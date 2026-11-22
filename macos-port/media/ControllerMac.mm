// SPDX-License-Identifier: GPL-3.0-or-later
#import <CoreHaptics/CoreHaptics.h>
#import <Foundation/Foundation.h>
#import <GameController/GameController.h>
#import <IOKit/IOKitLib.h>
#import <IOKit/usb/IOUSBLib.h>

#include "ControllerMac.h"
#include "veyra/Log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>

namespace pushfps_mac {
namespace {

int16_t axisToInt16(float value) {
    if (!std::isfinite(value)) return 0;
    const float clamped = std::clamp(value, -1.0f, 1.0f);
    const int v = int(std::lround(clamped * 32767.0f));
    return int16_t(std::clamp(v, -32767, 32767));
}

uint16_t triggerToUint16(float value) {
    if (!std::isfinite(value)) return 0;
    const float clamped = std::clamp(value, 0.0f, 1.0f);
    return uint16_t(std::lround(clamped * 65535.0f));
}

// Checks IOKit USB registry for Microsoft (VID 0x045E) gamepads to diagnose USB-C cable/permission state.
std::pair<bool, std::string> probeMicrosoftUsbController() {
    CFMutableDictionaryRef matching = IOServiceMatching(kIOUSBDeviceClassName);
    if (!matching) return {false, {}};
    io_iterator_t iter = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iter) != KERN_SUCCESS) {
        return {false, {}};
    }
    bool found = false;
    std::string productName;
    io_service_t dev = 0;
    while ((dev = IOIteratorNext(iter)) != 0) {
        CFTypeRef vidRef = IORegistryEntryCreateCFProperty(dev, CFSTR("idVendor"), kCFAllocatorDefault, 0);
        int vid = 0;
        if (vidRef && CFGetTypeID(vidRef) == CFNumberGetTypeID()) {
            CFNumberGetValue((CFNumberRef)vidRef, kCFNumberIntType, &vid);
        }
        if (vidRef) CFRelease(vidRef);

        if (vid == 0x045E) {
            CFTypeRef prodRef = IORegistryEntryCreateCFProperty(dev, CFSTR("USB Product Name"), kCFAllocatorDefault, 0);
            std::string name;
            if (prodRef && CFGetTypeID(prodRef) == CFStringGetTypeID()) {
                char buf[256] = {};
                if (CFStringGetCString((CFStringRef)prodRef, buf, sizeof(buf), kCFStringEncodingUTF8)) {
                    name = buf;
                }
            }
            if (prodRef) CFRelease(prodRef);
            if (name.find("Controller") != std::string::npos || name.find("Xbox") != std::string::npos ||
                name.find("XBOX") != std::string::npos || name.find("Gamepad") != std::string::npos || name.empty()) {
                found = true;
                productName = name.empty() ? "Microsoft Xbox USB Controller" : name;
                IOObjectRelease(dev);
                break;
            }
        }
        IOObjectRelease(dev);
    }
    IOObjectRelease(iter);
    return {found, productName};
}

} // namespace

struct ControllerMac::Impl {
    std::mutex mutex;
    GCController* active = nil;
    id connectObserver = nil;
    id disconnectObserver = nil;
    CHHapticEngine* leftHaptics = nil;
    CHHapticEngine* rightHaptics = nil;
    bool started = false;
    std::chrono::steady_clock::time_point lastUsbProbe{};
    bool cachedUsbFound = false;
    std::string cachedUsbName;

    void configureController(GCController* controller) {
        if (!controller) return;
        if (controller.extendedGamepad) {
            // Prevent macOS from hijacking the Xbox/Nexus Guide button for Launchpad/Games.
            if (controller.extendedGamepad.buttonHome) {
                if (@available(macOS 13.0, *)) {
                    controller.extendedGamepad.buttonHome.preferredSystemGestureState = GCSystemGestureStateDisabled;
                }
            }
        }
        tearDownHaptics();
        if (controller.haptics) {
            @try {
                NSError* err = nil;
                leftHaptics = [controller.haptics createEngineWithLocality:GCHapticsLocalityLeftHandle];
                if (leftHaptics) [leftHaptics startAndReturnError:&err];
                rightHaptics = [controller.haptics createEngineWithLocality:GCHapticsLocalityRightHandle];
                if (rightHaptics) [rightHaptics startAndReturnError:&err];
            } @catch (NSException*) {
                tearDownHaptics();
            }
        }
        const char* cname = controller.vendorName ? controller.vendorName.UTF8String : "Xbox Controller";
        veyra::log::info("controller", std::string("connected: ") + cname +
                         (leftHaptics || rightHaptics ? " (haptics ready)" : " (no haptics on current transport)"));
    }

    void tearDownHaptics() {
        @try {
            if (leftHaptics) { [leftHaptics stopWithCompletionHandler:nil]; leftHaptics = nil; }
            if (rightHaptics) { [rightHaptics stopWithCompletionHandler:nil]; rightHaptics = nil; }
        } @catch (NSException*) {
            leftHaptics = nil;
            rightHaptics = nil;
        }
    }

    void pickActiveLocked() {
        NSArray<GCController*>* list = [GCController controllers];
        if (active && [list containsObject:active]) return;
        active = nil;
        tearDownHaptics();
        for (GCController* c in list) {
            if (c.extendedGamepad) {
                active = c;
                configureController(c);
                return;
            }
        }
    }

    veyra::xbox::GamepadFrame readLocked(GCController* controller) const {
        veyra::xbox::GamepadFrame f{};
        if (!controller || !controller.extendedGamepad) return f;
        GCExtendedGamepad* gp = controller.extendedGamepad;
        using namespace veyra::xbox;
        uint16_t btns = 0;
        if (gp.buttonA.pressed) btns |= BtnA;
        if (gp.buttonB.pressed) btns |= BtnB;
        if (gp.buttonX.pressed) btns |= BtnX;
        if (gp.buttonY.pressed) btns |= BtnY;
        if (gp.dpad.up.pressed) btns |= BtnUp;
        if (gp.dpad.down.pressed) btns |= BtnDown;
        if (gp.dpad.left.pressed) btns |= BtnLeft;
        if (gp.dpad.right.pressed) btns |= BtnRight;
        if (gp.leftShoulder.pressed) btns |= BtnLeftShoulder;
        if (gp.rightShoulder.pressed) btns |= BtnRightShoulder;
        if (gp.leftThumbstickButton && gp.leftThumbstickButton.pressed) btns |= BtnLeftThumb;
        if (gp.rightThumbstickButton && gp.rightThumbstickButton.pressed) btns |= BtnRightThumb;
        if (gp.buttonMenu.pressed) btns |= BtnMenu;
        if (gp.buttonOptions && gp.buttonOptions.pressed) btns |= BtnView;
        if (gp.buttonHome && gp.buttonHome.pressed) btns |= BtnNexus;

        f.index = 0;
        f.buttons = btns;
        // GCController thumbstick yAxis is already +1.0 UP / -1.0 DOWN, matching Xbox GamepadFrame.
        f.leftX = axisToInt16(gp.leftThumbstick.xAxis.value);
        f.leftY = axisToInt16(gp.leftThumbstick.yAxis.value);
        f.rightX = axisToInt16(gp.rightThumbstick.xAxis.value);
        f.rightY = axisToInt16(gp.rightThumbstick.yAxis.value);
        f.leftTrigger = triggerToUint16(gp.leftTrigger.value);
        f.rightTrigger = triggerToUint16(gp.rightTrigger.value);
        return f;
    }

    void playMotor(CHHapticEngine* engine, float intensity, float sharpness, double durationSec) {
        if (!engine || intensity <= 0.01f || durationSec <= 0.0) return;
        @try {
            NSError* err = nil;
            CHHapticEventParameter* pInt = [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticIntensity value:intensity];
            CHHapticEventParameter* pSharp = [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticSharpness value:sharpness];
            CHHapticEvent* ev = [[CHHapticEvent alloc] initWithEventType:CHHapticEventTypeHapticContinuous
                                                              parameters:@[pInt, pSharp]
                                                            relativeTime:0
                                                                duration:durationSec];
            CHHapticPattern* pat = [[CHHapticPattern alloc] initWithEvents:@[ev] parameters:@[] error:&err];
            if (pat && !err) {
                id<CHHapticPatternPlayer> player = [engine createPlayerWithPattern:pat error:&err];
                if (player && !err) [player startAtTime:CHHapticTimeImmediate error:&err];
            }
        } @catch (NSException*) {}
    }
};

ControllerMac::ControllerMac() : impl_(std::make_unique<Impl>()) {}
ControllerMac::~ControllerMac() { stop(); }

void ControllerMac::start() {
    std::lock_guard lock(impl_->mutex);
    if (impl_->started) return;
    impl_->started = true;
    @autoreleasepool {
        if (@available(macOS 11.3, *)) {
            GCController.shouldMonitorBackgroundEvents = YES;
        }
        Impl* raw = impl_.get();
        NSNotificationCenter* nc = [NSNotificationCenter defaultCenter];
        impl_->connectObserver = [nc addObserverForName:GCControllerDidConnectNotification
                                                 object:nil
                                                  queue:nil
                                             usingBlock:^(NSNotification* note) {
            std::lock_guard l(raw->mutex);
            GCController* c = note.object;
            if (c && c.extendedGamepad && !raw->active) {
                raw->active = c;
                raw->configureController(c);
            } else {
                raw->pickActiveLocked();
            }
        }];
        impl_->disconnectObserver = [nc addObserverForName:GCControllerDidDisconnectNotification
                                                    object:nil
                                                     queue:nil
                                                usingBlock:^(NSNotification* note) {
            std::lock_guard l(raw->mutex);
            if (raw->active == note.object) {
                veyra::log::info("controller", "controller disconnected");
                raw->active = nil;
                raw->tearDownHaptics();
                raw->pickActiveLocked();
            }
        }];
        impl_->pickActiveLocked();
    }
}

void ControllerMac::stop() {
    std::lock_guard lock(impl_->mutex);
    if (!impl_->started) return;
    impl_->started = false;
    @autoreleasepool {
        NSNotificationCenter* nc = [NSNotificationCenter defaultCenter];
        if (impl_->connectObserver) { [nc removeObserver:impl_->connectObserver]; impl_->connectObserver = nil; }
        if (impl_->disconnectObserver) { [nc removeObserver:impl_->disconnectObserver]; impl_->disconnectObserver = nil; }
        impl_->tearDownHaptics();
        impl_->active = nil;
    }
}

veyra::xbox::GamepadFrame ControllerMac::poll(bool focused) {
    if (!focused) return {};
    std::lock_guard lock(impl_->mutex);
    if (!impl_->active) impl_->pickActiveLocked();
    return impl_->readLocked(impl_->active);
}

ControllerStatus ControllerMac::status() {
    ControllerStatus s;
    std::lock_guard lock(impl_->mutex);
    if (!impl_->active) impl_->pickActiveLocked();
    if (impl_->active) {
        s.connected = true;
        s.name = impl_->active.vendorName ? std::string(impl_->active.vendorName.UTF8String) : "Xbox Controller";
        s.hapticsSupported = (impl_->leftHaptics != nil || impl_->rightHaptics != nil);
        s.liveFrame = impl_->readLocked(impl_->active);
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - impl_->lastUsbProbe > std::chrono::seconds(2)) {
        auto [found, prod] = probeMicrosoftUsbController();
        impl_->cachedUsbFound = found;
        impl_->cachedUsbName = std::move(prod);
        impl_->lastUsbProbe = now;
    }
    s.usbMicrosoftDetected = impl_->cachedUsbFound;
    s.usbProductName = impl_->cachedUsbName;
    return s;
}

void ControllerMac::applyVibration(const veyra::xbox::Vibration& v) {
    if (v.gamepad != 0) return;
    std::lock_guard lock(impl_->mutex);
    const double dur = std::clamp(double(v.durationMs ? v.durationMs : 250) / 1000.0, 0.02, 2.0);
    const float left = std::clamp(float(v.leftMotor) / 100.0f, 0.0f, 1.0f);
    const float right = std::clamp(float(v.rightMotor) / 100.0f, 0.0f, 1.0f);
    impl_->playMotor(impl_->leftHaptics, left, 0.25f, dur);
    impl_->playMotor(impl_->rightHaptics, right, 0.75f, dur);
}

void ControllerMac::stopVibration() {
    std::lock_guard lock(impl_->mutex);
    // Haptic events are short-duration continuous events; nothing held indefinitely.
}

} // namespace pushfps_mac
