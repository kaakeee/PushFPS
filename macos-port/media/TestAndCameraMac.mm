// SPDX-License-Identifier: GPL-3.0-or-later
#import <AVFoundation/AVFoundation.h>
#import <Accelerate/Accelerate.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include "TestAndCameraMac.h"
#include "veyra/Log.h"
#include "veyra/portable/Image.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <thread>

namespace pushfps_mac {
namespace {

using Clock = std::chrono::steady_clock;

int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

void fillRect(veyra::portable::Bgra& img, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b) {
    x0 = std::clamp(x0, 0, img.width);
    x1 = std::clamp(x1, 0, img.width);
    y0 = std::clamp(y0, 0, img.height);
    y1 = std::clamp(y1, 0, img.height);
    for (int y = y0; y < y1; ++y) {
        uint8_t* p = img.pixel(x0, y);
        for (int x = x0; x < x1; ++x) {
            p[0] = b; p[1] = g; p[2] = r; p[3] = 255;
            p += 4;
        }
    }
}

void drawBorderRect(veyra::portable::Bgra& img, int x0, int y0, int x1, int y1, int t, uint8_t r, uint8_t g, uint8_t b) {
    fillRect(img, x0, y0, x1, y0 + t, r, g, b);
    fillRect(img, x0, y1 - t, x1, y1, r, g, b);
    fillRect(img, x0, y0, x0 + t, y1, r, g, b);
    fillRect(img, x1 - t, y0, x1, y1, r, g, b);
}

// 1280x720 synthetic 30 FPS scene with smooth horizontal camera pan + static GTA VI corner HUD elements
// so 30->120 FPS motion interpolation and GTA VI HUD protection are immediately visible.
veyra::portable::Bgra renderTestFrame(int w, int h, double sec) {
    veyra::portable::Bgra img(w, h);
    const int pan = int(std::fmod(sec * 260.0, double(w)));
    for (int y = 0; y < h; ++y) {
        const float yf = float(y) / float(h);
        const uint8_t bgR = uint8_t(18 + 38 * yf);
        const uint8_t bgG = uint8_t(22 + 30 * yf);
        const uint8_t bgB = uint8_t(36 + 52 * yf);
        uint8_t* row = img.pixel(0, y);
        for (int x = 0; x < w; ++x) {
            const int wx = (x + pan) % 160;
            const bool stripe = (wx < 8);
            const bool gridY = ((y % 90) < 3);
            row[0] = stripe ? 95 : (gridY ? 60 : bgB);
            row[1] = stripe ? 235 : (gridY ? 55 : bgG);
            row[2] = stripe ? 130 : (gridY ? 45 : bgR);
            row[3] = 255;
            row += 4;
        }
    }

    // Moving high-contrast sunset car/orb across the middle
    const int cx = int(std::fmod(sec * 420.0, double(w + 180))) - 90;
    const int cy = h / 2 + int(std::sin(sec * 2.4) * 110.0);
    const int rad = 54;
    for (int y = std::max(0, cy - rad); y < std::min(h, cy + rad); ++y) {
        for (int x = std::max(0, cx - rad); x < std::min(w, cx + rad); ++x) {
            const int dx = x - cx, dy = y - cy;
            if (dx * dx + dy * dy <= rad * rad) {
                uint8_t* p = img.pixel(x, y);
                p[0] = 66; p[1] = 175; p[2] = 255; p[3] = 255;
            }
        }
    }

    // Static GTA VI-style corner HUD elements (inside the exact GTA VI preset boxes):
    // 1. Bottom-left minimap {0.012, 0.72, 0.19, 0.97}
    fillRect(img, int(w * 0.018), int(h * 0.735), int(w * 0.184), int(h * 0.955), 24, 34, 42);
    drawBorderRect(img, int(w * 0.018), int(h * 0.735), int(w * 0.184), int(h * 0.955), 3, 137, 245, 42);
    fillRect(img, int(w * 0.03), int(h * 0.925), int(w * 0.10), int(h * 0.942), 80, 220, 100);
    fillRect(img, int(w * 0.11), int(h * 0.925), int(w * 0.172), int(h * 0.942), 70, 175, 250);

    // 2. Top-left health/focus bar {0.012, 0.02, 0.20, 0.10}
    fillRect(img, int(w * 0.018), int(h * 0.03), int(w * 0.192), int(h * 0.088), 22, 24, 30);
    fillRect(img, int(w * 0.026), int(h * 0.044), int(w * 0.165), int(h * 0.062), 137, 245, 42);
    fillRect(img, int(w * 0.026), int(h * 0.068), int(w * 0.135), int(h * 0.080), 255, 195, 50);

    // 3. Top-right wanted stars + cash {0.80, 0.02, 0.99, 0.14}
    fillRect(img, int(w * 0.808), int(h * 0.03), int(w * 0.982), int(h * 0.13), 22, 24, 30);
    for (int s = 0; s < 5; ++s) {
        const int sx = int(w * 0.82) + s * 36;
        fillRect(img, sx, int(h * 0.048), sx + 22, int(h * 0.078), 255, 220, 60);
    }
    fillRect(img, int(w * 0.82), int(h * 0.095), int(w * 0.965), int(h * 0.115), 95, 235, 120);

    return img;
}

} // namespace

} // namespace pushfps_mac

@interface PushFPSCameraDelegate : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property (nonatomic, assign) pushfps_mac::MetalEngineMac* engine;
@end

@implementation PushFPSCameraDelegate
- (void)captureOutput:(AVCaptureOutput*)output didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer fromConnection:(AVCaptureConnection*)connection {
    (void)output; (void)connection;
    if (!self.engine) return;
    CVImageBufferRef img = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!img) return;
    CVPixelBufferLockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
    const int w = int(CVPixelBufferGetWidth(img));
    const int h = int(CVPixelBufferGetHeight(img));
    const OSType fmt = CVPixelBufferGetPixelFormatType(img);
    veyra::portable::Bgra out(w, h);
    if (fmt == kCVPixelFormatType_32BGRA) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(img));
        const size_t stride = CVPixelBufferGetBytesPerRow(img);
        for (int y = 0; y < h; ++y) {
            std::memcpy(out.pixel(0, y), src + size_t(y) * stride, size_t(w) * 4);
        }
    }
    CVPixelBufferUnlockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
    self.engine->pushBgra(out, pushfps_mac::nowNs());
}
@end

namespace pushfps_mac {

struct LocalSourcesMac::Impl {
    std::shared_ptr<MetalEngineMac> engine;
    std::atomic<bool> stopFlag{false};
    std::atomic<bool> isRunning{false};
    std::mutex mutex;
    std::string kind;
    std::thread testThread;
    AVCaptureSession* captureSession = nil;
    PushFPSCameraDelegate* cameraDelegate = nil;
};

LocalSourcesMac::LocalSourcesMac(std::shared_ptr<MetalEngineMac> engine)
    : impl_(std::make_unique<Impl>()) {
    impl_->engine = std::move(engine);
}

LocalSourcesMac::~LocalSourcesMac() { stop(); }

std::vector<CaptureDeviceInfo> LocalSourcesMac::listCaptureDevices() const {
    std::vector<CaptureDeviceInfo> out;
    @autoreleasepool {
        NSMutableArray<AVCaptureDeviceType>* types = [NSMutableArray arrayWithObject:AVCaptureDeviceTypeBuiltInWideAngleCamera];
        if (@available(macOS 14.0, *)) {
            [types addObject:AVCaptureDeviceTypeExternal];
        }
        AVCaptureDeviceDiscoverySession* ds = [AVCaptureDeviceDiscoverySession
            discoverySessionWithDeviceTypes:types mediaType:AVMediaTypeVideo position:AVCaptureDevicePositionUnspecified];
        for (AVCaptureDevice* dev in ds.devices) {
            CaptureDeviceInfo info;
            info.uniqueId = dev.uniqueID ? dev.uniqueID.UTF8String : "";
            info.name = dev.localizedName ? dev.localizedName.UTF8String : "Capture Device";
            out.push_back(std::move(info));
        }
    }
    return out;
}

bool LocalSourcesMac::startTestPattern(bool uneven) {
    stop();
    impl_->engine->reset();
    impl_->stopFlag = false;
    impl_->isRunning = true;
    {
        std::lock_guard lock(impl_->mutex);
        impl_->kind = "test";
    }
    impl_->testThread = std::thread([this, uneven] {
        // 30 FPS game carried inside a 60 Hz signal (each real picture repeated twice, matching Xbox Series S).
        const auto start = Clock::now();
        int64_t tick = 0;
        veyra::portable::Bgra current;
        int64_t lastGameIndex = -1;
        while (!impl_->stopFlag.load()) {
            const int64_t gameIndex = uneven ? ((tick / 3) * 2 + ((tick % 3) >= 1 ? 1 : 0)) : (tick / 2);
            if (gameIndex != lastGameIndex) {
                current = renderTestFrame(1280, 720, double(gameIndex) / 30.0);
                lastGameIndex = gameIndex;
            }
            impl_->engine->pushBgra(current, nowNs());
            ++tick;
            const auto next = start + std::chrono::microseconds(tick * 16667LL);
            std::this_thread::sleep_until(next);
        }
    });
    return true;
}

bool LocalSourcesMac::startCamera(const std::string& uniqueId) {
    stop();
    impl_->engine->reset();
    @autoreleasepool {
        AVCaptureDevice* dev = [AVCaptureDevice deviceWithUniqueID:[NSString stringWithUTF8String:uniqueId.c_str()]];
        if (!dev) return false;
        NSError* err = nil;
        AVCaptureDeviceInput* input = [AVCaptureDeviceInput deviceInputWithDevice:dev error:&err];
        if (!input || err) return false;

        AVCaptureSession* session = [[AVCaptureSession alloc] init];
        if (![session canAddInput:input]) return false;
        [session addInput:input];

        AVCaptureVideoDataOutput* output = [[AVCaptureVideoDataOutput alloc] init];
        output.alwaysDiscardsLateVideoFrames = YES;
        output.videoSettings = @{(__bridge NSString*)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA)};

        PushFPSCameraDelegate* del = [[PushFPSCameraDelegate alloc] init];
        del.engine = impl_->engine.get();
        dispatch_queue_t q = dispatch_queue_create("io.github.dosukasol.pushfps.capture", DISPATCH_QUEUE_SERIAL);
        [output setSampleBufferDelegate:del queue:q];
        if (![session canAddOutput:output]) return false;
        [session addOutput:output];

        impl_->captureSession = session;
        impl_->cameraDelegate = del;
        impl_->isRunning = true;
        {
            std::lock_guard lock(impl_->mutex);
            impl_->kind = "camera";
        }
        [session startRunning];
        return true;
    }
}

void LocalSourcesMac::stop() {
    impl_->stopFlag = true;
    if (impl_->testThread.joinable()) impl_->testThread.join();
    @autoreleasepool {
        if (impl_->captureSession) {
            [impl_->captureSession stopRunning];
            impl_->captureSession = nil;
        }
        impl_->cameraDelegate = nil;
    }
    impl_->isRunning = false;
    std::lock_guard lock(impl_->mutex);
    impl_->kind.clear();
}

bool LocalSourcesMac::running() const { return impl_->isRunning.load(); }

std::string LocalSourcesMac::activeKind() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->kind;
}

} // namespace pushfps_mac
