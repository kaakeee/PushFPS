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

@implementation PushFPSCameraDelegate {
    uint64_t _frameCount;
    std::chrono::steady_clock::time_point _lastLog;
}

- (void)captureOutput:(AVCaptureOutput*)output didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer fromConnection:(AVCaptureConnection*)connection {
    (void)output; (void)connection;
    if (!self.engine) return;
    CVImageBufferRef img = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!img) return;

    const int64_t arrivalNs = pushfps_mac::nowNs();
    const CMTime pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer);
    int64_t ptsNs = 0;
    if (CMTIME_IS_NUMERIC(pts) && pts.timescale > 0) {
        ptsNs = int64_t(double(pts.value) * (1e9 / double(pts.timescale)));
    }

    const OSType fmt = CVPixelBufferGetPixelFormatType(img);
    const int w = int(CVPixelBufferGetWidth(img));
    const int h = int(CVPixelBufferGetHeight(img));

    // Zero-copy fast path: UVC NV12 (420v / 420f) IOSurface directly into Apple M4 Metal + MetalFX 4K!
    if (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
        fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) {
        self.engine->pushNv12(img, arrivalNs, ptsNs);
    } else if (fmt == kCVPixelFormatType_32BGRA) {
        CVPixelBufferLockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
        veyra::portable::Bgra out(w, h);
        const uint8_t* src = reinterpret_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(img));
        const size_t stride = CVPixelBufferGetBytesPerRow(img);
        for (int y = 0; y < h; ++y) {
            std::memcpy(out.pixel(0, y), src + size_t(y) * stride, size_t(w) * 4);
        }
        CVPixelBufferUnlockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
        self.engine->pushBgra(out, arrivalNs);
    }

    ++_frameCount;
    const auto now = std::chrono::steady_clock::now();
    if (_frameCount == 1 || _frameCount == 60 || (now - _lastLog >= std::chrono::seconds(5))) {
        _lastLog = now;
        const auto es = self.engine->stats();
        veyra::log::info("hdmi-stats", "res=" + std::to_string(w) + "x" + std::to_string(h) +
                         " frames=" + std::to_string(_frameCount) +
                         " nv12=" + std::string((fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange || fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) ? "1" : "0") +
                         " metal=" + std::string(es.metalGpuActive ? "1" : "0") +
                         " pass=" + std::string(es.autoPassthrough ? "1" : "0") +
                         " sigHz=" + std::to_string(es.transportFps).substr(0, 4) +
                         " gameFps=" + std::to_string(es.contentFps).substr(0, 4) +
                         " outFps=" + std::to_string(es.outputFps).substr(0, 4) +
                         " drawHz=" + std::to_string(es.displayHz).substr(0, 4) +
                         " estMs=" + std::to_string(es.estimateMs).substr(0, 4) +
                         " latMs=" + std::to_string(es.latencyMs).substr(0, 4));
    }
}
@end

namespace pushfps_mac {
namespace {

bool looksLikeExternalCaptureCard(AVCaptureDevice* dev) {
    if (!dev) return false;
    NSString* model = dev.modelID ?: @"";
    NSString* name = dev.localizedName ?: @"";
    // Continuity iPhone camera reports external on macOS 14+, exclude iPhone/iPad from HDMI capture priority
    if ([model rangeOfString:@"iPhone" options:NSCaseInsensitiveSearch].location != NSNotFound ||
        [model rangeOfString:@"iPad" options:NSCaseInsensitiveSearch].location != NSNotFound) {
        return false;
    }
    if (@available(macOS 14.0, *)) {
        if ([dev.deviceType isEqualToString:AVCaptureDeviceTypeExternal]) return true;
    }
    NSArray<NSString*>* keywords = @[@"USB", @"HDMI", @"Capture", @"Elgato", @"AVerMedia", @"Cam Link", @"ShadowCast", @"UGREEN", @"Video", @"EVGA", @"Ezcap"];
    for (NSString* kw in keywords) {
        if ([name rangeOfString:kw options:NSCaseInsensitiveSearch].location != NSNotFound ||
            [model rangeOfString:kw options:NSCaseInsensitiveSearch].location != NSNotFound) {
            return true;
        }
    }
    return false;
}

AVCaptureDevice* findMatchingHdmiAudioDevice(AVCaptureDevice* videoDev) {
    NSMutableArray<AVCaptureDeviceType>* types = [NSMutableArray arrayWithObject:AVCaptureDeviceTypeMicrophone];
    if (@available(macOS 14.0, *)) {
        [types addObject:AVCaptureDeviceTypeExternal];
    }
    AVCaptureDeviceDiscoverySession* ads = [AVCaptureDeviceDiscoverySession
        discoverySessionWithDeviceTypes:types mediaType:AVMediaTypeAudio position:AVCaptureDevicePositionUnspecified];

    NSString* vName = videoDev ? (videoDev.localizedName ?: @"") : @"";
    AVCaptureDevice* best = nil;
    int bestScore = 0;

    for (AVCaptureDevice* a in ads.devices) {
        NSString* uid = a.uniqueID ?: @"";
        NSString* name = a.localizedName ?: @"";
        NSString* mfg = a.manufacturer ?: @"";
        // Never select built-in laptop mic, iPhone mic, or virtual meeting loopbacks!
        if ([uid rangeOfString:@"BuiltIn" options:NSCaseInsensitiveSearch].location != NSNotFound ||
            [mfg rangeOfString:@"Apple" options:NSCaseInsensitiveSearch].location != NSNotFound ||
            [mfg rangeOfString:@"Microsoft" options:NSCaseInsensitiveSearch].location != NSNotFound ||
            [name rangeOfString:@"Teams" options:NSCaseInsensitiveSearch].location != NSNotFound) {
            continue;
        }
        int score = 0;
        if ([uid rangeOfString:@"AppleUSBAudioEngine" options:NSCaseInsensitiveSearch].location != NSNotFound) score += 20;
        if ([mfg rangeOfString:@"MACROSILICON" options:NSCaseInsensitiveSearch].location != NSNotFound) score += 30;
        if ([name rangeOfString:@"USB" options:NSCaseInsensitiveSearch].location != NSNotFound ||
            [name rangeOfString:@"HDMI" options:NSCaseInsensitiveSearch].location != NSNotFound ||
            [name rangeOfString:@"Digital Audio" options:NSCaseInsensitiveSearch].location != NSNotFound ||
            [name rangeOfString:@"Elgato" options:NSCaseInsensitiveSearch].location != NSNotFound ||
            [name rangeOfString:@"AVerMedia" options:NSCaseInsensitiveSearch].location != NSNotFound ||
            [name rangeOfString:@"Capture" options:NSCaseInsensitiveSearch].location != NSNotFound) {
            score += 25;
        }
        if (vName.length > 0 && [uid rangeOfString:vName options:NSCaseInsensitiveSearch].location != NSNotFound) {
            score += 25;
        }
        if (score > bestScore) {
            bestScore = score;
            best = a;
        }
    }
    return best;
}

struct CaptureFormatChoice {
    AVCaptureDeviceFormat* fmt = nil;
    CMTime dur = kCMTimeInvalid;
};

CaptureFormatChoice selectOptimalCaptureFormat(AVCaptureDevice* dev, int preferredMode) {
    // preferredMode:
    //   0 = 1080p 30 Hz
    //   1 = 2K (2560x1440) 30 Hz
    //   2 = 1080p 60 Hz
    //   3 = 2K (2560x1440) 60 Hz (gracefully falls back to 2K 30 Hz if card caps 1440p at 30 Hz)
    const bool want1440p = (preferredMode == 1 || preferredMode == 3);
    const bool want60Hz  = (preferredMode == 2 || preferredMode == 3);
    NSString* uid = dev.uniqueID ?: @"";
    NSString* model = dev.modelID ?: @"";
    const bool isMs2109 = ([uid rangeOfString:@"534d2109" options:NSCaseInsensitiveSearch].location != NSNotFound) ||
                          ([model rangeOfString:@"VendorID_21325" options:NSCaseInsensitiveSearch].location != NSNotFound &&
                           [model rangeOfString:@"ProductID_8457" options:NSCaseInsensitiveSearch].location != NSNotFound);

    CaptureFormatChoice choice;
    AVCaptureDeviceFormat* bestFmt = nil;
    AVFrameRateRange* bestRange = nil;
    double bestScore = -1.0;

    for (AVCaptureDeviceFormat* f in dev.formats) {
        CMFormatDescriptionRef desc = f.formatDescription;
        const CMVideoDimensions dim = CMVideoFormatDescriptionGetDimensions(desc);
        if (dim.width < 640 || dim.height < 480 || dim.width > 3840 || dim.height > 2160) continue;
        const double aspect = double(dim.width) / double(std::max(1, dim.height));
        const bool is16by9 = std::fabs(aspect - (16.0 / 9.0)) < 0.05;
        const bool is1080p = (dim.width == 1920 && dim.height == 1080);

        const FourCharCode sub = CMFormatDescriptionGetMediaSubType(desc);
        const bool isNv12 = (sub == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
                             sub == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange);

        for (AVFrameRateRange* r in f.videoSupportedFrameRateRanges) {
            const double maxFps = std::min(120.0, r.maxFrameRate);
            if (maxFps < 24.0) continue;
            // MS2109 USB 2.0 bogus 60.00024 Hz descriptor throttles to 25 Hz -> skip >31 Hz on MS2109
            if (isMs2109 && dim.height >= 1080 && maxFps > 31.0) continue;

            const bool is1440p = (dim.width == 2560 && dim.height == 1440);
            const bool is30Hz = (maxFps >= 29.5 && maxFps <= 30.5);
            const bool is60Hz = (maxFps >= 59.0 && maxFps <= 61.0);
            double score = 0.0;
            if (want1440p) {
                if (is1440p) score += 260000.0;
                else if (is1080p) score += 200000.0;
                if (dim.height > 1440) score -= 120000.0;
            } else {
                if (is1080p) score += 260000.0;
                if (dim.height > 1080) score -= 120000.0;
            }
            if (want60Hz) {
                if (is60Hz) score += 140000.0;
                else if (is30Hz) score += 90000.0;
            } else {
                if (is30Hz) score += 140000.0;
            }
            if (is16by9) score += 40000.0;
            if (isNv12) score += 20000.0;
            const int32_t capH = want1440p ? 1440 : 1080;
            score += double(std::min<int32_t>(dim.height, capH)) * 10.0;
            if (score > bestScore) {
                bestScore = score;
                bestFmt = f;
                bestRange = r;
            }
        }
    }

    if (bestFmt && bestRange) {
        choice.fmt = bestFmt;
        choice.dur = bestRange.minFrameDuration;
        NSError* lockErr = nil;
        if ([dev lockForConfiguration:&lockErr]) {
            dev.activeFormat = choice.fmt;
            dev.activeVideoMinFrameDuration = choice.dur;
            dev.activeVideoMaxFrameDuration = choice.dur;
            [dev unlockForConfiguration];

            const CMVideoDimensions d = CMVideoFormatDescriptionGetDimensions(bestFmt.formatDescription);
            const FourCharCode sub = CMFormatDescriptionGetMediaSubType(bestFmt.formatDescription);
            char fcc[5] = {
                char((sub >> 24) & 0xFF), char((sub >> 16) & 0xFF),
                char((sub >> 8) & 0xFF), char(sub & 0xFF), 0
            };
            const double appliedFps = (choice.dur.value > 0 && choice.dur.timescale > 0)
                ? (double(choice.dur.timescale) / double(choice.dur.value))
                : bestRange.maxFrameRate;
            veyra::log::info("hdmi-capture", std::string("Configured ") +
                             (dev.localizedName ? dev.localizedName.UTF8String : "Capture Card") +
                             " [30Hz lock] -> " + std::to_string(d.width) + "x" + std::to_string(d.height) +
                             " fourcc=" + fcc + " @ " + std::to_string(appliedFps).substr(0, 5) + " Hz");
        }
    }
    return choice;
}

} // namespace

struct LocalSourcesMac::Impl {
    std::shared_ptr<MetalEngineMac> engine;
    std::atomic<bool> stopFlag{false};
    std::atomic<bool> isRunning{false};
    std::mutex mutex;
    std::string kind;
    std::string deviceId;
    int preferredCaptureMode = 1; // 0 = 1080p 30 Hz, 1 = 2K (2560x1440) 30 Hz
    std::thread testThread;
    AVCaptureSession* captureSession = nil;
    PushFPSCameraDelegate* cameraDelegate = nil;
    AVCaptureAudioPreviewOutput* audioPreview = nil;
    bool audioEnabled = true;
    float audioVolume = 1.0f;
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
            info.isExternalCapture = looksLikeExternalCaptureCard(dev);
            out.push_back(std::move(info));
        }
    }
    // Sort external HDMI capture cards FIRST so USB Video / Elgato / AVerMedia is auto-selected over built-in webcam!
    std::stable_sort(out.begin(), out.end(), [](const CaptureDeviceInfo& a, const CaptureDeviceInfo& b) {
        return a.isExternalCapture > b.isExternalCapture;
    });
    return out;
}

bool LocalSourcesMac::startTestPattern(bool uneven) {
    stop();
    impl_->engine->reset();
    impl_->engine->setDirectCapture(false);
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
    impl_->engine->setDirectCapture(true);
    int mode = 1;
    {
        std::lock_guard lock(impl_->mutex);
        mode = impl_->preferredCaptureMode;
    }
    @autoreleasepool {
        const AVAuthorizationStatus vAuth = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
        if (vAuth == AVAuthorizationStatusDenied || vAuth == AVAuthorizationStatusRestricted) {
            veyra::log::warn("hdmi-capture", "macOS Camera permission denied for PushFPS");
            return false;
        }
        if (vAuth == AVAuthorizationStatusNotDetermined) {
            veyra::log::info("hdmi-capture", "Requesting macOS Camera permission for HDMI capture card...");
            const std::string uidCopy = uniqueId;
            [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo completionHandler:^(BOOL granted) {
                if (granted) {
                    dispatch_async(dispatch_get_main_queue(), ^{
                        this->startCamera(uidCopy);
                    });
                } else {
                    veyra::log::warn("hdmi-capture", "User declined macOS Camera permission");
                }
            }];
            return true;
        }

        AVCaptureDevice* dev = [AVCaptureDevice deviceWithUniqueID:[NSString stringWithUTF8String:uniqueId.c_str()]];
        if (!dev) {
            veyra::log::warn("hdmi-capture", "Capture device not found: " + uniqueId);
            return false;
        }

        // Pick optimal 2K30 or 1080p30 format BEFORE session preset
        const CaptureFormatChoice choice = selectOptimalCaptureFormat(dev, mode);
        const CMTime lockedDur = choice.dur;
        const CMVideoDimensions chosenDim = choice.fmt
            ? CMVideoFormatDescriptionGetDimensions(choice.fmt.formatDescription)
            : CMVideoDimensions{1920, 1080};

        AVCaptureSession* session = [[AVCaptureSession alloc] init];
        [session beginConfiguration];

        // Only apply 1080p preset when targeting 1080p; for 1440p we lock activeFormat directly after commit!
        if (chosenDim.height <= 1080 && [session canSetSessionPreset:AVCaptureSessionPreset1920x1080]) {
            session.sessionPreset = AVCaptureSessionPreset1920x1080;
        }

        NSError* err = nil;
        AVCaptureDeviceInput* input = [AVCaptureDeviceInput deviceInputWithDevice:dev error:&err];
        if (!input || err || ![session canAddInput:input]) {
            [session commitConfiguration];
            veyra::log::error("hdmi-capture", std::string("Failed to add video input: ") +
                              (err ? err.localizedDescription.UTF8String : "canAddInput=NO"));
            return false;
        }
        [session addInput:input];

        AVCaptureVideoDataOutput* output = [[AVCaptureVideoDataOutput alloc] init];
        output.alwaysDiscardsLateVideoFrames = YES;
        output.videoSettings = @{
            (__bridge NSString*)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),
            (__bridge NSString*)kCVPixelBufferWidthKey: @(chosenDim.width),
            (__bridge NSString*)kCVPixelBufferHeightKey: @(chosenDim.height),
            (__bridge NSString*)kCVPixelBufferMetalCompatibilityKey: @YES,
        };

        PushFPSCameraDelegate* del = [[PushFPSCameraDelegate alloc] init];
        del.engine = impl_->engine.get();
        dispatch_queue_t q = dispatch_queue_create("io.github.dosukasol.pushfps.capture",
                                                   dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
        [output setSampleBufferDelegate:del queue:q];
        if (![session canAddOutput:output]) {
            [session commitConfiguration];
            return false;
        }
        [session addOutput:output];

        if (CMTIME_IS_VALID(lockedDur)) {
            if (AVCaptureConnection* conn = [output connectionWithMediaType:AVMediaTypeVideo]) {
                if (conn.isVideoMinFrameDurationSupported) {
                    conn.videoMinFrameDuration = lockedDur;
                }
                if (conn.isVideoMaxFrameDurationSupported) {
                    conn.videoMaxFrameDuration = lockedDur;
                }
            }
        }

        // Attach matching USB/HDMI Digital Audio input -> default output (e.g. SAMSUNG 4K HDMI TV) when authorized
        AVCaptureAudioPreviewOutput* previewOut = nil;
        if (AVCaptureDevice* audioDev = findMatchingHdmiAudioDevice(dev)) {
            const AVAuthorizationStatus aAuth = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
            if (aAuth == AVAuthorizationStatusAuthorized) {
                NSError* aErr = nil;
                AVCaptureDeviceInput* aIn = [AVCaptureDeviceInput deviceInputWithDevice:audioDev error:&aErr];
                if (aIn && !aErr && [session canAddInput:aIn]) {
                    [session addInput:aIn];
                    previewOut = [[AVCaptureAudioPreviewOutput alloc] init];
                    previewOut.volume = impl_->audioEnabled ? impl_->audioVolume : 0.0f;
                    if ([session canAddOutput:previewOut]) {
                        [session addOutput:previewOut];
                        veyra::log::info("hdmi-audio", std::string("Routing HDMI audio from ") +
                                         (audioDev.localizedName ? audioDev.localizedName.UTF8String : "USB Audio") +
                                         " to system output");
                    }
                }
            } else if (aAuth == AVAuthorizationStatusNotDetermined) {
                const std::string uidCopy = uniqueId;
                [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL granted) {
                    if (granted && this->running() && this->activeKind() == "camera") {
                        dispatch_async(dispatch_get_main_queue(), ^{
                            this->startCamera(uidCopy);
                        });
                    }
                }];
            }
        }

        [session commitConfiguration];

        // Lock exact format & 30 Hz duration AFTER commitConfiguration so AVCaptureSessionPresetHigh cannot override it
        if (choice.fmt && CMTIME_IS_VALID(lockedDur)) {
            NSError* preErr = nil;
            if ([dev lockForConfiguration:&preErr]) {
                dev.activeFormat = choice.fmt;
                dev.activeVideoMinFrameDuration = lockedDur;
                dev.activeVideoMaxFrameDuration = lockedDur;
                [dev unlockForConfiguration];
            }
        }

        {
            std::lock_guard lock(impl_->mutex);
            impl_->captureSession = session;
            impl_->cameraDelegate = del;
            impl_->audioPreview = previewOut;
            impl_->kind = "camera";
            impl_->deviceId = uniqueId;
        }
        impl_->isRunning = true;
        [session startRunning];
        if (choice.fmt && CMTIME_IS_VALID(lockedDur)) {
            NSError* relockErr = nil;
            if ([dev lockForConfiguration:&relockErr]) {
                if (dev.activeFormat != choice.fmt) {
                    dev.activeFormat = choice.fmt;
                }
                dev.activeVideoMinFrameDuration = lockedDur;
                dev.activeVideoMaxFrameDuration = lockedDur;
                [dev unlockForConfiguration];
            }
            const CMVideoDimensions finalDim = CMVideoFormatDescriptionGetDimensions(dev.activeFormat.formatDescription);
            const CMTime finalDur = dev.activeVideoMinFrameDuration;
            const double finalHz = (finalDur.value > 0 && finalDur.timescale > 0)
                ? (double(finalDur.timescale) / double(finalDur.value))
                : 0.0;
            veyra::log::info("hdmi-capture", std::string("HDMI capture active on ") +
                             (dev.localizedName ? dev.localizedName.UTF8String : uniqueId) +
                             " (" + std::to_string(finalDim.width) + "x" + std::to_string(finalDim.height) +
                             " @ " + std::to_string(finalHz).substr(0, 5) + " Hz)");
        } else {
            veyra::log::info("hdmi-capture", std::string("HDMI capture active on ") +
                             (dev.localizedName ? dev.localizedName.UTF8String : uniqueId));
        }
        return true;
    }
}

void LocalSourcesMac::setPreferredCaptureMode(int mode) {
    std::lock_guard lock(impl_->mutex);
    impl_->preferredCaptureMode = std::clamp(mode, 0, 3);
}

int LocalSourcesMac::preferredCaptureMode() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->preferredCaptureMode;
}

void LocalSourcesMac::setAudioEnabled(bool enabled) {
    std::lock_guard lock(impl_->mutex);
    impl_->audioEnabled = enabled;
    if (impl_->audioPreview) {
        impl_->audioPreview.volume = enabled ? impl_->audioVolume : 0.0f;
    }
}

void LocalSourcesMac::setAudioVolume(float volume) {
    std::lock_guard lock(impl_->mutex);
    impl_->audioVolume = std::clamp(volume, 0.0f, 1.0f);
    if (impl_->audioPreview) {
        impl_->audioPreview.volume = impl_->audioEnabled ? impl_->audioVolume : 0.0f;
    }
}

void LocalSourcesMac::stop() {
    impl_->stopFlag = true;
    if (impl_->testThread.joinable()) impl_->testThread.join();
    @autoreleasepool {
        AVCaptureSession* sess = nil;
        {
            std::lock_guard lock(impl_->mutex);
            sess = impl_->captureSession;
            impl_->captureSession = nil;
            impl_->cameraDelegate = nil;
            impl_->audioPreview = nil;
            impl_->kind.clear();
            impl_->deviceId.clear();
        }
        if (sess) {
            [sess stopRunning];
        }
    }
    impl_->engine->setDirectCapture(false);
    impl_->isRunning = false;
}

bool LocalSourcesMac::running() const { return impl_->isRunning.load(); }

std::string LocalSourcesMac::activeKind() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->kind;
}

std::string LocalSourcesMac::activeDeviceId() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->deviceId;
}

} // namespace pushfps_mac
