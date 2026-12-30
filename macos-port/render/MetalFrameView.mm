// SPDX-License-Identifier: GPL-3.0-or-later
#import "MetalFrameView.h"
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/CAMetalLayer.h>

#include "veyra/Log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>

namespace {

struct FrameUniforms {
    simd_float4 viewRect;
    simd_float4 srcRect;
    float phase;
    float mode;
    float hudMaskOn;
    float hudBoxCount;
    simd_float2 frameSize;
    simd_float2 fieldGrid;
    float blockSize;
    float errLow;
    float errHigh;
    float hudFeatherPx;
    float brightness;
    float contrast;
    float saturation;
    float gamma;
    float showHudOutline;
    float isNv12;
    float sharpness;
    float deband;
    simd_float4 hudBoxes[4];
};

int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

@implementation PushFPSMetalView {
    id<MTLCommandQueue> _cmdQueue;
    id<MTLRenderPipelineState> _pipeline;
    id<MTLTexture> _blackRgba;
    id<MTLTexture> _blackR8;
    id<MTLTexture> _blackRg8;
    id<MTLTexture> _zeroFlow;
    id<MTLTexture> _zeroRifeGrids;
    uint64_t _lastPresentedRealId;

    std::mutex _engineMutex;
    std::shared_ptr<pushfps_mac::MetalEngineMac> _engine;
    std::function<void()> _onRealPresented;

    int _hudBoxCount;
    simd_float4 _hudBoxes[4];

    // Apple MetalFX hardware Spatial Super-Resolution (e.g. 1080p/1440p -> 4K 3840x2160 TV at 60/120 FPS)
    id<MTLFXSpatialScaler> _fxScaler;
    id<MTLTexture> _fxInTex;
    id<MTLTexture> _fxOutTex;
    int _fxInW, _fxInH, _fxOutW, _fxOutH;
    BOOL _metalFXActive;
    NSTrackingArea* _trackingArea;
    dispatch_source_t _highRateTimer;
    int _requestedFps;
}

@synthesize metalFXActive = _metalFXActive;

- (instancetype)initWithFrame:(NSRect)frameRect device:(id<MTLDevice>)device {
    id<MTLDevice> dev = device ?: MTLCreateSystemDefaultDevice();
    self = [super initWithFrame:frameRect device:dev];
    if (self) {
        _brightness = 0.0f;
        _contrast = 1.0f;
        _saturation = 1.0f;
        _gammaValue = 1.0f;
        _hudFeatherPx = 6.0f;
        _sharpness = 0.22f;
        _fillMode = 0;
        _upscaleMode = 1;
        _hudBoxCount = 0;
        _directPresent = NO;
        _requestedFps = 60;

        self.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
        self.clearColor = MTLClearColorMake(0.05, 0.055, 0.07, 1.0);
        [super setPreferredFramesPerSecond:60];
        self.autoResizeDrawable = NO;
        self.enableSetNeedsDisplay = NO;
        self.paused = NO;
        self.delegate = self;

        [self applyLayerSyncMode];

        [self setupMetalPipeline];
    }
    return self;
}

- (void)dealloc {
    if (_highRateTimer) {
        dispatch_source_cancel(_highRateTimer);
        _highRateTimer = nil;
    }
}

- (int)activeScreenMaxHz {
    NSScreen* scr = self.window.screen ?: [NSScreen mainScreen];
    const NSInteger hz = scr ? scr.maximumFramesPerSecond : 60;
    return (hz > 0) ? int(hz) : 60;
}

- (void)applyLayerSyncMode {
    const bool needUncapped120 = (_requestedFps >= 120 && [self activeScreenMaxHz] < 115);
    if ([self.layer isKindOfClass:[CAMetalLayer class]]) {
        CAMetalLayer* ml = (CAMetalLayer*)self.layer;
        // Keep maximumDrawableCount = 3 even with displaySyncEnabled = NO on macOS WindowServer:
        // maximumDrawableCount = 2 starves on WindowServer composition (~55-58 FPS), whereas 3 + displaySyncEnabled=NO
        // bypasses VSync hold latency completely while sustaining locked 60.0 / 120.0 FPS!
        ml.maximumDrawableCount = 3;
        ml.displaySyncEnabled = (_directPresent || needUncapped120) ? NO : YES;
    }
    [self updateHighRateTimer:needUncapped120];
}

- (void)updateHighRateTimer:(bool)enable120 {
    if (enable120) {
        if (!_highRateTimer) {
            self.paused = YES;
            self.enableSetNeedsDisplay = NO;
            dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, DISPATCH_TIMER_STRICT, dispatch_get_main_queue());
            const uint64_t intervalNs = 8'333'333ULL; // 120.00 Hz (8.333 ms)
            dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, 0), intervalNs, 250'000ULL);
            __weak PushFPSMetalView* weakSelf = self;
            dispatch_source_set_event_handler(timer, ^{
                PushFPSMetalView* strongSelf = weakSelf;
                if (strongSelf) {
                    [strongSelf draw];
                }
            });
            _highRateTimer = timer;
            dispatch_resume(timer);
            veyra::log::info("metal", "120 FPS high-precision render timer ACTIVE (generating 120 FPS on 60 Hz display for streaming / min scanout latency)");
        }
    } else {
        if (_highRateTimer) {
            dispatch_source_cancel(_highRateTimer);
            _highRateTimer = nil;
            veyra::log::info("metal", "120 FPS timer stopped; returning to native display cadence");
        }
        if (self.paused) {
            self.enableSetNeedsDisplay = NO;
            self.paused = NO;
        }
    }
}

- (void)setPreferredFramesPerSecond:(NSInteger)preferredFramesPerSecond {
    _requestedFps = int(preferredFramesPerSecond);
    [super setPreferredFramesPerSecond:preferredFramesPerSecond];
    [self applyLayerSyncMode];
}

- (void)setDirectPresent:(BOOL)directPresent {
    if (_directPresent != directPresent) {
        _directPresent = directPresent;
        [self applyLayerSyncMode];
        veyra::log::info("metal", std::string("CAMetalLayer presentation mode: ") +
                         (_directPresent ? "Direct Present (VSync OFF, min latency)"
                                         : "DisplaySync VSync ON (tear-free)"));
    }
}

- (void)updateDrawableResolution {
    const CGSize b = self.bounds.size;
    if (b.width < 16 || b.height < 16) return;
    static const CGFloat kHeights[3] = {1080.0, 1440.0, 2160.0};
    static const float kSharp[3] = {0.0f, 0.22f, 0.42f};
    const int idx = std::clamp(_upscaleMode, 0, 2);
    _sharpness = kSharp[idx];
    const CGFloat targetH = kHeights[idx];
    const CGFloat aspect = b.width / b.height;
    const CGFloat w = std::clamp(std::round(targetH * aspect), 640.0, 4096.0);
    const CGFloat h = std::clamp(std::round(targetH), 360.0, 2160.0);
    if (std::fabs(self.drawableSize.width - w) > 1.0 || std::fabs(self.drawableSize.height - h) > 1.0) {
        self.drawableSize = CGSizeMake(w, h);
    }
}

- (void)setUpscaleMode:(int)upscaleMode {
    const int clamped = std::clamp(upscaleMode, 0, 2);
    if (_upscaleMode != clamped) {
        _upscaleMode = clamped;
    }
    [self updateDrawableResolution];
}

- (void)layout {
    [super layout];
    [self updateDrawableResolution];
}

- (void)viewDidMoveToWindow {
    [super viewDidMoveToWindow];
    [self applyLayerSyncMode];
    [self updateDrawableResolution];
}

- (void)viewDidChangeBackingProperties {
    [super viewDidChangeBackingProperties];
    // Re-lock drawable resolution & refresh timer cleanly when dragged onto an external 120/144Hz monitor or 4K TV
    [self applyLayerSyncMode];
    [self updateDrawableResolution];
}

- (BOOL)ensureMetalFXForInputW:(int)inW inH:(int)inH outW:(int)outW outH:(int)outH {
    id<MTLDevice> dev = self.device;
    if (!dev || inW < 64 || inH < 64 || outW <= inW || outH <= inH) return NO;
    if (![MTLFXSpatialScalerDescriptor supportsDevice:dev]) return NO;
    if (_fxScaler && _fxInTex && _fxOutTex &&
        _fxInW == inW && _fxInH == inH && _fxOutW == outW && _fxOutH == outH) {
        return YES;
    }

    MTLFXSpatialScalerDescriptor* desc = [[MTLFXSpatialScalerDescriptor alloc] init];
    desc.colorTextureFormat = MTLPixelFormatBGRA8Unorm;
    desc.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
    desc.inputWidth = NSUInteger(inW);
    desc.inputHeight = NSUInteger(inH);
    desc.outputWidth = NSUInteger(outW);
    desc.outputHeight = NSUInteger(outH);
    desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;

    id<MTLFXSpatialScaler> scaler = [desc newSpatialScalerWithDevice:dev];
    if (!scaler) return NO;

    MTLTextureDescriptor* inDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:NSUInteger(inW)
                                                                                     height:NSUInteger(inH)
                                                                                  mipmapped:NO];
    inDesc.storageMode = MTLStorageModePrivate;
    inDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | scaler.colorTextureUsage;
    id<MTLTexture> inTex = [dev newTextureWithDescriptor:inDesc];

    MTLTextureDescriptor* outDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                       width:NSUInteger(outW)
                                                                                      height:NSUInteger(outH)
                                                                                   mipmapped:NO];
    outDesc.storageMode = MTLStorageModePrivate;
    outDesc.usage = MTLTextureUsageShaderRead | scaler.outputTextureUsage;
    id<MTLTexture> outTex = [dev newTextureWithDescriptor:outDesc];

    if (!inTex || !outTex) return NO;

    _fxScaler = scaler;
    _fxInTex = inTex;
    _fxOutTex = outTex;
    _fxInW = inW;
    _fxInH = inH;
    _fxOutW = outW;
    _fxOutH = outH;
    veyra::log::info("metalfx", "Apple MetalFX Spatial Super-Resolution active: " +
                     std::to_string(inW) + "x" + std::to_string(inH) + " -> " +
                     std::to_string(outW) + "x" + std::to_string(outH));
    return YES;
}

- (void)setupMetalPipeline {
    id<MTLDevice> dev = self.device;
    if (!dev) return;
    _cmdQueue = [dev newCommandQueue];

    NSError* err = nil;
    id<MTLLibrary> lib = nil;
    NSString* metallibPath = [[NSBundle mainBundle] pathForResource:@"PushFPS" ofType:@"metallib"];
    if (metallibPath) {
        lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:metallibPath] error:&err];
    }
    if (!lib) {
        NSString* srcPath = [[NSBundle mainBundle] pathForResource:@"PushFPS" ofType:@"metal"];
        if (srcPath) {
            NSString* src = [NSString stringWithContentsOfFile:srcPath encoding:NSUTF8StringEncoding error:&err];
            if (src) {
                MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
                opts.fastMathEnabled = YES;
                lib = [dev newLibraryWithSource:src options:opts error:&err];
                if (lib) {
                    veyra::log::info("metal", "Compiled PushFPS.metal at runtime via Metal.framework");
                }
            }
        }
    }
    if (!lib) lib = [dev newDefaultLibrary];
    if (!lib) {
        veyra::log::error("metal", std::string("failed to load PushFPS.metallib or PushFPS.metal: ") +
                          (err ? err.localizedDescription.UTF8String : "not found"));
        return;
    }

    id<MTLFunction> vfn = [lib newFunctionWithName:@"pushfps_vertex"];
    id<MTLFunction> ffn = [lib newFunctionWithName:@"pushfps_fragment"];
    MTLRenderPipelineDescriptor* pdesc = [[MTLRenderPipelineDescriptor alloc] init];
    pdesc.vertexFunction = vfn;
    pdesc.fragmentFunction = ffn;
    pdesc.colorAttachments[0].pixelFormat = self.colorPixelFormat;
    _pipeline = [dev newRenderPipelineStateWithDescriptor:pdesc error:&err];
    if (!_pipeline) {
        veyra::log::error("metal", std::string("pipeline creation failed: ") +
                          (err ? err.localizedDescription.UTF8String : "unknown"));
    }

    auto makeDummy = ^(MTLPixelFormat fmt, const void* bytes, NSUInteger bpr) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:1 height:1 mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> t = [dev newTextureWithDescriptor:td];
        [t replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:bytes bytesPerRow:bpr];
        return t;
    };
    const uint8_t z4[4] = {0, 0, 0, 255};
    const uint8_t z1 = 0;
    const uint8_t z2[2] = {128, 128};
    const uint16_t zf[2] = {0, 0};
    const uint16_t zr[4] = {0, 0, 0, 0};
    _blackRgba     = makeDummy(MTLPixelFormatRGBA8Unorm, z4, 4);
    _blackR8       = makeDummy(MTLPixelFormatR8Unorm, &z1, 1);
    _blackRg8      = makeDummy(MTLPixelFormatRG8Unorm, z2, 2);
    _zeroFlow      = makeDummy(MTLPixelFormatRG16Float, zf, 4);
    _zeroRifeGrids = makeDummy(MTLPixelFormatRGBA16Float, zr, 8);
}

- (void)setEngine:(std::shared_ptr<pushfps_mac::MetalEngineMac>)engine {
    std::lock_guard lock(_engineMutex);
    _engine = std::move(engine);
}

- (void)setOnRealFramePresented:(std::function<void()>)callback {
    std::lock_guard lock(_engineMutex);
    _onRealPresented = std::move(callback);
}

- (void)setHudBoxCount:(int)count box0:(simd_float4)b0 box1:(simd_float4)b1 box2:(simd_float4)b2 box3:(simd_float4)b3 {
    std::lock_guard lock(_engineMutex);
    _hudBoxCount = std::clamp(count, 0, 4);
    _hudBoxes[0] = b0;
    _hudBoxes[1] = b1;
    _hudBoxes[2] = b2;
    _hudBoxes[3] = b3;
}

- (void)mtkView:(MTKView*)view drawableSizeWillChange:(CGSize)size {
    (void)view; (void)size;
}

- (void)drawInMTKView:(MTKView*)view {
    if (!_pipeline || !_cmdQueue) return;

    std::shared_ptr<pushfps_mac::MetalEngineMac> engine;
    std::function<void()> onRealPresented;
    int hudCount = 0;
    simd_float4 hudBoxes[4];
    {
        std::lock_guard lock(_engineMutex);
        engine = _engine;
        onRealPresented = _onRealPresented;
        hudCount = _hudBoxCount;
        for (int i = 0; i < 4; ++i) hudBoxes[i] = _hudBoxes[i];
    }

    // MTKView lazily creates/updates its internal CAMetalLayer and can re-enable displaySyncEnabled=YES;
    // enforce our exact VSync / 120 FPS uncapped mode right before acquiring currentDrawable!
    if ([view.layer isKindOfClass:[CAMetalLayer class]]) {
        CAMetalLayer* ml = (CAMetalLayer*)view.layer;
        const BOOL wantSync = (_directPresent || _highRateTimer != nil) ? NO : YES;
        if (ml.maximumDrawableCount != 3) ml.maximumDrawableCount = 3;
        if (ml.displaySyncEnabled != wantSync) ml.displaySyncEnabled = wantSync;
    }

    MTLRenderPassDescriptor* rpd = view.currentRenderPassDescriptor;
    id<CAMetalDrawable> drawable = view.currentDrawable;
    if (!rpd || !drawable) return;

    id<MTLCommandBuffer> cb = [_cmdQueue commandBuffer];

    std::shared_ptr<const pushfps_mac::MetalFrame> keepA;
    std::shared_ptr<const pushfps_mac::MetalFrame> keepB;
    std::shared_ptr<const pushfps_mac::MetalPairFields> keepFields;
    bool drewFrame = false;

    if (engine) {
        const auto pick = engine->pick(nowNs());
        if (pick.valid() && pick.a && pick.a->texY) {
            keepA = pick.a;
            keepB = pick.b ?: pick.a;
            keepFields = pick.fields;

            const bool isNv12 = pick.a->isNv12;
            const bool isPushFlow = pick.generated() && keepB->texY && keepFields && keepFields->isPushFlow &&
                                    keepFields->rifeGrids && keepFields->rifeMask;
            const bool isOptical = pick.generated() && keepB->texY && keepFields && !keepFields->isPushFlow &&
                                   keepFields->flowForward && keepFields->flowBackward;
            const bool interpolating = isPushFlow || isOptical;

            id<MTLTexture> aY    = keepA->texY ?: _blackRgba;
            id<MTLTexture> aCbCr = (isNv12 && keepA->texCbCr) ? keepA->texCbCr : _blackRg8;
            id<MTLTexture> bY    = (keepB && keepB->texY) ? keepB->texY : aY;
            id<MTLTexture> bCbCr = (isNv12 && keepB && keepB->texCbCr) ? keepB->texCbCr : aCbCr;
            id<MTLTexture> tf    = isPushFlow ? keepFields->rifeGrids : (isOptical ? keepFields->flowForward : _zeroFlow);
            id<MTLTexture> tk    = isPushFlow ? keepFields->rifeMask  : (isOptical ? keepFields->flowBackward : _zeroFlow);
            id<MTLTexture> tm    = (interpolating && keepFields->hudMask) ? keepFields->hudMask : _blackR8;
            const bool hudOn     = (interpolating && keepFields->hudMask != nil);

            const float vw = std::max(1.0f, float(view.drawableSize.width));
            const float vh = std::max(1.0f, float(view.drawableSize.height));
            const float fw = float(keepA->width);
            const float fh = float(keepA->height);
            simd_float4 viewRect = simd_make_float4(-1.0f, -1.0f, 1.0f, 1.0f);
            simd_float4 srcRect = simd_make_float4(0.0f, 0.0f, 1.0f, 1.0f);
            if (_fillMode == 0) {
                const float scale = std::min(vw / fw, vh / fh);
                const float rx = (fw * scale) / vw;
                const float ry = (fh * scale) / vh;
                viewRect = simd_make_float4(-rx, -ry, rx, ry);
            } else if (_fillMode == 1) {
                const float scale = std::max(vw / fw, vh / fh);
                const float sw = std::clamp(vw / (fw * scale), 0.0f, 1.0f);
                const float sh = std::clamp(vh / (fh * scale), 0.0f, 1.0f);
                srcRect = simd_make_float4((1.0f - sw) * 0.5f, (1.0f - sh) * 0.5f, (1.0f + sw) * 0.5f, (1.0f + sh) * 0.5f);
            }

            static const int kOutH[3] = {1080, 1440, 2160};
            const int targetH = kOutH[std::clamp(_upscaleMode, 0, 2)];
            const int targetW = std::max(64, int(std::lround(double(targetH) * double(keepA->width) / std::max(1, keepA->height))));
            const BOOL useMetalFX = (targetH > keepA->height) &&
                                    [self ensureMetalFXForInputW:keepA->width inH:keepA->height outW:targetW outH:targetH];
            _metalFXActive = useMetalFX;

            FrameUniforms u{};
            u.viewRect = useMetalFX ? simd_make_float4(-1.0f, -1.0f, 1.0f, 1.0f) : viewRect;
            u.srcRect = useMetalFX ? simd_make_float4(0.0f, 0.0f, 1.0f, 1.0f) : srcRect;
            u.phase = pick.t;
            u.mode = isPushFlow ? 2.0f : (isOptical ? 1.0f : 0.0f);
            u.hudMaskOn = hudOn ? 1.0f : 0.0f;
            u.hudBoxCount = float(hudCount);
            u.frameSize = simd_make_float2(fw, fh);
            u.fieldGrid = interpolating
                ? simd_make_float2(float(keepFields->blocksX), float(keepFields->blocksY))
                : simd_make_float2(1.0f, 1.0f);
            u.blockSize = interpolating ? float(keepFields->blockSize) : 16.0f;
            u.errLow = 24.0f / 255.0f;
            u.errHigh = 48.0f / 255.0f;
            u.hudFeatherPx = _hudFeatherPx;
            u.brightness = _brightness;
            u.contrast = _contrast;
            u.saturation = _saturation;
            u.gamma = _gammaValue;
            // Draw HUD debug outline in final presentation pass so line thickness is crisp in 4K
            u.showHudOutline = (!useMetalFX && _showHudOutline) ? 1.0f : 0.0f;
            u.isNv12 = isNv12 ? float(std::max(1, keepA->nv12ColorMode)) : 0.0f;
            // In raw Directo mode (no interpolation, no MetalFX, no CAS), keep deband=0 for pure untouched signal
            u.sharpness = useMetalFX ? 0.0f : _sharpness;
            u.deband = (useMetalFX || (!interpolating && _sharpness <= 0.001f)) ? 0.0f : 2.0f;
            for (int i = 0; i < 4; ++i) u.hudBoxes[i] = hudBoxes[i];

            if (useMetalFX) {
                // Pass 1: Render native-res motion-compensated frame into _fxInTex
                MTLRenderPassDescriptor* fxRpd = [MTLRenderPassDescriptor renderPassDescriptor];
                fxRpd.colorAttachments[0].texture = _fxInTex;
                fxRpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                fxRpd.colorAttachments[0].storeAction = MTLStoreActionStore;

                id<MTLRenderCommandEncoder> fxEnc = [cb renderCommandEncoderWithDescriptor:fxRpd];
                [fxEnc setRenderPipelineState:_pipeline];
                [fxEnc setVertexBytes:&u length:sizeof(u) atIndex:0];
                [fxEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
                [fxEnc setFragmentTexture:aY atIndex:0];
                [fxEnc setFragmentTexture:aCbCr atIndex:1];
                [fxEnc setFragmentTexture:bY atIndex:2];
                [fxEnc setFragmentTexture:bCbCr atIndex:3];
                [fxEnc setFragmentTexture:tf atIndex:4];
                [fxEnc setFragmentTexture:tk atIndex:5];
                [fxEnc setFragmentTexture:tm atIndex:6];
                [fxEnc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                [fxEnc endEncoding];

                // Pass 2: Apple MetalFX hardware Spatial Super-Resolution (e.g. 1440p -> 4K 3840x2160)
                _fxScaler.colorTexture = _fxInTex;
                _fxScaler.inputContentWidth = NSUInteger(_fxInW);
                _fxScaler.inputContentHeight = NSUInteger(_fxInH);
                _fxScaler.outputTexture = _fxOutTex;
                [_fxScaler encodeToCommandBuffer:cb];

                // Pass 3: Present MetalFX 4K texture onto TV drawable with post-upscale CAS fine-detail polish
                FrameUniforms uOut{};
                uOut.viewRect = viewRect;
                uOut.srcRect = srcRect;
                uOut.phase = 0.0f;
                uOut.mode = 0.0f;
                uOut.hudMaskOn = 0.0f;
                uOut.hudBoxCount = float(hudCount);
                uOut.frameSize = simd_make_float2(float(_fxOutW), float(_fxOutH));
                uOut.fieldGrid = simd_make_float2(1.0f, 1.0f);
                uOut.blockSize = 16.0f;
                uOut.errLow = u.errLow;
                uOut.errHigh = u.errHigh;
                uOut.hudFeatherPx = _hudFeatherPx;
                uOut.brightness = 0.0f;
                uOut.contrast = 1.0f;
                uOut.saturation = 1.0f;
                uOut.gamma = 1.0f;
                uOut.showHudOutline = _showHudOutline ? 1.0f : 0.0f;
                uOut.isNv12 = 0.0f;
                uOut.sharpness = (_upscaleMode >= 2) ? ((_fxInH >= 1440) ? 0.16f : 0.22f) : 0.14f;
                uOut.deband = 2.0f;
                for (int i = 0; i < 4; ++i) uOut.hudBoxes[i] = hudBoxes[i];

                id<MTLRenderCommandEncoder> outEnc = [cb renderCommandEncoderWithDescriptor:rpd];
                [outEnc setRenderPipelineState:_pipeline];
                [outEnc setVertexBytes:&uOut length:sizeof(uOut) atIndex:0];
                [outEnc setFragmentBytes:&uOut length:sizeof(uOut) atIndex:0];
                [outEnc setFragmentTexture:_fxOutTex atIndex:0];
                [outEnc setFragmentTexture:_blackRg8 atIndex:1];
                [outEnc setFragmentTexture:_fxOutTex atIndex:2];
                [outEnc setFragmentTexture:_blackRg8 atIndex:3];
                [outEnc setFragmentTexture:_zeroFlow atIndex:4];
                [outEnc setFragmentTexture:_zeroFlow atIndex:5];
                [outEnc setFragmentTexture:_blackR8 atIndex:6];
                [outEnc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                [outEnc endEncoding];
            } else {
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
                [enc setRenderPipelineState:_pipeline];
                [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
                [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
                [enc setFragmentTexture:aY atIndex:0];
                [enc setFragmentTexture:aCbCr atIndex:1];
                [enc setFragmentTexture:bY atIndex:2];
                [enc setFragmentTexture:bCbCr atIndex:3];
                [enc setFragmentTexture:tf atIndex:4];
                [enc setFragmentTexture:tk atIndex:5];
                [enc setFragmentTexture:tm atIndex:6];
                [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                [enc endEncoding];
            }
            drewFrame = true;

            if (pick.aId != _lastPresentedRealId) {
                _lastPresentedRealId = pick.aId;
                if (onRealPresented) onRealPresented();
            }
        }
    }

    if (!drewFrame) {
        _metalFXActive = NO;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
        [enc endEncoding];
    }

    // Keep zero-copy CVPixelBuffer IOSurfaces retained until the GPU finishes presenting this frame!
    if (keepA || keepB || keepFields) {
        [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
            (void)keepA;
            (void)keepB;
            (void)keepFields;
        }];
    }

    [cb presentDrawable:drawable];
    [cb commit];
}

- (BOOL)acceptsFirstResponder { return YES; }

- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    if (_trackingArea) {
        [self removeTrackingArea:_trackingArea];
    }
    _trackingArea = [[NSTrackingArea alloc] initWithRect:NSZeroRect
                                                 options:(NSTrackingMouseMoved | NSTrackingActiveAlways | NSTrackingInVisibleRect)
                                                   owner:self
                                                userInfo:nil];
    [self addTrackingArea:_trackingArea];
}

- (void)mouseMoved:(NSEvent*)event {
    [super mouseMoved:event];
    if (self.onMouseActivity) self.onMouseActivity();
}

- (void)mouseDown:(NSEvent*)event {
    [super mouseDown:event];
    if (self.onMouseActivity) self.onMouseActivity();
    if (event.clickCount == 2 && self.onDoubleClick) {
        self.onDoubleClick();
    }
}

- (void)keyDown:(NSEvent*)event {
    if (event.keyCode == 48) { // Tab
        if (self.onToggleStats) self.onToggleStats();
        return;
    }
    if (event.keyCode == 53) { // Escape
        if (self.onEscape) self.onEscape();
        return;
    }
    if (event.keyCode == 103) { // F11
        if (self.onDoubleClick) self.onDoubleClick();
        return;
    }
    [super keyDown:event];
}

@end
