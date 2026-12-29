// SPDX-License-Identifier: GPL-3.0-or-later
// Native Apple Silicon (M4) Metal GPU zero-copy NV12 + compute optical-flow engine.
#import "MetalEngineMac.h"
#import <Foundation/Foundation.h>

#include "veyra/Log.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <vector>

namespace pushfps_mac {
namespace {

using Clock = std::chrono::steady_clock;

struct FlowParams {
    uint32_t gridX;
    uint32_t gridY;
    uint32_t lumaW;
    uint32_t lumaH;
    float blockStep;
    float scaleToFull;
    int32_t searchRadiusX;
    int32_t searchRadiusY;
};

struct HudParams {
    uint32_t lumaW;
    uint32_t lumaH;
    uint32_t resetFlag;
    uint32_t pad;
};

struct LumaParams {
    uint32_t isFullRange;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now().time_since_epoch()).count();
}

id<MTLTexture> makeTexture(id<MTLDevice> dev, MTLPixelFormat fmt, int w, int h,
                           MTLTextureUsage usage, MTLStorageMode storage) {
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                    width:NSUInteger(std::max(1, w))
                                                                                   height:NSUInteger(std::max(1, h))
                                                                                mipmapped:NO];
    desc.usage = usage;
    desc.storageMode = storage;
    return [dev newTextureWithDescriptor:desc];
}

void dispatch2D(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                uint32_t w, uint32_t h, uint32_t tgW = 16, uint32_t tgH = 16) {
    [enc setComputePipelineState:pso];
    MTLSize grid = MTLSizeMake(w, h, 1);
    MTLSize tg = MTLSizeMake(std::min<uint32_t>(tgW, std::max<uint32_t>(1, w)),
                             std::min<uint32_t>(tgH, std::max<uint32_t>(1, h)), 1);
    if (tg.width * tg.height > pso.maxTotalThreadsPerThreadgroup) {
        tg = MTLSizeMake(8, 8, 1);
    }
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
}

double fpsFromWindow(const std::deque<int64_t>& stamps) {
    if (stamps.size() < 2) return 0.0;
    const double dt = double(stamps.back() - stamps.front()) / 1e9;
    if (dt <= 0.05) return 0.0;
    return double(stamps.size() - 1) / dt;
}

void trimWindow(std::deque<int64_t>& stamps, int64_t now, int64_t spanNs = 1'000'000'000LL) {
    while (stamps.size() > 2 && (now - stamps.front()) > spanNs) {
        stamps.pop_front();
    }
    while (stamps.size() > 240) {
        stamps.pop_front();
    }
}

} // namespace

struct MetalEngineMac::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> computeQueue = nil;
    CVMetalTextureCacheRef texCache = nullptr;

    // Metal Compute Pipeline States (loaded from PushFPS.metallib)
    id<MTLComputePipelineState> psoLumaNv12 = nil;
    id<MTLComputePipelineState> psoLumaBgra = nil;
    id<MTLComputePipelineState> psoDown2x = nil;
    id<MTLComputePipelineState> psoDedup = nil;
    id<MTLComputePipelineState> psoFlowCoarse = nil;
    id<MTLComputePipelineState> psoFlowRefine = nil;
    id<MTLComputePipelineState> psoFlowSmooth = nil;
    id<MTLComputePipelineState> psoHudLock = nil;
    bool computeReady = false;

    // Reusable GPU scratch buffers & ping-pong Live HUD Lock state (owned by push thread)
    id<MTLBuffer> dedupBuf = nil;     // 3 x uint32
    int scratchW = 0, scratchH = 0, scratchBlock = 0;
    id<MTLTexture> flowTmpA = nil;
    id<MTLTexture> flowTmpB = nil;
    id<MTLTexture> hudStillA = nil;
    id<MTLTexture> hudStillB = nil;
    bool hudSwap = false;
    std::atomic<bool> hudNeedsReset{true};

    // 12-slot GPU texture & result ring pools (zero per-frame allocations at steady state!)
    int poolW = 0, poolH = 0, poolBlock = 0;
    struct PyrSet { id<MTLTexture> l1, l2, l3; };
    struct FlowSet { id<MTLTexture> f, k, hud; id<MTLBuffer> errBuf; };
    std::vector<PyrSet> pyrRing;
    size_t pyrIdx = 0;
    std::vector<FlowSet> flowRing;
    size_t flowIdx = 0;

    // Engine state synchronized between push thread, GPU completion handlers, and render thread
    mutable std::mutex m;
    MetalEngineSettings settings{};
    std::deque<std::shared_ptr<const MetalFrame>> frames;
    std::deque<std::shared_ptr<const MetalPairFields>> pairs;
    uint64_t nextId = 1;
    std::atomic<uint64_t> generation{1};
    bool forceInterpEnv = false;

    // Timing, RTP-to-Host Low-Envelope PLL, & FPS statistics
    std::deque<int64_t> transportTimes;
    std::deque<int64_t> contentTimes;
    std::deque<int64_t> outputTimes;
    std::deque<int64_t> pickTimes;
    int64_t lastKeptArrivalNs = 0;
    int64_t lastContentNs = 0;
    double contentIntervalNs = 16'666'667.0;
    double displayHz = 60.0;
    double delayNs = 0.0;
    double estimateMsAvg = 0.0;
    double latencyMsAvg = 0.0;
    bool autoPassthrough = false;
    bool passthroughPrimed = false;
    bool directCapture = false;
    bool loggedColorMode = false;
    int lastWidth = 0;
    int lastHeight = 0;

    // Low-envelope RTP clock PLL + macOS AWDL Wi-Fi burst detector
    bool pllInit = false;
    int64_t pllOffsetNs = 0;
    double wifiJitterMsAvg = 3.0;
    double wifiJitterPeakMs = 5.0;
    int64_t lastArrivalForGapNs = 0;
    double burstGapPeakMs = 18.0;

    uint64_t framesIn = 0;
    uint64_t duplicates = 0;
    uint64_t kept = 0;
    uint64_t sceneCuts = 0;
    uint64_t repeatedPicks = 0;

    uint64_t lastShownA = 0, lastShownB = 0;
    float lastShownT = -1.0f;

    // Previous kept frame's L2 for dedup (push thread only)
    std::shared_ptr<const MetalFrame> prevKeptFrame;

    Impl() {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            veyra::log::error("metal-engine", "MTLCreateSystemDefaultDevice() returned nil");
            return;
        }
        computeQueue = [device newCommandQueue];
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nullptr, device, nullptr, &texCache);

        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        NSString* metallibPath = [[NSBundle mainBundle] pathForResource:@"PushFPS" ofType:@"metallib"];
        if (metallibPath) {
            lib = [device newLibraryWithURL:[NSURL fileURLWithPath:metallibPath] error:&err];
        }
        if (!lib) {
            NSString* srcPath = [[NSBundle mainBundle] pathForResource:@"PushFPSMotion" ofType:@"metal"];
            if (srcPath) {
                NSString* src = [NSString stringWithContentsOfFile:srcPath encoding:NSUTF8StringEncoding error:&err];
                if (src) {
                    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
                    opts.fastMathEnabled = YES;
                    lib = [device newLibraryWithSource:src options:opts error:&err];
                    if (lib) {
                        veyra::log::info("metal-engine", "Compiled PushFPSMotion.metal at runtime via Metal.framework");
                    } else {
                        veyra::log::error("metal-engine", std::string("Runtime compile of PushFPSMotion.metal failed: ") +
                                          (err ? err.localizedDescription.UTF8String : "unknown"));
                    }
                }
            }
        }
        if (!lib) lib = [device newDefaultLibrary];
        if (!lib) {
            veyra::log::error("metal-engine", "Could not load PushFPS.metallib or PushFPSMotion.metal for compute kernels");
            return;
        }

        auto loadPso = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) {
                veyra::log::error("metal-engine", std::string("Missing Metal kernel: ") + name.UTF8String);
                return nil;
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) {
                veyra::log::error("metal-engine", std::string("PSO failed for ") + name.UTF8String + ": " +
                                  (perr ? perr.localizedDescription.UTF8String : "unknown"));
            }
            return pso;
        };

        psoLumaNv12   = loadPso(@"pushfps_luma_half_from_nv12");
        psoLumaBgra   = loadPso(@"pushfps_luma_half_from_bgra");
        psoDown2x     = loadPso(@"pushfps_downsample_2x");
        psoDedup      = loadPso(@"pushfps_dedup_sad");
        psoFlowCoarse = loadPso(@"pushfps_flow_coarse");
        psoFlowRefine = loadPso(@"pushfps_flow_refine");
        psoFlowSmooth = loadPso(@"pushfps_flow_smooth");
        psoHudLock    = loadPso(@"pushfps_hud_lock");

        dedupBuf = [device newBufferWithLength:sizeof(uint32_t) * 4 options:MTLResourceStorageModeShared];
        if (const char* fi = std::getenv("PUSHFPS_FORCE_INTERP"); fi && fi[0] == '1') {
            forceInterpEnv = true;
        }

        computeReady = (psoLumaNv12 && psoLumaBgra && psoDown2x && psoDedup &&
                        psoFlowCoarse && psoFlowRefine && psoFlowSmooth && psoHudLock &&
                        dedupBuf);

        veyra::log::info("metal-engine", std::string("Apple Metal GPU Engine initialized on ") +
                         device.name.UTF8String + (computeReady ? " (Zero-Copy NV12 + Async Metal Compute + RTP PLL ACTIVE)" : " (compute unavailable)"));
    }

    ~Impl() {
        if (texCache) {
            CVMetalTextureCacheFlush(texCache, 0);
            CFRelease(texCache);
            texCache = nullptr;
        }
    }

    void ensurePools(int w, int h, int blockSize) {
        if (w == poolW && h == poolH && blockSize == poolBlock && !pyrRing.empty() && !flowRing.empty()) {
            return;
        }
        poolW = w;
        poolH = h;
        poolBlock = blockSize;
        const int w1 = std::max(1, w / 2), h1 = std::max(1, h / 2);
        const int w2 = std::max(1, w1 / 2), h2 = std::max(1, h1 / 2);
        const int w3 = std::max(1, w2 / 2), h3 = std::max(1, h2 / 2);
        const int gx = std::max(1, (w + blockSize - 1) / blockSize);
        const int gy = std::max(1, (h + blockSize - 1) / blockSize);

        const MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        pyrRing.clear();
        for (int i = 0; i < 16; ++i) {
            PyrSet ps;
            ps.l1 = makeTexture(device, MTLPixelFormatR8Unorm, w1, h1, rw, MTLStorageModePrivate);
            ps.l2 = makeTexture(device, MTLPixelFormatR8Unorm, w2, h2, rw, MTLStorageModePrivate);
            ps.l3 = makeTexture(device, MTLPixelFormatR8Unorm, w3, h3, rw, MTLStorageModePrivate);
            pyrRing.push_back(ps);
        }
        pyrIdx = 0;

        flowRing.clear();
        for (int i = 0; i < 16; ++i) {
            FlowSet fs;
            fs.f      = makeTexture(device, MTLPixelFormatRG16Float, gx, gy, rw, MTLStorageModePrivate);
            fs.k      = makeTexture(device, MTLPixelFormatRG16Float, gx, gy, rw, MTLStorageModePrivate);
            fs.hud    = makeTexture(device, MTLPixelFormatR8Unorm, w2, h2, rw, MTLStorageModePrivate);
            fs.errBuf = [device newBufferWithLength:sizeof(uint32_t) * 4 options:MTLResourceStorageModeShared];
            flowRing.push_back(fs);
        }
        flowIdx = 0;

        flowTmpA  = makeTexture(device, MTLPixelFormatRG16Float, gx, gy, rw, MTLStorageModePrivate);
        flowTmpB  = makeTexture(device, MTLPixelFormatRG16Float, gx, gy, rw, MTLStorageModePrivate);
        hudStillA = makeTexture(device, MTLPixelFormatR16Float, w2, h2, rw, MTLStorageModePrivate);
        hudStillB = makeTexture(device, MTLPixelFormatR16Float, w2, h2, rw, MTLStorageModePrivate);
        hudNeedsReset.store(true, std::memory_order_relaxed);
    }

    int64_t computeLockedContentNsLocked(int64_t arrivalNs, int64_t sourcePtsNs) {
        if (sourcePtsNs <= 0) {
            return arrivalNs;
        }
        const int64_t rawOffset = arrivalNs - sourcePtsNs;
        if (!pllInit || std::llabs(rawOffset - pllOffsetNs) > 250'000'000LL) {
            pllOffsetNs = rawOffset;
            pllInit = true;
            wifiJitterMsAvg = 3.0;
            wifiJitterPeakMs = 5.0;
            return arrivalNs;
        }
        const double diffNs = double(rawOffset - pllOffsetNs);
        if (diffNs < 0.0) {
            // Packet arrived faster than baseline -> lower offset quickly toward true min-latency
            pllOffsetNs += int64_t(diffNs * 0.25);
        } else {
            // Packet arrived with Wi-Fi delay -> track slow crystal drift only & measure jitter envelope
            pllOffsetNs += int64_t(diffNs * 0.003);
            const double jitterMs = std::clamp(diffNs / 1e6, 0.0, 110.0);
            wifiJitterMsAvg = wifiJitterMsAvg * 0.94 + jitterMs * 0.06;
            if (jitterMs > wifiJitterPeakMs) {
                wifiJitterPeakMs = wifiJitterPeakMs * 0.35 + jitterMs * 0.65;
            } else {
                wifiJitterPeakMs = wifiJitterPeakMs * 0.998 + jitterMs * 0.002;
            }
        }
        return sourcePtsNs + pllOffsetNs;
    }

    void updateBurstGapLocked(int64_t arrivalNs) {
        if (lastArrivalForGapNs > 0) {
            const double gapMs = double(arrivalNs - lastArrivalForGapNs) / 1e6;
            if (gapMs > 0.0 && gapMs < 180.0) {
                if (gapMs > burstGapPeakMs) {
                    // Fast rise to immediately absorb macOS awdl0 75-90 ms off-channel radio scans
                    burstGapPeakMs = burstGapPeakMs * 0.25 + gapMs * 0.75;
                } else {
                    // Slow decay (~12 s half-life at 60 FPS): stays armed across 500 ms AWDL pulses,
                    // yet smoothly drops back to 1-frame (~18 ms) latency if AWDL/AirDrop is turned off!
                    burstGapPeakMs = burstGapPeakMs * 0.9985 + gapMs * 0.0015;
                }
            }
        }
        lastArrivalForGapNs = arrivalNs;
    }

    void resetLocked() {
        ++generation;
        frames.clear();
        pairs.clear();
        transportTimes.clear();
        contentTimes.clear();
        outputTimes.clear();
        lastKeptArrivalNs = 0;
        lastContentNs = 0;
        contentIntervalNs = 16'666'667.0;
        delayNs = 0.0;
        estimateMsAvg = 0.0;
        latencyMsAvg = 0.0;
        autoPassthrough = false;
        passthroughPrimed = false;
        loggedColorMode = false;
        pllInit = false;
        pllOffsetNs = 0;
        wifiJitterMsAvg = 3.0;
        wifiJitterPeakMs = 5.0;
        lastArrivalForGapNs = 0;
        burstGapPeakMs = 18.0;
        repeatedPicks = 0;
        lastShownA = lastShownB = 0;
        lastShownT = -1.0f;
        hudNeedsReset.store(true, std::memory_order_relaxed);
    }

    void encodeOneDirectionFlow(id<MTLComputeCommandEncoder> enc,
                                id<MTLTexture> aL1, id<MTLTexture> aL2, id<MTLTexture> aL3,
                                id<MTLTexture> bL1, id<MTLTexture> bL2, id<MTLTexture> bL3,
                                id<MTLTexture> outFlow,
                                id<MTLBuffer> slotErrBuf,
                                int fullW, int fullH, int blockSize, int quality,
                                bool accumulateErr) {
        const uint32_t gx = uint32_t(outFlow.width);
        const uint32_t gy = uint32_t(outFlow.height);

        // Pass 1: Coarse at L3 (1/8 res) -> flowTmpA
        // Scale search range proportionally to frame resolution:
        // 1920x1080 -> +-80 x +-56 px, 2560x1440 -> +-112 x +-72 px (eliminates 2K fast-pan tearing!)
        FlowParams pCoarse{};
        pCoarse.gridX = gx;
        pCoarse.gridY = gy;
        pCoarse.lumaW = uint32_t(aL3.width);
        pCoarse.lumaH = uint32_t(aL3.height);
        pCoarse.blockStep = float(blockSize) / 8.0f;
        pCoarse.scaleToFull = 8.0f;
        pCoarse.searchRadiusX = std::clamp(int32_t(std::lround(double(fullW) * 14.0 / 2560.0)), 8, 16);
        pCoarse.searchRadiusY = std::clamp(int32_t(std::lround(double(fullH) * 9.0 / 1440.0)), 6, 12);

        [enc setTexture:aL3 atIndex:0];
        [enc setTexture:bL3 atIndex:1];
        [enc setTexture:flowTmpA atIndex:2];
        [enc setBytes:&pCoarse length:sizeof(pCoarse) atIndex:0];
        dispatch2D(enc, psoFlowCoarse, gx, gy, 16, 8);

        // Pass 2: Refine at L2 (1/4 res) -> flowTmpB
        FlowParams pRef2{};
        pRef2.gridX = gx;
        pRef2.gridY = gy;
        pRef2.lumaW = uint32_t(aL2.width);
        pRef2.lumaH = uint32_t(aL2.height);
        pRef2.blockStep = float(blockSize) / 4.0f;
        pRef2.scaleToFull = 4.0f;
        pRef2.searchRadiusX = 2;
        pRef2.searchRadiusY = 2;

        [enc setTexture:aL2 atIndex:0];
        [enc setTexture:bL2 atIndex:1];
        [enc setTexture:flowTmpA atIndex:2];
        [enc setTexture:flowTmpB atIndex:3];
        [enc setBytes:&pRef2 length:sizeof(pRef2) atIndex:0];
        dispatch2D(enc, psoFlowRefine, gx, gy, 16, 8);

        id<MTLTexture> preSmooth = flowTmpB;

        // Pass 2b (Fine mode only): Refine at L1 (1/2 res) -> flowTmpA
        if (quality >= 1) {
            FlowParams pRef1{};
            pRef1.gridX = gx;
            pRef1.gridY = gy;
            pRef1.lumaW = uint32_t(aL1.width);
            pRef1.lumaH = uint32_t(aL1.height);
            pRef1.blockStep = float(blockSize) / 2.0f;
            pRef1.scaleToFull = 2.0f;
            pRef1.searchRadiusX = 1;
            pRef1.searchRadiusY = 1;

            [enc setTexture:aL1 atIndex:0];
            [enc setTexture:bL1 atIndex:1];
            [enc setTexture:flowTmpB atIndex:2];
            [enc setTexture:flowTmpA atIndex:3];
            [enc setBytes:&pRef1 length:sizeof(pRef1) atIndex:0];
            dispatch2D(enc, psoFlowRefine, gx, gy, 16, 8);
            preSmooth = flowTmpA;
        }

        // Pass 3: 3x3 Edge-Preserving Median Smooth + Scene-Cut Metric -> outFlow
        FlowParams pSmooth{};
        pSmooth.gridX = gx;
        pSmooth.gridY = gy;
        pSmooth.lumaW = uint32_t(aL2.width);
        pSmooth.lumaH = uint32_t(aL2.height);
        pSmooth.blockStep = float(blockSize) / 4.0f;
        pSmooth.scaleToFull = 4.0f;
        pSmooth.searchRadiusX = accumulateErr ? 1 : 0;
        pSmooth.searchRadiusY = 0;

        [enc setTexture:preSmooth atIndex:0];
        [enc setTexture:outFlow atIndex:1];
        [enc setTexture:aL2 atIndex:2];
        [enc setTexture:bL2 atIndex:3];
        [enc setBuffer:slotErrBuf offset:0 atIndex:0];
        [enc setBytes:&pSmooth length:sizeof(pSmooth) atIndex:1];
        dispatch2D(enc, psoFlowSmooth, gx, gy, 16, 8);
    }

    void ingestFrame(const std::shared_ptr<Impl>& selfShared, std::shared_ptr<MetalFrame> frame,
                     int64_t arrivalNs, int64_t sourcePtsNs) {
        if (!frame || frame->width <= 0 || frame->height <= 0 || !frame->texY) return;

        MetalEngineSettings cfg;
        double curDisplayHz = 60.0;
        uint64_t curGen = 0;
        std::shared_ptr<const MetalFrame> prevRef;
        {
            std::lock_guard lock(m);
            cfg = settings;
            curDisplayHz = displayHz;
            ++framesIn;
            transportTimes.push_back(arrivalNs);
            trimWindow(transportTimes, arrivalNs);
            if (lastWidth != 0 && (lastWidth != frame->width || lastHeight != frame->height)) {
                resetLocked();
                prevKeptFrame.reset();
            }
            updateBurstGapLocked(arrivalNs);
            lastWidth = frame->width;
            lastHeight = frame->height;
            curGen = generation.load(std::memory_order_relaxed);
            prevRef = prevKeptFrame;
        }

        // FAST ZERO-LATENCY PATH: Frame generation is OFF -> skip all compute!
        if (!cfg.frameGeneration || !computeReady) {
            std::lock_guard lock(m);
            const int64_t lockedContentNs = computeLockedContentNsLocked(arrivalNs, sourcePtsNs);
            frame->frameId = nextId++;
            frame->arrivalNs = arrivalNs;
            frame->contentNs = lockedContentNs;
            if (lastContentNs > 0) {
                const double dt = double(lockedContentNs - lastContentNs);
                if (dt > 2e6 && dt < 250e6) {
                    contentIntervalNs = contentIntervalNs * 0.85 + dt * 0.15;
                }
            }
            lastKeptArrivalNs = arrivalNs;
            lastContentNs = lockedContentNs;
            ++kept;
            contentTimes.push_back(arrivalNs);
            trimWindow(contentTimes, arrivalNs);
            autoPassthrough = false;
            estimateMsAvg = 0.0;
            delayNs = 0.0;
            frames.push_back(frame);
            while (frames.size() > 16) frames.pop_front();
            pairs.clear();
            prevKeptFrame = frame;
            return;
        }

        // Frame generation is ON -> build L1..L3 luma pyramid on M4 GPU
        // Apple M4 Fine/Ultra uses 8x8 blocks (4x finer silhouette edges), Fast uses 16x16 blocks.
        const int blockSize = (cfg.quality == 0) ? 16 : 8;
        ensurePools(frame->width, frame->height, blockSize);
        const PyrSet& ps = pyrRing[pyrIdx];
        pyrIdx = (pyrIdx + 1) % pyrRing.size();
        frame->l1 = ps.l1;
        frame->l2 = ps.l2;
        frame->l3 = ps.l3;

        int64_t sinceKeptBefore = 100'000'000LL;
        {
            std::lock_guard lock(m);
            if (lastKeptArrivalNs > 0) {
                sinceKeptBefore = arrivalNs - lastKeptArrivalNs;
            }
        }
        // Only run synchronous GPU dedup check when frames arrive faster than 26 ms (~60 Hz signal carrying 30 FPS).
        // On native 30 Hz HDMI capture (sinceKept >= 33 ms), skip dedup completely -> 0 CPU wait, single async GPU submit!
        const bool canDedup = cfg.removeDuplicates && prevRef && prevRef->l2 &&
                              prevRef->width == frame->width && prevRef->height == frame->height &&
                              (sinceKeptBefore < 26'000'000LL);

        auto encodePyramid = [&](id<MTLComputeCommandEncoder> enc) {
            [enc setTexture:frame->texY atIndex:0];
            [enc setTexture:frame->l1 atIndex:1];
            if (frame->isNv12) {
                LumaParams lp{};
                lp.isFullRange = (frame->nv12ColorMode == 2 || frame->nv12ColorMode == 4) ? 1u : 0u;
                [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                dispatch2D(enc, psoLumaNv12, uint32_t(frame->l1.width), uint32_t(frame->l1.height));
            } else {
                dispatch2D(enc, psoLumaBgra, uint32_t(frame->l1.width), uint32_t(frame->l1.height));
            }

            // L1 -> L2
            [enc setTexture:frame->l1 atIndex:0];
            [enc setTexture:frame->l2 atIndex:1];
            dispatch2D(enc, psoDown2x, uint32_t(frame->l2.width), uint32_t(frame->l2.height));

            // L2 -> L3
            [enc setTexture:frame->l2 atIndex:0];
            [enc setTexture:frame->l3 atIndex:1];
            dispatch2D(enc, psoDown2x, uint32_t(frame->l3.width), uint32_t(frame->l3.height));
        };

        bool pyramidEncoded = false;
        if (canDedup) {
            @autoreleasepool {
                std::memset(dedupBuf.contents, 0, sizeof(uint32_t) * 4);
                id<MTLCommandBuffer> pyrCb = [computeQueue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [pyrCb computeCommandEncoder];

                encodePyramid(enc);
                pyramidEncoded = true;

                // GPU duplicate-frame check on L2
                [enc setTexture:prevRef->l2 atIndex:0];
                [enc setTexture:frame->l2 atIndex:1];
                [enc setBuffer:dedupBuf offset:0 atIndex:0];
                [enc setComputePipelineState:psoDedup];
                const uint32_t w2 = uint32_t(frame->l2.width);
                const uint32_t h2 = uint32_t(frame->l2.height);
                const uint32_t gx = (w2 + 15) / 16;
                const uint32_t gy = (h2 + 15) / 16;
                [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                [enc endEncoding];
                [pyrCb commit];
                [pyrCb waitUntilCompleted];

                const uint32_t* st = reinterpret_cast<const uint32_t*>(dedupBuf.contents);
                const uint32_t cnt = st[2];
                if (cnt > 0) {
                    const double meanAbs = double(st[0]) / double(cnt);
                    const double chgFrac = double(st[1]) / double(cnt);
                    if (meanAbs < 1.8 && chgFrac < 0.006) {
                        std::lock_guard lock(m);
                        ++duplicates;
                        return;
                    }
                }
            }
        }

        // Keep this real frame and evaluate Display-Aware Smart Auto-Passthrough
        std::shared_ptr<const MetalFrame> prevA;
        bool shouldAutoPass = false;
        {
            std::lock_guard lock(m);
            const int64_t lockedContentNs = computeLockedContentNsLocked(arrivalNs, sourcePtsNs);
            frame->frameId = nextId++;
            frame->arrivalNs = arrivalNs;

            if (lastContentNs > 0) {
                const double dt = double(lockedContentNs - lastContentNs);
                if (dt > 5e6 && dt < 200e6) {
                    contentIntervalNs = contentIntervalNs * 0.85 + dt * 0.15;
                }
            }

            if (cfg.pacingRepair && lastContentNs > 0 && sourcePtsNs <= 0) {
                // Smooth jittery 30 FPS pacing to regular grid (when no hardware RTP PTS is available)
                const double grid = contentIntervalNs;
                const int64_t pred = lastContentNs + int64_t(grid);
                const int64_t diff = lockedContentNs - pred;
                if (std::abs(diff) < int64_t(grid * 0.45)) {
                    frame->contentNs = pred + diff / 4;
                } else {
                    frame->contentNs = lockedContentNs;
                }
            } else {
                frame->contentNs = lockedContentNs;
            }

            lastKeptArrivalNs = arrivalNs;
            lastContentNs = frame->contentNs;
            ++kept;
            contentTimes.push_back(arrivalNs);
            trimWindow(contentTimes, arrivalNs);

            // Display-Aware Smart Auto-Passthrough:
            // Cap effective target to the physical display refresh rate (+2 Hz margin).
            // On a 60 Hz MacBook Air display, an already-native 60 FPS Xbox stream engages passthrough
            // cleanly (zero warping + zero extra latency), while a 30 FPS Xbox game (GTA VI, etc.)
            // automatically engages Apple M4 Metal GPU 30 -> 60 FPS frame generation!
            // On a 120 Hz ProMotion / external monitor, curDisplayHz ~= 120 so 60 -> 120 FPS runs automatically.
            const double requestedTarget = (cfg.targetFps > 0.0) ? cfg.targetFps : std::max(60.0, curDisplayHz);
            const double effectiveTarget = forceInterpEnv
                ? std::max(120.0, requestedTarget)
                : std::min(requestedTarget, std::max(60.0, curDisplayHz + 2.0));
            const double measuredContentFps = (contentIntervalNs > 1e6) ? (1e9 / contentIntervalNs) : 0.0;
            if (forceInterpEnv) {
                autoPassthrough = false;
            } else if (autoPassthrough) {
                if (measuredContentFps > 5.0 && measuredContentFps < effectiveTarget * 0.78) {
                    autoPassthrough = false;
                }
            } else {
                if (kept >= 6 && measuredContentFps >= effectiveTarget * 0.85) {
                    autoPassthrough = true;
                    pairs.clear();
                    delayNs = 0.0;
                    estimateMsAvg = 0.0;
                }
            }
            shouldAutoPass = autoPassthrough;

            prevA = prevKeptFrame;
            prevKeptFrame = frame;
            frames.push_back(frame);
            while (frames.size() > 16) frames.pop_front();
        }

        if (shouldAutoPass || !prevA || !prevA->l1 || !prevA->l2 || !prevA->l3) {
            // Still build pyramid asynchronously on frame #1 so the next frame has valid prevA->l1..l3!
            if (!shouldAutoPass && !pyramidEncoded) {
                @autoreleasepool {
                    id<MTLCommandBuffer> pyrCb = [computeQueue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [pyrCb computeCommandEncoder];
                    encodePyramid(enc);
                    [enc endEncoding];
                    [pyrCb commit];
                }
            }
            return;
        }

        // Dispatch L1..L3 pyramid (if not already encoded) + Bidirectional Optical Flow + GPU Live HUD Lock
        // in ONE single 100% ASYNCHRONOUS Metal command buffer on Apple M4 GPU!
        const FlowSet& fs = flowRing[flowIdx];
        flowIdx = (flowIdx + 1) % flowRing.size();

        auto pairObj = std::make_shared<MetalPairFields>();
        pairObj->aId = prevA->frameId;
        pairObj->bId = frame->frameId;
        pairObj->blocksX = int(fs.f.width);
        pairObj->blocksY = int(fs.f.height);
        pairObj->blockSize = blockSize;
        pairObj->flowForward = fs.f;
        pairObj->flowBackward = fs.k;
        pairObj->hudMask = cfg.hudLock ? fs.hud : nil;

        id<MTLBuffer> slotErrBuf = fs.errBuf;

        @autoreleasepool {
            const int64_t tStartNs = nowNs();

            id<MTLCommandBuffer> flowCb = [computeQueue commandBuffer];

            // Zero per-slot error buffer directly on GPU (100% race-free for async compute!)
            id<MTLBlitCommandEncoder> blit = [flowCb blitCommandEncoder];
            [blit fillBuffer:slotErrBuf range:NSMakeRange(0, sizeof(uint32_t) * 4) value:0];
            [blit endEncoding];

            id<MTLComputeCommandEncoder> enc = [flowCb computeCommandEncoder];

            if (!pyramidEncoded) {
                encodePyramid(enc);
            }

            // Forward flow (prevA -> frame) + scene-cut error stats
            encodeOneDirectionFlow(enc,
                                   prevA->l1, prevA->l2, prevA->l3,
                                   frame->l1, frame->l2, frame->l3,
                                   fs.f, slotErrBuf, frame->width, frame->height, blockSize, cfg.quality, true);

            // Backward flow (frame -> prevA)
            encodeOneDirectionFlow(enc,
                                   frame->l1, frame->l2, frame->l3,
                                   prevA->l1, prevA->l2, prevA->l3,
                                   fs.k, slotErrBuf, frame->width, frame->height, blockSize, cfg.quality, false);

            // GPU Live HUD Lock
            if (cfg.hudLock) {
                id<MTLTexture> prevS = hudSwap ? hudStillB : hudStillA;
                id<MTLTexture> nextS = hudSwap ? hudStillA : hudStillB;
                hudSwap = !hudSwap;

                HudParams hp{};
                hp.lumaW = uint32_t(frame->l2.width);
                hp.lumaH = uint32_t(frame->l2.height);
                hp.resetFlag = hudNeedsReset.exchange(false, std::memory_order_relaxed) ? 1u : 0u;

                [enc setTexture:prevA->l2 atIndex:0];
                [enc setTexture:frame->l2 atIndex:1];
                [enc setTexture:fs.f atIndex:2];
                [enc setTexture:prevS atIndex:3];
                [enc setTexture:nextS atIndex:4];
                [enc setTexture:fs.hud atIndex:5];
                [enc setBytes:&hp length:sizeof(hp) atIndex:0];
                dispatch2D(enc, psoHudLock, hp.lumaW, hp.lumaH);
            }

            [enc endEncoding];

            // 100% non-blocking async Metal completion handler: decode thread immediately moves on!
            // Metal executes all command buffers on computeQueue in strict FIFO order so flowTmpA/B
            // and hudStillA/B are completely serialized on-GPU with zero CPU stalls.
            std::weak_ptr<Impl> weakImpl = selfShared;
            std::shared_ptr<const MetalFrame> holdA = prevA;
            std::shared_ptr<const MetalFrame> holdB = frame;
            [flowCb addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                auto strong = weakImpl.lock();
                if (!strong) return;
                const double estMs = (cb.GPUEndTime > cb.GPUStartTime)
                    ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0
                    : double(nowNs() - tStartNs) / 1e6;
                const uint32_t* es = reinterpret_cast<const uint32_t*>(slotErrBuf.contents);
                const double avgErr255 = (es[1] > 0) ? (double(es[0]) / double(es[1])) : 0.0;
                pairObj->sceneCut = (avgErr255 > 36.0);
                pairObj->estimateMs = estMs;

                std::lock_guard lock(strong->m);
                if (strong->generation.load(std::memory_order_relaxed) != curGen) return;
                strong->estimateMsAvg = strong->estimateMsAvg > 0.0
                    ? (strong->estimateMsAvg * 0.85 + estMs * 0.15) : estMs;
                if (pairObj->sceneCut) {
                    ++strong->sceneCuts;
                    strong->hudNeedsReset.store(true, std::memory_order_relaxed);
                }
                strong->pairs.push_back(pairObj);
                while (strong->pairs.size() > 16) strong->pairs.pop_front();
                (void)holdA;
                (void)holdB;
            }];
            [flowCb commit];
        }
    }
};

MetalEngineMac::MetalEngineMac() : impl_(std::make_shared<Impl>()) {}
MetalEngineMac::~MetalEngineMac() = default;

id<MTLDevice> MetalEngineMac::metalDevice() const {
    return impl_ ? impl_->device : nil;
}

void MetalEngineMac::setSettings(const MetalEngineSettings& settings) {
    std::lock_guard lock(impl_->m);
    const bool modeChanged = (impl_->settings.frameGeneration != settings.frameGeneration) ||
                             (impl_->settings.targetFps != settings.targetFps);
    impl_->settings = settings;
    if (modeChanged) {
        impl_->autoPassthrough = false;
        impl_->passthroughPrimed = false;
        if (!settings.frameGeneration) {
            impl_->pairs.clear();
            impl_->delayNs = 0.0;
            impl_->estimateMsAvg = 0.0;
        }
    }
    if (!settings.hudLock) {
        impl_->hudNeedsReset.store(true, std::memory_order_relaxed);
    }
}

MetalEngineSettings MetalEngineMac::settings() const {
    std::lock_guard lock(impl_->m);
    return impl_->settings;
}

void MetalEngineMac::setDirectCapture(bool direct) {
    std::lock_guard lock(impl_->m);
    impl_->directCapture = direct;
}

void MetalEngineMac::pushNv12(CVPixelBufferRef pixelBuffer, int64_t arrivalNs, int64_t sourcePtsNs) {
    if (!pixelBuffer || !impl_ || !impl_->texCache) return;

    @autoreleasepool {
        CVMetalTextureCacheFlush(impl_->texCache, 0);

        const size_t wY = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0);
        const size_t hY = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0);
        const size_t wC = CVPixelBufferGetWidthOfPlane(pixelBuffer, 1);
        const size_t hC = CVPixelBufferGetHeightOfPlane(pixelBuffer, 1);

        CVMetalTextureRef cvY = nullptr;
        CVMetalTextureRef cvCbCr = nullptr;
        CVReturn r0 = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, impl_->texCache, pixelBuffer, nullptr,
            MTLPixelFormatR8Unorm, wY, hY, 0, &cvY);
        CVReturn r1 = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, impl_->texCache, pixelBuffer, nullptr,
            MTLPixelFormatRG8Unorm, wC, hC, 1, &cvCbCr);

        if (r0 != kCVReturnSuccess || r1 != kCVReturnSuccess || !cvY || !cvCbCr) {
            if (cvY) CFRelease(cvY);
            if (cvCbCr) CFRelease(cvCbCr);
            return;
        }

        const OSType pixFmt = CVPixelBufferGetPixelFormatType(pixelBuffer);
        const bool isFullRange = (pixFmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange);
        bool isBt601 = false;
        if (CFTypeRef matrixRef = CVBufferCopyAttachment(pixelBuffer, kCVImageBufferYCbCrMatrixKey, nullptr)) {
            if (CFGetTypeID(matrixRef) == CFStringGetTypeID()) {
                isBt601 = (CFStringCompare(static_cast<CFStringRef>(matrixRef),
                                           kCVImageBufferYCbCrMatrix_ITU_R_601_4, 0) == kCFCompareEqualTo);
            }
            CFRelease(matrixRef);
        }
        const int colorMode = isBt601 ? (isFullRange ? 4 : 3) : (isFullRange ? 2 : 1);
        if (!impl_->loggedColorMode) {
            impl_->loggedColorMode = true;
            veyra::log::info("metal-engine", std::string("NV12 color space: ") +
                             (isBt601 ? "BT.601" : "BT.709") + " " +
                             (isFullRange ? "Full (0-255)" : "Limited (16-235)"));
        }

        auto frame = std::make_shared<MetalFrame>();
        frame->width = int(wY);
        frame->height = int(hY);
        frame->isNv12 = true;
        frame->nv12ColorMode = colorMode;
        frame->pixelBuffer = CVPixelBufferRetain(pixelBuffer);
        frame->cvTexY = cvY;
        frame->cvTexCbCr = cvCbCr;
        frame->texY = CVMetalTextureGetTexture(cvY);
        frame->texCbCr = CVMetalTextureGetTexture(cvCbCr);

        impl_->ingestFrame(impl_, std::move(frame), arrivalNs, sourcePtsNs);
    }
}

void MetalEngineMac::pushBgra(const veyra::portable::Bgra& bgra, int64_t arrivalNs) {
    if (bgra.empty() || !impl_ || !impl_->device) return;
    @autoreleasepool {
        id<MTLTexture> tex = makeTexture(impl_->device, MTLPixelFormatBGRA8Unorm,
                                         bgra.width, bgra.height,
                                         MTLTextureUsageShaderRead, MTLStorageModeShared);
        if (!tex) return;
        [tex replaceRegion:MTLRegionMake2D(0, 0, NSUInteger(bgra.width), NSUInteger(bgra.height))
               mipmapLevel:0
                 withBytes:bgra.px.data()
               bytesPerRow:NSUInteger(bgra.width * 4)];

        auto frame = std::make_shared<MetalFrame>();
        frame->width = bgra.width;
        frame->height = bgra.height;
        frame->isNv12 = false;
        frame->texY = tex;
        frame->texCbCr = nil;

        impl_->ingestFrame(impl_, std::move(frame), arrivalNs, 0);
    }
}

MetalPick MetalEngineMac::pick(int64_t displayNs) {
    std::lock_guard lock(impl_->m);
    MetalPick out;

    impl_->pickTimes.push_back(displayNs);
    trimWindow(impl_->pickTimes, displayNs);
    const double hz = fpsFromWindow(impl_->pickTimes);
    if (hz >= 24.0 && hz <= 240.0) {
        impl_->displayHz = hz;
    }

    if (impl_->frames.empty()) return out;

    const bool passthrough = !impl_->settings.frameGeneration ||
                             impl_->autoPassthrough ||
                             impl_->frames.size() < 2;

    if (passthrough) {
        // Auto-Adaptive Wi-Fi / macOS AWDL Burst-Absorbing FIFO Pacer:
        // - Clean LAN / Ethernet / AWDL off (burstGapPeakMs < 26 ms): 1-frame (~18 ms) cushion.
        // - macOS awdl0 active (75-90 ms off-channel radio blackout every 500 ms) and !lowLatency:
        //   automatically expands cushion to 5-6 frames (~85-100 ms) so every 500 ms blackout drains
        //   smoothly without repeating or skipping a single frame -> locked 60.0 FPS!
        // - If user enables lowLatency (or disables AirDrop/AWDL), smoothly returns to 1-frame (~18 ms).
        const double frameMs = std::clamp(impl_->contentIntervalNs / 1e6, 15.0, 35.0);
        const double excessBurstMs = std::max(0.0, impl_->burstGapPeakMs - frameMs);
        size_t targetCushion = 1;
        if (!impl_->settings.lowLatency && excessBurstMs >= 10.0) {
            targetCushion = std::clamp<size_t>(size_t(std::ceil(excessBurstMs / frameMs)) + 1, 2, 7);
        }
        const size_t maxQueue = targetCushion + 3;

        std::shared_ptr<const MetalFrame> chosen;
        size_t unshownCount = 0;
        size_t firstUnshownIdx = impl_->frames.size();
        for (size_t i = 0; i < impl_->frames.size(); ++i) {
            if (impl_->frames[i]->frameId > impl_->lastShownA) {
                if (firstUnshownIdx == impl_->frames.size()) firstUnshownIdx = i;
                ++unshownCount;
            }
        }
        if (unshownCount == 0) {
            chosen = impl_->frames.back();
            impl_->passthroughPrimed = false;
        } else if (!impl_->passthroughPrimed && unshownCount < targetCushion && impl_->lastShownA > 0) {
            // Rebuilding cushion cleanly after startup or a huge Wi-Fi stall
            const double oldestUnshownAgeMs = double(displayNs - impl_->frames[firstUnshownIdx]->arrivalNs) / 1e6;
            const double maxWaitMs = double(targetCushion) * frameMs;
            if (oldestUnshownAgeMs < maxWaitMs && firstUnshownIdx > 0) {
                chosen = impl_->frames[firstUnshownIdx - 1];
            } else {
                chosen = impl_->frames[firstUnshownIdx];
                impl_->passthroughPrimed = true;
            }
        } else if (unshownCount <= maxQueue) {
            chosen = impl_->frames[firstUnshownIdx];
            if (unshownCount >= targetCushion) impl_->passthroughPrimed = true;
        } else {
            // Backlog exceeded maxQueue: trim cleanly back to targetCushion frames
            const size_t keepBack = std::min(targetCushion + 1, impl_->frames.size());
            chosen = impl_->frames[impl_->frames.size() - keepBack];
            impl_->passthroughPrimed = true;
        }
        out.a = chosen;
        out.b = chosen;
        out.aId = chosen->frameId;
        out.bId = chosen->frameId;
        out.t = 0.0f;
        impl_->delayNs = (targetCushion > 1) ? (double(targetCushion) * frameMs * 1e6) : 0.0;

        const double latMs = std::max(0.0, double(displayNs - chosen->arrivalNs) / 1e6);
        impl_->latencyMsAvg = impl_->latencyMsAvg > 0.0 ? (impl_->latencyMsAvg * 0.9 + latMs * 0.1) : latMs;
    } else {
        // Crystal-locked RTP-clock GPU pacing with adaptive AWDL / Wi-Fi jitter cushion:
        // Frame contentNs is locked to Xbox's hardware 90 kHz clock (0.00 ms jitter).
        // Delay = 1 real frame interval + observed Wi-Fi jitter / AWDL blackout + GPU compute + margin.
        // Delay slews ultra-smoothly (+-0.12 ms/VSync max) so sampleTime advances at exact 1.000x speed!
        const double frameMs = std::clamp(impl_->contentIntervalNs / 1e6, 15.0, 35.0);
        const double excessBurstMs = std::max(0.0, impl_->burstGapPeakMs - frameMs);
        double jitterMarginMs = 0.0;
        if (impl_->directCapture && impl_->settings.lowLatency) {
            // Direct USB 3.0 HDMI capture has < 1.5 ms arrival jitter: keep tight 3.0-6.5 ms cushion
            // instead of Wi-Fi's 14 ms buffer -> cuts ~9-10 ms net latency!
            const double directJitter = std::min(impl_->wifiJitterMsAvg * 1.5, 2.5);
            jitterMarginMs = std::clamp(directJitter + impl_->estimateMsAvg + 1.5, 3.0, 6.5);
        } else {
            const double minMarginMs = impl_->settings.lowLatency ? 6.0 : 10.0;
            const double maxMarginMs = impl_->settings.lowLatency ? 14.0 : 105.0;
            const double observedJitterMs = std::max(impl_->wifiJitterPeakMs, excessBurstMs);
            jitterMarginMs = std::clamp(observedJitterMs + impl_->estimateMsAvg + (impl_->settings.lowLatency ? 3.5 : 6.0), minMarginMs, maxMarginMs);
        }
        const double targetDelayNs = frameMs * 1e6 + jitterMarginMs * 1e6;
        if (impl_->delayNs <= 0.0) {
            impl_->delayNs = targetDelayNs;
        } else {
            // Rise promptly (0.25 ms/VSync) when AWDL blackout is detected, decay gently (0.08 ms/VSync)
            const double rawDelta = (targetDelayNs - impl_->delayNs) * 0.04;
            const double delta = std::clamp(rawDelta, -80'000.0, 250'000.0);
            impl_->delayNs += delta;
        }

        const int64_t sampleTime = displayNs - int64_t(impl_->delayNs);

        // Locate bracketing real frames (A <= sampleTime <= B)
        size_t idxB = impl_->frames.size() - 1;
        for (size_t i = 1; i < impl_->frames.size(); ++i) {
            if (impl_->frames[i]->contentNs >= sampleTime) {
                idxB = i;
                break;
            }
        }
        const auto& A = impl_->frames[idxB - 1];
        const auto& B = impl_->frames[idxB];
        const double span = double(B->contentNs - A->contentNs);
        float t = 0.0f;
        if (span > 1e5) {
            t = float(std::clamp(double(sampleTime - A->contentNs) / span, 0.0, 1.0));
        }

        // Continuous phase t with zero quantization: every VSync renders a distinct, smooth frame
        std::shared_ptr<const MetalPairFields> matched;
        for (auto it = impl_->pairs.rbegin(); it != impl_->pairs.rend(); ++it) {
            if ((*it)->aId == A->frameId && (*it)->bId == B->frameId) {
                matched = *it;
                break;
            }
        }

        if (matched && !matched->sceneCut && t > 0.015f && t < 0.985f) {
            out.a = A;
            out.b = B;
            out.aId = A->frameId;
            out.bId = B->frameId;
            out.t = t;
            out.fields = matched;
        } else {
            const auto& nearF = (t < 0.5f) ? A : B;
            out.a = nearF;
            out.b = nearF;
            out.aId = nearF->frameId;
            out.bId = nearF->frameId;
            out.t = 0.0f;
        }

        const int64_t newestNeededArrival = out.fields ? B->arrivalNs : out.a->arrivalNs;
        const double latMs = std::max(0.0, double(displayNs - newestNeededArrival) / 1e6);
        impl_->latencyMsAvg = impl_->latencyMsAvg > 0.0 ? (impl_->latencyMsAvg * 0.9 + latMs * 0.1) : latMs;
    }

    const bool distinctPicture = (out.aId != impl_->lastShownA) ||
                                 (out.bId != impl_->lastShownB) ||
                                 (std::fabs(out.t - impl_->lastShownT) > 0.015f);
    if (distinctPicture) {
        impl_->lastShownA = out.aId;
        impl_->lastShownB = out.bId;
        impl_->lastShownT = out.t;
        impl_->outputTimes.push_back(displayNs);
        trimWindow(impl_->outputTimes, displayNs);
    } else if (impl_->lastShownA != 0) {
        ++impl_->repeatedPicks;
    }

    return out;
}

MetalEngineStats MetalEngineMac::stats() const {
    std::lock_guard lock(impl_->m);
    MetalEngineStats s;
    const int64_t now = nowNs();
    auto activeFps = [&](const std::deque<int64_t>& dq) {
        if (dq.size() < 2 || (now - dq.back()) > 1'200'000'000LL) return 0.0;
        return fpsFromWindow(dq);
    };
    s.transportFps = activeFps(impl_->transportTimes);
    s.contentFps = activeFps(impl_->contentTimes);
    s.outputFps = activeFps(impl_->outputTimes);
    s.displayHz = impl_->displayHz;
    s.latencyMs = impl_->latencyMsAvg;
    s.estimateMs = impl_->estimateMsAvg;
    s.delayMs = impl_->delayNs / 1e6;
    s.wifiJitterMs = impl_->wifiJitterMsAvg;
    s.wifiBurstMs = impl_->burstGapPeakMs;
    s.autoPassthrough = impl_->autoPassthrough;
    s.metalGpuActive = impl_->computeReady;
    s.framesIn = impl_->framesIn;
    s.duplicates = impl_->duplicates;
    s.kept = impl_->kept;
    s.sceneCuts = impl_->sceneCuts;
    s.repeatedPicks = impl_->repeatedPicks;
    s.width = impl_->lastWidth;
    s.height = impl_->lastHeight;
    return s;
}

void MetalEngineMac::reset() {
    std::lock_guard lock(impl_->m);
    impl_->resetLocked();
    impl_->prevKeptFrame.reset();
    impl_->lastWidth = 0;
    impl_->lastHeight = 0;
    if (impl_->texCache) {
        CVMetalTextureCacheFlush(impl_->texCache, 0);
    }
}

} // namespace pushfps_mac
