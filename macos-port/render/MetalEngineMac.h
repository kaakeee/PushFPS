// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "veyra/portable/Image.h"

#ifdef __OBJC__
#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>
#else
typedef struct __CVBuffer* CVPixelBufferRef;
#endif

#include <cstdint>
#include <memory>

namespace pushfps_mac {

struct MetalEngineSettings {
    bool frameGeneration = true;
    double targetFps = 60.0;     // 0 = match display, 60 = 2x, 120 = 4x
    bool removeDuplicates = true;
    bool pacingRepair = false;
    bool lowLatency = true;      // true = tight minimum buffer; false = auto-absorb macOS Wi-Fi AWDL bursts
    bool hudLock = true;
    int quality = 1;             // 0 = Fast (16px blocks, L2 refine), 1 = Ultra (8px blocks, L1 refine on Apple M4)
    int fgBackend = 0;           // 0 = Metal Optical Ultra 8x8, 1 = PushFlow IA (RIFE v4.25-lite on Apple M4 Neural Engine)
};

struct MetalEngineStats {
    double transportFps = 0;
    double contentFps = 0;
    double outputFps = 0;
    double displayHz = 0;
    double latencyMs = 0;
    double estimateMs = 0;
    double delayMs = 0;
    double wifiJitterMs = 0;
    double wifiBurstMs = 0;
    bool autoPassthrough = false;
    bool metalGpuActive = true;
    bool pushFlowAvailable = false;
    bool pushFlowActive = false;
    uint64_t framesIn = 0;
    uint64_t duplicates = 0;
    uint64_t kept = 0;
    uint64_t sceneCuts = 0;
    uint64_t repeatedPicks = 0;
    int width = 0;
    int height = 0;
};

struct MetalFrame;
struct MetalPairFields;

struct MetalPick {
    std::shared_ptr<const MetalFrame> a;
    std::shared_ptr<const MetalFrame> b;
    std::shared_ptr<const MetalPairFields> fields;
    uint64_t aId = 0;
    uint64_t bId = 0;
    float t = 0.0f;

    bool valid() const { return a != nullptr; }
    bool generated() const { return fields != nullptr && t > 0.02f && t < 0.98f && a != b; }
};

#ifdef __OBJC__
struct MetalFrame {
    uint64_t frameId = 0;
    int width = 0;
    int height = 0;
    int64_t arrivalNs = 0;
    int64_t contentNs = 0;
    bool isNv12 = false;
    int nv12ColorMode = 0;         // 0=BGRA, 1=BT.709 Limited, 2=BT.709 Full, 3=BT.601 Limited, 4=BT.601 Full

    CVPixelBufferRef pixelBuffer = nullptr;
    CVMetalTextureRef cvTexY = nullptr;
    CVMetalTextureRef cvTexCbCr = nullptr;

    id<MTLTexture> texY = nil;     // NV12: R8Unorm Y plane | BGRA: BGRA8Unorm image
    id<MTLTexture> texCbCr = nil;  // NV12: RG8Unorm CbCr plane | BGRA: nil

    // Luma pyramid textures on GPU (L1=1/2, L2=1/4, L3=1/8), nil in zero-copy passthrough
    id<MTLTexture> l1 = nil;
    id<MTLTexture> l2 = nil;
    id<MTLTexture> l3 = nil;

    ~MetalFrame() {
        texY = nil;
        texCbCr = nil;
        l1 = nil;
        l2 = nil;
        l3 = nil;
        if (cvTexY) CFRelease(cvTexY);
        if (cvTexCbCr) CFRelease(cvTexCbCr);
        if (pixelBuffer) CVPixelBufferRelease(pixelBuffer);
    }
};

struct MetalPairFields {
    uint64_t aId = 0;
    uint64_t bId = 0;
    int blocksX = 0;
    int blocksY = 0;
    int blockSize = 16;
    bool sceneCut = false;
    bool isPushFlow = false;
    double estimateMs = 0.0;
    id<MTLTexture> flowForward = nil;   // RG16Float (full-res px displacement A->B)
    id<MTLTexture> flowBackward = nil;  // RG16Float (full-res px displacement B->A)
    id<MTLTexture> rifeGrids = nil;     // RGBA16Float [grid0.x, grid0.y, grid1.x, grid1.y] (-1..1, 512x256)
    id<MTLTexture> rifeMask = nil;      // R16Float blend share of frame A (0..1, 512x256)
    id<MTLTexture> hudMask = nil;       // R8Unorm (GPU Live HUD Lock, nil when off)
};
#endif

// Native Apple Silicon Metal GPU frame-generation & zero-copy NV12 presentation engine.
class MetalEngineMac {
public:
    MetalEngineMac();
    ~MetalEngineMac();
    MetalEngineMac(const MetalEngineMac&) = delete;
    MetalEngineMac& operator=(const MetalEngineMac&) = delete;

#ifdef __OBJC__
    id<MTLDevice> metalDevice() const;
#endif

    void setSettings(const MetalEngineSettings& settings);
    MetalEngineSettings settings() const;
    void setDirectCapture(bool direct);

    // Zero-copy VideoToolbox NV12 frame ingress (retains CVPixelBufferRef internally).
    // sourcePtsNs: optional monotonic hardware presentation timestamp (e.g. from Xbox 90 kHz RTP clock)
    // used to lock frame pacing via a low-envelope PLL and eliminate Wi-Fi arrival jitter.
    void pushNv12(CVPixelBufferRef pixelBuffer, int64_t arrivalNs, int64_t sourcePtsNs = 0);

    // BGRA ingress (Test Pattern / HDMI capture fallback).
    void pushBgra(const veyra::portable::Bgra& bgra, int64_t arrivalNs);

    // Render thread: selects real or GPU-interpolated frame for displayNs. Never blocks GPU.
    MetalPick pick(int64_t displayNs);

    MetalEngineStats stats() const;
    void reset();

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace pushfps_mac
