// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "veyra/portable/Image.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

typedef struct __CVBuffer* CVPixelBufferRef;

namespace pushfps_mac {

struct DecodedFrame {
    int width = 0;
    int height = 0;
    // Zero-copy VideoToolbox IOSurface-backed NV12 pixel buffer (retained by ownerToken).
    CVPixelBufferRef pixelBuffer = nullptr;
    std::shared_ptr<void> ownerToken;
    // Lazy CPU BGRA converter used ONLY for optional debug PNG frame dump (never called in hot path).
    std::function<veyra::portable::Bgra()> toBgra;
    bool hardware = true;
};

class VideoToolboxDecoder {
public:
    VideoToolboxDecoder();
    ~VideoToolboxDecoder();
    VideoToolboxDecoder(const VideoToolboxDecoder&) = delete;
    VideoToolboxDecoder& operator=(const VideoToolboxDecoder&) = delete;

    // Decode one Annex-B H.264 access unit (may contain SPS/PPS/SEI/IDR/slice NALUs).
    // Returns true if a frame was produced (filled into `out`) or if only parameter sets arrived (out.width == 0).
    // Returns false on decode error (caller should run VideoDecodeRecovery and request a keyframe).
    bool decode(const uint8_t* annexB, size_t size, int64_t pts100ns, DecodedFrame& out, std::string* error = nullptr);

    void resetHistory();
    void close();
    bool hardwareActive() const;
    static bool isKeyframeOrSps(const uint8_t* annexB, size_t size);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace pushfps_mac
