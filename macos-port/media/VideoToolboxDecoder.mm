// SPDX-License-Identifier: GPL-3.0-or-later
// Hardware-accelerated H.264 Annex-B decoder using Apple VideoToolbox + Accelerate (vImage BT.709 NV12->BGRA).
#import <Accelerate/Accelerate.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>

#include "VideoToolboxDecoder.h"
#include "veyra/Log.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace pushfps_mac {
namespace {

struct NalSlice {
    const uint8_t* data;
    size_t size;
    uint8_t type;
};

std::vector<NalSlice> parseAnnexB(const uint8_t* data, size_t size) {
    std::vector<NalSlice> nals;
    if (!data || size < 4) return nals;

    auto findStart = [&](size_t from, size_t& scLen) -> size_t {
        for (size_t i = from; i + 2 < size; ++i) {
            if (data[i] == 0 && data[i + 1] == 0) {
                if (data[i + 2] == 1) {
                    scLen = 3;
                    return i;
                }
                if (i + 3 < size && data[i + 2] == 0 && data[i + 3] == 1) {
                    scLen = 4;
                    return i;
                }
            }
        }
        scLen = 0;
        return size;
    };

    size_t scLen = 0;
    size_t pos = findStart(0, scLen);
    while (pos < size) {
        const size_t nalStart = pos + scLen;
        size_t nextScLen = 0;
        const size_t nextPos = findStart(nalStart, nextScLen);
        size_t nalEnd = nextPos;
        while (nalEnd > nalStart && data[nalEnd - 1] == 0) --nalEnd;
        if (nalEnd > nalStart) {
            nals.push_back({data + nalStart, nalEnd - nalStart, uint8_t(data[nalStart] & 0x1F)});
        }
        pos = nextPos;
        scLen = nextScLen;
    }
    return nals;
}

const vImage_YpCbCrToARGB& bt709VideoConversion() {
    static const vImage_YpCbCrToARGB conv = [] {
        vImage_YpCbCrToARGB out{};
        vImage_YpCbCrPixelRange range = {16, 128, 235, 240, 255, 0, 255, 0};
        vImageConvert_YpCbCrToARGB_GenerateConversion(kvImage_YpCbCrToARGBMatrix_ITU_R_709_2, &range, &out,
                                                      kvImage420Yp8_CbCr8, kvImageARGB8888, kvImageNoFlags);
        return out;
    }();
    return conv;
}

veyra::portable::Bgra convertNv12ToBgra(CVPixelBufferRef pb) {
    CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    const int w = int(CVPixelBufferGetWidth(pb));
    const int h = int(CVPixelBufferGetHeight(pb));
    veyra::portable::Bgra bgra(w, h);

    vImage_Buffer yBuf{};
    yBuf.data = CVPixelBufferGetBaseAddressOfPlane(pb, 0);
    yBuf.width = vImagePixelCount(CVPixelBufferGetWidthOfPlane(pb, 0));
    yBuf.height = vImagePixelCount(CVPixelBufferGetHeightOfPlane(pb, 0));
    yBuf.rowBytes = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);

    vImage_Buffer cbcrBuf{};
    cbcrBuf.data = CVPixelBufferGetBaseAddressOfPlane(pb, 1);
    cbcrBuf.width = vImagePixelCount(CVPixelBufferGetWidthOfPlane(pb, 1));
    cbcrBuf.height = vImagePixelCount(CVPixelBufferGetHeightOfPlane(pb, 1));
    cbcrBuf.rowBytes = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);

    vImage_Buffer dstBuf{};
    dstBuf.data = bgra.px.data();
    dstBuf.width = vImagePixelCount(w);
    dstBuf.height = vImagePixelCount(h);
    dstBuf.rowBytes = size_t(w) * 4;

    // vImage produces ARGB (0=A,1=R,2=G,3=B); permute {3,2,1,0} writes BGRA (0=B,1=G,2=R,3=A).
    static constexpr uint8_t kPermuteBgra[4] = {3, 2, 1, 0};
    vImageConvert_420Yp8_CbCr8ToARGB8888(&yBuf, &cbcrBuf, &dstBuf, &bt709VideoConversion(), kPermuteBgra, 255, kvImageNoFlags);

    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    return bgra;
}

struct FrameHolder {
    CVPixelBufferRef pb = nullptr;
    explicit FrameHolder(CVPixelBufferRef ref) : pb(ref) {
        if (pb) CVPixelBufferRetain(pb);
    }
    ~FrameHolder() {
        if (pb) CVPixelBufferRelease(pb);
    }
    FrameHolder(const FrameHolder&) = delete;
    FrameHolder& operator=(const FrameHolder&) = delete;
};

struct DecodeCallbackContext {
    OSStatus status = noErr;
    CVPixelBufferRef pixelBuffer = nullptr;
};

void vtOutputCallback(void*, void* sourceFrameRefCon, OSStatus status, VTDecodeInfoFlags,
                      CVImageBufferRef imageBuffer, CMTime, CMTime) {
    auto* ctx = reinterpret_cast<DecodeCallbackContext*>(sourceFrameRefCon);
    if (!ctx) return;
    ctx->status = status;
    if (status == noErr && imageBuffer) {
        ctx->pixelBuffer = CVPixelBufferRetain(imageBuffer);
    }
}

} // namespace

struct VideoToolboxDecoder::Impl {
    std::vector<uint8_t> sps;
    std::vector<uint8_t> pps;
    CMVideoFormatDescriptionRef formatDesc = nullptr;
    VTDecompressionSessionRef session = nullptr;
    bool hardware = false;
    bool needKeyframe = true;

    void destroySession() {
        if (session) {
            VTDecompressionSessionWaitForAsynchronousFrames(session);
            VTDecompressionSessionInvalidate(session);
            CFRelease(session);
            session = nullptr;
        }
        if (formatDesc) {
            CFRelease(formatDesc);
            formatDesc = nullptr;
        }
        hardware = false;
    }

    bool createSession(std::string* error) {
        destroySession();
        if (sps.empty() || pps.empty()) return false;

        const uint8_t* paramSets[2] = {sps.data(), pps.data()};
        const size_t paramSizes[2] = {sps.size(), pps.size()};
        OSStatus st = CMVideoFormatDescriptionCreateFromH264ParameterSets(
            kCFAllocatorDefault, 2, paramSets, paramSizes, 4, &formatDesc);
        if (st != noErr || !formatDesc) {
            if (error) *error = "CMVideoFormatDescriptionCreate failed (" + std::to_string(int(st)) + ")";
            return false;
        }

        NSDictionary* decoderSpec = @{
            (__bridge NSString*)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: @YES,
        };
        NSDictionary* destAttrs = @{
            (__bridge NSString*)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),
            (__bridge NSString*)kCVPixelBufferMetalCompatibilityKey: @YES,
        };

        VTDecompressionOutputCallbackRecord cb{};
        cb.decompressionOutputCallback = vtOutputCallback;
        cb.decompressionOutputRefCon = nullptr;

        st = VTDecompressionSessionCreate(kCFAllocatorDefault, formatDesc,
                                          (__bridge CFDictionaryRef)decoderSpec,
                                          (__bridge CFDictionaryRef)destAttrs,
                                          &cb, &session);
        if (st != noErr || !session) {
            if (error) *error = "VTDecompressionSessionCreate failed (" + std::to_string(int(st)) + ")";
            destroySession();
            return false;
        }

        VTSessionSetProperty(session, kVTDecompressionPropertyKey_RealTime, kCFBooleanTrue);
        CFBooleanRef hwVal = kCFBooleanFalse;
        if (VTSessionCopyProperty(session, kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,
                                  kCFAllocatorDefault, &hwVal) == noErr && hwVal) {
            hardware = CFBooleanGetValue(hwVal);
            CFRelease(hwVal);
        }
        const CMVideoDimensions dims = CMVideoFormatDescriptionGetDimensions(formatDesc);
        veyra::log::info("vt-decode", "H.264 session ready " + std::to_string(dims.width) + "x" +
                         std::to_string(dims.height) + (hardware ? " (VideoToolbox HW)" : " (SW)"));
        return true;
    }

    ~Impl() { destroySession(); }
};

VideoToolboxDecoder::VideoToolboxDecoder() : impl_(std::make_unique<Impl>()) {}
VideoToolboxDecoder::~VideoToolboxDecoder() = default;

bool VideoToolboxDecoder::isKeyframeOrSps(const uint8_t* annexB, size_t size) {
    const auto nals = parseAnnexB(annexB, size);
    for (const auto& n : nals) {
        if (n.type == 5 || n.type == 7 || n.type == 8) return true;
    }
    return false;
}

bool VideoToolboxDecoder::hardwareActive() const { return impl_ && impl_->hardware; }

void VideoToolboxDecoder::resetHistory() {
    if (!impl_) return;
    impl_->needKeyframe = true;
}

void VideoToolboxDecoder::close() {
    if (!impl_) return;
    impl_->destroySession();
    impl_->sps.clear();
    impl_->pps.clear();
    impl_->needKeyframe = true;
}

bool VideoToolboxDecoder::decode(const uint8_t* annexB, size_t size, int64_t pts100ns, DecodedFrame& out, std::string* error) {
    out = {};
    const auto nals = parseAnnexB(annexB, size);
    if (nals.empty()) return true;

    bool paramsChanged = false;
    bool isKeyframe = false;
    std::vector<NalSlice> vcl;
    vcl.reserve(nals.size());

    for (const auto& n : nals) {
        if (n.type == 7) {
            if (impl_->sps.size() != n.size || std::memcmp(impl_->sps.data(), n.data, n.size) != 0) {
                impl_->sps.assign(n.data, n.data + n.size);
                paramsChanged = true;
            }
        } else if (n.type == 8) {
            if (impl_->pps.size() != n.size || std::memcmp(impl_->pps.data(), n.data, n.size) != 0) {
                impl_->pps.assign(n.data, n.data + n.size);
                paramsChanged = true;
            }
        } else if (n.type >= 1 && n.type <= 5) {
            if (n.type == 5) isKeyframe = true;
            vcl.push_back(n);
        }
    }

    if ((paramsChanged || !impl_->session) && !impl_->sps.empty() && !impl_->pps.empty()) {
        if (!impl_->createSession(error)) return false;
        impl_->needKeyframe = true;
    }

    if (vcl.empty()) return true;
    if (!impl_->session || !impl_->formatDesc) return true;
    if (impl_->needKeyframe && !isKeyframe) return true;

    size_t totalBytes = 0;
    for (const auto& n : vcl) totalBytes += 4 + n.size;
    std::vector<uint8_t> avcc(totalBytes);
    size_t offset = 0;
    for (const auto& n : vcl) {
        const uint32_t len = uint32_t(n.size);
        avcc[offset + 0] = uint8_t((len >> 24) & 0xFF);
        avcc[offset + 1] = uint8_t((len >> 16) & 0xFF);
        avcc[offset + 2] = uint8_t((len >> 8) & 0xFF);
        avcc[offset + 3] = uint8_t(len & 0xFF);
        std::memcpy(avcc.data() + offset + 4, n.data, n.size);
        offset += 4 + n.size;
    }

    CMBlockBufferRef block = nullptr;
    OSStatus st = CMBlockBufferCreateWithMemoryBlock(
        kCFAllocatorDefault, nullptr, avcc.size(), kCFAllocatorDefault, nullptr, 0, avcc.size(), 0, &block);
    if (st != noErr || !block) {
        if (error) *error = "CMBlockBufferCreate failed";
        return false;
    }
    st = CMBlockBufferReplaceDataBytes(avcc.data(), block, 0, avcc.size());
    if (st != noErr) {
        CFRelease(block);
        if (error) *error = "CMBlockBufferReplaceDataBytes failed";
        return false;
    }

    CMSampleTimingInfo timing{};
    timing.duration = CMTimeMake(1, 60);
    timing.presentationTimeStamp = CMTimeMake(pts100ns, 10000000);
    timing.decodeTimeStamp = kCMTimeInvalid;

    CMSampleBufferRef sample = nullptr;
    const size_t sampleSize = avcc.size();
    st = CMSampleBufferCreateReady(kCFAllocatorDefault, block, impl_->formatDesc, 1, 1, &timing, 1, &sampleSize, &sample);
    CFRelease(block);
    if (st != noErr || !sample) {
        if (error) *error = "CMSampleBufferCreateReady failed";
        return false;
    }

    DecodeCallbackContext cbCtx{};
    VTDecodeInfoFlags infoFlags = 0;
    st = VTDecompressionSessionDecodeFrame(impl_->session, sample, 0, &cbCtx, &infoFlags);
    CFRelease(sample);

    if (st != noErr || cbCtx.status != noErr || !cbCtx.pixelBuffer) {
        if (cbCtx.pixelBuffer) CVPixelBufferRelease(cbCtx.pixelBuffer);
        if (error) *error = "VTDecode failed (" + std::to_string(int(st != noErr ? st : cbCtx.status)) + ")";
        impl_->needKeyframe = true;
        return false;
    }

    impl_->needKeyframe = false;
    auto holder = std::make_shared<FrameHolder>(cbCtx.pixelBuffer);
    CVPixelBufferRelease(cbCtx.pixelBuffer);

    out.width = int(CVPixelBufferGetWidth(holder->pb));
    out.height = int(CVPixelBufferGetHeight(holder->pb));
    out.hardware = impl_->hardware;
    out.pixelBuffer = holder->pb;
    out.ownerToken = holder;
    out.toBgra = [holder]() { return convertNv12ToBgra(holder->pb); };
    return true;
}

} // namespace pushfps_mac
