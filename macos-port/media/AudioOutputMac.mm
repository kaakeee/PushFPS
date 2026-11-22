// SPDX-License-Identifier: GPL-3.0-or-later
#import <AudioToolbox/AudioToolbox.h>

#include "AudioOutputMac.h"
#include "veyra/Log.h"

#include <opus/opus.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

namespace pushfps_mac {
namespace {

constexpr int kSampleRate = 48000;
constexpr int kChannels = 2;
constexpr int kBufferFrames = 480;            // 10 ms per AudioQueue callback
constexpr int kQueueBuffers = 4;
constexpr size_t kRingCapacityFrames = kSampleRate * 2;  // 2 seconds stereo ring buffer

} // namespace

struct AudioOutputMac::Impl {
    OpusDecoder* opus = nullptr;
    AudioQueueRef queue = nullptr;
    AudioQueueBufferRef buffers[kQueueBuffers] = {};
    bool running = false;

    std::vector<float> decodePcm;
    bool haveRtp = false;
    uint32_t lastRtp = 0;

    std::mutex mutex;
    std::vector<float> ring;
    size_t readPos = 0;
    size_t writePos = 0;
    size_t available = 0;
    bool primed = false;

    std::atomic<float> volume{1.0f};
    std::atomic<bool> muted{false};
    std::atomic<double> targetDelayMs{60.0};

    void pushFramesLocked(const float* stereo, size_t frames) {
        if (frames >= kRingCapacityFrames) {
            stereo += (frames - kRingCapacityFrames + 1) * kChannels;
            frames = kRingCapacityFrames - 1;
        }
        const size_t overflow = (available + frames > kRingCapacityFrames) ? (available + frames - kRingCapacityFrames) : 0;
        if (overflow > 0) {
            readPos = (readPos + overflow) % kRingCapacityFrames;
            available -= overflow;
        }
        size_t first = std::min(frames, kRingCapacityFrames - writePos);
        std::memcpy(ring.data() + writePos * kChannels, stereo, first * kChannels * sizeof(float));
        if (frames > first) {
            std::memcpy(ring.data(), stereo + first * kChannels, (frames - first) * kChannels * sizeof(float));
        }
        writePos = (writePos + frames) % kRingCapacityFrames;
        available += frames;
    }

    void pullFrames(float* out, size_t frames) {
        const float gain = muted.load(std::memory_order_relaxed) ? 0.0f : volume.load(std::memory_order_relaxed);
        const double delayMs = std::clamp(targetDelayMs.load(std::memory_order_relaxed), 15.0, 450.0);
        const size_t targetFrames = size_t(delayMs * double(kSampleRate) / 1000.0);

        std::lock_guard lock(mutex);
        if (!primed) {
            if (available < targetFrames) {
                std::memset(out, 0, frames * kChannels * sizeof(float));
                return;
            }
            primed = true;
        }
        // Keep audio synced with PushFPS's frame-generation delay without harsh jumps.
        const size_t maxAllowed = targetFrames + size_t(kSampleRate / 20);  // +50 ms tolerance
        if (available > maxAllowed + frames) {
            const size_t skip = available - targetFrames;
            readPos = (readPos + skip) % kRingCapacityFrames;
            available -= skip;
        }
        if (available < frames) {
            std::memset(out, 0, frames * kChannels * sizeof(float));
            primed = false;
            return;
        }
        size_t first = std::min(frames, kRingCapacityFrames - readPos);
        std::memcpy(out, ring.data() + readPos * kChannels, first * kChannels * sizeof(float));
        if (frames > first) {
            std::memcpy(out + first * kChannels, ring.data(), (frames - first) * kChannels * sizeof(float));
        }
        readPos = (readPos + frames) % kRingCapacityFrames;
        available -= frames;

        if (gain != 1.0f) {
            const size_t n = frames * kChannels;
            for (size_t i = 0; i < n; ++i) out[i] *= gain;
        }
    }

    static void audioQueueCallback(void* userData, AudioQueueRef q, AudioQueueBufferRef buf) {
        auto* self = reinterpret_cast<Impl*>(userData);
        if (!self || !self->running) return;
        float* dst = reinterpret_cast<float*>(buf->mAudioData);
        self->pullFrames(dst, kBufferFrames);
        buf->mAudioDataByteSize = kBufferFrames * kChannels * sizeof(float);
        AudioQueueEnqueueBuffer(q, buf, 0, nullptr);
    }
};

AudioOutputMac::AudioOutputMac() : impl_(std::make_unique<Impl>()) {
    impl_->ring.assign(kRingCapacityFrames * kChannels, 0.0f);
    impl_->decodePcm.assign(5760 * kChannels, 0.0f);
}

AudioOutputMac::~AudioOutputMac() { stop(); }

bool AudioOutputMac::start() {
    stop();
    int err = 0;
    impl_->opus = opus_decoder_create(kSampleRate, kChannels, &err);
    if (!impl_->opus || err != OPUS_OK) {
        veyra::log::error("xbox-audio", "opus_decoder_create failed: " + std::to_string(err));
        return false;
    }

    AudioStreamBasicDescription fmt{};
    fmt.mSampleRate = kSampleRate;
    fmt.mFormatID = kAudioFormatLinearPCM;
    fmt.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    fmt.mBitsPerChannel = 32;
    fmt.mChannelsPerFrame = kChannels;
    fmt.mBytesPerFrame = kChannels * sizeof(float);
    fmt.mFramesPerPacket = 1;
    fmt.mBytesPerPacket = fmt.mBytesPerFrame;

    OSStatus st = AudioQueueNewOutput(&fmt, Impl::audioQueueCallback, impl_.get(), nullptr, nullptr, 0, &impl_->queue);
    if (st != noErr || !impl_->queue) {
        veyra::log::error("xbox-audio", "AudioQueueNewOutput failed: " + std::to_string(int(st)));
        stop();
        return false;
    }

    {
        std::lock_guard lock(impl_->mutex);
        impl_->readPos = impl_->writePos = impl_->available = 0;
        impl_->primed = false;
    }
    impl_->haveRtp = false;
    impl_->running = true;

    const UInt32 byteSize = kBufferFrames * kChannels * sizeof(float);
    for (int i = 0; i < kQueueBuffers; ++i) {
        AudioQueueAllocateBuffer(impl_->queue, byteSize, &impl_->buffers[i]);
        std::memset(impl_->buffers[i]->mAudioData, 0, byteSize);
        impl_->buffers[i]->mAudioDataByteSize = byteSize;
        AudioQueueEnqueueBuffer(impl_->queue, impl_->buffers[i], 0, nullptr);
    }

    st = AudioQueueStart(impl_->queue, nullptr);
    if (st != noErr) {
        veyra::log::error("xbox-audio", "AudioQueueStart failed: " + std::to_string(int(st)));
        stop();
        return false;
    }
    veyra::log::info("xbox-audio", "Opus stereo 48000 Hz CoreAudio output started");
    return true;
}

void AudioOutputMac::stop() {
    if (!impl_) return;
    impl_->running = false;
    if (impl_->queue) {
        AudioQueueStop(impl_->queue, true);
        AudioQueueDispose(impl_->queue, true);
        impl_->queue = nullptr;
        for (auto& b : impl_->buffers) b = nullptr;
    }
    if (impl_->opus) {
        opus_decoder_destroy(impl_->opus);
        impl_->opus = nullptr;
    }
}

void AudioOutputMac::pushOpus(const uint8_t* data, size_t size, uint32_t rtpTimestamp) {
    if (!impl_ || !impl_->running || !impl_->opus || !data || size == 0) return;
    if (impl_->haveRtp) {
        const int32_t advance = int32_t(rtpTimestamp - impl_->lastRtp);
        if (advance <= 0) return;
    }
    impl_->lastRtp = rtpTimestamp;
    impl_->haveRtp = true;

    const int frames = opus_decode_float(impl_->opus, data, opus_int32(size), impl_->decodePcm.data(), 5760, 0);
    if (frames <= 0) return;
    std::lock_guard lock(impl_->mutex);
    impl_->pushFramesLocked(impl_->decodePcm.data(), size_t(frames));
}

void AudioOutputMac::setVolume(float volume) {
    if (impl_) impl_->volume.store(std::clamp(volume, 0.0f, 1.0f), std::memory_order_relaxed);
}

void AudioOutputMac::setMuted(bool muted) {
    if (impl_) impl_->muted.store(muted, std::memory_order_relaxed);
}

void AudioOutputMac::setDelayMs(double delayMs) {
    if (impl_) impl_->targetDelayMs.store(delayMs, std::memory_order_relaxed);
}

} // namespace pushfps_mac
