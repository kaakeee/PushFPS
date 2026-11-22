// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace pushfps_mac {

// Decodes 48 kHz stereo Opus RTP packets from Xbox Remote Play and plays them via CoreAudio AudioQueue
// with automatic lip-sync delay matching PushFPS's frame-generation buffer.
class AudioOutputMac {
public:
    AudioOutputMac();
    ~AudioOutputMac();
    AudioOutputMac(const AudioOutputMac&) = delete;
    AudioOutputMac& operator=(const AudioOutputMac&) = delete;

    bool start();
    void stop();
    void pushOpus(const uint8_t* data, size_t size, uint32_t rtpTimestamp);
    void setVolume(float volume);     // 0.0 .. 1.0
    void setMuted(bool muted);
    void setDelayMs(double delayMs);  // automatic engine delay + manual lip-sync trim

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace pushfps_mac
