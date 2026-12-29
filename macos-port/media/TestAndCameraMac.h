// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "../render/MetalEngineMac.h"

#include <memory>
#include <string>
#include <vector>

namespace pushfps_mac {

struct CaptureDeviceInfo {
    std::string uniqueId;
    std::string name;
    bool isExternalCapture = false;
};

// Built-in 30 FPS-in-60 Hz test pattern (with GTA VI-style static corner HUD elements to test
// 30->120 FPS interpolation + HUD protection without a console) plus zero-copy NV12 AVFoundation
// HDMI capture card + USB Digital Audio passthrough support.
class LocalSourcesMac {
public:
    explicit LocalSourcesMac(std::shared_ptr<MetalEngineMac> engine);
    ~LocalSourcesMac();
    LocalSourcesMac(const LocalSourcesMac&) = delete;
    LocalSourcesMac& operator=(const LocalSourcesMac&) = delete;

    std::vector<CaptureDeviceInfo> listCaptureDevices() const;
    bool startTestPattern(bool uneven = false);
    bool startCamera(const std::string& uniqueId);
    void setPreferredCaptureMode(int mode);  // 0 = 1080p 30 Hz, 1 = 2K (2560x1440) 30 Hz
    int preferredCaptureMode() const;
    void setAudioEnabled(bool enabled);
    void setAudioVolume(float volume);
    void stop();
    bool running() const;
    std::string activeKind() const;      // "", "test", "camera"
    std::string activeDeviceId() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace pushfps_mac
