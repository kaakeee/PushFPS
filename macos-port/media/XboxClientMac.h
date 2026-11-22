// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "ControllerMac.h"
#include "../render/MetalEngineMac.h"
#include "veyra/xbox/Account.h"
#include "veyra/xbox/StreamApi.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pushfps_mac {

struct XboxUiStats {
    enum class State { Idle, Starting, Connecting, Streaming, Ended, Failed };
    State state = State::Idle;
    std::string message;
    bool hardwareDecode = false;
    bool noVideoWarning = false;
    uint32_t width = 0, height = 0;
    double receivedFps = 0, decodedFps = 0, videoMbps = 0, decodeMs = 0, rttMs = 0;
    uint64_t units = 0, decoded = 0, dropped = 0, decodeErrors = 0, keyframeRequests = 0;
};

// Full Xbox Remote Play client for macOS:
// Account (MSAL) + StreamApi (xHome) + WebRtcSession (libdatachannel)
// + VideoToolbox H.264 HW decode -> zero-copy Metal GPU engine
// + Opus CoreAudio lip-synced sound + GameController USB-C/BT input.
class XboxClientMac {
public:
    XboxClientMac(std::shared_ptr<MetalEngineMac> engine, std::shared_ptr<ControllerMac> controller);
    ~XboxClientMac();
    XboxClientMac(const XboxClientMac&) = delete;
    XboxClientMac& operator=(const XboxClientMac&) = delete;

    // Account & consoles
    bool signedIn() const;
    veyra::xbox::DeviceCode beginSignIn();
    veyra::xbox::SignInPoll pollSignIn(const veyra::xbox::DeviceCode& code, std::string* detail = nullptr);
    void signOut();
    std::vector<veyra::xbox::Console> listConsoles();

    // Console power via Xbox Live (xccs.xboxlive.com): "TurnOff" = soft standby (not full shutdown), "WakeUp".
    // Returns true on success; `detail` gets the service answer / error.
    bool sendPowerCommand(const std::string& serverId, const std::string& command, std::string* detail = nullptr);

    // Streaming lifecycle
    bool startStream(const std::string& serverId, const std::string& locale = "es-AR");
    void stopStream();
    bool streaming() const;
    XboxUiStats stats() const;

    // Live controls
    void setGamepadEnabled(bool enabled);
    void setWindowFocused(bool focused);
    void setAudioEnabled(bool enabled);
    void setAudioVolume(float volume);
    void setAudioDelayMs(double delayMs);
    void notifyVideoPresented();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace pushfps_mac
