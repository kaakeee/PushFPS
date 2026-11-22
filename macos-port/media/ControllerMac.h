// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "veyra/xbox/Protocol.h"

#include <functional>
#include <memory>
#include <string>

namespace pushfps_mac {

struct ControllerStatus {
    bool connected = false;
    bool usbMicrosoftDetected = false;  // True if IOKit sees a Microsoft USB controller (0x045E)
    bool hapticsSupported = false;
    std::string name;
    std::string usbProductName;
    veyra::xbox::GamepadFrame liveFrame;
};

// Native macOS GameController + CoreHaptics Xbox controller handler.
// Supports wired USB-C (macOS 15+/27+ native GIP driver) and Bluetooth Xbox Series X|S / Xbox One controllers.
class ControllerMac {
public:
    ControllerMac();
    ~ControllerMac();
    ControllerMac(const ControllerMac&) = delete;
    ControllerMac& operator=(const ControllerMac&) = delete;

    void start();
    void stop();
    veyra::xbox::GamepadFrame poll(bool focused);
    ControllerStatus status();
    void applyVibration(const veyra::xbox::Vibration& v);
    void stopVibration();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace pushfps_mac
