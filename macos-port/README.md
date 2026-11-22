# PushFPS — Native macOS Port (Apple Silicon · Metal GPU)

**Play 30 FPS Xbox Series X|S console games at a locked 60 FPS (or up to 120 FPS for streaming/ProMotion) natively on Apple Silicon Macs — using 100% Apple Metal GPU compute and VideoToolbox hardware decoding, with zero Windows/DirectX/NVIDIA dependencies.**

This branch (`feat/macos-metal`) adds a complete, native **macOS 14+ (`arm64`)** application built specifically for **Apple M1 / M2 / M3 / M4** unified-memory GPUs. It lets you stream directly from your Xbox Series X|S over your local network via **Xbox Remote Play (WebRTC)** — or from an HDMI capture card — and run real-time optical-flow frame generation, HUD protection, and local 1080p/2K/4K sharpening directly on Metal.

---

## What This macOS Version Is For

- **Turn 30 FPS console games (e.g. GTA VI / GTA Online Fidelity Mode, Starfield, RDR2) into smooth 60 FPS** (2× default) or **120 FPS** (4× optional for ProMotion / external 120 Hz displays / streaming) directly on a MacBook Air, MacBook Pro, Mac mini, or Mac Studio.
- **Play directly from Xbox Series X|S with no capture card required:** built-in Microsoft/Xbox Live OAuth login, direct LAN WebRTC streaming up to **2560×1440 (2K)**, Opus stereo audio, and full **USB-C / Bluetooth Xbox controller + haptics** support.
- **Zero-copy Apple Silicon pipeline:** decoded NV12 video frames stay on unified GPU memory from VideoToolbox straight through Metal Compute optical flow and Metal fragment upscaling — no CPU pixel readbacks, low battery/thermal footprint, and **< 2 ms GPU frame-generation time on Apple M4**.
- **Keep your console at 4K for your TV while upscaling locally on Mac:** switch local Metal output between **1080p, 2K, and 4K** with AMD CAS-style 5-tap sharpening without altering console display settings.

---

## Measured Live Performance (MacBook Air M4 · Xbox Series S · 2560×1440)

| Mode (Live Xbox Series S Stream) | Input → Output | `drawHz` | Steady-State Repeats | H.264 Decode Errors | Metal GPU Optical Flow | VideoToolbox HW Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **30 FPS Game → 60 FPS (Metal Frame Gen)** | `30.0 → 60.0 FPS` | `60.0 Hz` | **`0`** | **`0`** | **`1.5–1.9 ms`** (Fine) | `2.9–3.3 ms` |
| **60 FPS Game → 60 FPS (Auto-Passthrough)** | `60.0 → 60.0 FPS` | `60.0 Hz` | **`0`** | **`0`** | **`0.00 ms`** (bypass) | `1.6–2.2 ms` |
| **60 FPS Forced Metal Optical Flow (2K)** | `60.0 → 60.0 FPS` | `60.0 Hz` | **`0`** | **`0`** | **`0.73–0.81 ms`** (Fast) | `2.4–3.2 ms` |

*With AirDrop disabled (or 5 GHz Wi-Fi on channel 149 / Ethernet), 30→60 FPS total display latency reaches **35.0 ms** — within ~1.7 ms of the theoretical 1-frame (33.3 ms) physical floor for 30 FPS interpolation.*

---

## Everything Built & Modified

### 1. Native Apple Silicon Metal GPU Engine (`macos-port/render/`)
- **`PushFPSMotion.metal`:** 8 custom Metal Compute kernels running entirely on Apple GPU:
  - Zero-copy NV12 Y-plane & BGRA luma extraction (`L1 = 1/2`), 2× downsampling (`L2 = 1/4`, `L3 = 1/8`).
  - GPU duplicate-frame SAD detector (`pushfps_dedup_sad`) to strip duplicated frames from 30-in-60 console feeds.
  - Coarse-to-fine bidirectional optical flow (`pushfps_flow_coarse`, `pushfps_flow_refine`) with parabolic sub-pixel refinement.
  - Edge-preserving 3×3 median flow smoothing + GPU scene-cut error accumulator (`pushfps_flow_smooth`).
  - GPU Live HUD Lock (`pushfps_hud_lock`) to keep static HUD elements sharp without warping.
- **`PushFPS.metal`:** Zero-copy BT.709 NV12 & BGRA sampling, bidirectional flow-warped interpolation with HUD box & Live HUD mask feathering, and 5-tap CAS sharpening for **1080p / 2K / 4K** local upscaling.
- **`MetalEngineMac.h/.mm`:**
  - `CVMetalTextureCacheRef` zero-copy `CVPixelBufferRef` ingress with 16-slot GPU texture & error-buffer ring pools.
  - **100% asynchronous Metal compute submission** (`addCompletedHandler:` on a serial `MTLCommandQueue` with GPU-side blit buffer clearing — zero `waitUntilCompleted` stalls on the decode thread).
  - **Display-aware Smart Auto-Passthrough:** compares measured source FPS against the physical display refresh rate (`displayHz`), bypassing optical flow automatically when the source already matches display Hz (zero warping and lowest latency).
  - **Crystal-locked 90 kHz RTP Clock PLL:** locks frame timestamps to the Xbox's hardware 90 kHz RTP video clock via an asymmetric low-envelope PLL, removing ±15 ms Wi-Fi arrival jitter from frame interpolation.
  - **Adaptive macOS Wi-Fi (AWDL) Burst Cushion:** detects periodic off-channel macOS `awdl0` Wi-Fi radio pauses and smoothly expands the pacing cushion (syncing audio delay automatically) so playback stays locked at 60.0 FPS without micro-stutters; shrinks back to a 1-frame cushion when Wi-Fi is clean or `Low Latency` is enabled.
- **`MetalFrameView.h/.mm`:** Triple-buffered `MTKView` (`CAMetalLayer.maximumDrawableCount = 3`, `displaySyncEnabled = YES`) preventing macOS VSync-halving, with live `1080p / 2K / 4K` drawable resizing and CAS sharpness adjustment.

### 2. Hardware Media, Audio & Controller Pipeline (`macos-port/media/`)
- **`VideoToolboxDecoder.h/.mm`:** Hardware-accelerated H.264 Annex-B → AVCC decoder via Apple VideoToolbox outputting Metal-compatible IOSurface NV12 buffers directly (`kCVPixelBufferMetalCompatibilityKey = YES`).
- **`AudioOutputMac.h/.mm`:** CoreAudio (`AudioUnit`) 48 kHz stereo Opus playback with dynamic lip-sync delay tracking the video pacing buffer.
- **`ControllerMac.h/.mm`:** 250 Hz USB-C & Bluetooth Xbox controller polling using Apple `GameController` + `CoreHaptics` motor vibration, with an `IOKit` raw USB HID fallback for wired Xbox controllers.
- **`XboxClientMac.h/.mm`:** Full Xbox Remote Play session lifecycle, synchronous session `DELETE` on disconnect (prevents wedging the console's H.264 encoder), off-main-thread `videoPresented` feedback and cached WebRTC stats (zero network mutexes on the main Metal render thread), "no video" watchdog, and remote console power commands (**Soft Standby `Power/TurnOff`** and **Soft Reboot `Power/Reboot`** via `xccs.xboxlive.com`).
- **`TestAndCameraMac.h/.mm`:** Built-in 30 FPS smooth/uneven test patterns and `AVFoundation` HDMI capture-card support.

### 3. Native macOS Xbox WebRTC Stack & Patches (`macos-port/xbox/` & `macos-port/patches/`)
- **`AccountMac.cpp`, `StreamApiMac.cpp`, `HttpsMac.mm`, `WebRtcSessionMac.cpp`, `LogMac.cpp`:** Native `NSURLSession` HTTPS transport, Xbox Live OAuth device-code auth + token refresh, xHome streaming API client, and WebRTC media/datachannel session.
- **Upstream header additions (`include/veyra/xbox/`):**
  - `Account.h`: added `xboxLiveAuthHeader()` (`XBL3.0`) for Xbox Live Remote Management power commands.
  - `Protocol.h`: populated the full Xbox physical controller button bitmask in `gamepadReport()`.
- **WebRTC `libdatachannel` v0.24.7 + `libjuice` v1.7.4 patches (`macos-port/patches/`):**
  - RFC 4585 Generic NACK loss recovery and RFC 4588 RTX packet unwrapping (skipping pure bandwidth probes).
  - TWCC (Transport-Wide Congestion Control) + REMB bitrate feedback.
  - Fixed single-frame depacketizer timeout (`mPending.size() <= 1` never prematurely chops an in-progress frame during macOS Wi-Fi pauses, eliminating `-12909` VideoToolbox decode freezes) and wrap-safe RTP sequence ordering.
  - macOS `SO_NET_SERVICE_TYPE = NET_SERVICE_TYPE_VI` (WMM AC_VI Interactive Video QoS) and 2 MiB UDP socket buffers in `libjuice/src/udp.c`.

### 4. Native SwiftUI Interface & Bridge (`macos-port/ui/`, `macos-port/bridge/`)
- **`PushFPSApp.swift` & `PushFPSBridge.h/.mm`:**
  - Dark UI styled in PushFPS `#89F52A` neon green with custom `PushSegmentedControl` and `PushPillToggle` controls (replacing overlapping native AppKit controls).
  - Live player toolbar: target FPS (`Off / 60 FPS / 120 FPS / Mon`), local Metal upscale (`1080p / 2K / 4K`), HUD controls (`HUD / Bordes / Live`), one-click **Reposo Xbox** (Soft Standby) & **Reiniciar Xbox** (Soft Reboot), Stats HUD toggle, and fullscreen.
  - Built-in game HUD protection presets (defaulting to **GTA VI · 2K · 60 FPS 2×**, with 120 FPS available anytime).
  - Real-time Stats HUD displaying input/output FPS, Metal GPU compute time (`ms`), VideoToolbox HW status, RTT, bitrate, decode errors, and macOS AWDL Wi-Fi burst warnings.

---

## Requirements & Building from Source

### Requirements
- macOS 14.0+ on Apple Silicon (`arm64`: M1 / M2 / M3 / M4)
- Xcode Command Line Tools (`xcode-select --install`)
- Homebrew (`cmake`, `openssl@3`, `opus`, `nlohmann-json`)

### Build & Run
```bash
git clone -b feat/macos-metal https://github.com/kaakeee/PushFPS.git
cd PushFPS
chmod +x macos-port/build.sh macos-port/build-deps.sh
./macos-port/build.sh
open macos-port/.build/PushFPS.app
```

`build.sh` automatically invokes `build-deps.sh` on the first run to build `libpushfps_portable_core.a` and the patched static `libdatachannel` / `libjuice` / `libusrsctp` / `libsrtp2` libraries inside `macos-port/.deps/`, compiles both Metal shaders into `PushFPS.metallib`, links the standalone `arm64` SwiftUI + Objective-C++ binary, and ad-hoc signs `PushFPS.app`.

---

## Wi-Fi 6 Low-Latency Tip on macOS

Even on 5 GHz / 80 MHz Wi-Fi 6, Apple Silicon Macs use a single Wi-Fi radio shared with **`awdl0`** (AirDrop, Handoff, Universal Control, AirPlay Receiver). `awdl0` operates on **5 GHz channel 149** (Americas) / **channel 44** (Europe). If your router uses a different 5 GHz channel, macOS periodically retunes the radio off-channel for 40–95 ms every 500 ms.

- PushFPS automatically detects and absorbs these bursts so gameplay stays locked at **60.0 FPS without micro-stutters**.
- To drop total latency to the physical minimum (**~16–20 ms** at 60 FPS, **~35 ms** at 30→60 FPS), do any one of:
  1. Set your 5 GHz (80 MHz) router channel to **Channel 149** (Americas) or **Channel 44** (Europe) so `awdl0` never leaves your router's channel.
  2. Disable **AirDrop & Handoff** in macOS System Settings while playing.
  3. Connect via Ethernet.

---

## Privacy & Local Credentials

Your Xbox Live sign-in token (`account.bin`) is stored locally only (`~/Library/Application Support/PushFPS/xbox/account.bin`, or `./xbox/account.bin` in portable mode) and is strictly excluded by `.gitignore` (`/xbox/`, `**/account.bin`). No session cookies, credentials, or logs are ever committed to this repository.
