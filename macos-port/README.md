# PushFPS — Native macOS Apple Silicon (Metal) Port

Native macOS 14+ (Apple Silicon `arm64`) port of **PushFPS** featuring zero-copy **VideoToolbox** hardware H.264 decoding, **Apple Metal Compute** optical-flow frame generation, local **1080p / 2K / 4K** Metal CAS upscaling, and direct **Xbox Series X|S Remote Play** (WebRTC + USB-C/Bluetooth Xbox controller + haptics + remote standby/reboot).

## Highlights

- **100% Native Apple Silicon Metal GPU Pipeline (`MetalEngineMac` + `PushFPSMotion.metal` + `PushFPS.metal`):**
  - Zero-copy `CVPixelBufferRef` (NV12 BT.709 IOSurface) directly from VideoToolbox into Metal (`CVMetalTextureCacheRef`).
  - Asynchronous Metal Compute optical flow (3-level luma pyramid, coarse-to-fine bidirectional block matching, parabolic sub-pixel refinement, edge-preserving 3×3 median smoothing, scene-cut detection, and GPU Live HUD Lock) running in **~0.7–1.8 ms** on Apple M4 at 2560×1440.
  - Display-aware Auto-Passthrough (zero warping & minimum delay when source FPS already matches display Hz; seamless 30→60 FPS or 60→120 FPS interpolation otherwise).
  - Local Metal output upscaling selector (**1080p / 2K / 4K** + CAS sharpening) without changing the Xbox's console/TV resolution.
- **Xbox Remote Play (`WebRtcSessionMac` + patched `libdatachannel` v0.24.7):**
  - RFC 4585 Generic NACK, RFC 4588 RTX retransmission unwrapping, TWCC + REMB feedback, and macOS `NET_SERVICE_TYPE_VI` Wi-Fi QoS.
  - Low-envelope 90 kHz RTP clock PLL + adaptive macOS AWDL Wi-Fi burst cushion (eliminates periodic stutters and keeps audio/video lip-synced).
  - 250 Hz USB-C / Bluetooth Xbox controller polling (`GameController` + `CoreHaptics` + raw `IOKit` fallback).
  - Remote console Soft Standby (`Power/TurnOff`) and Soft Reboot (`Power/Reboot`) via Xbox Live Remote Management (`xccs.xboxlive.com`).

## Requirements

- macOS 14.0+ on Apple Silicon (M1 / M2 / M3 / M4)
- Xcode Command Line Tools (`xcode-select --install`)
- Homebrew (`cmake`, `openssl@3`, `opus`, `nlohmann-json`)

## Building from Source

```bash
chmod +x macos-port/build.sh macos-port/build-deps.sh
./macos-port/build.sh
open macos-port/.build/PushFPS.app
```

## Privacy & Local Session Data

Your Xbox Live authentication token (`account.bin`) is stored locally only (in `~/Library/Application Support/PushFPS/xbox/account.bin`, or `./xbox/account.bin` when `portable.txt` is present next to the app bundle) and is excluded by `.gitignore`.

## Wi-Fi 6 Low-Latency Tip on macOS

macOS uses `awdl0` (AirDrop / Handoff / Continuity) on 5 GHz channel **149** (Americas) / **44** (Europe). If your 5 GHz router uses a different channel, macOS periodically retunes the single Wi-Fi radio off-channel for 40–90 ms every 500 ms. PushFPS automatically absorbs these bursts so gameplay stays locked at 60 FPS; to drop total latency below 20 ms on Wi-Fi 6, either set your 5 GHz router to **channel 149** (or **44** in Europe) or disable AirDrop/Handoff while streaming.
