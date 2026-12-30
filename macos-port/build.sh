#!/usr/bin/env bash
set -euo pipefail

PORT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$PORT_DIR/.." && pwd)"
DEPS_ROOT="${PUSHFPS_DEPS_DIR:-$PORT_DIR/.deps}"
DEPS="$DEPS_ROOT/install"
BUILD="${PUSHFPS_BUILD_DIR:-$PORT_DIR/.build}"
APP_BUNDLE="${PUSHFPS_OUT_APP:-$BUILD/PushFPS.app}"
CORE_LIB="${PUSHFPS_CORE_LIB:-$DEPS/lib/libpushfps_portable_core.a}"

if [ ! -f "$DEPS/lib/libdatachannel.a" ] || [ ! -f "$CORE_LIB" ]; then
    echo "==> Dependencies not built yet; running build-deps.sh..."
    PUSHFPS_DEPS_DIR="$DEPS_ROOT" bash "$PORT_DIR/build-deps.sh"
fi

mkdir -p "$BUILD/obj"

echo "==> [1/5] Preparing Metal shaders (PushFPS.metal + PushFPSMotion.metal)"
HAVE_METALLIB=0
if xcrun -sdk macosx metal -c -O2 -mmacosx-version-min=14.0 \
        "$PORT_DIR/render/PushFPS.metal" -o "$BUILD/PushFPS.air" 2>/dev/null && \
   xcrun -sdk macosx metal -c -O2 -mmacosx-version-min=14.0 \
        "$PORT_DIR/render/PushFPSMotion.metal" -o "$BUILD/PushFPSMotion.air" 2>/dev/null && \
   xcrun -sdk macosx metallib "$BUILD/PushFPS.air" "$BUILD/PushFPSMotion.air" -o "$BUILD/PushFPS.metallib" 2>/dev/null; then
    HAVE_METALLIB=1
else
    echo "    (MetalToolchain offline compiler not installed; bundling .metal sources for instant Metal.framework runtime compilation)"
fi

echo "==> [2/5] Compiling C++ & Objective-C++ modules (arm64)"
COMMON_INCLUDES=(
    -I"$PORT_DIR/include"
    -I"$REPO_ROOT/include"
    -I"$REPO_ROOT/portable/core/include"
    -I"$DEPS/include"
)
if [ -d "$DEPS_ROOT/include" ]; then
    COMMON_INCLUDES+=(-I"$DEPS_ROOT/include")
fi
CXX_FLAGS=(-std=c++20 -O2 -arch arm64 -mmacosx-version-min=14.0 -Wall -Wextra -Wno-unused-parameter)
OBJCXX_FLAGS=("${CXX_FLAGS[@]}" -fobjc-arc)

clang++ "${CXX_FLAGS[@]}" "${COMMON_INCLUDES[@]}" -c "$PORT_DIR/xbox/LogMac.cpp" -o "$BUILD/obj/LogMac.o"
clang++ "${CXX_FLAGS[@]}" "${COMMON_INCLUDES[@]}" -c "$PORT_DIR/xbox/AccountMac.cpp" -o "$BUILD/obj/AccountMac.o"
clang++ "${CXX_FLAGS[@]}" "${COMMON_INCLUDES[@]}" -c "$PORT_DIR/xbox/StreamApiMac.cpp" -o "$BUILD/obj/StreamApiMac.o"
clang++ "${CXX_FLAGS[@]}" "${COMMON_INCLUDES[@]}" -c "$PORT_DIR/xbox/WebRtcSessionMac.cpp" -o "$BUILD/obj/WebRtcSessionMac.o"

clang++ "${OBJCXX_FLAGS[@]}" "${COMMON_INCLUDES[@]}" -c "$PORT_DIR/xbox/HttpsMac.mm" -o "$BUILD/obj/HttpsMac.o"
clang++ "${OBJCXX_FLAGS[@]}" "${COMMON_INCLUDES[@]}" -c "$PORT_DIR/media/VideoToolboxDecoder.mm" -o "$BUILD/obj/VideoToolboxDecoder.o"
clang++ "${OBJCXX_FLAGS[@]}" "${COMMON_INCLUDES[@]}" -c "$PORT_DIR/media/AudioOutputMac.mm" -o "$BUILD/obj/AudioOutputMac.o"
clang++ "${OBJCXX_FLAGS[@]}" "${COMMON_INCLUDES[@]}" -c "$PORT_DIR/media/ControllerMac.mm" -o "$BUILD/obj/ControllerMac.o"
clang++ "${OBJCXX_FLAGS[@]}" "${COMMON_INCLUDES[@]}" -c "$PORT_DIR/media/XboxClientMac.mm" -o "$BUILD/obj/XboxClientMac.o"
clang++ "${OBJCXX_FLAGS[@]}" "${COMMON_INCLUDES[@]}" -c "$PORT_DIR/media/TestAndCameraMac.mm" -o "$BUILD/obj/TestAndCameraMac.o"
clang++ "${OBJCXX_FLAGS[@]}" "${COMMON_INCLUDES[@]}" -c "$PORT_DIR/render/MetalEngineMac.mm" -o "$BUILD/obj/MetalEngineMac.o"
clang++ "${OBJCXX_FLAGS[@]}" "${COMMON_INCLUDES[@]}" -c "$PORT_DIR/render/MetalFrameView.mm" -o "$BUILD/obj/MetalFrameView.o"
clang++ "${OBJCXX_FLAGS[@]}" "${COMMON_INCLUDES[@]}" -c "$PORT_DIR/bridge/PushFPSBridge.mm" -o "$BUILD/obj/PushFPSBridge.o"

echo "==> [3/5] Compiling SwiftUI app & linking standalone PushFPS binary"
swiftc -O -parse-as-library -target arm64-apple-macos14.0 \
    -import-objc-header "$PORT_DIR/bridge/BridgingHeader.h" \
    "$PORT_DIR/ui/PushFPSApp.swift" \
    "$BUILD/obj/"*.o \
    "$CORE_LIB" \
    "$DEPS/lib/libdatachannel.a" \
    "$DEPS/lib/libjuice.a" \
    "$DEPS/lib/libusrsctp.a" \
    "$DEPS/lib/libsrtp2.a" \
    "$DEPS/lib/libssl.a" \
    "$DEPS/lib/libcrypto.a" \
    "$DEPS/lib/libopus.a" \
    -lc++ \
    -framework Cocoa \
    -framework SwiftUI \
    -framework Metal \
    -framework MetalFX \
    -framework MetalKit \
    -framework CoreML \
    -framework QuartzCore \
    -framework VideoToolbox \
    -framework CoreMedia \
    -framework CoreVideo \
    -framework Accelerate \
    -framework AudioToolbox \
    -framework AVFoundation \
    -framework GameController \
    -framework CoreHaptics \
    -framework IOKit \
    -framework CoreFoundation \
    -framework Foundation \
    -framework Security \
    -o "$BUILD/PushFPS"

echo "==> [4/5] Assembling PushFPS.app bundle"
rm -rf "$APP_BUNDLE"
mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources"
cp "$BUILD/PushFPS" "$APP_BUNDLE/Contents/MacOS/PushFPS"
chmod +x "$APP_BUNDLE/Contents/MacOS/PushFPS"
cp "$PORT_DIR/render/PushFPS.metal" "$APP_BUNDLE/Contents/Resources/PushFPS.metal"
cp "$PORT_DIR/render/PushFPSMotion.metal" "$APP_BUNDLE/Contents/Resources/PushFPSMotion.metal"
if [ "$HAVE_METALLIB" = "1" ] && [ -f "$BUILD/PushFPS.metallib" ]; then
    cp "$BUILD/PushFPS.metallib" "$APP_BUNDLE/Contents/Resources/PushFPS.metallib"
fi
if [ -f "$REPO_ROOT/assets/PushFPS.icns" ]; then
    cp "$REPO_ROOT/assets/PushFPS.icns" "$APP_BUNDLE/Contents/Resources/PushFPS.icns"
fi
if [ -n "${PUSHFPS_PUSHFLOW_MLMODELC:-}" ] && [ -d "$PUSHFPS_PUSHFLOW_MLMODELC" ]; then
    cp -R "$PUSHFPS_PUSHFLOW_MLMODELC" "$APP_BUNDLE/Contents/Resources/PushFlowRifeLite.mlmodelc"
elif [ -d "$PORT_DIR/resources/PushFlowRifeLite.mlmodelc" ]; then
    cp -R "$PORT_DIR/resources/PushFlowRifeLite.mlmodelc" "$APP_BUNDLE/Contents/Resources/PushFlowRifeLite.mlmodelc"
fi

cat > "$APP_BUNDLE/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>es</string>
    <key>CFBundleExecutable</key>
    <string>PushFPS</string>
    <key>CFBundleIconFile</key>
    <string>PushFPS.icns</string>
    <key>CFBundleIdentifier</key>
    <string>io.github.dosukasol.pushfps</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>PushFPS</string>
    <key>CFBundleDisplayName</key>
    <string>PushFPS</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>4.9.0</string>
    <key>CFBundleVersion</key>
    <string>4.9.0-macos-metal</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.games</string>
    <key>GCSupportsControllerUserInteraction</key>
    <true/>
    <key>GCSupportedGameControllers</key>
    <array>
        <dict>
            <key>ProfileName</key>
            <string>ExtendedGamepad</string>
        </dict>
    </array>
    <key>NSCameraUsageDescription</key>
    <string>PushFPS muestra la imagen de tu capturadora HDMI (macOS la lista como cámara).</string>
    <key>NSMicrophoneUsageDescription</key>
    <string>PushFPS reproduce el sonido de tu capturadora HDMI.</string>
</dict>
</plist>
PLIST

echo "==> [5/5] Ad-hoc signing PushFPS.app"
codesign --force --deep --sign - "$APP_BUNDLE"
codesign --verify --deep --strict "$APP_BUNDLE"
ls -lh "$APP_BUNDLE/Contents/MacOS/PushFPS" "$APP_BUNDLE/Contents/Resources/"
echo "==> BUILD SUCCEEDED: $APP_BUNDLE"
