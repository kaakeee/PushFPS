#!/usr/bin/env bash
set -euo pipefail

# Builds macOS Apple Silicon (arm64) static dependencies for PushFPS macos-port:
#   - portable/core (libpushfps_portable_core.a)
#   - patched libdatachannel v0.24.7 + libjuice v1.7.4 (RFC 4585 NACK, RFC 4588 RTX, TWCC, NET_SERVICE_TYPE_VI)
#   - OpenSSL 3, Opus, nlohmann/json (uses Homebrew when available)

PORT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$PORT_DIR/.." && pwd)"
DEPS_ROOT="${PUSHFPS_DEPS_DIR:-$PORT_DIR/.deps}"
SRC_DIR="$DEPS_ROOT/src"
INST_DIR="$DEPS_ROOT/install"
CORE_BUILD="$DEPS_ROOT/build-core"
NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
mkdir -p "$SRC_DIR" "$INST_DIR/include" "$INST_DIR/lib" "$CORE_BUILD"

echo "==> [deps 1/4] Building PushFPS portable core (arm64)"
cmake -S "$REPO_ROOT/portable" -B "$CORE_BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0
cmake --build "$CORE_BUILD" --target pushfps_portable_core -j"$NCPU"
cp "$CORE_BUILD/core/libpushfps_portable_core.a" "$INST_DIR/lib/libpushfps_portable_core.a"

echo "==> [deps 2/4] Preparing OpenSSL, Opus, and nlohmann/json"
if ! command -v brew >/dev/null 2>&1; then
    echo "ERROR: Homebrew is required to provide cmake/openssl@3/opus/nlohmann-json, or set PUSHFPS_DEPS_DIR to prebuilt deps." >&2
    exit 1
fi
OPENSSL_PREFIX="$(brew --prefix openssl@3 2>/dev/null || true)"
OPUS_PREFIX="$(brew --prefix opus 2>/dev/null || true)"
JSON_PREFIX="$(brew --prefix nlohmann-json 2>/dev/null || true)"

if [ -z "$OPENSSL_PREFIX" ] || [ ! -d "$OPENSSL_PREFIX" ] || [ -z "$OPUS_PREFIX" ] || [ ! -d "$OPUS_PREFIX" ] || [ -z "$JSON_PREFIX" ] || [ ! -d "$JSON_PREFIX" ]; then
    echo "Installing missing Homebrew dependencies (cmake, openssl@3, opus, nlohmann-json)..."
    brew install cmake openssl@3 opus nlohmann-json
    OPENSSL_PREFIX="$(brew --prefix openssl@3)"
    OPUS_PREFIX="$(brew --prefix opus)"
    JSON_PREFIX="$(brew --prefix nlohmann-json)"
fi

cp "$OPENSSL_PREFIX/lib/libssl.a" "$INST_DIR/lib/libssl.a"
cp "$OPENSSL_PREFIX/lib/libcrypto.a" "$INST_DIR/lib/libcrypto.a"
cp "$OPUS_PREFIX/lib/libopus.a" "$INST_DIR/lib/libopus.a"
mkdir -p "$INST_DIR/include/opus" "$INST_DIR/include/nlohmann"
cp -R "$OPUS_PREFIX/include/opus/"* "$INST_DIR/include/opus/"
cp -R "$JSON_PREFIX/include/nlohmann/"* "$INST_DIR/include/nlohmann/"

echo "==> [deps 3/4] Fetching & patching libdatachannel v0.24.7 + libjuice"
LDC_SRC="$SRC_DIR/libdatachannel"
if [ ! -d "$LDC_SRC" ]; then
    git clone --branch v0.24.7 --depth 1 --recurse-submodules --shallow-submodules \
        https://github.com/paullouisageneau/libdatachannel.git "$LDC_SRC"
    git -C "$LDC_SRC" apply "$PORT_DIR/patches/libdatachannel.patch"
    git -C "$LDC_SRC/deps/libjuice" apply "$PORT_DIR/patches/libjuice.patch"
fi

echo "==> [deps 4/4] Building static libdatachannel + libjuice + libusrsctp + libsrtp2"
LDC_BUILD="$SRC_DIR/libdatachannel-build"
cmake -S "$LDC_SRC" -B "$LDC_BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
    -DOPENSSL_ROOT_DIR="$OPENSSL_PREFIX" \
    -DNO_WEBSOCKET=ON \
    -DNO_EXAMPLES=ON \
    -DNO_TESTS=ON \
    -DBUILD_SHARED_LIBS=OFF
cmake --build "$LDC_BUILD" --target datachannel-static -j"$NCPU"

cp "$LDC_BUILD/libdatachannel-static.a" "$INST_DIR/lib/libdatachannel.a"
cp "$LDC_BUILD/deps/libjuice/libjuice-static.a" "$INST_DIR/lib/libjuice.a"
cp "$LDC_BUILD/deps/usrsctp/usrsctplib/libusrsctp.a" "$INST_DIR/lib/libusrsctp.a"
cp "$LDC_BUILD/deps/libsrtp/libsrtp2.a" "$INST_DIR/lib/libsrtp2.a"
cp -R "$LDC_SRC/include/rtc" "$INST_DIR/include/"

echo "==> Dependencies ready in $INST_DIR"
