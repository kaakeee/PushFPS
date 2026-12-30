// SPDX-License-Identifier: GPL-3.0-or-later
#import "PushFPSBridge.h"

#include "../media/ControllerMac.h"
#include "../media/TestAndCameraMac.h"
#include "../media/XboxClientMac.h"
#include "../render/MetalEngineMac.h"
#include "veyra/Log.h"

#include <ifaddrs.h>
#include <mach-o/dyld.h>
#include <net/if.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>

@implementation PushFPSXboxConsole
@end

@implementation PushFPSCaptureDevice
@end

@implementation PushFPSSnapshot
@end

namespace {

std::filesystem::path findPortableDir() {
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string exe(size, '\0');
    if (_NSGetExecutablePath(exe.data(), &size) == 0) {
        std::error_code ec;
        auto p = std::filesystem::canonical(exe.c_str(), ec);
        if (!ec) {
            auto bundleParent = p.parent_path().parent_path().parent_path().parent_path();
            if (std::filesystem::exists(bundleParent / "portable.txt", ec)) return bundleParent;
            if (std::filesystem::exists(p.parent_path() / "portable.txt", ec)) return p.parent_path();
        }
    }
    return {};
}

std::pair<std::filesystem::path, bool> resolveConfigPath() {
    auto portable = findPortableDir();
    if (!portable.empty()) return {portable / "PushFPS.ini", true};
    const char* home = std::getenv("HOME");
    std::filesystem::path dir = home ? (std::filesystem::path(home) / "Library" / "Application Support" / "PushFPS")
                                     : std::filesystem::temp_directory_path();
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return {dir / "PushFPS.ini", false};
}

std::map<std::string, std::string> parseIni(const std::filesystem::path& file) {
    std::map<std::string, std::string> out;
    std::ifstream in(file);
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
        if (line.empty() || line[0] == '#' || line[0] == ';' || line[0] == '[') continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq);
        std::string v = line.substr(eq + 1);
        out[k] = v;
    }
    return out;
}

bool parseBool(const std::map<std::string, std::string>& m, const char* key, bool def) {
    auto it = m.find(key);
    if (it == m.end()) return def;
    return it->second == "true" || it->second == "1" || it->second == "yes";
}

int parseInt(const std::map<std::string, std::string>& m, const char* key, int def) {
    auto it = m.find(key);
    if (it == m.end()) return def;
    try { return std::stoi(it->second); } catch (...) { return def; }
}

float parseFloat(const std::map<std::string, std::string>& m, const char* key, float def) {
    auto it = m.find(key);
    if (it == m.end()) return def;
    try { return std::stof(it->second); } catch (...) { return def; }
}

// Fast ~5 us C syscall check: returns true if macOS awdl0 (AirDrop/Handoff/AirPlay) has IFF_UP set.
bool isAwdlInterfaceUp() {
    struct ifaddrs* ifap = nullptr;
    if (getifaddrs(&ifap) != 0 || !ifap) return false;
    bool up = false;
    for (struct ifaddrs* cur = ifap; cur != nullptr; cur = cur->ifa_next) {
        if (cur->ifa_name && std::string_view(cur->ifa_name) == "awdl0") {
            if ((cur->ifa_flags & IFF_UP) != 0) {
                up = true;
                break;
            }
        }
    }
    freeifaddrs(ifap);
    return up;
}

bool checkAwdlSudoAuthorized() {
    if (std::filesystem::exists("/private/etc/sudoers.d/pushfps_awdl")) return true;
    return std::system("/usr/bin/sudo -n /sbin/ifconfig awdl0 >/dev/null 2>&1") == 0;
}

bool setAwdlInterfaceUpNonInteractive(bool up) {
    const char* cmd = up
        ? "/usr/bin/sudo -n /sbin/ifconfig awdl0 up >/dev/null 2>&1"
        : "/usr/bin/sudo -n /sbin/ifconfig awdl0 down >/dev/null 2>&1";
    const bool ok = (std::system(cmd) == 0);
    if (ok) {
        veyra::log::info("wifi-awdl", std::string("awdl0 automatically set ") + (up ? "UP (Handoff/AirDrop restored)" : "DOWN (0 ms Wi-Fi gaming mode)"));
    }
    return ok;
}

} // namespace

@implementation PushFPSBridge {
    std::shared_ptr<pushfps_mac::MetalEngineMac> _engine;
    std::shared_ptr<pushfps_mac::ControllerMac> _controller;
    std::unique_ptr<pushfps_mac::XboxClientMac> _xbox;
    std::unique_ptr<pushfps_mac::LocalSourcesMac> _local;
    __weak PushFPSMetalView* _metalView;

    std::filesystem::path _configPath;
    BOOL _portableMode;
    id<NSObject> _activityToken;

    std::atomic<bool> _signInCancelled;
    int _savedQuality;
    BOOL _savedPacing;

    std::atomic<bool> _awdlAuthorized;
    std::atomic<bool> _awdlSuppressedByUs;
    std::atomic<bool> _awdlAuthBusy;
    bool _wasXbActive;
    std::chrono::steady_clock::time_point _lastAwdlGuard;

    int _hudCount;
    simd_float4 _hudBoxes[4];
    float _hudFeather;
}

+ (instancetype)shared {
    static PushFPSBridge* inst = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{ inst = [[PushFPSBridge alloc] init]; });
    return inst;
}

- (instancetype)init {
    self = [super init];
    if (self) {
        auto [cfgPath, isPortable] = resolveConfigPath();
        _configPath = cfgPath;
        _portableMode = isPortable ? YES : NO;

        veyra::openMacLogFile((_configPath.parent_path() / "PushFPS-macos.log").string());
        veyra::log::info("app", "PushFPS macOS Xbox Edition starting (config: " + _configPath.string() + ")");

        // Prevent macOS App Nap from throttling frame-generation and 120 Hz timers.
        _activityToken = [[NSProcessInfo processInfo]
            beginActivityWithOptions:(NSActivityUserInitiated | NSActivityLatencyCritical)
                              reason:@"PushFPS real-time frame generation and Xbox streaming"];

        // Defaults tailored for GTA VI 60 FPS (2x default, 120 FPS optional) on Xbox Series S
        _targetMode = 1;          // 60 FPS (2x)
        _hudLock = YES;
        _hudBoxesEnabled = YES;
        _showHudOutline = NO;
        _removeDuplicates = YES;
        _pacingRepair = NO;
        _lowLatency = YES;
        _autoSuppressAwdl = YES;
        _awdlAuthorized = checkAwdlSudoAuthorized();
        _awdlSuppressedByUs = false;
        _awdlAuthBusy = false;
        _wasXbActive = false;
        _lastAwdlGuard = std::chrono::steady_clock::now();
        _quality = 1;
        _fgBackend = 1;           // Default to PushFlow IA (RIFE v4.25-lite on Apple M4 Neural Engine) when available
        _directPresent = NO;
        _savedQuality = 1;
        _savedPacing = NO;
        _showStats = YES;
        _gamepadEnabled = YES;
        _audioEnabled = YES;
        _audioVolume = 1.0f;
        _audioTrimMs = 0;
        _fillMode = 0;
        _upscaleMode = 1;
        _hdmiCaptureMode = 1;
        _presetId = @"gta6";
        _hudFeather = 6.0f;

        [self loadConfig];

        _engine = std::make_shared<pushfps_mac::MetalEngineMac>();
        _controller = std::make_shared<pushfps_mac::ControllerMac>();
        _controller->start();
        _xbox = std::make_unique<pushfps_mac::XboxClientMac>(_engine, _controller);
        _local = std::make_unique<pushfps_mac::LocalSourcesMac>(_engine);

        [self syncEngine];
        _xbox->setGamepadEnabled(_gamepadEnabled);
        _xbox->setAudioEnabled(_audioEnabled);
        _xbox->setAudioVolume(_audioVolume);
        _local->setAudioEnabled(_audioEnabled);
        _local->setAudioVolume(_audioVolume);
        _local->setPreferredCaptureMode(_hdmiCaptureMode);
    }
    return self;
}

- (BOOL)isPortableMode { return _portableMode; }
- (NSString*)configFilePath { return [NSString stringWithUTF8String:_configPath.c_str()]; }

- (void)loadConfig {
    const auto ini = parseIni(_configPath);
    if (ini.empty()) return;
    _targetMode = std::clamp(parseInt(ini, "targetMode", 1), 0, 3);
    _hudLock = parseBool(ini, "hudLock", true);
    _hudBoxesEnabled = parseBool(ini, "hudBoxesEnabled", true);
    _removeDuplicates = parseBool(ini, "removeDuplicates", true);
    _pacingRepair = parseBool(ini, "pacingRepair", false);
    _lowLatency = parseBool(ini, "lowLatency", true);
    _autoSuppressAwdl = parseBool(ini, "autoSuppressAwdl", true);
    _quality = std::clamp(parseInt(ini, "quality", 1), 0, 1);
    _fgBackend = std::clamp(parseInt(ini, "fgBackend", 1), 0, 1);
    _directPresent = parseBool(ini, "directPresent", false);
    _showStats = parseBool(ini, "showStats", true);
    _gamepadEnabled = parseBool(ini, "gamepadEnabled", true);
    _audioEnabled = parseBool(ini, "audioPassthrough", true);
    _audioVolume = std::clamp(parseFloat(ini, "volume", 1.0f), 0.0f, 1.0f);
    _audioTrimMs = std::clamp(parseInt(ini, "audioTrimMs", 0), -250, 250);
    _fillMode = std::clamp(parseInt(ini, "fillMode", 0), 0, 2);
    _upscaleMode = std::clamp(parseInt(ini, "upscaleMode", 1), 0, 2);
    _hdmiCaptureMode = std::clamp(parseInt(ini, "hdmiCaptureMode", 1), 0, 1);
    auto it = ini.find("presetId");
    if (it != ini.end() && !it->second.empty()) {
        _presetId = [NSString stringWithUTF8String:it->second.c_str()];
    }
}

- (void)saveConfig {
    std::error_code ec;
    std::filesystem::create_directories(_configPath.parent_path(), ec);
    std::ofstream out(_configPath, std::ios::trunc);
    if (!out) return;
    out << "[General]\n";
    out << "targetMode=" << _targetMode << "\n";
    out << "hudLock=" << (_hudLock ? "true" : "false") << "\n";
    out << "hudBoxesEnabled=" << (_hudBoxesEnabled ? "true" : "false") << "\n";
    out << "removeDuplicates=" << (_removeDuplicates ? "true" : "false") << "\n";
    out << "pacingRepair=" << (_pacingRepair ? "true" : "false") << "\n";
    out << "lowLatency=" << (_lowLatency ? "true" : "false") << "\n";
    out << "autoSuppressAwdl=" << (_autoSuppressAwdl ? "true" : "false") << "\n";
    out << "quality=" << _quality << "\n";
    out << "fgBackend=" << _fgBackend << "\n";
    out << "directPresent=" << (_directPresent ? "true" : "false") << "\n";
    out << "showStats=" << (_showStats ? "true" : "false") << "\n";
    out << "gamepadEnabled=" << (_gamepadEnabled ? "true" : "false") << "\n";
    out << "audioPassthrough=" << (_audioEnabled ? "true" : "false") << "\n";
    out << "volume=" << _audioVolume << "\n";
    out << "audioTrimMs=" << _audioTrimMs << "\n";
    out << "fillMode=" << _fillMode << "\n";
    out << "upscaleMode=" << _upscaleMode << "\n";
    out << "hdmiCaptureMode=" << _hdmiCaptureMode << "\n";
    out << "presetId=" << (_presetId ? _presetId.UTF8String : "gta6") << "\n";
    out << "language=auto\n";
}

- (void)syncEngine {
    if (!_engine) return;
    pushfps_mac::MetalEngineSettings s;
    s.frameGeneration = (_targetMode != 0);
    s.targetFps = (_targetMode == 1) ? 60.0 : (_targetMode == 2 ? 120.0 : 0.0);
    s.pacingRepair = _pacingRepair;
    s.lowLatency = _lowLatency;
    s.hudLock = _hudLock;
    s.removeDuplicates = _removeDuplicates;
    s.quality = _quality;
    s.fgBackend = _fgBackend;
    _engine->setSettings(s);
}

- (void)syncMetalView {
    PushFPSMetalView* view = _metalView;
    if (!view) return;
    view.fillMode = _fillMode;
    view.upscaleMode = _upscaleMode;
    view.showHudOutline = _showHudOutline;
    view.directPresent = _directPresent;
    view.hudFeatherPx = _hudFeather;
    view.preferredFramesPerSecond = (_targetMode == 2 || _targetMode == 3) ? 120 : 60;
    const int activeCount = _hudBoxesEnabled ? _hudCount : 0;
    [view setHudBoxCount:activeCount box0:_hudBoxes[0] box1:_hudBoxes[1] box2:_hudBoxes[2] box3:_hudBoxes[3]];
}

- (void)setTargetMode:(int)m {
    _targetMode = std::clamp(m, 0, 3);
    [self syncEngine];
    [self syncMetalView];
    [self saveConfig];
}
- (void)setHudLock:(BOOL)v { _hudLock = v; [self syncEngine]; [self saveConfig]; }
- (void)setHudBoxesEnabled:(BOOL)v { _hudBoxesEnabled = v; [self syncMetalView]; [self saveConfig]; }
- (void)setShowHudOutline:(BOOL)v { _showHudOutline = v; [self syncMetalView]; }
- (void)setRemoveDuplicates:(BOOL)v {
    _removeDuplicates = v;
    if (!v) _pacingRepair = NO;
    [self syncEngine];
    [self saveConfig];
}
- (void)setPacingRepair:(BOOL)v {
    _pacingRepair = v;
    if (v) { _removeDuplicates = YES; _lowLatency = NO; }
    [self syncEngine];
    [self saveConfig];
}
- (void)setLowLatency:(BOOL)v {
    if (v == _lowLatency) return;
    if (v) {
        _savedPacing = _pacingRepair;
        _lowLatency = YES;
        _pacingRepair = NO;
    } else {
        _lowLatency = NO;
        _pacingRepair = _savedPacing;
    }
    [self syncEngine];
    [self saveConfig];
}
- (void)setAutoSuppressAwdl:(BOOL)v {
    _autoSuppressAwdl = v;
    [self saveConfig];
    if (!v && _awdlSuppressedByUs.exchange(false)) {
        std::thread([] { setAwdlInterfaceUpNonInteractive(true); }).detach();
    } else if (v && _awdlAuthorized.load() && _xbox && _xbox->streaming()) {
        _awdlSuppressedByUs = true;
        std::thread([] { setAwdlInterfaceUpNonInteractive(false); }).detach();
    }
}
- (void)setQuality:(int)q {
    _quality = std::clamp(q, 0, 1);
    [self syncEngine];
    [self saveConfig];
}
- (void)setFgBackend:(int)b {
    _fgBackend = std::clamp(b, 0, 1);
    [self syncEngine];
    [self saveConfig];
}
- (void)setDirectPresent:(BOOL)v {
    _directPresent = v;
    [self syncMetalView];
    [self saveConfig];
}
- (void)setShowStats:(BOOL)v { _showStats = v; [self saveConfig]; }
- (void)setGamepadEnabled:(BOOL)v {
    _gamepadEnabled = v;
    if (_xbox) _xbox->setGamepadEnabled(v);
    [self saveConfig];
}
- (void)setAudioEnabled:(BOOL)v {
    _audioEnabled = v;
    if (_xbox) _xbox->setAudioEnabled(v);
    if (_local) _local->setAudioEnabled(v);
    [self saveConfig];
}
- (void)setAudioVolume:(float)v {
    _audioVolume = std::clamp(v, 0.0f, 1.0f);
    if (_xbox) _xbox->setAudioVolume(_audioVolume);
    if (_local) _local->setAudioVolume(_audioVolume);
    [self saveConfig];
}
- (void)setAudioTrimMs:(int)ms {
    _audioTrimMs = std::clamp(ms, -250, 250);
    [self saveConfig];
}
- (void)setFillMode:(int)m {
    _fillMode = std::clamp(m, 0, 2);
    [self syncMetalView];
    [self saveConfig];
}
- (void)setUpscaleMode:(int)m {
    _upscaleMode = std::clamp(m, 0, 2);
    [self syncMetalView];
    [self saveConfig];
}
- (void)setHdmiCaptureMode:(int)m {
    const int clamped = std::clamp(m, 0, 1);
    if (_hdmiCaptureMode == clamped) return;
    _hdmiCaptureMode = clamped;
    if (_local) {
        _local->setPreferredCaptureMode(clamped);
        if (_local->running() && _local->activeKind() == "camera") {
            const std::string devId = _local->activeDeviceId();
            if (!devId.empty()) {
                _local->startCamera(devId);
            }
        }
    }
    [self saveConfig];
}

- (void)attachMetalView:(PushFPSMetalView*)view {
    _metalView = view;
    [view setEngine:_engine];
    pushfps_mac::XboxClientMac* xboxPtr = _xbox.get();
    [view setOnRealFramePresented:[xboxPtr] {
        if (xboxPtr) xboxPtr->notifyVideoPresented();
    }];
    [self syncMetalView];
}

- (void)applyHudBoxesCount:(int)count box0:(simd_float4)b0 box1:(simd_float4)b1 box2:(simd_float4)b2 box3:(simd_float4)b3 featherPx:(float)feather {
    _hudCount = std::clamp(count, 0, 4);
    _hudBoxes[0] = b0;
    _hudBoxes[1] = b1;
    _hudBoxes[2] = b2;
    _hudBoxes[3] = b3;
    _hudFeather = feather;
    [self syncMetalView];
}

- (void)setWindowFocused:(BOOL)focused {
    if (_xbox) _xbox->setWindowFocused(focused);
}

// ---- Xbox Account & Consoles ----

- (void)beginXboxSignInWithCodeHandler:(void (^)(NSString*, NSString*))codeHandler
                            completion:(void (^)(BOOL, NSString*))completion {
    _signInCancelled = false;
    std::thread([self, codeHandler, completion] {
        try {
            const auto code = _xbox->beginSignIn();
            NSString* userCode = [NSString stringWithUTF8String:code.userCode.c_str()];
            NSString* uri = [NSString stringWithUTF8String:code.verificationUri.c_str()];
            dispatch_async(dispatch_get_main_queue(), ^{
                if (codeHandler) codeHandler(userCode, uri);
            });

            int interval = std::max(2, code.intervalSeconds);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(std::max(60, code.expiresInSeconds));
            while (!_signInCancelled.load() && std::chrono::steady_clock::now() < deadline) {
                for (int i = 0; i < interval * 10 && !_signInCancelled.load(); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                if (_signInCancelled.load()) break;
                std::string detail;
                const auto res = _xbox->pollSignIn(code, &detail);
                if (res == veyra::xbox::SignInPoll::Done) {
                    dispatch_async(dispatch_get_main_queue(), ^{
                        if (completion) completion(YES, nil);
                    });
                    return;
                }
                if (res == veyra::xbox::SignInPoll::SlowDown) { interval += 2; continue; }
                if (res == veyra::xbox::SignInPoll::Pending) continue;
                NSString* msg = res == veyra::xbox::SignInPoll::Expired
                    ? @"El código expiró. Volvé a intentar."
                    : (res == veyra::xbox::SignInPoll::Declined
                       ? @"Inicio de sesión rechazado."
                       : [NSString stringWithFormat:@"No se pudo iniciar sesión (%s).", detail.c_str()]);
                dispatch_async(dispatch_get_main_queue(), ^{
                    if (completion) completion(NO, msg);
                });
                return;
            }
            dispatch_async(dispatch_get_main_queue(), ^{
                if (completion) completion(NO, _signInCancelled.load() ? nil : @"Tiempo agotado esperando la confirmación.");
            });
        } catch (const std::exception& e) {
            NSString* err = [NSString stringWithUTF8String:e.what()];
            dispatch_async(dispatch_get_main_queue(), ^{
                if (completion) completion(NO, err);
            });
        }
    }).detach();
}

- (void)cancelXboxSignIn { _signInCancelled = true; }

- (void)signOutXbox {
    _signInCancelled = true;
    if (_xbox) _xbox->signOut();
}

- (void)refreshXboxConsoles:(void (^)(NSArray<PushFPSXboxConsole*>*, NSString*))completion {
    std::thread([self, completion] {
        try {
            const auto list = _xbox->listConsoles();
            NSMutableArray<PushFPSXboxConsole*>* arr = [NSMutableArray arrayWithCapacity:list.size()];
            for (const auto& c : list) {
                PushFPSXboxConsole* item = [[PushFPSXboxConsole alloc] init];
                item.serverId = [NSString stringWithUTF8String:c.serverId.c_str()];
                item.name = [NSString stringWithUTF8String:c.name.c_str()];
                item.powerState = [NSString stringWithUTF8String:c.powerState.c_str()];
                item.consoleType = [NSString stringWithUTF8String:c.consoleType.c_str()];
                item.outOfHomeWarning = c.outOfHomeWarning ? YES : NO;
                [arr addObject:item];
            }
            dispatch_async(dispatch_get_main_queue(), ^{
                if (completion) completion(arr, nil);
            });
        } catch (const std::exception& e) {
            NSString* err = [NSString stringWithUTF8String:e.what()];
            dispatch_async(dispatch_get_main_queue(), ^{
                if (completion) completion(@[], err);
            });
        }
    }).detach();
}

- (void)authorizeAutoAwdlWithCompletion:(void (^)(BOOL, NSString*))completion {
    if (_awdlAuthBusy.exchange(true)) {
        if (completion) completion(NO, @"Ya hay una solicitud de autorización en curso.");
        return;
    }
    NSString* nsUser = NSUserName();
    const std::string user = nsUser ? std::string(nsUser.UTF8String) : "";
    bool validUser = !user.empty();
    for (unsigned char c : user) {
        if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) {
            validUser = false;
            break;
        }
    }
    if (!validUser) {
        _awdlAuthBusy = false;
        if (completion) completion(NO, @"Nombre de usuario de macOS no válido para sudoers.");
        return;
    }

    const bool shouldDownNow = (_autoSuppressAwdl && _xbox && _xbox->streaming());
    std::thread([self, user, shouldDownNow, completion] {
        // Official macOS Touch ID / Administrator prompt via NSAppleScript ("with administrator privileges").
        // Installs a strictly-scoped, visudo-validated rule allowing ONLY `/sbin/ifconfig awdl0 down` and `up`.
        std::string sh =
            "TMP=/private/tmp/pushfps_awdl_$$; "
            "printf '%s ALL=(root) NOPASSWD: /sbin/ifconfig awdl0 down, /sbin/ifconfig awdl0 up\\n' '" + user + "' > \"$TMP\" && "
            "/usr/sbin/chown root:wheel \"$TMP\" && "
            "/bin/chmod 0440 \"$TMP\" && "
            "/usr/sbin/visudo -cf \"$TMP\" >/dev/null && "
            "/bin/mkdir -p /private/etc/sudoers.d && "
            "/bin/mv -f \"$TMP\" /private/etc/sudoers.d/pushfps_awdl";
        if (shouldDownNow) {
            sh += " && /sbin/ifconfig awdl0 down";
        }
        sh += " || { /bin/rm -f \"$TMP\"; exit 1; }";

        NSString* escaped = [[NSString stringWithUTF8String:sh.c_str()]
            stringByReplacingOccurrencesOfString:@"\\" withString:@"\\\\"];
        escaped = [escaped stringByReplacingOccurrencesOfString:@"\"" withString:@"\\\""];
        NSString* appleScriptSrc = [NSString stringWithFormat:@"do shell script \"%@\" with administrator privileges", escaped];

        __block BOOL ok = NO;
        __block NSString* errMsg = nil;
        dispatch_sync(dispatch_get_main_queue(), ^{
            NSDictionary* errDict = nil;
            NSAppleScript* script = [[NSAppleScript alloc] initWithSource:appleScriptSrc];
            NSAppleEventDescriptor* res = [script executeAndReturnError:&errDict];
            ok = (res != nil && errDict == nil);
            if (!ok && errDict) {
                errMsg = errDict[NSAppleScriptErrorBriefMessage] ?: errDict[NSAppleScriptErrorMessage];
            }
        });

        if (ok) {
            _awdlAuthorized = true;
            if (shouldDownNow) _awdlSuppressedByUs = true;
            veyra::log::info("wifi-awdl", "One-time automatic awdl0 gaming mode authorized by user");
        }
        _awdlAuthBusy = false;
        NSString* finalMsg = ok
            ? @"Modo automático Wi-Fi activado. PushFPS pausará Handoff/AirDrop (awdl0) automáticamente al conectar a Xbox y lo restaurará al salir."
            : (errMsg ?: @"Autorización cancelada.");
        dispatch_async(dispatch_get_main_queue(), ^{
            if (completion) completion(ok, finalMsg);
        });
    }).detach();
}

- (void)connectXboxServerId:(NSString*)serverId {
    if (!serverId || serverId.length == 0) return;
    _local->stop();
    if (_engine) _engine->setDirectCapture(false);
    if (_autoSuppressAwdl) {
        if (checkAwdlSudoAuthorized()) {
            _awdlAuthorized = true;
            _awdlSuppressedByUs = true;
            std::thread([] { setAwdlInterfaceUpNonInteractive(false); }).detach();
        } else {
            const char* autoEnv = std::getenv("PUSHFPS_AUTO_CONNECT");
            if (!autoEnv || autoEnv[0] != '1') {
                // First interactive Xbox connect: prompt macOS Touch ID / password once so future sessions are 100% automatic!
                [self authorizeAutoAwdlWithCompletion:^(BOOL ok, NSString*) {
                    if (ok) {
                        self->_awdlSuppressedByUs = true;
                        std::thread([] { setAwdlInterfaceUpNonInteractive(false); }).detach();
                    }
                }];
            }
        }
    }
    _xbox->startStream(std::string(serverId.UTF8String), "es-AR");
}

- (void)sendPower:(NSString*)serverId command:(const char*)command completion:(void (^)(BOOL, NSString*))completion {
    if (!serverId || serverId.length == 0) {
        if (completion) completion(NO, @"Seleccioná una consola primero.");
        return;
    }
    const std::string sid(serverId.UTF8String);
    const std::string cmd(command);
    std::thread([self, sid, cmd, completion] {
        if (cmd == "TurnOff" || cmd == "Reboot") _xbox->stopStream();
        std::string detail;
        const bool ok = _xbox->sendPowerCommand(sid, cmd, &detail);
        NSString* msg;
        if (cmd == "TurnOff") {
            msg = ok ? @"Xbox enviada a reposo (apagado simple). Esperá ~10 s y tocá Conectar para despertar y resetear la conexión."
                     : [NSString stringWithFormat:@"No se pudo enviar reposo a la Xbox: %s", detail.substr(0, 200).c_str()];
        } else if (cmd == "Reboot") {
            msg = ok ? @"Reiniciando Xbox (soft reboot). Esperá ~35 s y tocá Conectar para retomar con el encoder de video limpio."
                     : [NSString stringWithFormat:@"No se pudo reiniciar la Xbox: %s", detail.substr(0, 200).c_str()];
        } else {
            msg = ok ? @"Orden de encendido enviada a la Xbox."
                     : [NSString stringWithFormat:@"No se pudo despertar la Xbox: %s", detail.substr(0, 200).c_str()];
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            if (completion) completion(ok ? YES : NO, msg);
        });
    }).detach();
}

- (void)sleepXboxServerId:(NSString*)serverId completion:(void (^)(BOOL, NSString*))completion {
    [self sendPower:serverId command:"TurnOff" completion:completion];
}

- (void)rebootXboxServerId:(NSString*)serverId completion:(void (^)(BOOL, NSString*))completion {
    [self sendPower:serverId command:"Reboot" completion:completion];
}

- (void)wakeXboxServerId:(NSString*)serverId completion:(void (^)(BOOL, NSString*))completion {
    [self sendPower:serverId command:"WakeUp" completion:completion];
}

- (void)startTestPattern:(BOOL)uneven {
    _xbox->stopStream();
    _local->startTestPattern(uneven ? true : false);
}

- (NSArray<PushFPSCaptureDevice*>*)listCaptureDevices {
    const auto devs = _local->listCaptureDevices();
    NSMutableArray<PushFPSCaptureDevice*>* arr = [NSMutableArray arrayWithCapacity:devs.size()];
    for (const auto& d : devs) {
        PushFPSCaptureDevice* item = [[PushFPSCaptureDevice alloc] init];
        item.uniqueId = [NSString stringWithUTF8String:d.uniqueId.c_str()];
        item.name = [NSString stringWithUTF8String:d.name.c_str()];
        item.isExternalCapture = d.isExternalCapture ? YES : NO;
        [arr addObject:item];
    }
    return arr;
}

- (BOOL)startCaptureDevice:(NSString*)uniqueId {
    if (!uniqueId || uniqueId.length == 0) return NO;
    _xbox->stopStream();
    return _local->startCamera(std::string(uniqueId.UTF8String)) ? YES : NO;
}

- (void)stopAll {
    _xbox->stopStream();
    _local->stop();
    if (_engine) _engine->setDirectCapture(false);
    _engine->reset();
    _wasXbActive = false;
    if (_awdlSuppressedByUs.exchange(false)) {
        setAwdlInterfaceUpNonInteractive(true);
    }
}

- (PushFPSSnapshot*)pollSnapshot {
    PushFPSSnapshot* snap = [[PushFPSSnapshot alloc] init];
    const auto est = _engine->stats();
    const auto xst = _xbox->stats();
    const auto cst = _controller->status();

    const bool xbActive = (xst.state == pushfps_mac::XboxUiStats::State::Starting ||
                           xst.state == pushfps_mac::XboxUiStats::State::Connecting ||
                           xst.state == pushfps_mac::XboxUiStats::State::Streaming);
    const bool localActive = _local->running();

    // Automatic awdl0 lifecycle guard: keep awdl0 DOWN while Xbox streaming is active (if sharingd wakes it),
    // and automatically restore awdl0 UP if the Xbox session ends on its own!
    const bool awdlUpNow = isAwdlInterfaceUp();
    if (xbActive && _autoSuppressAwdl && _awdlAuthorized.load()) {
        const auto now = std::chrono::steady_clock::now();
        if (awdlUpNow && (now - _lastAwdlGuard >= std::chrono::seconds(3))) {
            _lastAwdlGuard = now;
            _awdlSuppressedByUs = true;
            std::thread([] { setAwdlInterfaceUpNonInteractive(false); }).detach();
        }
    } else if (_wasXbActive && !xbActive && _awdlSuppressedByUs.exchange(false)) {
        std::thread([] { setAwdlInterfaceUpNonInteractive(true); }).detach();
    }
    _wasXbActive = xbActive;

    snap.running = (xbActive || localActive) ? YES : NO;
    snap.awdlSuppressed = !awdlUpNow ? YES : NO;
    snap.awdlAutoAuthorized = _awdlAuthorized.load() ? YES : NO;
    if (xbActive) snap.sourceKind = @"xbox";
    else if (localActive) snap.sourceKind = [NSString stringWithUTF8String:_local->activeKind().c_str()];
    else snap.sourceKind = @"";

    snap.xboxSignedIn = _xbox->signedIn() ? YES : NO;
    snap.xboxState = int(xst.state);
    snap.xboxMessage = [NSString stringWithUTF8String:xst.message.c_str()];
    snap.xboxHardwareDecode = xst.hardwareDecode ? YES : NO;

    snap.width = est.width > 0 ? est.width : int(xst.width);
    snap.height = est.height > 0 ? est.height : int(xst.height);
    snap.transportFps = est.transportFps;
    snap.contentFps = est.contentFps;
    snap.outputFps = est.outputFps;
    snap.delayMs = est.delayMs;
    snap.latencyMs = est.latencyMs;
    snap.estimateMs = est.estimateMs;
    snap.decodeMs = xst.decodeMs;
    snap.rttMs = xst.rttMs;
    snap.videoMbps = xst.videoMbps;
    snap.wifiBurstMs = est.wifiBurstMs;
    snap.dropped = xst.dropped;
    snap.decodeErrors = xst.decodeErrors;
    snap.autoPassthrough = est.autoPassthrough ? YES : NO;
    snap.metalGpuActive = est.metalGpuActive ? YES : NO;
    snap.pushFlowAvailable = est.pushFlowAvailable ? YES : NO;
    snap.pushFlowActive = est.pushFlowActive ? YES : NO;
    PushFPSMetalView* view = _metalView;
    snap.metalFXActive = (view && view.metalFXActive) ? YES : NO;
    snap.noVideoWarning = xst.noVideoWarning ? YES : NO;
    static const int kOutH[3] = {1080, 1440, 2160};
    snap.outputHeight = kOutH[std::clamp(_upscaleMode, 0, 2)];
    snap.outputWidth = snap.outputHeight * 16 / 9;

    // Audio follows active video pacing buffer (frame-gen OR adaptive Wi-Fi AWDL cushion) + manual trim.
    const double autoDelay = std::clamp(est.delayMs, 0.0, 140.0);
    _xbox->setAudioDelayMs(std::max(10.0, autoDelay + double(_audioTrimMs)));

    snap.controllerConnected = cst.connected ? YES : NO;
    snap.controllerName = [NSString stringWithUTF8String:cst.name.c_str()];
    snap.controllerUsbDetected = cst.usbMicrosoftDetected ? YES : NO;
    snap.controllerUsbName = [NSString stringWithUTF8String:cst.usbProductName.c_str()];
    snap.controllerHaptics = cst.hapticsSupported ? YES : NO;
    snap.controllerButtons = cst.liveFrame.buttons;
    snap.leftX = cst.liveFrame.leftX;
    snap.leftY = cst.liveFrame.leftY;
    snap.rightX = cst.liveFrame.rightX;
    snap.rightY = cst.liveFrame.rightY;
    snap.leftTrigger = cst.liveFrame.leftTrigger;
    snap.rightTrigger = cst.liveFrame.rightTrigger;
    return snap;
}

@end
