// SPDX-License-Identifier: GPL-3.0-only
#import <AppKit/AppKit.h>

#include "XboxClientMac.h"
#include "AudioOutputMac.h"
#include "VideoToolboxDecoder.h"

#include "veyra/Log.h"
#include "veyra/xbox/DisconnectPolicy.h"
#include "veyra/xbox/VideoDecodeRecovery.h"
#include "veyra/xbox/WebRtcSession.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <random>
#include <thread>

namespace pushfps_mac {
namespace {

using Clock = std::chrono::steady_clock;

int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

int64_t now100ns() { return nowNs() / 100; }

double movingAvg(double cur, double sample) { return cur > 0 ? cur * 0.95 + sample * 0.05 : sample; }

std::string describeSessionFailureEs(const std::string& code, const std::string& message) {
    if (message.find("WaitingForServerToRegister") != std::string::npos) {
        return "La consola no respondió al servicio de Xbox. Verificá que tu Xbox Series S esté encendida o en reposo y que 'Habilitar funciones remotas' esté activado en Configuración → Dispositivos y conexiones → Funciones remotas.";
    }
    if (code == "ConsoleNotFound" || message.find("not found") != std::string::npos) {
        return "No se encontró esa consola en tu cuenta. Actualizá la lista de consolas.";
    }
    if (message.find("InUse") != std::string::npos || message.find("busy") != std::string::npos) {
        return "La consola ya está transmitiendo a otro dispositivo. Cerrá la otra sesión primero.";
    }
    return "La consola rechazó la conexión (" + code + (message.empty() ? "" : " · " + message) + ").";
}

class ApiSignaling final : public veyra::xbox::Signaling {
public:
    ApiSignaling(veyra::xbox::StreamApi& api, std::string session) : api_(api), session_(std::move(session)) {}
    std::string exchangeSdp(const std::string& offer) override { return api_.exchangeSdp(session_, offer); }
    std::vector<veyra::xbox::IceCandidate> exchangeIce(const std::vector<veyra::xbox::IceCandidate>& local) override {
        return api_.exchangeIce(session_, local);
    }
private:
    veyra::xbox::StreamApi& api_;
    std::string session_;
};

} // namespace

struct XboxClientMac::Impl {
    std::shared_ptr<MetalEngineMac> engine;
    std::shared_ptr<ControllerMac> controller;

    std::atomic<bool> authCancel{false};
    std::shared_ptr<veyra::xbox::HttpsTransport> authHttp;
    std::unique_ptr<veyra::xbox::Account> account;

    std::atomic<bool> cancel{false};
    std::atomic<bool> isStreaming{false};
    std::atomic<bool> ended{false};
    std::atomic<bool> gamepadEnabled{true};
    std::atomic<bool> windowFocused{true};

    mutable std::mutex stateMutex;
    XboxUiStats uiStats;

    std::thread ownerThread;

    // Session state owned by ownerThread while active
    struct VideoUnit {
        std::vector<uint8_t> data;
        uint32_t rtp = 0;
        int64_t arrival100ns = 0;
        bool inputLoss = false;
    };
    std::mutex queueMutex;
    std::condition_variable queueCv;
    std::deque<VideoUnit> queue;
    bool stopDecode = false;

    std::unique_ptr<veyra::xbox::WebRtcSession> rtc;
    AudioOutputMac audio;
    std::atomic<uint64_t> units{0}, decoded{0}, dropped{0}, decodeErrors{0};
    std::atomic<bool> hwDecode{false};

    struct FrameTiming {
        uint32_t rtp = 0;
        int64_t arrival = 0, submitted = 0, decoded = 0;
    };
    std::mutex timingMutex;
    FrameTiming lastDecodedTiming{};
    bool haveTiming = false;
    int64_t pendingPresented100 = 0;
    bool hasPresentedToSend = false;

    mutable std::mutex rateMutex;
    double decodeMs = 0;
    mutable Clock::time_point rateStart = Clock::now();
    mutable uint64_t rateUnits = 0, rateDecoded = 0, rateBytes = 0;
    mutable double receivedFps = 0, decodedFps = 0, videoMbps = 0;
    veyra::xbox::WebRtcStats cachedRtcStats{};

    std::string activeHost, activeToken, activeSessionId;
    std::mutex stopInfoMutex;

    void setState(XboxUiStats::State st, std::string msg) {
        std::lock_guard lock(stateMutex);
        uiStats.state = st;
        uiStats.message = std::move(msg);
        if (st != XboxUiStats::State::Streaming) uiStats.noVideoWarning = false;
    }

    void runSession(std::string serverId, std::string locale) {
        ended = false;
        isStreaming = false;
        units = decoded = dropped = decodeErrors = 0;
        hwDecode = false;
        {
            std::lock_guard lock(rateMutex);
            decodeMs = receivedFps = decodedFps = videoMbps = 0;
            rateUnits = rateDecoded = rateBytes = 0;
            rateStart = Clock::now();
            cachedRtcStats = {};
        }
        {
            std::lock_guard lock(timingMutex);
            haveTiming = false;
            hasPresentedToSend = false;
            pendingPresented100 = 0;
        }
        {
            std::lock_guard lock(queueMutex);
            queue.clear();
            stopDecode = false;
        }
        engine->reset();

        std::thread decodeThread, keepaliveThread, inputThread;
        auto localHttp = veyra::xbox::makeWinHttpTransport(&cancel);
        std::unique_ptr<veyra::xbox::StreamApi> api;
        std::string sessionId, host, gsToken;

        auto cleanupThreads = [&] {
            isStreaming = false;
            if (rtc && rtc->ready()) {
                rtc->sendGamepad(veyra::xbox::GamepadFrame{});
            }
            {
                std::lock_guard lock(queueMutex);
                stopDecode = true;
            }
            queueCv.notify_all();
            if (inputThread.joinable()) inputThread.join();
            if (decodeThread.joinable()) decodeThread.join();
            if (keepaliveThread.joinable()) keepaliveThread.join();
            if (rtc) {
                rtc->close();
                rtc.reset();
            }
            audio.stop();
            if (!sessionId.empty() && !host.empty() && !gsToken.empty()) {
                try {
                    veyra::xbox::StreamApi(veyra::xbox::makeWinHttpTransport(), host, gsToken).stop(sessionId);
                    veyra::log::info("xbox", "session " + sessionId + " stopped");
                } catch (const std::exception& e) {
                    veyra::log::warn("xbox", std::string("session stop: ") + e.what());
                }
                sessionId.clear();
            }
        };

        try {
            if (!account || !account->signedIn()) {
                setState(XboxUiStats::State::Failed, "Iniciá sesión con tu cuenta de Xbox primero.");
                return;
            }
            setState(XboxUiStats::State::Starting, "Autenticando con el servicio de Xbox…");
            const auto access = account->streamingAccess();
            host = access.host;
            gsToken = access.gsToken;
            api = std::make_unique<veyra::xbox::StreamApi>(localHttp, host, gsToken);
            veyra::log::info("xbox", "streaming region " + access.regionName + " host " + host);

            setState(XboxUiStats::State::Starting, "Despertando tu Xbox Series S y preparando transmisión…");
            sessionId = api->play(serverId, locale, veyra::xbox::PushStreamSize::QuadHd);
            veyra::log::info("xbox", "session " + sessionId);

            bool connectSent = false;
            const auto deadline = Clock::now() + std::chrono::seconds(120);
            for (;;) {
                if (cancel.load()) {
                    setState(XboxUiStats::State::Idle, "Cancelado.");
                    cleanupThreads();
                    return;
                }
                if (Clock::now() > deadline) {
                    setState(XboxUiStats::State::Failed, "La consola tardó demasiado en responder. Verificá que esté encendida y en la misma red.");
                    cleanupThreads();
                    return;
                }
                const auto st = api->state(sessionId);
                veyra::log::info("xbox", "session state " + st.state);
                if (st.state == "Provisioned") break;
                if (st.state == "Failed") {
                    veyra::log::warn("xbox", "session failed: code=" + st.errorCode + " msg=" + st.errorMessage);
                    setState(XboxUiStats::State::Failed, describeSessionFailureEs(st.errorCode, st.errorMessage));
                    cleanupThreads();
                    return;
                }
                if (st.state == "ReadyToConnect" && !connectSent) {
                    setState(XboxUiStats::State::Starting, "Autorizando sesión con la consola…");
                    api->connect(sessionId, account->transferToken());
                    connectSent = true;
                    continue;
                }
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }

            setState(XboxUiStats::State::Connecting, "Estableciendo enlace WebRTC directo con la Xbox…");
            rtc = std::make_unique<veyra::xbox::WebRtcSession>();
            rtc->setStreamSize(veyra::xbox::PushStreamSize::QuadHd);

            veyra::xbox::WebRtcCallbacks callbacks;
            callbacks.video = [this](std::vector<uint8_t>&& unit, uint32_t rtp, int64_t arrival) {
                ++units;
                std::lock_guard lock(queueMutex);
                const auto lost = veyra::xbox::trimVideoInputs(queue, 16);
                dropped += lost;
                queue.push_back({std::move(unit), rtp, arrival, lost > 0 && queue.empty()});
                queueCv.notify_one();
            };
            callbacks.audio = [this](const uint8_t* data, size_t size, uint32_t rtp) {
                audio.pushOpus(data, size, rtp);
            };
            callbacks.vibration = [this](const veyra::xbox::Vibration& v) {
                if (gamepadEnabled.load() && controller) {
                    controller->applyVibration(v);
                }
            };
            callbacks.serverVideoSize = [this](uint32_t w, uint32_t h) {
                std::lock_guard lock(stateMutex);
                uiStats.width = w;
                uiStats.height = h;
            };
            callbacks.ended = [this](const std::string& reason) {
                if (ended.exchange(true)) return;
                std::string msg = reason == "connection lost"
                    ? "Se perdió la conexión con la consola."
                    : "Xbox finalizó la transmisión (" + reason + ").";
                setState(XboxUiStats::State::Ended, msg);
            };
            rtc->setCallbacks(std::move(callbacks));

            audio.start();

            ApiSignaling signaling(*api, sessionId);
            std::string rtcError;
            if (!rtc->start(signaling, &rtcError, std::chrono::seconds(20))) {
                setState(XboxUiStats::State::Failed, "Error de conexión WebRTC: " + rtcError);
                cleanupThreads();
                return;
            }
            if (!rtc->waitReady(std::chrono::seconds(10))) {
                setState(XboxUiStats::State::Failed, "La consola conectó pero no completó el handshake. Reintentá.");
                cleanupThreads();
                return;
            }

            // Decode thread: VideoToolbox HW H.264 -> PushFPS portable Engine (30->120 FPS)
            decodeThread = std::thread([this] {
                VideoToolboxDecoder decoder;
                veyra::xbox::VideoDecodeRecovery recovery;
                bool seenKeyframe = false;
                Clock::time_point lastKeyframeReq{};
                int64_t lastPts = -1;
                uint32_t lastRtp = 0;
                int64_t rtpHigh = 0;
                bool haveRtp = false;

                auto requestKeyframe = [&] {
                    const auto now = Clock::now();
                    if (now - lastKeyframeReq < std::chrono::milliseconds(500)) return;
                    lastKeyframeReq = now;
                    if (rtc) rtc->requestKeyframe();
                };

                requestKeyframe();
                veyra::log::info("xbox", "VideoToolbox decode thread started");

                for (;;) {
                    VideoUnit unit;
                    {
                        std::unique_lock lock(queueMutex);
                        queueCv.wait_for(lock, std::chrono::milliseconds(500), [&] { return stopDecode || !queue.empty(); });
                        if (stopDecode) break;
                        if (queue.empty()) {
                            if (!seenKeyframe) requestKeyframe();
                            continue;
                        }
                        unit = std::move(queue.front());
                        queue.pop_front();
                    }
                    if (unit.inputLoss) {
                        decoder.resetHistory();
                        seenKeyframe = false;
                        requestKeyframe();
                    }
                    if (!seenKeyframe && !VideoToolboxDecoder::isKeyframeOrSps(unit.data.data(), unit.data.size())) {
                        ++dropped;
                        requestKeyframe();
                        continue;
                    }

                    if (haveRtp && unit.rtp < lastRtp && lastRtp - unit.rtp > 0x80000000u) rtpHigh += int64_t(1) << 32;
                    lastRtp = unit.rtp;
                    haveRtp = true;
                    const int64_t sourcePtsNs = (rtpHigh + int64_t(unit.rtp)) * 100000LL / 9LL;
                    int64_t pts100 = sourcePtsNs / 100;
                    if (pts100 <= lastPts) pts100 = lastPts + 166667;
                    lastPts = pts100;

                    const int64_t submitted100 = now100ns();
                    const auto t0 = Clock::now();
                    DecodedFrame frame;
                    std::string err;
                    const bool ok = decoder.decode(unit.data.data(), unit.data.size(), pts100, frame, &err);
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

                    if (!ok) {
                        ++decodeErrors;
                        seenKeyframe = false;
                        const auto action = recovery.failed(decoder.hardwareActive());
                        veyra::log::warn("xbox-decode", "decode error (" + err + "), requesting keyframe");
                        if (action == veyra::xbox::VideoDecodeRecoveryAction::Stop) {
                            setState(XboxUiStats::State::Failed, "Error continuo de decodificación H.264 (" + err + "). Reconectá.");
                            ended = true;
                            break;
                        }
                        if (action == veyra::xbox::VideoDecodeRecoveryAction::ResetHistory) decoder.resetHistory();
                        else decoder.close();
                        requestKeyframe();
                        continue;
                    }
                    if (frame.width <= 0 || frame.height <= 0 || !frame.pixelBuffer) {
                        if (!seenKeyframe) requestKeyframe();
                        continue;
                    }

                    if (!seenKeyframe) {
                        veyra::log::info("xbox", "first decoded video frame " + std::to_string(frame.width) + "x" +
                                         std::to_string(frame.height) + (frame.hardware ? " (VideoToolbox HW)" : " (SW)") +
                                         " decode=" + std::to_string(ms) + "ms");
                    }
                    seenKeyframe = true;
                    recovery.picture();
                    hwDecode.store(frame.hardware, std::memory_order_relaxed);
                    {
                        std::lock_guard lock(stateMutex);
                        uiStats.width = uint32_t(frame.width);
                        uiStats.height = uint32_t(frame.height);
                    }
                    {
                        std::lock_guard lock(rateMutex);
                        decodeMs = movingAvg(decodeMs, ms);
                    }
                    {
                        std::lock_guard lock(timingMutex);
                        lastDecodedTiming = {unit.rtp, unit.arrival100ns, submitted100, now100ns()};
                        haveTiming = true;
                    }
                    ++decoded;
                    if (decoded == 60) {
                        if (const char* dumpPath = std::getenv("PUSHFPS_DUMP_FRAME"); dumpPath && dumpPath[0] && frame.toBgra) {
                            auto bgra = frame.toBgra();
                            if (!bgra.empty()) {
                                const int w = bgra.width, h = bgra.height;
                                std::vector<uint8_t> rgba(size_t(w) * size_t(h) * 4);
                                for (size_t i = 0; i < size_t(w) * size_t(h); ++i) {
                                    rgba[i * 4 + 0] = bgra.px[i * 4 + 2];
                                    rgba[i * 4 + 1] = bgra.px[i * 4 + 1];
                                    rgba[i * 4 + 2] = bgra.px[i * 4 + 0];
                                    rgba[i * 4 + 3] = 255;
                                }
                                unsigned char* planes[1] = {rgba.data()};
                                NSBitmapImageRep* rep = [[NSBitmapImageRep alloc]
                                    initWithBitmapDataPlanes:planes
                                                  pixelsWide:w
                                                  pixelsHigh:h
                                               bitsPerSample:8
                                             samplesPerPixel:4
                                                    hasAlpha:YES
                                                    isPlanar:NO
                                              colorSpaceName:NSCalibratedRGBColorSpace
                                                 bytesPerRow:w * 4
                                                bitsPerPixel:32];
                                NSData* png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
                                [png writeToFile:[NSString stringWithUTF8String:dumpPath] atomically:YES];
                                veyra::log::info("xbox", std::string("dumped verification frame to ") + dumpPath);
                            }
                        }
                    }
                    static Clock::time_point lastLog{};
                    const auto nowLog = Clock::now();
                    if (decoded == 1 || nowLog - lastLog >= std::chrono::seconds(5)) {
                        lastLog = nowLog;
                        const auto st = rtc ? rtc->stats() : veyra::xbox::WebRtcStats{};
                        const auto es = engine->stats();
                        veyra::log::info("xbox-stats", "res=" + std::to_string(frame.width) + "x" + std::to_string(frame.height) +
                                         " decoded=" + std::to_string(decoded.load()) +
                                         " drop=" + std::to_string(dropped.load()) +
                                         " errs=" + std::to_string(decodeErrors.load()) +
                                         " hw=" + std::string(frame.hardware ? "1" : "0") +
                                         " metal=" + std::string(es.metalGpuActive ? "1" : "0") +
                                         " pass=" + std::string(es.autoPassthrough ? "1" : "0") +
                                         " gameFps=" + std::to_string(es.contentFps).substr(0, 4) +
                                         " outFps=" + std::to_string(es.outputFps).substr(0, 4) +
                                         " drawHz=" + std::to_string(es.displayHz).substr(0, 4) +
                                         " estMs=" + std::to_string(es.estimateMs).substr(0, 4) +
                                         " delayMs=" + std::to_string(es.delayMs).substr(0, 4) +
                                         " jitMs=" + std::to_string(es.wifiJitterMs).substr(0, 4) +
                                         " burstMs=" + std::to_string(es.wifiBurstMs).substr(0, 4) +
                                         " latMs=" + std::to_string(es.latencyMs).substr(0, 4) +
                                         " rep=" + std::to_string(es.repeatedPicks) +
                                         " decodeMs=" + std::to_string(ms).substr(0, 4) +
                                         " rtt=" + std::to_string(st.rttMs).substr(0, 4) + "ms");
                    }

                    // Zero-copy: hand VideoToolbox IOSurface NV12 buffer + exact Xbox 90 kHz RTP PTS
                    // straight to the Apple M4 Metal GPU engine (async compute + RTP-clock PLL).
                    engine->pushNv12(frame.pixelBuffer, nowNs(), sourcePtsNs);
                }
                decoder.close();
                veyra::log::info("xbox", "VideoToolbox decode thread stopped");
            });

            // Keepalive thread (every 30 s)
            keepaliveThread = std::thread([this, &api, &sessionId] {
                auto next = Clock::now() + std::chrono::seconds(30);
                while (!cancel.load() && !ended.load()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                    if (Clock::now() < next) continue;
                    next = Clock::now() + std::chrono::seconds(30);
                    try {
                        api->keepalive(sessionId);
                    } catch (const veyra::xbox::ServiceError& e) {
                        veyra::log::warn("xbox", "keepalive HTTP " + std::to_string(e.status));
                        if (e.status == 404 && !ended.exchange(true)) {
                            setState(XboxUiStats::State::Ended, "La sesión expiró en el servidor de Xbox.");
                        }
                    } catch (const std::exception& e) {
                        veyra::log::warn("xbox", std::string("keepalive: ") + e.what());
                    }
                }
            });

            // 250 Hz Controller polling + async videoPresented feedback + cached WebRTC stats thread
            // Keeps ALL WebRTC/SCTP/network mutexes completely off the Main Metal Render Thread!
            inputThread = std::thread([this] {
                veyra::xbox::GamepadFrame lastPad{};
                bool sentOnce = false;
                Clock::time_point lastSent{};
                Clock::time_point lastStatsRefresh{};
                auto next = Clock::now();
                while (!cancel.load() && !ended.load()) {
                    const bool enabled = gamepadEnabled.load(std::memory_order_relaxed);
                    const bool focused = windowFocused.load(std::memory_order_relaxed);
                    const veyra::xbox::GamepadFrame frame = (enabled && controller) ? controller->poll(focused) : veyra::xbox::GamepadFrame{};
                    const auto now = Clock::now();
                    if (!sentOnce || !(frame == lastPad) || now - lastSent >= std::chrono::milliseconds(33)) {
                        if (rtc && rtc->ready()) {
                            rtc->sendGamepad(frame);
                            lastPad = frame;
                            lastSent = now;
                            sentOnce = true;
                        }
                    }

                    // Flush video presentation feedback queued by MetalFrameView off the main thread
                    FrameTiming fbTiming{};
                    int64_t fbPresented = 0;
                    bool sendFb = false;
                    {
                        std::lock_guard lock(timingMutex);
                        if (hasPresentedToSend && haveTiming) {
                            fbTiming = lastDecodedTiming;
                            fbPresented = pendingPresented100;
                            haveTiming = false;
                            hasPresentedToSend = false;
                            sendFb = true;
                        }
                    }
                    if (sendFb && rtc && rtc->ready()) {
                        rtc->videoPresented(fbTiming.rtp, fbTiming.arrival, fbTiming.submitted, fbTiming.decoded, fbPresented);
                    }

                    // Refresh cached WebRTC stats every 250 ms so UI polling on main thread never locks WebRTC
                    if (now - lastStatsRefresh >= std::chrono::milliseconds(250)) {
                        lastStatsRefresh = now;
                        if (rtc) {
                            const auto rs = rtc->stats();
                            std::lock_guard lock(rateMutex);
                            cachedRtcStats = rs;
                        }
                    }

                    next += std::chrono::milliseconds(4);
                    if (next < Clock::now()) next = Clock::now();
                    std::this_thread::sleep_until(next);
                }
            });

            isStreaming = true;
            setState(XboxUiStats::State::Streaming, "Transmitiendo desde Xbox Series S");
            veyra::log::info("xbox", "streaming active");

            const auto streamStart = Clock::now();
            auto lastWatch = streamStart;
            uint64_t lastWatchUnits = 0;
            bool warnedNoVideo = false;
            while (!cancel.load() && !ended.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                const auto now = Clock::now();
                if (now - lastWatch < std::chrono::seconds(3)) continue;
                lastWatch = now;
                const uint64_t u = units.load();
                const auto rs = rtc ? rtc->stats() : veyra::xbox::WebRtcStats{};
                if (u == lastWatchUnits) {
                    veyra::log::warn("xbox-watch", "no video access units in the last 3 s (units=" + std::to_string(u) +
                                     " decoded=" + std::to_string(decoded.load()) +
                                     " audioPkts=" + std::to_string(rs.audioPackets) +
                                     " dcBytes=" + std::to_string(rs.bytesReceived) + "), requesting keyframe");
                    if (rtc) rtc->requestKeyframe();
                    if (!warnedNoVideo && now - streamStart >= std::chrono::seconds(9)) {
                        warnedNoVideo = true;
                        std::lock_guard lock(stateMutex);
                        uiStats.noVideoWarning = true;
                    }
                } else if (warnedNoVideo) {
                    warnedNoVideo = false;
                    std::lock_guard lock(stateMutex);
                    uiStats.noVideoWarning = false;
                }
                lastWatchUnits = u;
            }
            cleanupThreads();
            if (cancel.load()) {
                setState(XboxUiStats::State::Idle, "");
            }
        } catch (const veyra::xbox::ServiceError& e) {
            veyra::log::error("xbox", "service error " + std::to_string(e.status) + ": " + e.what());
            std::string msg;
            if (e.status == 401 || e.status == 403 || std::string(e.what()) == "sign-in expired") {
                msg = "Tu sesión de Xbox venció. Volvé a iniciar sesión.";
            } else {
                msg = "Xbox devolvió un error HTTP " + std::to_string(e.status) + ".";
            }
            setState(XboxUiStats::State::Failed, msg);
            cleanupThreads();
        } catch (const veyra::xbox::NetworkError& e) {
            veyra::log::error("xbox", std::string("network error: ") + e.what());
            setState(cancel.load() ? XboxUiStats::State::Idle : XboxUiStats::State::Failed,
                     cancel.load() ? "" : std::string("Error de red con Xbox: ") + e.what());
            cleanupThreads();
        } catch (const std::exception& e) {
            veyra::log::error("xbox", std::string("session failed: ") + e.what());
            setState(XboxUiStats::State::Failed, std::string("Error al conectar con Xbox: ") + e.what());
            cleanupThreads();
        }
    }
};

XboxClientMac::XboxClientMac(std::shared_ptr<MetalEngineMac> engine, std::shared_ptr<ControllerMac> controller)
    : impl_(std::make_unique<Impl>()) {
    impl_->engine = std::move(engine);
    impl_->controller = std::move(controller);
    impl_->authHttp = veyra::xbox::makeWinHttpTransport(&impl_->authCancel);
    const auto dir = veyra::xbox::dataDirectory();
    impl_->account = std::make_unique<veyra::xbox::Account>(impl_->authHttp, dir / "account.bin");
}

XboxClientMac::~XboxClientMac() {
    stopStream();
    impl_->authCancel = true;
}

bool XboxClientMac::signedIn() const { return impl_->account && impl_->account->signedIn(); }

veyra::xbox::DeviceCode XboxClientMac::beginSignIn() {
    impl_->authCancel = false;
    return impl_->account->beginSignIn();
}

veyra::xbox::SignInPoll XboxClientMac::pollSignIn(const veyra::xbox::DeviceCode& code, std::string* detail) {
    return impl_->account->pollSignIn(code, detail);
}

void XboxClientMac::signOut() {
    stopStream();
    if (impl_->account) impl_->account->signOut();
}

std::vector<veyra::xbox::Console> XboxClientMac::listConsoles() {
    impl_->authCancel = false;
    const auto access = impl_->account->streamingAccess();
    veyra::xbox::StreamApi api(impl_->authHttp, access.host, access.gsToken);
    auto list = api.consoles();
    for (const auto& c : list) {
        veyra::log::info("xbox", "console " + c.name + " (" + c.consoleType + ") id=" + c.serverId + " power=" + c.powerState);
    }
    return list;
}

bool XboxClientMac::sendPowerCommand(const std::string& serverId, const std::string& command, std::string* detail) {
    impl_->authCancel = false;
    try {
        const std::string auth = impl_->account->xboxLiveAuthHeader();
        static std::mt19937_64 rng{std::random_device{}()};
        char uuid[40];
        const uint64_t a = rng(), b = rng();
        std::snprintf(uuid, sizeof(uuid), "%08x-%04x-4%03x-%04x-%012llx",
                      uint32_t(a >> 32), uint32_t((a >> 16) & 0xFFFF), uint32_t(a & 0x0FFF),
                      uint32_t(((b >> 48) & 0x3FFF) | 0x8000), (unsigned long long)(b & 0xFFFFFFFFFFFFULL));

        veyra::xbox::HttpsRequest r;
        r.method = "POST";
        r.host = "xccs.xboxlive.com";
        r.path = "/commands";
        r.headers["Authorization"] = auth;
        r.headers["x-xbl-contract-version"] = "4";
        r.headers["skillplatform"] = "RemoteManagement";
        r.headers["Content-Type"] = "application/json";
        r.headers["Accept"] = "application/json";
        r.headers["Accept-Language"] = "es-AR";
        r.body = std::string("{\"destination\":\"Xbox\",\"type\":\"Power\",\"command\":\"") + command +
                 "\",\"sessionId\":\"" + uuid + "\",\"sourceId\":\"com.microsoft.smartglass\",\"parameters\":[{}],\"linkedXboxId\":\"" +
                 serverId + "\"}";
        const auto resp = impl_->authHttp->send(r);
        veyra::log::info("xbox-power", "Power/" + command + " -> HTTP " + std::to_string(resp.status) + " " + resp.body.substr(0, 400));
        if (detail) *detail = resp.body;
        if (resp.status < 200 || resp.status > 299) return false;
        if (resp.body.find("\"errorCode\":\"OK\"") != std::string::npos || resp.body.find("\"OK\"") != std::string::npos) return true;
        return resp.body.find("rror") == std::string::npos;
    } catch (const std::exception& e) {
        veyra::log::warn("xbox-power", std::string("Power/") + command + " failed: " + e.what());
        if (detail) *detail = e.what();
        return false;
    }
}

bool XboxClientMac::startStream(const std::string& serverId, const std::string& locale) {
    stopStream();
    impl_->cancel = false;
    impl_->setState(XboxUiStats::State::Starting, "Iniciando conexión con Xbox…");
    impl_->ownerThread = std::thread([this, serverId, locale] { impl_->runSession(serverId, locale); });
    return true;
}

void XboxClientMac::stopStream() {
    impl_->cancel = true;
    if (impl_->ownerThread.joinable()) impl_->ownerThread.join();
    impl_->isStreaming = false;
}

bool XboxClientMac::streaming() const { return impl_->isStreaming.load(); }

XboxUiStats XboxClientMac::stats() const {
    XboxUiStats s;
    {
        std::lock_guard lock(impl_->stateMutex);
        s = impl_->uiStats;
    }
    s.units = impl_->units.load();
    s.decoded = impl_->decoded.load();
    s.dropped = impl_->dropped.load();
    s.decodeErrors = impl_->decodeErrors.load();
    s.hardwareDecode = impl_->hwDecode.load();

    uint64_t videoBytes = 0;
    std::lock_guard lock(impl_->rateMutex);
    if (impl_->isStreaming.load()) {
        s.keyframeRequests = impl_->cachedRtcStats.keyframeRequests;
        s.rttMs = impl_->cachedRtcStats.rttMs;
        videoBytes = impl_->cachedRtcStats.videoBytes;
    }
    s.decodeMs = impl_->decodeMs;
    const auto now = Clock::now();
    const double secs = std::chrono::duration<double>(now - impl_->rateStart).count();
    if (secs >= 1.0) {
        impl_->receivedFps = double(s.units - impl_->rateUnits) / secs;
        impl_->decodedFps = double(s.decoded - impl_->rateDecoded) / secs;
        impl_->videoMbps = double(videoBytes - impl_->rateBytes) * 8.0 / secs / 1e6;
        impl_->rateUnits = s.units;
        impl_->rateDecoded = s.decoded;
        impl_->rateBytes = videoBytes;
        impl_->rateStart = now;
    }
    s.receivedFps = impl_->receivedFps;
    s.decodedFps = impl_->decodedFps;
    s.videoMbps = impl_->videoMbps;
    return s;
}

void XboxClientMac::setGamepadEnabled(bool enabled) { impl_->gamepadEnabled.store(enabled); }
void XboxClientMac::setWindowFocused(bool focused) { impl_->windowFocused.store(focused); }
void XboxClientMac::setAudioEnabled(bool enabled) { impl_->audio.setMuted(!enabled); }
void XboxClientMac::setAudioVolume(float volume) { impl_->audio.setVolume(volume); }
void XboxClientMac::setAudioDelayMs(double delayMs) { impl_->audio.setDelayMs(delayMs); }

void XboxClientMac::notifyVideoPresented() {
    if (!impl_->isStreaming.load()) return;
    std::lock_guard lock(impl_->timingMutex);
    if (!impl_->haveTiming) return;
    impl_->pendingPresented100 = now100ns();
    impl_->hasPresentedToSend = true;
}

} // namespace pushfps_mac
