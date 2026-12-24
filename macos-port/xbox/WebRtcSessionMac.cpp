// SPDX-License-Identifier: GPL-3.0-only
// macOS port of veyra/src/xbox/WebRtcSession.cpp (identical libdatachannel WebRTC protocol to Windows PushFPS).
#include "veyra/xbox/WebRtcSession.h"

#include <rtc/rtc.hpp>

#include <cstdlib>
#include <cstring>
#include <nlohmann/json.hpp>
#include <random>
#include <sstream>

#include "veyra/Log.h"

namespace veyra::xbox {
namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

int64_t host100ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count() / 100;
}

bool rtcDebugEnabled() {
    const char* v = std::getenv("VEYRA_XBOX_RTC_DEBUG");
    return v && *v && std::strcmp(v, "0") != 0;
}

std::string uuid4() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    uint8_t b[16];
    for (int i = 0; i < 16; i += 8) {
        const uint64_t r = rng();
        std::memcpy(b + i, &r, 8);
    }
    b[6] = uint8_t((b[6] & 0x0F) | 0x40);
    b[8] = uint8_t((b[8] & 0x3F) | 0x80);
    static const char* hex = "0123456789abcdef";
    std::string s;
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) s += '-';
        s += hex[b[i] >> 4];
        s += hex[b[i] & 15];
    }
    return s;
}

std::string nextCv() {
    static std::atomic<uint64_t> counter{0};
    return "0." + std::to_string(++counter);
}

std::string incrementCv(const std::string& cv) {
    if (cv.empty()) return nextCv();
    const auto dot = cv.rfind('.');
    if (dot != std::string::npos) {
        try {
            const long long last = std::stoll(cv.substr(dot + 1));
            return cv.substr(0, dot + 1) + std::to_string(last + 1);
        } catch (...) {}
    }
    return cv + ".1";
}

std::string message(const std::string& target, const json& content) {
    return json{{"type", "Message"}, {"content", content.dump()}, {"id", uuid4()}, {"target", target}, {"cv", nextCv()}}.dump();
}

void logOnce() {
    static std::once_flag once;
    std::call_once(once, [] {
        const bool debug = rtcDebugEnabled();
        rtc::InitLogger(debug ? rtc::LogLevel::Verbose : rtc::LogLevel::Warning, [](rtc::LogLevel level, std::string text) {
            if (level <= rtc::LogLevel::Error) log::warn("xbox-rtc", text);
            else log::info("xbox-rtc", text);
        });
    });
}

std::string withoutCandidates(const std::string& sdp) {
    std::istringstream in(sdp);
    std::string out, line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("a=candidate:", 0) == 0 || line == "a=end-of-candidates") continue;
        if (line == "a=group:LS 0 1") line = "a=extmap-allow-mixed";
        if (line.rfind("c=IN ", 0) == 0) line = "c=IN IP4 0.0.0.0";
        if (line.rfind("m=audio ", 0) == 0 || line.rfind("m=video ", 0) == 0 || line.rfind("m=application ", 0) == 0) {
            const auto sp1 = line.find(' ');
            const auto sp2 = line.find(' ', sp1 + 1);
            if (sp1 != std::string::npos && sp2 != std::string::npos) {
                line = line.substr(0, sp1 + 1) + "9" + line.substr(sp2);
            }
        }
        out += line;
        out += "\r\n";
    }
    return out;
}

} // namespace

WebRtcSession::WebRtcSession() { logOnce(); }

WebRtcSession::~WebRtcSession() { close(); }

double WebRtcSession::nowMs() const {
    return std::chrono::duration<double, std::milli>(Clock::now() - origin_).count();
}

std::string WebRtcSession::describeCodecs(const std::string& sdp) {
    std::istringstream in(sdp);
    std::string out, line;
    while (std::getline(in, line)) {
        if (line.rfind("a=rtpmap:", 0) == 0 || line.rfind("a=fmtp:", 0) == 0 || line.rfind("m=", 0) == 0 ||
            line.rfind("a=ssrc", 0) == 0 || line.rfind("a=rtcp-fb:", 0) == 0 || line.rfind("a=imageattr", 0) == 0 ||
            line.rfind("a=extmap:", 0) == 0) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            out += line + "\n";
        }
    }
    return out;
}

bool WebRtcSession::start(Signaling& signaling, std::string* error, std::chrono::milliseconds timeout) {
    const auto fail = [&](const std::string& why) {
        if (error) *error = why;
        log::warn("xbox", "webrtc start failed: " + why);
        return false;
    };
    rtc::Configuration config;
    config.disableAutoNegotiation = true;
    config.maxMessageSize = 256 * 1024;
    if (!bindAddress_.empty()) config.bindAddress = bindAddress_;
    pc_ = std::make_shared<rtc::PeerConnection>(config);

    pc_->onStateChange([this, gate = gate_](rtc::PeerConnection::State state) {
        std::lock_guard callbackLock(gate->mutex);
        if (!gate->open) return;
        log::info("xbox", std::string("peer connection state ") + std::to_string(int(state)));
        if (state == rtc::PeerConnection::State::Connected) connected_ = true;
        if (state == rtc::PeerConnection::State::Failed || state == rtc::PeerConnection::State::Closed ||
            state == rtc::PeerConnection::State::Disconnected) {
            const bool wasConnected = connected_.exchange(false);
            failed_ = true;
            if (wasConnected && !closed_ && callbacks_.ended) callbacks_.ended("connection lost");
        }
        changed_.notify_all();
    });
    pc_->onGatheringStateChange([this, gate = gate_](rtc::PeerConnection::GatheringState) {
        std::lock_guard lock(gate->mutex);
        if (gate->open) changed_.notify_all();
    });
    pc_->onIceStateChange([](rtc::PeerConnection::IceState state) {
        log::info("xbox", "ICE state " + std::to_string(int(state)));
    });

    rtc::Description::Audio audio("0", rtc::Description::Direction::SendRecv);
    audio.addOpusCodec(111, std::string("minptime=10;useinbandfec=1;stereo=1"));
    audio.addExtMap(rtc::Description::Entry::ExtMap(1, "urn:ietf:params:rtp-hdrext:ssrc-audio-level"));
    audio.addExtMap(rtc::Description::Entry::ExtMap(2, "http://www.webrtc.org/experiments/rtp-hdrext/abs-send-time"));
    audio.addExtMap(rtc::Description::Entry::ExtMap(4, "urn:ietf:params:rtp-hdrext:sdes:mid"));
    audio_ = pc_->addTrack(audio);

    rtc::Description::Video video("1", rtc::Description::Direction::RecvOnly);
    video.addH264Codec(102, std::string("level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=4d002a"));
    video.addRtxCodec(103, 102, 90000);
    video.addH264Codec(104, std::string("level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e02a"));
    video.addRtxCodec(105, 104, 90000);
    video.addH264Codec(106, std::string("level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42002a"));
    video.addRtxCodec(107, 106, 90000);
    video.addH264Codec(108, std::string("level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=4d001f"));
    video.addRtxCodec(109, 108, 90000);
    video.addH264Codec(112, std::string("level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42001f"));
    video.addRtxCodec(113, 112, 90000);
    video.addExtMap(rtc::Description::Entry::ExtMap(2, "http://www.webrtc.org/experiments/rtp-hdrext/abs-send-time"));
    video.addExtMap(rtc::Description::Entry::ExtMap(3, "http://www.ietf.org/id/draft-holmer-rmcat-transport-wide-cc-extensions-01"));
    video.addExtMap(rtc::Description::Entry::ExtMap(4, "urn:ietf:params:rtp-hdrext:sdes:mid"));
    video.addExtMap(rtc::Description::Entry::ExtMap(5, "http://www.webrtc.org/experiments/rtp-hdrext/playout-delay"));
    video.addExtMap(rtc::Description::Entry::ExtMap(6, "http://www.webrtc.org/experiments/rtp-hdrext/video-content-type"));
    video.addExtMap(rtc::Description::Entry::ExtMap(7, "http://www.webrtc.org/experiments/rtp-hdrext/video-timing"));
    video.addExtMap(rtc::Description::Entry::ExtMap(8, "http://www.webrtc.org/experiments/rtp-hdrext/color-space"));
    video.addExtMap(rtc::Description::Entry::ExtMap(13, "urn:3gpp:video-orientation"));
    video.addExtMap(rtc::Description::Entry::ExtMap(14, "urn:ietf:params:rtp-hdrext:toffset"));
    video_ = pc_->addTrack(video);

    auto depacketizer = std::make_shared<rtc::H264RtpDepacketizer>(rtc::NalUnit::Separator::LongStartSequence);
    video_->setMediaHandler(depacketizer);
    video_->chainMediaHandler(std::make_shared<rtc::RtcpReceivingSession>());
    video_->onFrame([this, gate = gate_](rtc::binary data, rtc::FrameInfo info) {
        std::lock_guard callbackLock(gate->mutex);
        if (!gate->open) return;
        ++videoUnits_;
        videoBytes_ += data.size();
        if (!callbacks_.video) return;
        std::vector<uint8_t> unit(data.size());
        std::memcpy(unit.data(), data.data(), data.size());
        callbacks_.video(std::move(unit), info.timestamp, host100ns());
    });
    audio_->setMediaHandler(std::make_shared<rtc::OpusRtpDepacketizer>());
    audio_->chainMediaHandler(std::make_shared<rtc::RtcpReceivingSession>());
    audio_->onFrame([this, gate = gate_](rtc::binary data, rtc::FrameInfo info) {
        std::lock_guard callbackLock(gate->mutex);
        if (!gate->open) return;
        ++audioPackets_;
        if (callbacks_.audio) callbacks_.audio(reinterpret_cast<const uint8_t*>(data.data()), data.size(), info.timestamp);
    });

    const auto channel = [&](const char* label, const char* protocol) {
        rtc::DataChannelInit init;
        init.protocol = protocol;
        return pc_->createDataChannel(label, init);
    };
    input_ = channel("input", "1.0");
    chat_ = channel("chat", "chatV1");
    control_ = channel("control", "controlV1");
    message_ = channel("message", "messageV1");

    const auto maybeHandshake = [this, gate = gate_] {
        std::lock_guard callbackLock(gate->mutex);
        if (!gate->open) return;
        if (!message_ || !control_ || !input_) return;
        if (!message_->isOpen() || !control_->isOpen() || !input_->isOpen()) return;
        if (handshakeSent_.exchange(true)) return;
        log::info("xbox", "data channels open; sending handshake");
        sendMessageJson(json{{"type", "Handshake"}, {"version", "messageV1"}, {"id", uuid4()}, {"cv", nextCv()}}.dump());
    };
    for (const auto& dc : {input_, control_, message_}) dc->onOpen(maybeHandshake);
    message_->onMessage([this, gate = gate_](rtc::message_variant data) {
        std::lock_guard callbackLock(gate->mutex);
        if (!gate->open) return;
        if (const auto* text = std::get_if<std::string>(&data)) onMessageChannel(*text);
        else if (const auto* bin = std::get_if<rtc::binary>(&data))
            onMessageChannel(std::string(reinterpret_cast<const char*>(bin->data()), bin->size()));
    });
    input_->onMessage([this, gate = gate_](rtc::message_variant data) {
        std::lock_guard callbackLock(gate->mutex);
        if (!gate->open) return;
        if (const auto* bin = std::get_if<rtc::binary>(&data)) onInputChannel(reinterpret_cast<const uint8_t*>(bin->data()), bin->size());
    });
    control_->onMessage([](rtc::message_variant data) {
        if (const auto* text = std::get_if<std::string>(&data)) log::info("xbox-control", *text);
        else if (const auto* bin = std::get_if<rtc::binary>(&data))
            log::info("xbox-control", std::string(reinterpret_cast<const char*>(bin->data()), bin->size()));
    });

    pc_->setLocalDescription(rtc::Description::Type::Offer);
    {
        std::unique_lock lock(mutex_);
        changed_.wait_for(lock, std::chrono::seconds(5), [&] { return pc_->gatheringState() == rtc::PeerConnection::GatheringState::Complete; });
    }
    const auto local = pc_->localDescription();
    if (!local) return fail("no local description");
    const std::string offer = withoutCandidates(std::string(*local));
    std::vector<IceCandidate> candidates;
    for (const auto& c : local->candidates()) {
        std::string text = c.candidate();
        if (text.rfind("a=", 0) == 0) text = text.substr(2);
        candidates.push_back({text, c.mid(), c.mid() == "0" ? 0 : (c.mid() == "1" ? 1 : 2)});
        if (rtcDebugEnabled()) log::info("xbox", "local candidate [" + text + "] mid " + c.mid());
    }
    log::info("xbox", "offer codecs:\n" + describeCodecs(offer));

    std::string answer;
    try {
        answer = signaling.exchangeSdp(offer);
    } catch (const std::exception& e) {
        return fail(std::string("SDP exchange: ") + e.what());
    }
    log::info("xbox", "answer codecs:\n" + describeCodecs(answer));
    try {
        pc_->setRemoteDescription(rtc::Description(answer, rtc::Description::Type::Answer));
    } catch (const std::exception& e) {
        return fail(std::string("the console's answer was not accepted: ") + e.what());
    }
    std::vector<IceCandidate> remote;
    try {
        remote = signaling.exchangeIce(candidates);
    } catch (const std::exception& e) {
        return fail(std::string("ICE exchange: ") + e.what());
    }
    int added = 0;
    for (const auto& c : remote) {
        std::string text = c.candidate;
        if (text.rfind("a=", 0) == 0) text = text.substr(2);
        while (!text.empty() && text.back() == ' ') text.pop_back();
        if (rtcDebugEnabled()) log::info("xbox", "remote candidate [" + text + "] mid " + c.sdpMid);
        try {
            pc_->addRemoteCandidate(rtc::Candidate(text, c.sdpMid.empty() ? "0" : c.sdpMid));
            ++added;
        } catch (const std::exception& e) {
            log::warn("xbox", std::string("remote candidate ignored: ") + e.what() + " [" + text + "]");
        }
    }
    log::info("xbox", "local candidates " + std::to_string(candidates.size()) + ", remote " + std::to_string(added));
    if (added == 0) return fail("the console sent no usable network candidates");

    std::unique_lock lock(mutex_);
    if (!changed_.wait_for(lock, timeout, [&] { return connected_.load() || failed_.load(); }) || !connected_)
        return fail(failed_ ? "the connection to the console failed (network or firewall)" : "timed out connecting to the console");
    return true;
}

bool WebRtcSession::waitReady(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, timeout, [&] { return handshakeDone_.load() || failed_.load(); }) && handshakeDone_;
}

void WebRtcSession::sendFailure(const std::exception& error) {
    if (!sendErrorLogged_) {
        sendErrorLogged_ = true;
        log::warn("xbox", std::string("transport send stopped: ") + error.what());
    }
}

bool WebRtcSession::sendBinary(const std::shared_ptr<rtc::DataChannel>& channel, const uint8_t* data, size_t size) {
    if (closed_ || !channel || !channel->isOpen()) return false;
    try {
        channel->send(reinterpret_cast<const std::byte*>(data), size);
        return true;
    } catch (const std::exception& error) {
        sendFailure(error);
        return false;
    }
}

bool WebRtcSession::sendMessageJson(const std::string& text) {
    return sendBinary(message_, reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

bool WebRtcSession::sendClientConfig() {
    const auto ext = pushStreamExtent(streamSize_);
    const uint32_t w = (streamSize_ == PushStreamSize::Auto) ? 2560u : ext.width;
    const uint32_t h = (streamSize_ == PushStreamSize::Auto) ? 1440u : ext.height;
    bool sent = true;
    sent &= sendMessageJson(message("/streaming/systemUi/configuration", {{"version", {0, 2, 0}}, {"systemUis", {10, 19, 31, 27, 32, -44, 40, 41, -43}}}));
    sent &= sendMessageJson(message("/streaming/properties/clientappinstallidchanged", {{"clientAppInstallId", "c97d7ee0-73b2-4239-bf1d-9d805a338429"}}));
    sent &= sendMessageJson(message("/streaming/characteristics/orientationchanged", {{"orientation", 0}}));
    sent &= sendMessageJson(message("/streaming/characteristics/touchinputenabledchanged", {{"touchInputEnabled", false}}));
    sent &= sendMessageJson(message("/streaming/characteristics/clientdevicecapabilities", json::object()));
    sent &= sendMessageJson(message("/streaming/characteristics/dimensionschanged", {
        {"horizontal", w}, {"vertical", h}, {"preferredWidth", w}, {"preferredHeight", h},
        {"safeAreaLeft", 0}, {"safeAreaTop", 0}, {"safeAreaRight", w}, {"safeAreaBottom", h}, {"supportsCustomResolution", true}}));
    return sent;
}

void WebRtcSession::onMessageChannel(const std::string& text) {
    json j;
    try { j = json::parse(text); } catch (const json::exception&) { log::warn("xbox", "message channel: not JSON"); return; }
    try {
        const std::string type = j.value("type", "");
        if (type == "HandshakeAck") {
            log::info("xbox", "handshake acknowledged");
            const auto sendControl = [this](const std::string& s) {
                return sendBinary(control_, reinterpret_cast<const uint8_t*>(s.data()), s.size());
            };
            bool initialized = sendControl(json{{"message", "authorizationRequest"}, {"accessKey", "4BDB3609-C1F1-4195-9B37-FEFF45DA8B8E"}}.dump());
            // PushFPS 4.6.1 PushPadRegistration: announce "removed" first, then "added" 500 ms later via sendPadAddIfDue()
            // so the console never races registration and drops controller input.
            const bool removed = sendControl(json{{"message", "gamepadChanged"}, {"gamepadIndex", 0}, {"wasAdded", false}}.dump());
            initialized &= removed;
            if (removed) {
                std::lock_guard lock(gate_->mutex);
                padRegistration_.removed(std::chrono::steady_clock::now());
            }
            if (input_ && input_->isOpen()) {
                const auto report = clientMetadataReport(0, nowMs(), 0);
                initialized &= sendBinary(input_, report.data(), report.size());
            }
            initialized &= sendClientConfig();
            handshakeDone_ = initialized;
            changed_.notify_all();
            return;
        }
        if (type == "TransactionStart" || type == "Message") {
            const std::string target = j.value("target", "");
            const std::string id = j.value("id", "");
            const std::string cv = incrementCv(j.value("cv", ""));
            log::info("xbox-message", type + " " + target + " " + j.value("content", std::string()).substr(0, 300));
            if (target == "/streaming/sessionLifetimeManagement/serverInitiatedDisconnect") {
                sendMessageJson(json{{"type", "TransactionComplete"}, {"content", "\"\""}, {"id", id}, {"cv", cv}}.dump());
                const auto content = json::parse(j.value("content", std::string()), nullptr, false);
                const std::string reason = content.is_object() && content.contains("reason") && content["reason"].is_string()
                    ? content["reason"].get<std::string>() : "unknown server disconnect";
                if (callbacks_.ended) callbacks_.ended(reason);
            } else if (target == "/streaming/systemUi/messages/ShowMessageDialog") {
                sendMessageJson(json{{"type", "TransactionComplete"}, {"content", json{{"Result", 0}}.dump()}, {"id", id}, {"cv", cv}}.dump());
            } else if (target.rfind("/streaming/touchcontrols", 0) == 0) {
                if (type == "TransactionStart") {
                    sendMessageJson(json{{"type", "ReceiverCancel"}, {"id", id}, {"cv", cv}}.dump());
                }
            } else if (type == "TransactionStart") {
                sendMessageJson(json{{"type", "TransactionComplete"}, {"content", "\"\""}, {"id", id}, {"cv", cv}}.dump());
            }
            return;
        }
        log::info("xbox-message", "unhandled " + type + " " + text.substr(0, 200));
    } catch (const json::exception&) {
        log::warn("xbox", "message channel: invalid field type");
    }
}

void WebRtcSession::onInputChannel(const uint8_t* data, size_t size) {
    if (size < 2) return;
    if (auto v = parseVibration(data, size)) {
        if (callbacks_.vibration) callbacks_.vibration(*v);
        return;
    }
    uint32_t w = 0, h = 0;
    if (parseServerMetadata(data, size, &w, &h)) {
        log::info("xbox", "server video " + std::to_string(w) + "x" + std::to_string(h));
        if (callbacks_.serverVideoSize) callbacks_.serverVideoSize(w, h);
    }
}

void WebRtcSession::sendPadAddIfDue() {
    if (closed_ || !padRegistration_.addDue(std::chrono::steady_clock::now())) return;
    const std::string added = json{{"message", "gamepadChanged"}, {"gamepadIndex", 0}, {"wasAdded", true}}.dump();
    if (sendBinary(control_, reinterpret_cast<const uint8_t*>(added.data()), added.size())) {
        log::info("xbox", "controller announced to the console (pad 0 added)");
    } else {
        log::warn("xbox", "pad 0 added could not be sent on the control channel");
    }
}

void WebRtcSession::sendGamepad(const GamepadFrame& frame) {
    std::lock_guard lock(gate_->mutex);
    if (!gate_->open || !handshakeDone_) return;
    sendPadAddIfDue();
    const auto report = gamepadReport(++inputSequence_, nowMs(), {frame});
    sendBinary(input_, report.data(), report.size());
}

void WebRtcSession::videoPresented(uint32_t rtp, int64_t arrival, int64_t submitted, int64_t decoded, int64_t presented) {
    std::lock_guard lock(gate_->mutex);
    if (!gate_->open || !handshakeDone_) return;
    sendPadAddIfDue();
    if (feedbackSent_ && rtp == lastFeedbackRtp_) return;
    const auto origin = std::chrono::duration_cast<std::chrono::nanoseconds>(origin_.time_since_epoch()).count() / 100;
    const auto ms = [origin](int64_t stamp) { return uint32_t(uint64_t(std::max<int64_t>(0, stamp - origin) / 10000)); };
    const auto report = videoFeedbackReport(++inputSequence_, nowMs(), {rtp, ms(arrival), ms(submitted), ms(decoded), ms(presented)});
    if (sendBinary(input_, report.data(), report.size())) {
        if (!feedbackSent_) log::info("xbox", "video presentation feedback started");
        feedbackSent_ = true;
        lastFeedbackRtp_ = rtp;
    }
}

void WebRtcSession::requestKeyframe() {
    std::lock_guard lock(gate_->mutex);
    if (!gate_->open || closed_) return;
    ++keyframeRequests_;
    try {
        if (video_) {
            video_->requestKeyframe();
            video_->requestBitrate(20000000);
        }
    } catch (const std::exception& error) { sendFailure(error); }
    if (handshakeDone_) {
        const std::string s = json{{"message", "videoKeyframeRequested"}, {"ifrRequested", true}}.dump();
        sendBinary(control_, reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }
}

void WebRtcSession::close() {
    if (closed_.exchange(true)) return;
    {
        std::lock_guard lock(gate_->mutex);
        gate_->open = false;
        handshakeDone_ = false;
        connected_ = false;
        padRegistration_.clear();
    }
    for (const auto& dc : {chat_, control_, input_, message_}) if (dc) dc->resetCallbacks();
    if (audio_) audio_->resetCallbacks();
    if (video_) video_->resetCallbacks();
    if (pc_) pc_->resetCallbacks();
    if (pc_) {
        try { pc_->close(); } catch (...) {}
    }
    changed_.notify_all();
    chat_.reset(); control_.reset(); input_.reset(); message_.reset();
    audio_.reset(); video_.reset();
    pc_.reset();
}

WebRtcStats WebRtcSession::stats() const {
    std::lock_guard lock(gate_->mutex);
    WebRtcStats s;
    s.videoUnits = videoUnits_.load();
    s.audioPackets = audioPackets_.load();
    s.keyframeRequests = keyframeRequests_.load();
    s.videoBytes = videoBytes_.load();
    s.handshakeDone = handshakeDone_.load();
    if (const auto pc = gate_->open ? pc_ : nullptr) {
        s.bytesReceived = pc->bytesReceived();
        if (const auto rtt = pc->rtt()) s.rttMs = double(rtt->count());
    }
    return s;
}

} // namespace veyra::xbox
