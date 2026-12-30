// SPDX-License-Identifier: GPL-3.0-or-later
import AppKit
import Combine
import MetalKit
import SwiftUI
import simd

// MARK: - PushFPS Theme

enum PushTheme {
    static let bg = Color(red: 0.067, green: 0.075, blue: 0.094)
    static let card = Color(red: 0.106, green: 0.118, blue: 0.145)
    static let cardAlt = Color(red: 0.137, green: 0.153, blue: 0.188)
    static let stroke = Color.white.opacity(0.09)
    static let accent = Color(red: 0.537, green: 0.961, blue: 0.165) // #89F52A
    static let accentDark = Color(red: 0.051, green: 0.102, blue: 0.016)
    static let warn = Color(red: 0.98, green: 0.75, blue: 0.22)
    static let err = Color(red: 0.96, green: 0.34, blue: 0.34)
    static let text1 = Color.white
    static let text2 = Color.white.opacity(0.74)
    static let text3 = Color.white.opacity(0.50)
}

// MARK: - Game Presets (ported directly from qml/Veyra/PushGamePresets.js)

struct GamePreset: Identifiable, Hashable {
    let id: String
    let name: String
    let subtitle: String
    let featherPx: Float
    let boxes: [SIMD4<Float>] // (left, top, right, bottom) normalized 0..1

    static let all: [GamePreset] = [
        GamePreset(
            id: "gta6",
            name: "GTA VI · 2K (60/120 FPS)",
            subtitle: "2560×1440 · 60 FPS (2×) por defecto · 120 FPS (4×) para retransmitir · Protección de HUD",
            featherPx: 6,
            boxes: [
                SIMD4<Float>(0.012, 0.72, 0.19, 0.97),
                SIMD4<Float>(0.80, 0.02, 0.99, 0.14),
                SIMD4<Float>(0.012, 0.02, 0.20, 0.10)
            ]
        ),
        GamePreset(
            id: "open-world-bl",
            name: "Mundo abierto · minimapa abajo-izq",
            subtitle: "Protege el minimapa en la esquina inferior izquierda",
            featherPx: 6,
            boxes: [SIMD4<Float>(0.012, 0.72, 0.20, 0.97)]
        ),
        GamePreset(
            id: "open-world-tr",
            name: "Mundo abierto · minimapa arriba-der",
            subtitle: "Protege minimapa o brújula arriba a la derecha",
            featherPx: 6,
            boxes: [SIMD4<Float>(0.80, 0.025, 0.985, 0.30)]
        ),
        GamePreset(
            id: "action-corners",
            name: "Acción · HUD esquinas inferiores",
            subtitle: "Salud abajo-izq, arma y munición abajo-der",
            featherPx: 6,
            boxes: [
                SIMD4<Float>(0.012, 0.80, 0.30, 0.98),
                SIMD4<Float>(0.70, 0.80, 0.988, 0.98)
            ]
        ),
        GamePreset(
            id: "racing",
            name: "Carreras · velocímetro abajo-der",
            subtitle: "Velocímetro, marchas y minimapa abajo a la derecha",
            featherPx: 6,
            boxes: [SIMD4<Float>(0.72, 0.68, 0.99, 0.98)]
        ),
        GamePreset(
            id: "shooter",
            name: "Shooter · 4 esquinas",
            subtitle: "Protege elementos HUD pequeños en las cuatro esquinas",
            featherPx: 4,
            boxes: [
                SIMD4<Float>(0.01, 0.02, 0.20, 0.16),
                SIMD4<Float>(0.80, 0.02, 0.99, 0.16),
                SIMD4<Float>(0.01, 0.84, 0.24, 0.98),
                SIMD4<Float>(0.76, 0.84, 0.99, 0.98)
            ]
        ),
        GamePreset(
            id: "cinematic",
            name: "Cinemático · sin cajas HUD",
            subtitle: "Toda la imagen recibe generación de cuadros",
            featherPx: 6,
            boxes: []
        )
    ]

    static func byId(_ id: String) -> GamePreset {
        all.first(where: { $0.id == id }) ?? all[0]
    }
}

// MARK: - Benchmark Suite Models

struct BenchmarkProfile: Identifiable, Hashable {
    let id: String
    let name: String
    let inputLabel: String
    let outputLabel: String
    let targetMode: Int          // 0=Off, 1=60 FPS
    let fgBackend: Int           // 0=Metal Optical, 1=PushFlow IA (RIFE ANE)
    let quality: Int             // 0=Fast 16x16, 1=Ultra 8x8
    let hdmiCaptureMode: Int     // 0=1080p 30Hz, 1=2K 30Hz
    let upscaleMode: Int         // 0=1080p, 1=2K, 2=4K
    let directPresent: Bool
}

struct BenchmarkResult: Identifiable {
    let id = UUID()
    let profile: BenchmarkProfile
    let inputWidth: Int
    let inputHeight: Int
    let avgSigHz: Double
    let avgGameFps: Double
    let avgOutFps: Double
    let minOutFps: Double
    let avgEstMs: Double
    let avgLatMs: Double
    let metalFXActive: Bool
    let sampleCount: Int

    var verdictText: String {
        if profile.targetMode == 0 { return "Base 0 ms" }
        if avgOutFps >= 57.0 && minOutFps >= 50.0 { return "Óptimo" }
        if avgOutFps >= 50.0 { return "Aceptable" }
        return "Saturado"
    }

    var verdictColor: Color {
        if profile.targetMode == 0 { return PushTheme.text2 }
        if avgOutFps >= 57.0 && minOutFps >= 50.0 { return PushTheme.accent }
        if avgOutFps >= 50.0 { return PushTheme.warn }
        return PushTheme.err
    }
}

struct SavedUserConfig {
    let targetMode: Int
    let fgBackend: Int
    let quality: Int
    let hdmiCaptureMode: Int
    let upscaleMode: Int
    let directPresent: Bool
    let showStats: Bool
}

// MARK: - ViewModel

final class PushFPSViewModel: ObservableObject {
    let bridge = PushFPSBridge.shared()

    @Published var snapshot: PushFPSSnapshot
    @Published var consoles: [PushFPSXboxConsole] = []
    @Published var selectedConsoleId: String = ""
    @Published var captureDevices: [PushFPSCaptureDevice] = []
    @Published var selectedCaptureId: String = ""

    @Published var signingIn: Bool = false
    @Published var signInCode: String = ""
    @Published var signInUrl: String = "https://www.microsoft.com/link"
    @Published var loadingConsoles: Bool = false
    @Published var bannerError: String = ""
    @Published var bannerInfo: String = ""

    @Published var targetMode: Int
    @Published var upscaleMode: Int
    @Published var hdmiCaptureMode: Int
    @Published var presetId: String
    @Published var hudLock: Bool
    @Published var hudBoxesEnabled: Bool
    @Published var showHudOutline: Bool
    @Published var removeDuplicates: Bool
    @Published var pacingRepair: Bool
    @Published var lowLatency: Bool
    @Published var autoSuppressAwdl: Bool
    @Published var awdlAuthBusy: Bool = false
    @Published var quality: Int
    @Published var fgBackend: Int
    @Published var directPresent: Bool
    @Published var showStats: Bool
    @Published var gamepadEnabled: Bool
    @Published var audioEnabled: Bool
    @Published var audioVolume: Double
    @Published var audioTrimMs: Int
    @Published var fillMode: Int
    @Published var screenMaxHz: Int = 60
    @Published var powerBusy: Bool = false

    // Benchmark suite state
    @Published var benchmarkRunning: Bool = false
    @Published var benchmarkStepIndex: Int = 0
    @Published var benchmarkTotalSteps: Int = 0
    @Published var benchmarkStepName: String = ""
    @Published var benchmarkStepRemainingSec: Int = 30
    @Published var benchmarkStepProgress: Double = 0.0
    @Published var benchmarkWarmingUp: Bool = false
    @Published var benchmarkResults: [BenchmarkResult] = []
    @Published var showBenchmarkDashboard: Bool = false
    @Published var benchmarkSourceLabel: String = ""
    @Published var benchmarkJsonPath: String = ""
    @Published var benchInclude1080p: Bool = true
    @Published var benchInclude2K: Bool = true
    @Published var benchInclude4K: Bool = false
    let metalDeviceName: String = MTLCreateSystemDefaultDevice()?.name ?? "Apple Silicon"

    private var benchQueue: [BenchmarkProfile] = []
    private var benchUseHdmi: Bool = false
    private var benchStepStart: Date = Date()
    private var benchSavedConfig: SavedUserConfig?
    private var benchSigSamples: [Double] = []
    private var benchGameSamples: [Double] = []
    private var benchOutSamples: [Double] = []
    private var benchEstSamples: [Double] = []
    private var benchLatSamples: [Double] = []
    private var benchLastW: Int = 0
    private var benchLastH: Int = 0
    private var benchMetalFXSeen: Bool = false
    private let benchStepDurationSec: Double = 30.0
    private let benchWarmupSec: Double = 4.0

    private var timer: Timer?
    private var focusObservers: [NSObjectProtocol] = []
    private var didAutoConnect = false

    init() {
        let b = PushFPSBridge.shared()
        self.snapshot = b.pollSnapshot()
        self.targetMode = Int(b.targetMode)
        self.upscaleMode = Int(b.upscaleMode)
        self.hdmiCaptureMode = Int(b.hdmiCaptureMode)
        self.presetId = b.presetId
        self.hudLock = b.hudLock
        self.hudBoxesEnabled = b.hudBoxesEnabled
        self.showHudOutline = b.showHudOutline
        self.removeDuplicates = b.removeDuplicates
        self.pacingRepair = b.pacingRepair
        self.lowLatency = b.lowLatency
        self.autoSuppressAwdl = b.autoSuppressAwdl
        self.quality = Int(b.quality)
        self.fgBackend = Int(b.fgBackend)
        self.directPresent = b.directPresent
        self.showStats = b.showStats
        self.gamepadEnabled = b.gamepadEnabled
        self.audioEnabled = b.audioEnabled
        self.audioVolume = Double(b.audioVolume)
        self.audioTrimMs = Int(b.audioTrimMs)
        self.fillMode = Int(b.fillMode)

        applyPresetBoxes(GamePreset.byId(presetId))
        refreshCaptureDevices()
        updateScreenRefreshRate()

        if ProcessInfo.processInfo.environment["PUSHFPS_AUTO_HDMI"] == "1" {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) { [weak self] in
                guard let self, !self.snapshot.running else { return }
                if let ext = self.captureDevices.first(where: { $0.isExternalCapture }) ?? self.captureDevices.first {
                    self.selectedCaptureId = ext.uniqueId
                    self.startSelectedCapture()
                }
            }
        }

        if snapshot.xboxSignedIn {
            refreshConsoles()
        }

        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            guard let self else { return }
            self.snapshot = self.bridge.pollSnapshot()
            self.updateScreenRefreshRate()
            if self.benchmarkRunning {
                self.tickBenchmark()
            }
        }

        let nc = NotificationCenter.default
        focusObservers.append(nc.addObserver(forName: NSApplication.didBecomeActiveNotification, object: nil, queue: .main) { [weak self] _ in
            self?.bridge.setWindowFocused(true)
        })
        focusObservers.append(nc.addObserver(forName: NSApplication.didResignActiveNotification, object: nil, queue: .main) { [weak self] _ in
            self?.bridge.setWindowFocused(false)
        })
    }

    deinit {
        timer?.invalidate()
        for o in focusObservers { NotificationCenter.default.removeObserver(o) }
    }

    func updateScreenRefreshRate() {
        let activeScreen = NSApp.keyWindow?.screen ?? NSApp.windows.first?.screen ?? NSScreen.main
        let hz = Int(activeScreen?.maximumFramesPerSecond ?? 60)
        if hz != screenMaxHz { screenMaxHz = hz }
    }

    var activePreset: GamePreset { GamePreset.byId(presetId) }

    func selectPreset(_ id: String) {
        presetId = id
        bridge.presetId = id
        let preset = GamePreset.byId(id)
        applyPresetBoxes(preset)
        if id == "gta6" {
            // Ensure optimal GTA VI 120 FPS settings
            setHudLock(true)
            setHudBoxesEnabled(true)
            setRemoveDuplicates(true)
        }
        bridge.saveConfig()
    }

    func applyPresetBoxes(_ preset: GamePreset) {
        let zero = SIMD4<Float>(0, 0, 0, 0)
        let b0 = preset.boxes.count > 0 ? preset.boxes[0] : zero
        let b1 = preset.boxes.count > 1 ? preset.boxes[1] : zero
        let b2 = preset.boxes.count > 2 ? preset.boxes[2] : zero
        let b3 = preset.boxes.count > 3 ? preset.boxes[3] : zero
        bridge.applyHudBoxesCount(Int32(preset.boxes.count), box0: b0, box1: b1, box2: b2, box3: b3, featherPx: preset.featherPx)
    }

    func setTargetMode(_ mode: Int) { targetMode = mode; bridge.targetMode = Int32(mode) }
    func setUpscaleMode(_ mode: Int) { upscaleMode = mode; bridge.upscaleMode = Int32(mode) }
    func setHdmiCaptureMode(_ mode: Int) { hdmiCaptureMode = mode; bridge.hdmiCaptureMode = Int32(mode) }
    func setFgBackend(_ mode: Int) { fgBackend = mode; bridge.fgBackend = Int32(mode) }
    func setDirectPresent(_ v: Bool) { directPresent = v; bridge.directPresent = v }
    var upscaleLabel: String {
        switch upscaleMode {
        case 0: return "1080p"
        case 2: return "4K"
        default: return "2K"
        }
    }
    func setHudLock(_ v: Bool) { hudLock = v; bridge.hudLock = v }
    func setHudBoxesEnabled(_ v: Bool) { hudBoxesEnabled = v; bridge.hudBoxesEnabled = v }
    func setShowHudOutline(_ v: Bool) { showHudOutline = v; bridge.showHudOutline = v }
    func setRemoveDuplicates(_ v: Bool) {
        removeDuplicates = v
        bridge.removeDuplicates = v
        pacingRepair = bridge.pacingRepair
    }
    func setPacingRepair(_ v: Bool) {
        pacingRepair = v
        bridge.pacingRepair = v
        removeDuplicates = bridge.removeDuplicates
        lowLatency = bridge.lowLatency
    }
    func setLowLatency(_ v: Bool) {
        lowLatency = v
        bridge.lowLatency = v
        quality = Int(bridge.quality)
        pacingRepair = bridge.pacingRepair
    }
    func setAutoSuppressAwdl(_ v: Bool) {
        autoSuppressAwdl = v
        bridge.autoSuppressAwdl = v
        snapshot = bridge.pollSnapshot()
    }
    func authorizeAutoAwdl() {
        guard !awdlAuthBusy else { return }
        awdlAuthBusy = true
        bannerError = ""
        bridge.authorizeAutoAwdl { [weak self] ok, msg in
            guard let self else { return }
            self.awdlAuthBusy = false
            self.snapshot = self.bridge.pollSnapshot()
            if ok {
                self.bannerInfo = msg
            } else if !msg.isEmpty {
                self.bannerError = msg
            }
        }
    }
    func setQuality(_ q: Int) {
        quality = q
        bridge.quality = Int32(q)
        lowLatency = bridge.lowLatency
    }
    func setShowStats(_ v: Bool) { showStats = v; bridge.showStats = v }
    func setGamepadEnabled(_ v: Bool) { gamepadEnabled = v; bridge.gamepadEnabled = v }
    func setAudioEnabled(_ v: Bool) { audioEnabled = v; bridge.audioEnabled = v }
    func setAudioVolume(_ v: Double) { audioVolume = v; bridge.audioVolume = Float(v) }
    func setAudioTrimMs(_ ms: Int) {
        let clamped = max(-250, min(250, ms))
        audioTrimMs = clamped
        bridge.audioTrimMs = Int32(clamped)
    }
    func setFillMode(_ m: Int) { fillMode = m; bridge.fillMode = Int32(m) }

    // MARK: Xbox Actions

    func beginXboxSignIn() {
        bannerError = ""
        bannerInfo = ""
        signingIn = true
        signInCode = ""
        bridge.beginXboxSignIn(codeHandler: { [weak self] code, uri in
            guard let self else { return }
            self.signInCode = code
            self.signInUrl = uri
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(code, forType: .string)
            self.bannerInfo = "Código copiado al portapapeles. Pegalo en \(uri)"
        }, completion: { [weak self] ok, err in
            guard let self else { return }
            self.signingIn = false
            self.signInCode = ""
            if ok {
                self.bannerInfo = "Cuenta de Xbox conectada correctamente."
                self.snapshot = self.bridge.pollSnapshot()
                self.refreshConsoles()
            } else if let err, !err.isEmpty {
                self.bannerError = err
            }
        })
    }

    func cancelXboxSignIn() {
        bridge.cancelXboxSignIn()
        signingIn = false
        signInCode = ""
    }

    func openSignInPage() {
        if !signInCode.isEmpty {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(signInCode, forType: .string)
        }
        if let url = URL(string: signInUrl) {
            NSWorkspace.shared.open(url)
        }
    }

    func signOutXbox() {
        bridge.signOutXbox()
        consoles = []
        selectedConsoleId = ""
        bannerInfo = "Sesión de Xbox cerrada."
        bannerError = ""
        snapshot = bridge.pollSnapshot()
    }

    func refreshConsoles() {
        loadingConsoles = true
        bannerError = ""
        bridge.refreshXboxConsoles { [weak self] list, err in
            guard let self else { return }
            self.loadingConsoles = false
            self.consoles = list
            if let err, !err.isEmpty {
                self.bannerError = err
            } else if list.isEmpty {
                self.bannerInfo = "No se encontraron consolas Xbox con funciones remotas habilitadas en esta cuenta."
            } else if self.selectedConsoleId.isEmpty || !list.contains(where: { $0.serverId == self.selectedConsoleId }) {
                self.selectedConsoleId = list[0].serverId
            }
            if !list.isEmpty && !self.didAutoConnect && ProcessInfo.processInfo.environment["PUSHFPS_AUTO_CONNECT"] == "1" {
                self.didAutoConnect = true
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                    if !self.snapshot.running {
                        self.connectSelectedConsole()
                    }
                }
            }
        }
    }

    func connectSelectedConsole() {
        guard !selectedConsoleId.isEmpty else { return }
        bannerError = ""
        bannerInfo = ""
        applyPresetBoxes(activePreset)
        bridge.connectXboxServerId(selectedConsoleId)
    }

    func sleepSelectedConsole() {
        let targetId = selectedConsoleId.isEmpty ? (consoles.first?.serverId ?? "") : selectedConsoleId
        guard !targetId.isEmpty else {
            bannerError = "Seleccioná una consola Xbox primero."
            return
        }
        powerBusy = true
        bannerError = ""
        bannerInfo = "Enviando comando de reposo (apagado simple) a tu Xbox…"
        bridge.sleepXboxServerId(targetId) { [weak self] ok, msg in
            guard let self else { return }
            self.powerBusy = false
            if ok {
                self.bannerInfo = msg
                DispatchQueue.main.asyncAfter(deadline: .now() + 4.0) {
                    self.refreshConsoles()
                }
            } else {
                self.bannerError = msg
            }
        }
    }

    func rebootSelectedConsole() {
        let targetId = selectedConsoleId.isEmpty ? (consoles.first?.serverId ?? "") : selectedConsoleId
        guard !targetId.isEmpty else {
            bannerError = "Seleccioná una consola Xbox primero."
            return
        }
        powerBusy = true
        bannerError = ""
        bannerInfo = "Reiniciando tu Xbox (soft reboot) para destrabar el encoder de video…"
        bridge.rebootXboxServerId(targetId) { [weak self] ok, msg in
            guard let self else { return }
            self.powerBusy = false
            if ok {
                self.bannerInfo = msg
                DispatchQueue.main.asyncAfter(deadline: .now() + 15.0) {
                    self.refreshConsoles()
                }
            } else {
                self.bannerError = msg
            }
        }
    }

    func wakeSelectedConsole() {
        let targetId = selectedConsoleId.isEmpty ? (consoles.first?.serverId ?? "") : selectedConsoleId
        guard !targetId.isEmpty else { return }
        powerBusy = true
        bannerError = ""
        bannerInfo = "Despertando tu Xbox…"
        bridge.wakeXboxServerId(targetId) { [weak self] ok, msg in
            guard let self else { return }
            self.powerBusy = false
            if ok {
                self.bannerInfo = msg
                DispatchQueue.main.asyncAfter(deadline: .now() + 3.0) {
                    self.refreshConsoles()
                }
            } else {
                self.bannerError = msg
            }
        }
    }

    func startTestPattern() {
        bannerError = ""
        applyPresetBoxes(activePreset)
        bridge.startTestPattern(false)
    }

    func refreshCaptureDevices() {
        captureDevices = bridge.listCaptureDevices()
        if let ext = captureDevices.first(where: { $0.isExternalCapture }) {
            if selectedCaptureId.isEmpty || !captureDevices.contains(where: { $0.uniqueId == selectedCaptureId && $0.isExternalCapture }) {
                selectedCaptureId = ext.uniqueId
            }
        } else if selectedCaptureId.isEmpty, let first = captureDevices.first {
            selectedCaptureId = first.uniqueId
        }
    }

    func startSelectedCapture() {
        guard !selectedCaptureId.isEmpty else { return }
        bannerError = ""
        applyPresetBoxes(activePreset)
        if !bridge.startCaptureDevice(selectedCaptureId) {
            bannerError = "No se pudo abrir el dispositivo de captura. Verificá los permisos de Cámara en Ajustes del Sistema."
        }
    }

    func stopSession() {
        if benchmarkRunning {
            cancelBenchmark()
            return
        }
        bridge.stopAll()
    }

    // MARK: - Automated Multi-Mode Hardware Benchmark (30s per mode)

    var benchmarkPlannedCount: Int {
        buildBenchmarkProfiles().count
    }

    private func buildBenchmarkProfiles() -> [BenchmarkProfile] {
        let hasExternal = captureDevices.contains(where: { $0.isExternalCapture })
        let hasRife = snapshot.pushFlowAvailable
        let inc1080 = benchInclude1080p
        let inc2K = benchInclude2K
        let inc4K = benchInclude4K
        var list: [BenchmarkProfile] = []

        if hasExternal {
            // Base Directo (sin filtros, sin interpolación, sin MetalFX)
            if inc1080 {
                list.append(BenchmarkProfile(id: "base_1080p30", name: "Base Directo · 1080p 30Hz (sin filtros)", inputLabel: "HDMI 1080p 30Hz", outputLabel: "Nativo 1080p", targetMode: 0, fgBackend: 0, quality: 0, hdmiCaptureMode: 0, upscaleMode: 0, directPresent: false))
                list.append(BenchmarkProfile(id: "base_1080p60", name: "Base Directo · 1080p 60Hz (sin filtros)", inputLabel: "HDMI 1080p 60Hz", outputLabel: "Nativo 1080p", targetMode: 0, fgBackend: 0, quality: 0, hdmiCaptureMode: 2, upscaleMode: 0, directPresent: false))
            }
            if inc2K {
                list.append(BenchmarkProfile(id: "base_2k30", name: "Base Directo · 2K 30Hz (sin filtros)", inputLabel: "HDMI 2K 30Hz", outputLabel: "Nativo 2K", targetMode: 0, fgBackend: 0, quality: 0, hdmiCaptureMode: 1, upscaleMode: 1, directPresent: false))
                list.append(BenchmarkProfile(id: "base_2k60", name: "Base Directo · 2K 60Hz (sin filtros)", inputLabel: "HDMI 2K 60Hz", outputLabel: "Nativo 2K", targetMode: 0, fgBackend: 0, quality: 0, hdmiCaptureMode: 3, upscaleMode: 1, directPresent: false))
            }

            // 1080p output · all Hz & filters
            if inc1080 {
                list.append(BenchmarkProfile(id: "metal16_1080p30_1080", name: "Metal 16×16 · 1080p 30Hz → 1080p · 60 FPS", inputLabel: "HDMI 1080p 30Hz", outputLabel: "1080p", targetMode: 1, fgBackend: 0, quality: 0, hdmiCaptureMode: 0, upscaleMode: 0, directPresent: false))
                list.append(BenchmarkProfile(id: "metal8_1080p30_1080", name: "Metal 8×8 Ultra · 1080p 30Hz → 1080p · 60 FPS", inputLabel: "HDMI 1080p 30Hz", outputLabel: "1080p", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 0, upscaleMode: 0, directPresent: false))
                list.append(BenchmarkProfile(id: "metal8_1080p30_1080_vsyncoff", name: "Metal 8×8 Ultra · 1080p 30Hz → 1080p · VSync Off", inputLabel: "HDMI 1080p 30Hz", outputLabel: "1080p VSync Off", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 0, upscaleMode: 0, directPresent: true))
                list.append(BenchmarkProfile(id: "metal8_1080p60_1080", name: "Metal 8×8 Ultra · 1080p 60Hz → 1080p · 60 FPS", inputLabel: "HDMI 1080p 60Hz", outputLabel: "1080p", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 2, upscaleMode: 0, directPresent: false))
                if hasRife {
                    list.append(BenchmarkProfile(id: "rife_1080p30_1080", name: "PushFlow IA (RIFE ANE) · 1080p 30Hz → 1080p", inputLabel: "HDMI 1080p 30Hz", outputLabel: "1080p", targetMode: 1, fgBackend: 1, quality: 1, hdmiCaptureMode: 0, upscaleMode: 0, directPresent: false))
                }
            }

            // 2K output · all Hz & filters (including 2K 30Hz -> 2K 60 FPS!)
            if inc2K {
                list.append(BenchmarkProfile(id: "metal16_2k30_2k", name: "Metal 16×16 · 2K 30Hz → 2K · 60 FPS", inputLabel: "HDMI 2K 30Hz", outputLabel: "2K Nativo", targetMode: 1, fgBackend: 0, quality: 0, hdmiCaptureMode: 1, upscaleMode: 1, directPresent: false))
                list.append(BenchmarkProfile(id: "metal8_2k30_2k", name: "Metal 8×8 Ultra · 2K 30Hz → 2K · 60 FPS", inputLabel: "HDMI 2K 30Hz", outputLabel: "2K Nativo", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 1, upscaleMode: 1, directPresent: false))
                list.append(BenchmarkProfile(id: "metal8_2k30_2k_vsyncoff", name: "Metal 8×8 Ultra · 2K 30Hz → 2K · VSync Off", inputLabel: "HDMI 2K 30Hz", outputLabel: "2K VSync Off", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 1, upscaleMode: 1, directPresent: true))
                list.append(BenchmarkProfile(id: "metal8_2k60_2k", name: "Metal 8×8 Ultra · 2K 60Hz → 2K · 60 FPS", inputLabel: "HDMI 2K 60Hz", outputLabel: "2K Nativo", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 3, upscaleMode: 1, directPresent: false))
                if hasRife {
                    list.append(BenchmarkProfile(id: "rife_2k30_2k", name: "PushFlow IA (RIFE ANE) · 2K 30Hz → 2K · 60 FPS", inputLabel: "HDMI 2K 30Hz", outputLabel: "2K Nativo", targetMode: 1, fgBackend: 1, quality: 1, hdmiCaptureMode: 1, upscaleMode: 1, directPresent: false))
                }
                if inc1080 {
                    list.append(BenchmarkProfile(id: "metal16_1080_2k", name: "Metal 16×16 · 1080p 30Hz → 2K · 60 FPS", inputLabel: "HDMI 1080p 30Hz", outputLabel: "2K MetalFX", targetMode: 1, fgBackend: 0, quality: 0, hdmiCaptureMode: 0, upscaleMode: 1, directPresent: false))
                    list.append(BenchmarkProfile(id: "metal8_1080_2k", name: "Metal 8×8 Ultra · 1080p 30Hz → 2K · 60 FPS", inputLabel: "HDMI 1080p 30Hz", outputLabel: "2K MetalFX", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 0, upscaleMode: 1, directPresent: false))
                }
            }

            // 4K output (optional)
            if inc4K {
                list.append(BenchmarkProfile(id: "metal16_1080_4k", name: "Metal 16×16 · 1080p 30Hz → 4K · 60 FPS", inputLabel: "HDMI 1080p 30Hz", outputLabel: "4K MetalFX", targetMode: 1, fgBackend: 0, quality: 0, hdmiCaptureMode: 0, upscaleMode: 2, directPresent: false))
                list.append(BenchmarkProfile(id: "metal8_1080_4k", name: "Metal 8×8 Ultra · 1080p 30Hz → 4K · 60 FPS", inputLabel: "HDMI 1080p 30Hz", outputLabel: "4K MetalFX", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 0, upscaleMode: 2, directPresent: false))
                list.append(BenchmarkProfile(id: "metal8_1080p60_4k", name: "Metal 8×8 Ultra · 1080p 60Hz → 4K · 60 FPS", inputLabel: "HDMI 1080p 60Hz", outputLabel: "4K MetalFX", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 2, upscaleMode: 2, directPresent: false))
                list.append(BenchmarkProfile(id: "metal8_2k_4k", name: "Metal 8×8 Ultra · 2K 30Hz → 4K · 60 FPS", inputLabel: "HDMI 2K 30Hz", outputLabel: "4K MetalFX", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 1, upscaleMode: 2, directPresent: false))
                list.append(BenchmarkProfile(id: "metal8_2k_4k_vsyncoff", name: "Metal 8×8 Ultra · 2K 30Hz → 4K · VSync Off", inputLabel: "HDMI 2K 30Hz", outputLabel: "4K VSync Off", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 1, upscaleMode: 2, directPresent: true))
                if hasRife {
                    list.append(BenchmarkProfile(id: "rife_1080_4k", name: "PushFlow IA (RIFE ANE) · 1080p 30Hz → 4K", inputLabel: "HDMI 1080p 30Hz", outputLabel: "4K MetalFX", targetMode: 1, fgBackend: 1, quality: 1, hdmiCaptureMode: 0, upscaleMode: 2, directPresent: false))
                    list.append(BenchmarkProfile(id: "rife_2k_4k", name: "PushFlow IA (RIFE ANE) · 2K 30Hz → 4K", inputLabel: "HDMI 2K 30Hz", outputLabel: "4K MetalFX", targetMode: 1, fgBackend: 1, quality: 1, hdmiCaptureMode: 1, upscaleMode: 2, directPresent: false))
                }
            }
        } else {
            list.append(BenchmarkProfile(id: "test_direct_raw", name: "Base Directo · Test 720p (sin filtros)", inputLabel: "Test 720p 30Hz", outputLabel: "Nativo", targetMode: 0, fgBackend: 0, quality: 0, hdmiCaptureMode: 0, upscaleMode: 0, directPresent: false))
            if inc1080 {
                list.append(BenchmarkProfile(id: "test_metal16_1080", name: "Metal 16×16 · Test → 1080p · 60 FPS", inputLabel: "Test 720p 30Hz", outputLabel: "1080p MetalFX", targetMode: 1, fgBackend: 0, quality: 0, hdmiCaptureMode: 0, upscaleMode: 0, directPresent: false))
                list.append(BenchmarkProfile(id: "test_metal8_1080", name: "Metal 8×8 Ultra · Test → 1080p · 60 FPS", inputLabel: "Test 720p 30Hz", outputLabel: "1080p MetalFX", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 0, upscaleMode: 0, directPresent: false))
            }
            if inc2K {
                list.append(BenchmarkProfile(id: "test_metal16_2k", name: "Metal 16×16 · Test → 2K · 60 FPS", inputLabel: "Test 720p 30Hz", outputLabel: "2K MetalFX", targetMode: 1, fgBackend: 0, quality: 0, hdmiCaptureMode: 0, upscaleMode: 1, directPresent: false))
                list.append(BenchmarkProfile(id: "test_metal8_2k", name: "Metal 8×8 Ultra · Test → 2K · 60 FPS", inputLabel: "Test 720p 30Hz", outputLabel: "2K MetalFX", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 0, upscaleMode: 1, directPresent: false))
                list.append(BenchmarkProfile(id: "test_metal8_2k_vsyncoff", name: "Metal 8×8 Ultra · Test → 2K · VSync Off", inputLabel: "Test 720p 30Hz", outputLabel: "2K VSync Off", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 0, upscaleMode: 1, directPresent: true))
                if hasRife {
                    list.append(BenchmarkProfile(id: "test_rife_2k", name: "PushFlow IA (RIFE ANE) · Test → 2K", inputLabel: "Test 720p 30Hz", outputLabel: "2K MetalFX", targetMode: 1, fgBackend: 1, quality: 1, hdmiCaptureMode: 0, upscaleMode: 1, directPresent: false))
                }
            }
            if inc4K {
                list.append(BenchmarkProfile(id: "test_metal8_4k", name: "Metal 8×8 Ultra · Test → 4K · 60 FPS", inputLabel: "Test 720p 30Hz", outputLabel: "4K MetalFX", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 0, upscaleMode: 2, directPresent: false))
                list.append(BenchmarkProfile(id: "test_metal8_4k_vsyncoff", name: "Metal 8×8 Ultra · Test → 4K · VSync Off", inputLabel: "Test 720p 30Hz", outputLabel: "4K VSync Off", targetMode: 1, fgBackend: 0, quality: 1, hdmiCaptureMode: 0, upscaleMode: 2, directPresent: true))
                if hasRife {
                    list.append(BenchmarkProfile(id: "test_rife_4k", name: "PushFlow IA (RIFE ANE) · Test → 4K", inputLabel: "Test 720p 30Hz", outputLabel: "4K MetalFX", targetMode: 1, fgBackend: 1, quality: 1, hdmiCaptureMode: 0, upscaleMode: 2, directPresent: false))
                }
            }
        }
        return list
    }

    func startBenchmark() {
        refreshCaptureDevices()
        let profiles = buildBenchmarkProfiles()
        guard !profiles.isEmpty else { return }

        benchSavedConfig = SavedUserConfig(
            targetMode: targetMode,
            fgBackend: fgBackend,
            quality: quality,
            hdmiCaptureMode: hdmiCaptureMode,
            upscaleMode: upscaleMode,
            directPresent: directPresent,
            showStats: showStats
        )

        benchQueue = profiles
        benchmarkResults = []
        benchmarkStepIndex = 0
        benchmarkTotalSteps = profiles.count
        benchmarkRunning = true
        showBenchmarkDashboard = false
        bannerError = ""
        bannerInfo = ""

        if let ext = captureDevices.first(where: { $0.isExternalCapture }) {
            benchUseHdmi = true
            selectedCaptureId = ext.uniqueId
            benchmarkSourceLabel = "Capturadora HDMI (\(ext.name))"
        } else {
            benchUseHdmi = false
            benchmarkSourceLabel = "Escena de prueba GTA VI (30 FPS)"
        }

        setShowStats(true)
        beginBenchmarkStep(index: 0)
    }

    private func beginBenchmarkStep(index: Int) {
        guard index < benchQueue.count else {
            finishBenchmark()
            return
        }
        let p = benchQueue[index]
        benchmarkStepIndex = index
        benchmarkStepName = p.name
        benchmarkStepRemainingSec = Int(benchStepDurationSec)
        benchmarkStepProgress = 0.0
        benchmarkWarmingUp = true
        benchStepStart = Date()
        benchSigSamples.removeAll(keepingCapacity: true)
        benchGameSamples.removeAll(keepingCapacity: true)
        benchOutSamples.removeAll(keepingCapacity: true)
        benchEstSamples.removeAll(keepingCapacity: true)
        benchLatSamples.removeAll(keepingCapacity: true)
        benchLastW = 0
        benchLastH = 0
        benchMetalFXSeen = false

        setTargetMode(p.targetMode)
        setFgBackend(p.fgBackend)
        setQuality(p.quality)
        setUpscaleMode(p.upscaleMode)
        setDirectPresent(p.directPresent)

        if benchUseHdmi {
            let needModeChange = (hdmiCaptureMode != p.hdmiCaptureMode)
            if needModeChange {
                setHdmiCaptureMode(p.hdmiCaptureMode)
            }
            if !snapshot.running || snapshot.sourceKind != "camera" {
                startSelectedCapture()
            }
        } else {
            if !snapshot.running || snapshot.sourceKind != "test" {
                startTestPattern()
            }
        }
    }

    private func tickBenchmark() {
        guard benchmarkRunning, benchmarkStepIndex < benchQueue.count else { return }
        let elapsed = Date().timeIntervalSince(benchStepStart)
        benchmarkStepRemainingSec = max(0, Int(ceil(benchStepDurationSec - elapsed)))
        benchmarkStepProgress = min(1.0, max(0.0, elapsed / benchStepDurationSec))
        benchmarkWarmingUp = (elapsed < benchWarmupSec)

        if !benchmarkWarmingUp {
            if snapshot.width > 0 { benchLastW = Int(snapshot.width) }
            if snapshot.height > 0 { benchLastH = Int(snapshot.height) }
            if snapshot.metalFXActive { benchMetalFXSeen = true }
            if snapshot.transportFps > 0.5 { benchSigSamples.append(snapshot.transportFps) }
            if snapshot.contentFps > 0.5 { benchGameSamples.append(snapshot.contentFps) }
            if snapshot.outputFps > 0.5 { benchOutSamples.append(snapshot.outputFps) }
            if snapshot.estimateMs > 0.01 { benchEstSamples.append(snapshot.estimateMs) }
            if snapshot.latencyMs > 0.01 { benchLatSamples.append(snapshot.latencyMs) }
        }

        if elapsed >= benchStepDurationSec {
            let p = benchQueue[benchmarkStepIndex]
            let avg = { (arr: [Double]) -> Double in arr.isEmpty ? 0.0 : arr.reduce(0, +) / Double(arr.count) }
            let low1 = { (arr: [Double]) -> Double in
                guard !arr.isEmpty else { return 0.0 }
                let s = arr.sorted()
                return s[min(s.count - 1, max(0, Int(Double(s.count) * 0.05)))]
            }
            let res = BenchmarkResult(
                profile: p,
                inputWidth: benchLastW,
                inputHeight: benchLastH,
                avgSigHz: avg(benchSigSamples),
                avgGameFps: avg(benchGameSamples),
                avgOutFps: avg(benchOutSamples),
                minOutFps: low1(benchOutSamples),
                avgEstMs: avg(benchEstSamples),
                avgLatMs: avg(benchLatSamples),
                metalFXActive: benchMetalFXSeen,
                sampleCount: benchOutSamples.count
            )
            benchmarkResults.append(res)
            beginBenchmarkStep(index: benchmarkStepIndex + 1)
        }
    }

    private func restoreSavedConfig() {
        guard let saved = benchSavedConfig else { return }
        benchSavedConfig = nil
        setTargetMode(saved.targetMode)
        setFgBackend(saved.fgBackend)
        setQuality(saved.quality)
        setHdmiCaptureMode(saved.hdmiCaptureMode)
        setUpscaleMode(saved.upscaleMode)
        setDirectPresent(saved.directPresent)
        setShowStats(saved.showStats)
    }

    func cancelBenchmark() {
        benchmarkRunning = false
        bridge.stopAll()
        restoreSavedConfig()
        bannerInfo = "Benchmark cancelado. Se restauró tu configuración anterior."
    }

    private func finishBenchmark() {
        benchmarkRunning = false
        bridge.stopAll()
        restoreSavedConfig()
        saveBenchmarkJson()
        showBenchmarkDashboard = true
    }

    func applyBenchmarkProfile(_ p: BenchmarkProfile) {
        setTargetMode(p.targetMode)
        setFgBackend(p.fgBackend)
        setQuality(p.quality)
        setHdmiCaptureMode(p.hdmiCaptureMode)
        setUpscaleMode(p.upscaleMode)
        setDirectPresent(p.directPresent)
        showBenchmarkDashboard = false
        bannerInfo = "Configuración aplicada desde Benchmark: \(p.name)"
    }

    var bestLatencyResult: BenchmarkResult? {
        benchmarkResults
            .filter { $0.profile.targetMode != 0 && $0.avgOutFps >= 55.0 }
            .min(by: { $0.avgLatMs < $1.avgLatMs })
    }

    var bestQualityResult: BenchmarkResult? {
        benchmarkResults
            .filter { $0.profile.targetMode != 0 && $0.avgOutFps >= 55.0 }
            .max(by: { a, b in
                let scoreA = (a.profile.upscaleMode * 100) + (a.profile.hdmiCaptureMode * 50) + (a.profile.fgBackend * 35) + (a.profile.quality * 20)
                let scoreB = (b.profile.upscaleMode * 100) + (b.profile.hdmiCaptureMode * 50) + (b.profile.fgBackend * 35) + (b.profile.quality * 20)
                return scoreA < scoreB
            })
    }

    func benchmarkSummaryText() -> String {
        var lines = [
            "PushFPS macOS Benchmark — \(metalDeviceName) · Pantalla \(screenMaxHz) Hz · \(benchmarkSourceLabel)",
            String(repeating: "-", count: 78)
        ]
        for r in benchmarkResults {
            lines.append(String(format: "%-38s | %dx%d %.0fHz -> %.1f FPS (min %.1f) | mov %.2fms | lat %.1fms | %@",
                                (r.profile.name as NSString).utf8String ?? "",
                                r.inputWidth, r.inputHeight, r.avgSigHz, r.avgOutFps, r.minOutFps,
                                r.avgEstMs, r.avgLatMs, r.verdictText))
        }
        return lines.joined(separator: "\n")
    }

    private func saveBenchmarkJson() {
        let cfgUrl = URL(fileURLWithPath: bridge.configFilePath)
        let outUrl = cfgUrl.deletingLastPathComponent().appendingPathComponent("PushFPS-benchmark.json")
        let rows: [[String: Any]] = benchmarkResults.map { r in
            [
                "id": r.profile.id,
                "name": r.profile.name,
                "input": r.profile.inputLabel,
                "output": r.profile.outputLabel,
                "resolution": "\(r.inputWidth)x\(r.inputHeight)",
                "sigHz": round(r.avgSigHz * 10) / 10,
                "gameFps": round(r.avgGameFps * 10) / 10,
                "outFps": round(r.avgOutFps * 10) / 10,
                "minOutFps": round(r.minOutFps * 10) / 10,
                "estMs": round(r.avgEstMs * 100) / 100,
                "latMs": round(r.avgLatMs * 10) / 10,
                "metalFX": r.metalFXActive,
                "verdict": r.verdictText
            ]
        }
        let payload: [String: Any] = [
            "gpu": metalDeviceName,
            "screenMaxHz": screenMaxHz,
            "source": benchmarkSourceLabel,
            "durationPerModeSec": Int(benchStepDurationSec),
            "results": rows
        ]
        if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: outUrl)
            benchmarkJsonPath = outUrl.path
        }
    }
}

// MARK: - Metal NSViewRepresentable

struct MetalCanvasView: NSViewRepresentable {
    @ObservedObject var vm: PushFPSViewModel
    let onToggleFullscreen: () -> Void
    let onMouseActivity: () -> Void

    func makeNSView(context: Context) -> PushFPSMetalView {
        let view = PushFPSMetalView(frame: .zero, device: MTLCreateSystemDefaultDevice())
        vm.bridge.attach(view)
        view.onDoubleClick = { onToggleFullscreen() }
        view.onMouseActivity = { DispatchQueue.main.async { onMouseActivity() } }
        view.onToggleStats = { DispatchQueue.main.async { vm.setShowStats(!vm.showStats) } }
        view.onEscape = {
            if let win = NSApp.keyWindow, win.styleMask.contains(.fullScreen) {
                win.toggleFullScreen(nil)
            }
        }
        return view
    }

    func updateNSView(_ view: PushFPSMetalView, context: Context) {
        view.fillMode = Int32(vm.fillMode)
        view.upscaleMode = Int32(vm.upscaleMode)
        view.showHudOutline = vm.showHudOutline
        view.directPresent = vm.directPresent
        let wantFps = (vm.targetMode == 2 || vm.targetMode == 3) ? max(120, vm.screenMaxHz) : 60
        if view.preferredFramesPerSecond != wantFps {
            view.preferredFramesPerSecond = wantFps
        }
    }
}

// MARK: - Main Content View

struct ContentView: View {
    @StateObject private var vm = PushFPSViewModel()
    @State private var showToolbar = true
    @State private var isFullscreen = false

    var body: some View {
        ZStack {
            (vm.snapshot.running ? Color.black : PushTheme.bg)
                .ignoresSafeArea(.all)
            if vm.snapshot.running {
                PlayerScreen(vm: vm, showToolbar: $showToolbar, isFullscreen: $isFullscreen)
            } else {
                HomeScreen(vm: vm)
            }
        }
        .preferredColorScheme(.dark)
        .frame(minWidth: 860, minHeight: 540)
        .sheet(isPresented: $vm.showBenchmarkDashboard) {
            BenchmarkDashboardView(vm: vm)
        }
        .onReceive(NotificationCenter.default.publisher(for: NSWindow.didEnterFullScreenNotification)) { _ in
            isFullscreen = true
            NSApp.presentationOptions = [.fullScreen, .autoHideMenuBar, .autoHideDock]
        }
        .onReceive(NotificationCenter.default.publisher(for: NSWindow.didExitFullScreenNotification)) { _ in
            isFullscreen = false
            showToolbar = true
            NSApp.presentationOptions = []
        }
    }
}

// MARK: - Home Screen

struct HomeScreen: View {
    @ObservedObject var vm: PushFPSViewModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                headerView

                if !vm.bannerError.isEmpty {
                    bannerBox(text: vm.bannerError, color: PushTheme.err) { vm.bannerError = "" }
                } else if vm.snapshot.xboxState == 5 && !vm.snapshot.xboxMessage.isEmpty {
                    bannerBox(text: vm.snapshot.xboxMessage, color: PushTheme.err) {}
                } else if vm.snapshot.xboxState == 4 && !vm.snapshot.xboxMessage.isEmpty {
                    bannerBox(text: vm.snapshot.xboxMessage, color: PushTheme.warn) {}
                } else if !vm.bannerInfo.isEmpty {
                    bannerBox(text: vm.bannerInfo, color: PushTheme.accent) { vm.bannerInfo = "" }
                }

                if vm.captureDevices.contains(where: { $0.isExternalCapture }) {
                    localSourcesCard
                }
                xboxCard
                controllerCard
                gtaProfileCard
                audioAndDisplayCard
                if !vm.captureDevices.contains(where: { $0.isExternalCapture }) {
                    localSourcesCard
                }
                benchmarkCard
                footerView
            }
            .padding(24)
            .frame(maxWidth: 780)
            .frame(maxWidth: .infinity)
        }
    }

    private var headerView: some View {
        HStack(alignment: .center, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 0) {
                    Text("Push").font(.system(size: 32, weight: .black, design: .rounded)).italic().foregroundColor(PushTheme.text1)
                    Text("FPS").font(.system(size: 32, weight: .black, design: .rounded)).italic().foregroundColor(PushTheme.accent)
                    Text("  macOS · Xbox Edition")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundColor(PushTheme.accent)
                        .padding(.horizontal, 10).padding(.vertical, 4)
                        .background(PushTheme.accent.opacity(0.14))
                        .cornerRadius(6)
                        .padding(.leading, 10)
                }
                Text("Xbox Series S por red (WebRTC + VideoToolbox Zero-Copy) · Motor Metal GPU (Apple M4) · Reescalado 1080p / 2K / 4K")
                    .font(.system(size: 13))
                    .foregroundColor(PushTheme.text2)
            }
            Spacer()
            displayHzBadge
        }
    }

    private var displayHzBadge: some View {
        HStack(spacing: 6) {
            Circle().fill((vm.targetMode == 2 ? vm.screenMaxHz >= 120 : vm.screenMaxHz >= 60) ? PushTheme.accent : PushTheme.warn).frame(width: 8, height: 8)
            Text("Metal \(vm.upscaleLabel) · \(vm.screenMaxHz) Hz")
                .font(.system(size: 12, weight: .semibold))
                .foregroundColor(PushTheme.text1)
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
        .background(PushTheme.card)
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(PushTheme.stroke, lineWidth: 1))
        .cornerRadius(8)
    }

    private func bannerBox(text: String, color: Color, onClose: @escaping () -> Void) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Text(text).font(.system(size: 13)).foregroundColor(PushTheme.text1)
            Spacer()
            Button("✕") { onClose() }.buttonStyle(.plain).foregroundColor(PushTheme.text2)
        }
        .padding(12)
        .background(color.opacity(0.15))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(color.opacity(0.65), lineWidth: 1))
        .cornerRadius(10)
    }

    // MARK: Card 1 - Xbox Series S por red

    private var xboxCard: some View {
        SectionCard(title: "Xbox Series S por red (Remote Play)", subtitle: "Protocolo nativo xHome WebRTC · Mismo motor que PushFPS Windows") {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(vm.snapshot.xboxSignedIn ? "Cuenta de Xbox conectada" : "Cuenta de Xbox no iniciada")
                            .font(.system(size: 14, weight: .semibold)).foregroundColor(PushTheme.text1)
                        Text(vm.snapshot.xboxSignedIn
                             ? "Token guardado cifrado localmente en esta Mac (AES-256-GCM)."
                             : "Iniciá sesión en microsoft.com/link con código de dispositivo. PushFPS nunca ve tu contraseña.")
                            .font(.system(size: 12)).foregroundColor(PushTheme.text3)
                    }
                    Spacer()
                    if vm.snapshot.xboxSignedIn {
                        Button("Actualizar consolas") { vm.refreshConsoles() }
                            .buttonStyle(SecondaryButtonStyle())
                            .disabled(vm.loadingConsoles)
                        Button("Cerrar sesión") { vm.signOutXbox() }
                            .buttonStyle(SecondaryButtonStyle())
                    } else if vm.signingIn {
                        ProgressView().scaleEffect(0.75)
                        Button("Cancelar") { vm.cancelXboxSignIn() }
                            .buttonStyle(SecondaryButtonStyle())
                    } else {
                        Button("Iniciar sesión con Xbox") { vm.beginXboxSignIn() }
                            .buttonStyle(PrimaryButtonStyle())
                    }
                }

                if !vm.signInCode.isEmpty {
                    VStack(spacing: 10) {
                        Text("Abrí \(vm.signInUrl) e ingresá este código:")
                            .font(.system(size: 13)).foregroundColor(PushTheme.text2)
                        Text(vm.signInCode)
                            .font(.system(size: 32, weight: .bold, design: .monospaced))
                            .kerning(4)
                            .foregroundColor(PushTheme.accent)
                        Button("Copiar código y abrir microsoft.com/link") { vm.openSignInPage() }
                            .buttonStyle(PrimaryButtonStyle())
                    }
                    .frame(maxWidth: .infinity)
                    .padding(16)
                    .background(PushTheme.accent.opacity(0.08))
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(PushTheme.accent.opacity(0.6), lineWidth: 1))
                    .cornerRadius(10)
                }

                if vm.snapshot.xboxSignedIn {
                    Divider().background(PushTheme.stroke)
                    if vm.loadingConsoles {
                        HStack(spacing: 8) {
                            ProgressView().scaleEffect(0.75)
                            Text("Buscando consolas Xbox en tu cuenta…").font(.system(size: 13)).foregroundColor(PushTheme.text2)
                        }
                    } else if vm.consoles.isEmpty {
                        Text("No se detectaron consolas. En tu Xbox Series S abrí Configuración → Dispositivos y conexiones → Funciones remotas → Habilitar funciones remotas.")
                            .font(.system(size: 12)).foregroundColor(PushTheme.text2)
                    } else {
                        VStack(spacing: 8) {
                            ForEach(vm.consoles, id: \.serverId) { c in
                                let selected = vm.selectedConsoleId == c.serverId
                                HStack {
                                    Circle()
                                        .fill(c.powerState == "On" ? PushTheme.accent : (c.powerState == "ConnectedStandby" ? PushTheme.warn : Color.gray))
                                        .frame(width: 9, height: 9)
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(c.name.isEmpty ? "Xbox" : c.name)
                                            .font(.system(size: 14, weight: .semibold)).foregroundColor(PushTheme.text1)
                                        Text("\(c.consoleType) · Estado: \(translatePower(c.powerState))")
                                            .font(.system(size: 12)).foregroundColor(PushTheme.text3)
                                    }
                                    Spacer()
                                    if selected {
                                        Text("Seleccionada").font(.system(size: 11, weight: .semibold)).foregroundColor(PushTheme.accent)
                                    }
                                }
                                .padding(10)
                                .background(selected ? PushTheme.accent.opacity(0.12) : PushTheme.cardAlt)
                                .overlay(RoundedRectangle(cornerRadius: 8).stroke(selected ? PushTheme.accent : PushTheme.stroke, lineWidth: 1))
                                .cornerRadius(8)
                                .onTapGesture { vm.selectedConsoleId = c.serverId }
                            }
                        }

                        HStack(spacing: 10) {
                            Button(vm.powerBusy ? "Enviando…" : "Reposo (apagado simple)") {
                                vm.sleepSelectedConsole()
                            }
                            .buttonStyle(WarnButtonStyle())
                            .disabled(vm.selectedConsoleId.isEmpty || vm.powerBusy)
                            .help("Envía apagado simple / reposo (NO apagado total) para resetear la conexión")

                            Button("Reiniciar Xbox") {
                                vm.rebootSelectedConsole()
                            }
                            .buttonStyle(SecondaryButtonStyle())
                            .disabled(vm.selectedConsoleId.isEmpty || vm.powerBusy)
                            .help("Reinicio suave del sistema Xbox si el video de Remote Play quedó colgado")

                            if let sel = vm.consoles.first(where: { $0.serverId == vm.selectedConsoleId }), sel.powerState != "On" {
                                Button("Despertar") { vm.wakeSelectedConsole() }
                                    .buttonStyle(SecondaryButtonStyle())
                                    .disabled(vm.powerBusy)
                            }

                            Spacer()
                            Button("Conectar a Xbox") { vm.connectSelectedConsole() }
                                .buttonStyle(PrimaryButtonStyle())
                                .disabled(vm.selectedConsoleId.isEmpty || vm.powerBusy)
                        }

                        Divider().background(PushTheme.stroke)

                        // Automatic macOS Handoff / AirDrop (awdl0) Wi-Fi Gaming Optimizer
                        HStack(spacing: 12) {
                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: 6) {
                                    Text("Auto-pausar Handoff / AirDrop (awdl0) al jugar")
                                        .font(.system(size: 13, weight: .semibold)).foregroundColor(PushTheme.text1)
                                    if vm.snapshot.awdlAutoAuthorized {
                                        Text("Automático activo")
                                            .font(.system(size: 10.5, weight: .bold))
                                            .foregroundColor(PushTheme.accentDark)
                                            .padding(.horizontal, 7).padding(.vertical, 2)
                                            .background(PushTheme.accent)
                                            .cornerRadius(5)
                                    }
                                }
                                Text(vm.snapshot.awdlAutoAuthorized
                                     ? "Se apaga solo al conectar a Xbox (0 ms de pulsos Wi-Fi) y restaura Handoff/AirDrop automáticamente al salir."
                                     : "Autorizalo 1 sola vez con Touch ID / clave de Mac (o se te pedirá la primera vez que toques Conectar) para que apague y restaure awdl0 solo siempre.")
                                    .font(.system(size: 11.5)).foregroundColor(PushTheme.text3)
                            }
                            Spacer()
                            if vm.autoSuppressAwdl && !vm.snapshot.awdlAutoAuthorized {
                                Button(vm.awdlAuthBusy ? "Autorizando…" : "Autorizar (1 vez)") {
                                    vm.authorizeAutoAwdl()
                                }
                                .buttonStyle(SecondaryButtonStyle())
                                .disabled(vm.awdlAuthBusy)
                            }
                            Toggle("", isOn: Binding(get: { vm.autoSuppressAwdl }, set: { vm.setAutoSuppressAwdl($0) }))
                                .toggleStyle(.switch)
                                .labelsHidden()
                        }
                    }
                }
            }
        }
    }

    // MARK: Card 2 - Joystick Xbox USB-C

    private var controllerCard: some View {
        SectionCard(title: "Joystick de Xbox (USB-C / Bluetooth)", subtitle: "Soporte nativo macOS GameController · Envío a 120 Hz hacia tu Xbox") {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Circle()
                        .fill(vm.snapshot.controllerConnected ? PushTheme.accent : (vm.snapshot.controllerUsbDetected ? PushTheme.warn : Color.gray))
                        .frame(width: 10, height: 10)
                    VStack(alignment: .leading, spacing: 2) {
                        if vm.snapshot.controllerConnected {
                            Text("Conectado: \(vm.snapshot.controllerName)")
                                .font(.system(size: 14, weight: .semibold)).foregroundColor(PushTheme.text1)
                            Text(vm.snapshot.controllerHaptics
                                 ? "Listo para jugar · Vibración soportada"
                                 : "Listo para jugar por cable USB-C (macOS no habilita vibración por USB, sí todos los botones y ejes)")
                                .font(.system(size: 12)).foregroundColor(PushTheme.text3)
                        } else if vm.snapshot.controllerUsbDetected {
                            Text("Mando Xbox detectado en USB (\(vm.snapshot.controllerUsbName)), esperando permiso de macOS")
                                .font(.system(size: 13, weight: .semibold)).foregroundColor(PushTheme.warn)
                            Text("Aceptá el aviso '¿Permitir accesorio?' de macOS o revisá Ajustes del Sistema → Controles de juegos.")
                                .font(.system(size: 12)).foregroundColor(PushTheme.text3)
                        } else {
                            Text("Ningún joystick detectado todavía")
                                .font(.system(size: 14, weight: .semibold)).foregroundColor(PushTheme.text2)
                            Text("Conectá tu joystick de Xbox por un cable USB-C de datos (no solo carga). En cuanto lo enchufes aparecerá acá al instante.")
                                .font(.system(size: 12)).foregroundColor(PushTheme.text3)
                        }
                    }
                    Spacer()
                    Toggle("Enviar a Xbox", isOn: Binding(get: { vm.gamepadEnabled }, set: { vm.setGamepadEnabled($0) }))
                        .toggleStyle(.switch)
                        .labelsHidden()
                }

                if vm.snapshot.controllerConnected {
                    liveControllerPreview
                }
            }
        }
    }

    private var liveControllerPreview: some View {
        let mask = vm.snapshot.controllerButtons
        let labels: [(String, UInt16)] = [
            ("A", 16), ("B", 32), ("X", 64), ("Y", 128),
            ("LB", 4096), ("RB", 8192), ("Menu", 4), ("View", 8), ("Xbox", 2),
            ("↑", 256), ("↓", 512), ("←", 1024), ("→", 2048), ("L3", 16384), ("R3", 32768)
        ]
        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                ForEach(labels, id: \.0) { item in
                    let on = (mask & item.1) != 0
                    Text(item.0)
                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                        .foregroundColor(on ? PushTheme.accentDark : PushTheme.text3)
                        .padding(.horizontal, 6).padding(.vertical, 3)
                        .background(on ? PushTheme.accent : PushTheme.cardAlt)
                        .cornerRadius(4)
                }
            }
            HStack(spacing: 18) {
                Text(String(format: "Stick Izq: %+.2f, %+.2f", Double(vm.snapshot.leftX) / 32767.0, Double(vm.snapshot.leftY) / 32767.0))
                Text(String(format: "Stick Der: %+.2f, %+.2f", Double(vm.snapshot.rightX) / 32767.0, Double(vm.snapshot.rightY) / 32767.0))
                Text(String(format: "LT: %d%%  RT: %d%%", Int(Double(vm.snapshot.leftTrigger) * 100.0 / 65535.0), Int(Double(vm.snapshot.rightTrigger) * 100.0 / 65535.0)))
            }
            .font(.system(size: 11, design: .monospaced))
            .foregroundColor(PushTheme.text2)
        }
        .padding(10)
        .background(Color.black.opacity(0.28))
        .cornerRadius(8)
    }

    // MARK: Card 3 - Perfil GTA VI 2K (60 FPS por defecto, 120 FPS opcional)

    private var gtaProfileCard: some View {
        SectionCard(title: "Perfil GTA VI · 2K (60 FPS / 120 FPS)", subtitle: "Resolución 2K (2560×1440) · 60 FPS (2×) por defecto · 120 FPS (4×) opcional para retransmitir") {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text("Perfil de juego").font(.system(size: 13, weight: .medium)).foregroundColor(PushTheme.text1)
                    Spacer()
                    Picker("", selection: Binding(get: { vm.presetId }, set: { vm.selectPreset($0) })) {
                        ForEach(GamePreset.all) { p in
                            Text(p.name).tag(p.id)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 280)
                }
                Text(vm.activePreset.subtitle)
                    .font(.system(size: 12)).foregroundColor(PushTheme.text3)

                Divider().background(PushTheme.stroke)

                HStack(alignment: .center, spacing: 12) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("FPS objetivo (Metal GPU)").font(.system(size: 13, weight: .medium)).foregroundColor(PushTheme.text1)
                        Text(vm.targetMode == 0
                             ? "Sin generación de cuadros · Latencia mínima (0 ms de buffer)"
                             : (vm.targetMode == 2 && vm.screenMaxHz < 120
                                ? "Modo stream 120 FPS (4×): generando 120 FPS en Metal para captura/OBS (pantalla \(vm.screenMaxHz) Hz)"
                                : (vm.targetMode == 1
                                   ? "Por defecto: 60 FPS (2×) en juegos de 30 FPS · Auto-passthrough 0 ms si el juego ya va a 60 FPS"
                                   : "Ajusta los FPS de salida automáticamente al refresco del monitor")))
                            .font(.system(size: 11.5))
                            .foregroundColor(vm.targetMode == 2 && vm.screenMaxHz < 120 ? PushTheme.warn : PushTheme.text3)
                    }
                    Spacer()
                    PushSegmentedControl(
                        options: [(0, "Off"), (1, "60 FPS"), (2, "120 FPS"), (3, "Monitor")],
                        selection: Binding(get: { vm.targetMode }, set: { vm.setTargetMode($0) })
                    )
                }

                HStack(alignment: .center, spacing: 12) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Resolución de reescalado Metal").font(.system(size: 13, weight: .medium)).foregroundColor(PushTheme.text1)
                        Text("Reescalado local en GPU Metal + nitidez CAS · No cambia la resolución 4K de tu consola Xbox")
                            .font(.system(size: 11.5))
                            .foregroundColor(PushTheme.text3)
                    }
                    Spacer()
                    PushSegmentedControl(
                        options: [(0, "1080p"), (1, "2K"), (2, "4K")],
                        selection: Binding(get: { vm.upscaleMode }, set: { vm.setUpscaleMode($0) })
                    )
                }

                toggleRow("Protección de HUD del perfil (\(vm.activePreset.boxes.count) zonas)",
                          hint: "Mantiene intactos el minimapa, barras de salud/enfoque y estrellas de GTA VI sin interpolarlos",
                          isOn: Binding(get: { vm.hudBoxesEnabled }, set: { vm.setHudBoxesEnabled($0) }))

                toggleRow("Mostrar bordes verdes de HUD (calibración)",
                          hint: "Dibuja un recuadro verde sobre las zonas protegidas para comprobar el encuadre en GTA VI",
                          isOn: Binding(get: { vm.showHudOutline }, set: { vm.setShowHudOutline($0) }))

                toggleRow("Live HUD Lock",
                          hint: "Detecta automáticamente texto, miras y barras fijas en cada cuadro para que no se borroneen",
                          isOn: Binding(get: { vm.hudLock }, set: { vm.setHudLock($0) }))

                toggleRow("Quitar cuadros duplicados (60 Hz → 30 FPS)",
                          hint: "Esencial para juegos de 30 FPS como GTA VI transmitidos dentro de una señal de 60 Hz",
                          isOn: Binding(get: { vm.removeDuplicates }, set: { vm.setRemoveDuplicates($0) }))

                toggleRow("Baja latencia (un toque)",
                          hint: "Usa estimación rápida (bloques de 32 px) y desactiva Frame Pacing Repair para menor demora",
                          isOn: Binding(get: { vm.lowLatency }, set: { vm.setLowLatency($0) }))

                toggleRow("Frame Pacing Repair",
                          hint: "Activalo solo si un juego bloqueado a 30 FPS se ve con tirones rítmicos",
                          isOn: Binding(get: { vm.pacingRepair }, set: { vm.setPacingRepair($0) }))

                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Motor de generación de cuadros").font(.system(size: 13, weight: .medium)).foregroundColor(PushTheme.text1)
                        Text("PushFlow IA usa la red neuronal RIFE v4.25-lite en el Neural Engine del Apple M4 · Metal 8×8 usa flujo óptico GPU")
                            .font(.system(size: 11.5)).foregroundColor(PushTheme.text3)
                    }
                    Spacer()
                    PushSegmentedControl(
                        options: [(0, "Metal 8×8"), (1, "PushFlow IA (M4 ANE)")],
                        selection: Binding(get: { vm.fgBackend }, set: { vm.setFgBackend($0) })
                    )
                }

                toggleRow("Presentación directa VSync Off (doble buffer CAMetalLayer)",
                          hint: "Desactiva la cola VSync de WindowServer (maximumDrawableCount=2) para recortar ~10–15 ms extra de latencia",
                          isOn: Binding(get: { vm.directPresent }, set: { vm.setDirectPresent($0) }))

                HStack {
                    Text("Precisión de movimiento (Metal)").font(.system(size: 13, weight: .medium)).foregroundColor(PushTheme.text1)
                    Spacer()
                    PushSegmentedControl(
                        options: [(0, "Rápido"), (1, "Fino")],
                        selection: Binding(get: { vm.quality }, set: { vm.setQuality($0) })
                    )
                }

                toggleRow("Mostrar estadísticas en pantalla (tecla Tab)",
                          hint: "Muestra FPS de entrada/salida, latencia, RTT de red y decodificador VideoToolbox",
                          isOn: Binding(get: { vm.showStats }, set: { vm.setShowStats($0) }))
            }
        }
    }

    // MARK: Card 4 - Audio & Aspect

    private var audioAndDisplayCard: some View {
        SectionCard(title: "Sonido y pantalla", subtitle: "Audio Opus 48 kHz sincronizado automáticamente con la demora de generación de cuadros") {
            VStack(alignment: .leading, spacing: 12) {
                toggleRow("Audio de Xbox", hint: "Reproduce el sonido de la consola por los parlantes o auriculares de la Mac",
                          isOn: Binding(get: { vm.audioEnabled }, set: { vm.setAudioEnabled($0) }))
                HStack {
                    Text("Volumen").font(.system(size: 13)).foregroundColor(PushTheme.text1)
                    Slider(value: Binding(get: { vm.audioVolume }, set: { vm.setAudioVolume($0) }), in: 0...1)
                    Text("\(Int(vm.audioVolume * 100))%").font(.system(size: 12, design: .monospaced)).foregroundColor(PushTheme.text2).frame(width: 42)
                }
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Ajuste manual de Lip-Sync").font(.system(size: 13)).foregroundColor(PushTheme.text1)
                        Text("Se suma al retardo automático del motor de cuadros").font(.system(size: 11.5)).foregroundColor(PushTheme.text3)
                    }
                    Spacer()
                    Button("-10 ms") { vm.setAudioTrimMs(vm.audioTrimMs - 10) }.buttonStyle(SecondaryButtonStyle())
                    Text("\(vm.audioTrimMs >= 0 ? "+" : "")\(vm.audioTrimMs) ms")
                        .font(.system(size: 12, design: .monospaced)).foregroundColor(PushTheme.text1).frame(width: 64)
                    Button("+10 ms") { vm.setAudioTrimMs(vm.audioTrimMs + 10) }.buttonStyle(SecondaryButtonStyle())
                    if vm.audioTrimMs != 0 {
                        Button("0") { vm.setAudioTrimMs(0) }.buttonStyle(SecondaryButtonStyle())
                    }
                }
                HStack {
                    Text("Ajuste de imagen").font(.system(size: 13)).foregroundColor(PushTheme.text1)
                    Spacer()
                    PushSegmentedControl(
                        options: [(0, "Barras"), (1, "Recortar"), (2, "Estirar")],
                        selection: Binding(get: { vm.fillMode }, set: { vm.setFillMode($0) })
                    )
                }
            }
        }
    }

    // MARK: Card 5 - Test & Capture Card

    private var localSourcesCard: some View {
        let hasExternal = vm.captureDevices.contains(where: { $0.isExternalCapture })
        return SectionCard(
            title: hasExternal ? "Capturadora HDMI Directa (USB · Zero-Copy MetalFX 4K)" : "Prueba instantánea y Capturadora HDMI",
            subtitle: hasExternal
                ? "Capturadora HDMI detectada · Señal directa NV12 sin compresión (1080p 30Hz / 2K 30Hz) + Audio Digital USB hacia tu TV 4K"
                : "Probá el motor Metal 30 → 60/120 FPS ahora mismo sin encender la consola, o conectá una capturadora USB"
        ) {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 10) {
                    if !vm.captureDevices.isEmpty {
                        Circle()
                            .fill(hasExternal ? PushTheme.accent : PushTheme.text3)
                            .frame(width: 9, height: 9)
                        Picker("", selection: $vm.selectedCaptureId) {
                            ForEach(vm.captureDevices, id: \.uniqueId) { d in
                                Text(d.isExternalCapture ? "HDMI: \(d.name)" : d.name).tag(d.uniqueId)
                            }
                        }
                        .labelsHidden()
                        .frame(minWidth: 190, maxWidth: 240)

                        Button("Actualizar") { vm.refreshCaptureDevices() }
                            .buttonStyle(SecondaryButtonStyle())

                        Spacer()

                        if hasExternal {
                            Button("Conectar Capturadora HDMI") { vm.startSelectedCapture() }
                                .buttonStyle(PrimaryButtonStyle())
                        } else {
                            Button("Conectar HDMI") { vm.startSelectedCapture() }
                                .buttonStyle(SecondaryButtonStyle())
                        }
                    }
                }
                if hasExternal {
                    HStack(spacing: 10) {
                        Text("Entrada de capturadora HDMI")
                            .font(.system(size: 12.5, weight: .medium)).foregroundColor(PushTheme.text1)
                        Spacer()
                        PushSegmentedControl(
                            options: [(0, "1080p 30"), (2, "1080p 60"), (1, "2K 30"), (3, "2K 60")],
                            selection: Binding(get: { vm.hdmiCaptureMode }, set: { vm.setHdmiCaptureMode($0) }),
                            compact: true
                        )
                    }
                }
                HStack {
                    Button("Probar escena 30 → 60/120 FPS (GTA VI Test)") { vm.startTestPattern() }
                        .buttonStyle(SecondaryButtonStyle())
                    Spacer()
                    if hasExternal {
                        Text("Tip: conectá el mando inalámbrico directo a la Xbox para 0 ms de lag.")
                            .font(.system(size: 11.5)).foregroundColor(PushTheme.text3)
                    }
                }
            }
        }
    }

    private var benchmarkCard: some View {
        let count = vm.benchmarkPlannedCount
        let totalMin = Double(count * 30) / 60.0
        let noneSelected = !(vm.benchInclude1080p || vm.benchInclude2K || vm.benchInclude4K)
        return SectionCard(
            title: "Benchmark",
            subtitle: "Elegí qué resoluciones probar (30 s por modo · \(count) combinaciones · ~\(String(format: "%.1f", totalMin)) min) incluyendo bases Directo sin filtros, todos los Hz, Metal 16×16 / 8×8, PushFlow IA (RIFE ANE) y VSync Off."
        ) {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Text("Resoluciones a incluir:")
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundColor(PushTheme.text2)
                    PushPillToggle(label: "1080p", isOn: $vm.benchInclude1080p)
                    PushPillToggle(label: "2K", isOn: $vm.benchInclude2K)
                    PushPillToggle(label: "4K", isOn: $vm.benchInclude4K)
                    Spacer()
                    Text("\(vm.metalDeviceName) · \(vm.screenMaxHz) Hz")
                        .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                        .foregroundColor(PushTheme.text3)
                }

                HStack(spacing: 10) {
                    Button("Ejecutar Benchmark (\(count) modos · 30 s c/u)") {
                        vm.startBenchmark()
                    }
                    .buttonStyle(PrimaryButtonStyle())
                    .disabled(noneSelected)

                    if !vm.benchmarkResults.isEmpty {
                        Button("Ver dashboard de resultados (\(vm.benchmarkResults.count))") {
                            vm.showBenchmarkDashboard = true
                        }
                        .buttonStyle(SecondaryButtonStyle())
                    }

                    Spacer()
                }
            }
        }
    }

    private var footerView: some View {
        HStack {
            Text("PushFPS v4.9.0 · Puerto nativo macOS (Apple Silicon Metal + MetalFX 4K + Deband + VideoToolbox) · GPL-3.0")
                .font(.system(size: 11)).foregroundColor(PushTheme.text3)
            Spacer()
            Text(vm.bridge.isPortableMode ? "Modo portable" : "Modo estándar")
                .font(.system(size: 11)).foregroundColor(PushTheme.accent.opacity(0.8))
        }
        .padding(.top, 4)
    }

    private func toggleRow(_ title: String, hint: String, isOn: Binding<Bool>) -> some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 13, weight: .medium)).foregroundColor(PushTheme.text1)
                Text(hint).font(.system(size: 11.5)).foregroundColor(PushTheme.text3)
            }
            Spacer()
            Toggle("", isOn: isOn).toggleStyle(.switch).labelsHidden()
        }
    }

    private func translatePower(_ p: String) -> String {
        switch p {
        case "On": return "Encendida"
        case "ConnectedStandby": return "En reposo (lista para despertar)"
        case "Off": return "Apagada"
        default: return p.isEmpty ? "Desconocido" : p
        }
    }
}

// MARK: - Player Screen (Metal 120 FPS Canvas + Floating Controls + Telemetry HUD)

struct PlayerScreen: View {
    @ObservedObject var vm: PushFPSViewModel
    @Binding var showToolbar: Bool
    @Binding var isFullscreen: Bool
    @State private var hideWorkItem: DispatchWorkItem?

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .topLeading) {
                MetalCanvasView(
                    vm: vm,
                    onToggleFullscreen: toggleFullscreen,
                    onMouseActivity: registerMouseActivity
                )
                .frame(width: geo.size.width, height: geo.size.height)
                .ignoresSafeArea(.all)

                // Connecting / warning centered modal overlays
                if vm.snapshot.sourceKind == "xbox" && vm.snapshot.xboxState != 3 {
                    VStack(spacing: 14) {
                        ProgressView().scaleEffect(1.2)
                        Text(vm.snapshot.xboxMessage.isEmpty ? "Conectando con Xbox Series S…" : vm.snapshot.xboxMessage)
                            .font(.system(size: 15, weight: .semibold)).foregroundColor(PushTheme.text1)
                            .multilineTextAlignment(.center)
                        Button("Cancelar") { vm.stopSession() }
                            .buttonStyle(SecondaryButtonStyle())
                    }
                    .padding(24)
                    .background(PushTheme.card.opacity(0.92))
                    .overlay(RoundedRectangle(cornerRadius: 14).stroke(PushTheme.stroke, lineWidth: 1))
                    .cornerRadius(14)
                    .frame(width: geo.size.width, height: geo.size.height)
                } else if vm.snapshot.sourceKind == "xbox" && vm.snapshot.noVideoWarning {
                    VStack(spacing: 12) {
                        Text("La Xbox conectó pero no está enviando video")
                            .font(.system(size: 15, weight: .bold)).foregroundColor(PushTheme.warn)
                        Text("Si un juego quedó trabado o la sesión anterior se cortó, poné la Xbox en reposo (apagado simple) para reiniciar su transmisión sin apagarla del todo.")
                            .font(.system(size: 12.5)).foregroundColor(PushTheme.text2)
                            .multilineTextAlignment(.center)
                            .frame(maxWidth: 420)
                        HStack(spacing: 10) {
                            Button(vm.powerBusy ? "Enviando…" : "Reposo (apagado simple)") {
                                vm.sleepSelectedConsole()
                            }
                            .buttonStyle(WarnButtonStyle())
                            .disabled(vm.powerBusy)
                            Button(vm.powerBusy ? "…" : "Reiniciar Xbox (destrabar video)") {
                                vm.rebootSelectedConsole()
                            }
                            .buttonStyle(PrimaryButtonStyle())
                            .disabled(vm.powerBusy)
                            Button("Desconectar") { vm.stopSession() }
                                .buttonStyle(SecondaryButtonStyle())
                        }
                    }
                    .padding(22)
                    .background(PushTheme.card.opacity(0.94))
                    .overlay(RoundedRectangle(cornerRadius: 14).stroke(PushTheme.warn.opacity(0.55), lineWidth: 1))
                    .cornerRadius(14)
                    .frame(width: geo.size.width, height: geo.size.height)
                }

                // Floating top toolbar & Stats HUD:
                // - In Windowed mode: sits strictly BELOW the macOS title bar (zero overlap with traffic lights!).
                // - In Fullscreen mode: floats 44pt below the top edge so macOS's dropdown menu/titlebar NEVER overlaps our buttons!
                VStack(alignment: .leading, spacing: 0) {
                    if showToolbar {
                        let barWidth = isFullscreen ? max(320, geo.size.width - 28) : geo.size.width
                        playerToolbar(maxWidth: barWidth)
                            .padding(.top, isFullscreen ? 44 : 0)
                            .padding(.horizontal, isFullscreen ? 14 : 0)
                            .transition(.opacity.combined(with: .move(edge: .top)))
                    }
                    if vm.showStats {
                        statsOverlay
                            .frame(maxWidth: max(260, geo.size.width - 28), alignment: .leading)
                            .padding(.horizontal, 14)
                            .padding(.top, showToolbar ? 10 : 14)
                    }
                    Spacer(minLength: 0)

                    if vm.benchmarkRunning {
                        benchmarkProgressBanner
                            .frame(maxWidth: .infinity)
                            .padding(.horizontal, 16)
                            .padding(.bottom, 18)
                    }
                }
                .frame(width: geo.size.width, height: geo.size.height, alignment: .topLeading)
            }
            .frame(width: geo.size.width, height: geo.size.height)
            .clipped()
        }
        .onAppear {
            if let win = NSApp.keyWindow ?? NSApp.windows.first, win.styleMask.contains(.fullScreen) {
                isFullscreen = true
                NSApp.presentationOptions = [.fullScreen, .autoHideMenuBar, .autoHideDock]
            }
            scheduleAutoHideIfNeeded()
        }
        .onChange(of: isFullscreen) {
            if isFullscreen {
                scheduleAutoHideIfNeeded()
            } else {
                hideWorkItem?.cancel()
                withAnimation(.easeInOut(duration: 0.18)) { showToolbar = true }
            }
        }
    }

    private func registerMouseActivity() {
        if !showToolbar {
            withAnimation(.easeInOut(duration: 0.18)) { showToolbar = true }
        }
        scheduleAutoHideIfNeeded()
    }

    private func scheduleAutoHideIfNeeded() {
        hideWorkItem?.cancel()
        guard isFullscreen else { return }
        let work = DispatchWorkItem {
            if isFullscreen {
                withAnimation(.easeInOut(duration: 0.25)) { showToolbar = false }
                NSCursor.setHiddenUntilMouseMoves(true)
            }
        }
        hideWorkItem = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.2, execute: work)
    }

    private func playerToolbar(maxWidth: CGFloat) -> some View {
        let compact = maxWidth < 1180
        let fsTitle = isFullscreen ? (compact ? "⤡ Salir" : "Salir completa") : (compact ? "⤢ Completa" : "Pantalla completa")
        let aspectTitle = (vm.fillMode == 1) ? "Llenar" : "16:9"
        let isHdmi = (vm.snapshot.sourceKind == "camera")

        return ViewThatFits(in: .horizontal) {
            // Single-row adaptive toolbar
            HStack(spacing: compact ? 6 : 8) {
                Button("← Salir") { vm.stopSession() }
                    .buttonStyle(SecondaryButtonStyle())

                PushSegmentedControl(
                    options: compact
                        ? [(0, "Off"), (1, "60"), (2, "120"), (3, "Mon")]
                        : [(0, "Off"), (1, "60 FPS"), (2, "120 FPS"), (3, "Mon")],
                    selection: Binding(get: { vm.targetMode }, set: { vm.setTargetMode($0) }),
                    compact: true
                )

                PushSegmentedControl(
                    options: [(0, "Metal"), (1, "IA RIFE")],
                    selection: Binding(get: { vm.fgBackend }, set: { vm.setFgBackend($0) }),
                    compact: true
                )
                .help("Alternar entre Flujo Óptico Metal 8×8 y PushFlow IA (RIFE en Apple M4 Neural Engine)")

                if isHdmi {
                    PushSegmentedControl(
                        options: [(0, "In 1080p"), (1, "In 2K")],
                        selection: Binding(get: { vm.hdmiCaptureMode }, set: { vm.setHdmiCaptureMode($0) }),
                        compact: true
                    )
                    .help("Resolución de entrada de la capturadora HDMI (30 Hz sin compresión)")
                }

                PushSegmentedControl(
                    options: [(0, "1080p"), (1, "2K"), (2, "4K")],
                    selection: Binding(get: { vm.upscaleMode }, set: { vm.setUpscaleMode($0) }),
                    compact: true
                )
                .help("Resolución de salida MetalFX")

                HStack(spacing: 4) {
                    PushPillToggle(label: "VSync Off", isOn: Binding(get: { vm.directPresent }, set: { vm.setDirectPresent($0) }))
                    PushPillToggle(label: "HUD", isOn: Binding(get: { vm.hudBoxesEnabled }, set: { vm.setHudBoxesEnabled($0) }))
                    if !compact {
                        PushPillToggle(label: "Bordes", isOn: Binding(get: { vm.showHudOutline }, set: { vm.setShowHudOutline($0) }))
                    }
                    PushPillToggle(label: "Live", isOn: Binding(get: { vm.hudLock }, set: { vm.setHudLock($0) }))
                }

                Button(aspectTitle) {
                    vm.setFillMode(vm.fillMode == 1 ? 0 : 1)
                }
                .buttonStyle(SecondaryButtonStyle())
                .help("Alternar entre 16:9 original (ideal TV 4K) y Llenar pantalla completa sin bordes")

                Spacer(minLength: 4)

                if !isHdmi {
                    HStack(spacing: 5) {
                        Circle().fill(vm.snapshot.controllerConnected ? PushTheme.accent : PushTheme.warn).frame(width: 7, height: 7)
                        if !compact {
                            Text(vm.snapshot.controllerConnected ? "Mando OK" : "Sin mando")
                                .font(.system(size: 11.5, weight: .medium)).foregroundColor(PushTheme.text2)
                        }
                    }
                }

                if vm.snapshot.sourceKind == "xbox" {
                    Button(vm.powerBusy ? "…" : (compact ? "Reposo" : "Reposo Xbox")) { vm.sleepSelectedConsole() }
                        .buttonStyle(WarnButtonStyle())
                        .disabled(vm.powerBusy)
                        .help("Apagado simple (reposo) para resetear la conexión de la consola")
                }

                Button("Stats") { vm.setShowStats(!vm.showStats) }
                    .buttonStyle(SecondaryButtonStyle())
                Button(fsTitle) { toggleFullscreen() }
                    .buttonStyle(PrimaryButtonStyle())
            }
            .padding(.horizontal, 12).padding(.vertical, 8)
            .frame(width: maxWidth)

            // Narrow-window 2-row fallback so controls NEVER clip at any window size
            VStack(spacing: 6) {
                HStack(spacing: 6) {
                    Button("← Salir") { vm.stopSession() }.buttonStyle(SecondaryButtonStyle())
                    PushSegmentedControl(
                        options: [(0, "Off"), (1, "60"), (2, "120"), (3, "Mon")],
                        selection: Binding(get: { vm.targetMode }, set: { vm.setTargetMode($0) }),
                        compact: true
                    )
                    if isHdmi {
                        PushSegmentedControl(
                            options: [(0, "In 1080p"), (1, "In 2K")],
                            selection: Binding(get: { vm.hdmiCaptureMode }, set: { vm.setHdmiCaptureMode($0) }),
                            compact: true
                        )
                    }
                    PushSegmentedControl(
                        options: [(0, "1080p"), (1, "2K"), (2, "4K")],
                        selection: Binding(get: { vm.upscaleMode }, set: { vm.setUpscaleMode($0) }),
                        compact: true
                    )
                    Spacer(minLength: 4)
                    Button(fsTitle) { toggleFullscreen() }.buttonStyle(PrimaryButtonStyle())
                }
                HStack(spacing: 6) {
                    PushSegmentedControl(
                        options: [(0, "Metal"), (1, "IA RIFE")],
                        selection: Binding(get: { vm.fgBackend }, set: { vm.setFgBackend($0) }),
                        compact: true
                    )
                    PushPillToggle(label: "VSync Off", isOn: Binding(get: { vm.directPresent }, set: { vm.setDirectPresent($0) }))
                    PushPillToggle(label: "HUD", isOn: Binding(get: { vm.hudBoxesEnabled }, set: { vm.setHudBoxesEnabled($0) }))
                    PushPillToggle(label: "Bordes", isOn: Binding(get: { vm.showHudOutline }, set: { vm.setShowHudOutline($0) }))
                    PushPillToggle(label: "Live", isOn: Binding(get: { vm.hudLock }, set: { vm.setHudLock($0) }))
                    Button(aspectTitle) { vm.setFillMode(vm.fillMode == 1 ? 0 : 1) }.buttonStyle(SecondaryButtonStyle())
                    Spacer(minLength: 4)
                    if vm.snapshot.sourceKind == "xbox" {
                        Button(vm.powerBusy ? "…" : "Reposo") { vm.sleepSelectedConsole() }
                            .buttonStyle(WarnButtonStyle()).disabled(vm.powerBusy)
                    }
                    Button("Stats") { vm.setShowStats(!vm.showStats) }.buttonStyle(SecondaryButtonStyle())
                }
            }
            .padding(.horizontal, 10).padding(.vertical, 7)
            .frame(width: maxWidth)
        }
        .background(Color(red: 0.055, green: 0.062, blue: 0.08).opacity(isFullscreen ? 0.88 : 0.94))
        .clipShape(RoundedRectangle(cornerRadius: isFullscreen ? 12 : 0))
        .overlay(
            Group {
                if isFullscreen {
                    RoundedRectangle(cornerRadius: 12).stroke(PushTheme.stroke, lineWidth: 1)
                } else {
                    Rectangle().frame(height: 1).foregroundColor(PushTheme.stroke)
                }
            },
            alignment: isFullscreen ? .center : .bottom
        )
        .onHover { hovering in
            if hovering {
                hideWorkItem?.cancel()
            } else {
                scheduleAutoHideIfNeeded()
            }
        }
    }

    private var statsOverlay: some View {
        let s = vm.snapshot
        let modeBadge: String = {
            if vm.targetMode == 0 { return "Directo 0 ms" }
            if s.autoPassthrough { return "Auto-Passthrough 0 ms" }
            if s.pushFlowActive { return "PushFlow IA (M4 ANE)" }
            return s.metalGpuActive ? "Metal 8×8 GPU" : "CPU"
        }()
        let syncBadge = vm.directPresent ? " · VSync Off (2-Buf)" : ""
        return VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                Text("PushFPS").font(.system(size: 12, weight: .black)).foregroundColor(PushTheme.accent)
                Text("\(s.width)×\(s.height) → \(vm.upscaleLabel)\(s.metalFXActive ? " MetalFX" : "")")
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .foregroundColor(s.metalFXActive ? PushTheme.accent : PushTheme.text1)
                if s.sourceKind == "xbox" {
                    Text(s.xboxHardwareDecode ? "VideoToolbox HW" : "SW")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor(PushTheme.accent)
                }
                Text("· \(modeBadge)\(syncBadge)")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundColor((s.autoPassthrough || vm.targetMode == 0 || s.pushFlowActive) ? PushTheme.accent : PushTheme.text2)
            }
            Text(String(format: "Juego: %.1f FPS  →  Salida: %.1f FPS  (Señal %.0f Hz)", s.contentFps, s.outputFps, s.transportFps))
            Text(String(format: "Motor Metal: %.2f ms mov · %.1f ms latencia · Pantalla %d Hz", s.estimateMs, s.latencyMs, vm.screenMaxHz))
            if vm.targetMode == 2 && vm.screenMaxHz < 115 {
                Text("120 FPS activo (4× para OBS / menor lag) · Tu pantalla actual es de \(vm.screenMaxHz) Hz físicos")
                    .foregroundColor(PushTheme.warn)
            }
            if s.sourceKind == "xbox" {
                Text(String(format: "Xbox Red: %.1f ms RTT · %.1f Mbps · Decode %.1f ms · Err %llu%@",
                            s.rttMs, s.videoMbps, s.decodeMs, s.decodeErrors,
                            s.awdlSuppressed ? " · AWDL Pausado (0 ms)" : ""))
                if s.wifiBurstMs >= 42.0 && !s.awdlSuppressed {
                    Text(String(format: "Wi-Fi macOS (AirDrop/AWDL): pulsos %.0f ms · amortiguado · autorizá Auto-pausar AWDL en Inicio", s.wifiBurstMs))
                        .foregroundColor(PushTheme.warn)
                }
            }
        }
        .font(.system(size: 11.5, design: .monospaced))
        .foregroundColor(PushTheme.text1)
        .padding(10)
        .background(Color.black.opacity(0.76))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(PushTheme.accent.opacity(0.35), lineWidth: 1))
        .cornerRadius(8)
    }

    private var benchmarkProgressBanner: some View {
        let s = vm.snapshot
        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                Text("BENCHMARK \(vm.benchmarkStepIndex + 1)/\(max(1, vm.benchmarkTotalSteps))")
                    .font(.system(size: 11.5, weight: .black, design: .monospaced))
                    .foregroundColor(PushTheme.accentDark)
                    .padding(.horizontal, 8).padding(.vertical, 3)
                    .background(PushTheme.accent)
                    .cornerRadius(6)
                Text(vm.benchmarkStepName)
                    .font(.system(size: 13.5, weight: .bold))
                    .foregroundColor(PushTheme.text1)
                Spacer()
                Text(vm.benchmarkWarmingUp
                     ? "Calentando… (\(vm.benchmarkStepRemainingSec) s)"
                     : "Midiendo… \(vm.benchmarkStepRemainingSec) s restantes")
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .foregroundColor(vm.benchmarkWarmingUp ? PushTheme.warn : PushTheme.accent)
                Button("Cancelar") { vm.cancelBenchmark() }
                    .buttonStyle(SecondaryButtonStyle())
            }
            ProgressView(value: vm.benchmarkStepProgress)
                .tint(PushTheme.accent)
            HStack(spacing: 16) {
                Text(String(format: "Res: %dx%d", s.width, s.height))
                Text(String(format: "Salida: %.1f FPS", s.outputFps))
                Text(String(format: "Motor: %.2f ms", s.estimateMs))
                Text(String(format: "Latencia: %.1f ms", s.latencyMs))
                Spacer()
                Text("No cierres la ventana; al terminar verás el dashboard completo.")
                    .foregroundColor(PushTheme.text3)
            }
            .font(.system(size: 11.5, design: .monospaced))
            .foregroundColor(PushTheme.text2)
        }
        .padding(14)
        .frame(maxWidth: 760)
        .background(Color(red: 0.055, green: 0.065, blue: 0.088).opacity(0.94))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(PushTheme.accent.opacity(0.55), lineWidth: 1.2))
        .cornerRadius(12)
    }

    private func toggleFullscreen() {
        NSApp.keyWindow?.toggleFullScreen(nil)
    }
}

// MARK: - Reusable Styled Components

struct PushSegmentedControl: View {
    let options: [(Int, String)]
    @Binding var selection: Int
    var compact: Bool = false

    var body: some View {
        HStack(spacing: 2) {
            ForEach(options, id: \.0) { value, label in
                let active = (selection == value)
                Button {
                    selection = value
                } label: {
                    Text(label)
                        .font(.system(size: compact ? 11.5 : 12.5, weight: active ? .bold : .semibold))
                        .foregroundColor(active ? PushTheme.accentDark : PushTheme.text2)
                        .padding(.horizontal, compact ? 9 : 12)
                        .padding(.vertical, compact ? 5 : 6)
                        .background(active ? PushTheme.accent : Color.clear)
                        .cornerRadius(6)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
        .padding(3)
        .background(Color.white.opacity(0.06))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(PushTheme.stroke, lineWidth: 1))
        .cornerRadius(8)
    }
}

struct PushPillToggle: View {
    let label: String
    @Binding var isOn: Bool

    var body: some View {
        Button {
            isOn.toggle()
        } label: {
            HStack(spacing: 5) {
                Circle()
                    .fill(isOn ? PushTheme.accent : Color.white.opacity(0.25))
                    .frame(width: 6, height: 6)
                Text(label)
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundColor(isOn ? PushTheme.text1 : PushTheme.text3)
            }
            .padding(.horizontal, 8).padding(.vertical, 5)
            .background(isOn ? PushTheme.accent.opacity(0.14) : Color.white.opacity(0.05))
            .overlay(RoundedRectangle(cornerRadius: 7).stroke(isOn ? PushTheme.accent.opacity(0.55) : PushTheme.stroke, lineWidth: 1))
            .cornerRadius(7)
        }
        .buttonStyle(.plain)
    }
}

struct WarnButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var enabled
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12, weight: .semibold))
            .foregroundColor(PushTheme.warn.opacity(enabled ? 1.0 : 0.4))
            .padding(.horizontal, 11).padding(.vertical, 6)
            .background(PushTheme.warn.opacity(configuration.isPressed ? 0.24 : 0.14))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(PushTheme.warn.opacity(0.5), lineWidth: 1))
            .cornerRadius(8)
    }
}

struct SectionCard<Content: View>: View {
    let title: String
    let subtitle: String
    @ViewBuilder let content: () -> Content

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 16, weight: .bold)).foregroundColor(PushTheme.text1)
                Text(subtitle).font(.system(size: 12)).foregroundColor(PushTheme.text3)
            }
            content()
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(PushTheme.card)
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(PushTheme.stroke, lineWidth: 1))
        .cornerRadius(12)
    }
}

struct PrimaryButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var enabled
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 13, weight: .bold))
            .foregroundColor(PushTheme.accentDark)
            .padding(.horizontal, 14).padding(.vertical, 8)
            .background(PushTheme.accent.opacity(enabled ? (configuration.isPressed ? 0.78 : 1.0) : 0.35))
            .cornerRadius(8)
    }
}

struct SecondaryButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var enabled
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12.5, weight: .semibold))
            .foregroundColor(PushTheme.text1.opacity(enabled ? 1.0 : 0.4))
            .padding(.horizontal, 12).padding(.vertical, 7)
            .background(PushTheme.cardAlt.opacity(configuration.isPressed ? 0.7 : 1.0))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(PushTheme.stroke, lineWidth: 1))
            .cornerRadius(8)
    }
}

// MARK: - Benchmark Results Dashboard

struct BenchmarkDashboardView: View {
    @ObservedObject var vm: PushFPSViewModel
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .center) {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 8) {
                        Text("Dashboard de Benchmark")
                            .font(.system(size: 20, weight: .bold))
                            .foregroundColor(PushTheme.text1)
                        Text(vm.metalDeviceName)
                            .font(.system(size: 11.5, weight: .bold))
                            .foregroundColor(PushTheme.accentDark)
                            .padding(.horizontal, 8).padding(.vertical, 3)
                            .background(PushTheme.accent)
                            .cornerRadius(6)
                    }
                    Text("\(vm.benchmarkSourceLabel) · Pantalla \(vm.screenMaxHz) Hz · 30 s por modo (\(vm.benchmarkResults.count) perfiles medidos)")
                        .font(.system(size: 12))
                        .foregroundColor(PushTheme.text2)
                }
                Spacer()
                Button(copied ? "Copiado ✓" : "Copiar resumen") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(vm.benchmarkSummaryText(), forType: .string)
                    copied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) { copied = false }
                }
                .buttonStyle(SecondaryButtonStyle())
                Button("Cerrar") { vm.showBenchmarkDashboard = false }
                    .buttonStyle(PrimaryButtonStyle())
            }

            // Auto-recommendations tailored to this exact Mac
            if vm.bestLatencyResult != nil || vm.bestQualityResult != nil {
                HStack(spacing: 12) {
                    if let bestLat = vm.bestLatencyResult {
                        recommendationCard(
                            badge: "MEJOR LATENCIA",
                            title: bestLat.profile.name,
                            detail: String(format: "%.1f FPS · %.1f ms latencia · %.2f ms motor", bestLat.avgOutFps, bestLat.avgLatMs, bestLat.avgEstMs),
                            profile: bestLat.profile
                        )
                    }
                    if let bestQ = vm.bestQualityResult {
                        recommendationCard(
                            badge: "MEJOR CALIDAD 4K",
                            title: bestQ.profile.name,
                            detail: String(format: "%.1f FPS · %.1f ms latencia · %.2f ms motor", bestQ.avgOutFps, bestQ.avgLatMs, bestQ.avgEstMs),
                            profile: bestQ.profile
                        )
                    }
                }
            }

            // Results table
            VStack(spacing: 0) {
                HStack(spacing: 8) {
                    Text("Modo probado").frame(maxWidth: .infinity, alignment: .leading)
                    Text("Entrada").frame(width: 96, alignment: .leading)
                    Text("Salida").frame(width: 82, alignment: .leading)
                    Text("FPS (mín)").frame(width: 94, alignment: .trailing)
                    Text("Motor").frame(width: 68, alignment: .trailing)
                    Text("Latencia").frame(width: 72, alignment: .trailing)
                    Text("Estado").frame(width: 76, alignment: .center)
                    Text("").frame(width: 58)
                }
                .font(.system(size: 11, weight: .bold))
                .foregroundColor(PushTheme.text3)
                .padding(.horizontal, 12).padding(.vertical, 8)
                .background(PushTheme.cardAlt)

                Divider().background(PushTheme.stroke)

                ScrollView {
                    VStack(spacing: 0) {
                        ForEach(vm.benchmarkResults) { r in
                            HStack(spacing: 8) {
                                VStack(alignment: .leading, spacing: 1) {
                                    Text(r.profile.name)
                                        .font(.system(size: 12.5, weight: .semibold))
                                        .foregroundColor(PushTheme.text1)
                                        .lineLimit(1)
                                    Text("\(r.inputWidth)×\(r.inputHeight) @ \(String(format: "%.0f", r.avgSigHz)) Hz\(r.metalFXActive ? " · MetalFX" : "")")
                                        .font(.system(size: 10.5, design: .monospaced))
                                        .foregroundColor(PushTheme.text3)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)

                                Text(r.profile.inputLabel)
                                    .font(.system(size: 11.5)).foregroundColor(PushTheme.text2)
                                    .frame(width: 96, alignment: .leading)

                                Text(r.profile.outputLabel)
                                    .font(.system(size: 11.5)).foregroundColor(PushTheme.text2)
                                    .frame(width: 82, alignment: .leading)

                                Text(String(format: "%.1f (%.0f)", r.avgOutFps, r.minOutFps))
                                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                    .foregroundColor(PushTheme.text1)
                                    .frame(width: 94, alignment: .trailing)

                                Text(String(format: "%.2f ms", r.avgEstMs))
                                    .font(.system(size: 11.5, design: .monospaced))
                                    .foregroundColor(PushTheme.text2)
                                    .frame(width: 68, alignment: .trailing)

                                Text(String(format: "%.1f ms", r.avgLatMs))
                                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                    .foregroundColor(r.avgLatMs <= 22.0 ? PushTheme.accent : PushTheme.text1)
                                    .frame(width: 72, alignment: .trailing)

                                Text(r.verdictText)
                                    .font(.system(size: 11, weight: .bold))
                                    .foregroundColor(r.verdictColor)
                                    .padding(.horizontal, 6).padding(.vertical, 2)
                                    .background(r.verdictColor.opacity(0.14))
                                    .cornerRadius(5)
                                    .frame(width: 76, alignment: .center)

                                Button("Usar") { vm.applyBenchmarkProfile(r.profile) }
                                    .buttonStyle(SecondaryButtonStyle())
                                    .frame(width: 58)
                            }
                            .padding(.horizontal, 12).padding(.vertical, 8)
                            Divider().background(PushTheme.stroke)
                        }
                    }
                }
            }
            .background(PushTheme.card)
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(PushTheme.stroke, lineWidth: 1))
            .cornerRadius(10)

            if !vm.benchmarkJsonPath.isEmpty {
                Text("Reporte JSON guardado en: \(vm.benchmarkJsonPath)")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundColor(PushTheme.text3)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
        }
        .padding(20)
        .frame(minWidth: 880, minHeight: 540)
        .background(PushTheme.bg)
        .preferredColorScheme(.dark)
    }

    private func recommendationCard(badge: String, title: String, detail: String, profile: BenchmarkProfile) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text(badge)
                    .font(.system(size: 10, weight: .black, design: .monospaced))
                    .foregroundColor(PushTheme.accent)
                Text(title)
                    .font(.system(size: 13.5, weight: .bold))
                    .foregroundColor(PushTheme.text1)
                    .lineLimit(1)
                Text(detail)
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundColor(PushTheme.text2)
            }
            Spacer()
            Button("Aplicar") { vm.applyBenchmarkProfile(profile) }
                .buttonStyle(PrimaryButtonStyle())
        }
        .padding(12)
        .frame(maxWidth: .infinity)
        .background(PushTheme.card)
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(PushTheme.accent.opacity(0.4), lineWidth: 1))
        .cornerRadius(10)
    }
}

// MARK: - App Entry Point

@main
struct PushFPSMacApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate

    var body: some Scene {
        WindowGroup("PushFPS · macOS Xbox Edition") {
            ContentView()
        }
        .defaultSize(width: 1180, height: 740)
        .windowStyle(.titleBar)
        .commands {
            CommandGroup(after: .windowSize) {
                Button("Pantalla completa") {
                    NSApp.keyWindow?.toggleFullScreen(nil)
                }
                .keyboardShortcut("f", modifiers: [.command])
            }
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        DispatchQueue.main.async {
            for win in NSApp.windows {
                win.collectionBehavior.insert([.fullScreenPrimary, .fullScreenAllowsTiling])
                if !win.styleMask.contains(.fullScreen) && win.frame.width < 1140 {
                    var f = win.frame
                    f.size.width = 1180
                    f.size.height = max(f.size.height, 720)
                    win.setFrame(f, display: true)
                    win.center()
                }
            }
        }
    }
    func applicationWillTerminate(_ notification: Notification) {
        PushFPSBridge.shared().stopAll()
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}
