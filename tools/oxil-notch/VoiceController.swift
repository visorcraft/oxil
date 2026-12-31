// Coordinator for OXIL Voice inside oxil-notch:
// Manages ANE engine lifecycle, permissions, hotkey gestures, audio capture, auto-paste & 5-item RAM history.

import AppKit
import Foundation

enum VoiceUIState: Equatable {
    case idle
    case loading
    case listening(locked: Bool, elapsedSec: Double, levels: [Float])
    case transcribing
    case done(preview: String, latencyMs: Int, copiedOnly: Bool)
    case notice(message: String)
    case error(message: String)

    var isNotchVisible: Bool {
        switch self {
        case .idle, .loading:
            return false
        case .listening, .transcribing, .done, .notice, .error:
            return true
        }
    }
}

struct VoiceSnapshot {
    var enabled: Bool = false
    var state: VoiceUIState = .idle
    var modelReady: Bool = false
    var modelLoading: Bool = false
    var modelError: String? = nil
    var permissions: VoicePermissionsStatus = VoicePermissionsStatus.current()
    var hotkeyBadge: String = "FN"
    var languageBadge: String = "AUTO"
    var modeLabel: String = "CLEAN"
    var history: [VoiceHistoryItem] = []
    var lastCopiedId: UUID? = nil
}

final class VoiceController: @unchecked Sendable {
    private var config: VoiceConfig
    private let recorder = VoiceAudioRecorder()
    private let hotkeyMonitor: VoiceHotkeyMonitor
    private let engineQueue = DispatchQueue(label: "dev.oxil.voice.ane", qos: .userInitiated)

    // Stored as `AnyObject?` so VoiceController compiles cleanly across deployment targets
    // while strictly invoking `@available(macOS 15.0, *) VoiceAneEngine` on macOS 15+.
    private var aneEngineStorage: AnyObject?
    private var isEngineLoading = false
    private var engineError: String?

    private var state: VoiceUIState = .idle
    private var history: [VoiceHistoryItem] = []
    private var lastCopiedId: UUID?
    private var isPreRolling = false
    private var isCapturingVisible = false
    private var captureStartedAt: CFAbsoluteTime = 0
    private var currentLocked = false
    private var currentLevels: [Float] = [0.08, 0.08, 0.08, 0.08, 0.08]

    private var elapsedTimer: Timer?
    private var permissionTimer: Timer?
    private var resetWork: DispatchWorkItem?
    private var copiedFlashWork: DispatchWorkItem?

    var onUpdate: ((VoiceSnapshot) -> Void)?

    init(explicitModelDir: String? = nil) {
        self.config = VoiceConfig.load(explicitModelDir: explicitModelDir)
        self.hotkeyMonitor = VoiceHotkeyMonitor(kind: config.hotkey)
        wireCallbacks()
    }

    func start() {
        publish()
        hotkeyMonitor.start()
        loadEngineInBackground()

        // Periodically refresh macOS permission state & reload config changes cleanly
        permissionTimer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            self?.periodicRefresh()
        }
        if let t = permissionTimer {
            RunLoop.main.add(t, forMode: .common)
        }
    }

    func stop() {
        permissionTimer?.invalidate()
        permissionTimer = nil
        elapsedTimer?.invalidate()
        elapsedTimer = nil
        resetWork?.cancel()
        copiedFlashWork?.cancel()
        hotkeyMonitor.stop()
        recorder.stopAndDiscard()
    }

    func copyHistoryItem(at index: Int) {
        guard index >= 0, index < history.count else { return }
        let item = history[index]
        VoicePaster.copyToClipboard(item.text)
        lastCopiedId = item.id
        publish()
        copiedFlashWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            self?.lastCopiedId = nil
            self?.publish()
        }
        copiedFlashWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2, execute: work)
    }

    func fixMissingPermission() {
        let perms = VoicePermissionsStatus.current()
        if !perms.microphoneGranted {
            if perms.microphoneNotDetermined {
                VoicePermissionsStatus.requestMicrophone { [weak self] _ in
                    DispatchQueue.main.async { self?.periodicRefresh() }
                }
            } else {
                VoicePermissionsStatus.openMicrophoneSettings()
            }
            return
        }
        if !perms.accessibilityGranted {
            VoicePermissionsStatus.promptAccessibility()
            VoicePermissionsStatus.openAccessibilitySettings()
        }
    }

    private func wireCallbacks() {
        recorder.onLevels = { [weak self] levels in
            guard let self, self.isCapturingVisible else { return }
            self.currentLevels = levels
            let elapsed = max(0, CFAbsoluteTimeGetCurrent() - self.captureStartedAt)
            self.state = .listening(locked: self.currentLocked, elapsedSec: elapsed, levels: levels)
            self.publish()
        }

        hotkeyMonitor.onPreRollStart = { [weak self] in
            self?.beginPreRoll()
        }
        hotkeyMonitor.onListeningActivated = { [weak self] locked in
            self?.activateVisibleListening(locked: locked)
        }
        hotkeyMonitor.onDiscardPreRoll = { [weak self] in
            self?.discardPreRoll()
        }
        hotkeyMonitor.onCancelCapture = { [weak self] in
            self?.cancelCapture()
        }
        hotkeyMonitor.onCommitCapture = { [weak self] in
            self?.commitCapture()
        }
    }

    private func loadEngineInBackground() {
        guard #available(macOS 15.0, *) else {
            engineError = "Requires macOS 15+"
            publish()
            return
        }
        guard !isEngineLoading, aneEngineStorage == nil else { return }
        let modelDir = config.modelDirectory
        guard VoiceAneEngine.isPackComplete(at: modelDir) else {
            engineError = "Run `oxil voice setup`"
            publish()
            return
        }

        isEngineLoading = true
        engineError = nil
        publish()

        engineQueue.async { [weak self] in
            do {
                let engine = try VoiceAneEngine(modelDirectory: modelDir, computeUnits: .cpuAndNeuralEngine)
                engine.warmUp()
                DispatchQueue.main.async {
                    guard let self else { return }
                    self.aneEngineStorage = engine
                    self.isEngineLoading = false
                    self.engineError = nil
                    self.publish()
                }
            } catch {
                DispatchQueue.main.async {
                    guard let self else { return }
                    self.isEngineLoading = false
                    self.engineError = "ANE load error"
                    self.publish()
                }
            }
        }
    }

    private func periodicRefresh() {
        let latest = VoiceConfig.load()
        if latest.hotkey != config.hotkey {
            hotkeyMonitor.updateKind(latest.hotkey)
        }
        let dirChanged = latest.modelDirectory.path != config.modelDirectory.path
        config = latest
        hotkeyMonitor.retryEventTapIfNeeded()
        if (aneEngineStorage == nil && !isEngineLoading) || dirChanged {
            if dirChanged { aneEngineStorage = nil }
            loadEngineInBackground()
        }
        publish()
    }

    private func beginPreRoll() {
        guard case .transcribing = state else {
            startPreRollInternal()
            return
        }
    }

    private func startPreRollInternal() {
        let perms = VoicePermissionsStatus.current()
        guard perms.microphoneGranted else {
            if perms.microphoneNotDetermined {
                VoicePermissionsStatus.requestMicrophone { [weak self] _ in
                    DispatchQueue.main.async { self?.publish() }
                }
            }
            return
        }
        guard !isPreRolling else { return }
        do {
            try recorder.start()
            isPreRolling = true
            captureStartedAt = CFAbsoluteTimeGetCurrent()
        } catch {
            isPreRolling = false
        }
    }

    private func activateVisibleListening(locked: Bool) {
        resetWork?.cancel()
        resetWork = nil

        let perms = VoicePermissionsStatus.current()
        if !perms.microphoneGranted {
            hotkeyMonitor.forceReset()
            showTransient(.error(message: "Allow Microphone"), duration: 2.4)
            return
        }
        if aneEngineStorage == nil {
            hotkeyMonitor.forceReset()
            recorder.stopAndDiscard()
            isPreRolling = false
            let msg = isEngineLoading ? "Warming ANE…" : "Run oxil voice setup"
            showTransient(.notice(message: msg), duration: 2.0)
            return
        }

        if !isPreRolling {
            do {
                try recorder.start()
                isPreRolling = true
                captureStartedAt = CFAbsoluteTimeGetCurrent()
            } catch {
                hotkeyMonitor.forceReset()
                showTransient(.error(message: "Mic unavailable"), duration: 2.0)
                return
            }
        }

        isCapturingVisible = true
        currentLocked = locked
        currentLevels = [0.14, 0.22, 0.28, 0.22, 0.14]
        NSHapticFeedbackManager.defaultPerformer.perform(.generic, performanceTime: .now)
        state = .listening(locked: locked, elapsedSec: 0, levels: currentLevels)
        publish()

        elapsedTimer?.invalidate()
        elapsedTimer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            guard let self, self.isCapturingVisible else { return }
            let elapsed = max(0, CFAbsoluteTimeGetCurrent() - self.captureStartedAt)
            self.state = .listening(locked: self.currentLocked, elapsedSec: elapsed, levels: self.currentLevels)
            self.publish()
        }
        if let t = elapsedTimer {
            RunLoop.main.add(t, forMode: .common)
        }
    }

    private func discardPreRoll() {
        elapsedTimer?.invalidate()
        elapsedTimer = nil
        isCapturingVisible = false
        if isPreRolling {
            recorder.stopAndDiscard()
            isPreRolling = false
        }
    }

    private func cancelCapture() {
        discardPreRoll()
        state = .idle
        publish()
    }

    private func commitCapture() {
        elapsedTimer?.invalidate()
        elapsedTimer = nil
        isCapturingVisible = false

        guard isPreRolling else {
            state = .idle
            publish()
            return
        }
        isPreRolling = false
        let capture = recorder.stopAndCollect()

        // Guard against accidental micro-presses (< 200 ms) or dead silence
        if capture.durationSeconds < 0.20 || capture.peakAmplitude < 0.004 {
            state = .idle
            publish()
            return
        }

        guard #available(macOS 15.0, *), let engine = aneEngineStorage as? VoiceAneEngine else {
            showTransient(.error(message: "ANE not ready"), duration: 1.8)
            return
        }

        state = .transcribing
        publish()

        let langArg = config.languageArg
        let mode = config.mode
        let samples = capture.samples

        engineQueue.async { [weak self] in
            do {
                let output = try engine.transcribe(samples: samples, language: langArg, mode: mode)
                DispatchQueue.main.async {
                    self?.handleTranscriptionSuccess(output)
                }
            } catch {
                DispatchQueue.main.async {
                    self?.showTransient(.error(message: "ANE failed"), duration: 2.2)
                }
            }
        }
    }

    private func handleTranscriptionSuccess(_ output: VoiceTranscriptionOutput) {
        let clean = output.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else {
            showTransient(.notice(message: "No speech"), duration: 0.9)
            return
        }

        let latencyMs = max(1, Int(output.totalMs.rounded()))
        let item = VoiceHistoryItem(text: clean, timestamp: Date(), latencyMs: latencyMs)
        history.insert(item, at: 0)
        if history.count > 5 {
            history.removeLast(history.count - 5)
        }

        let outcome = VoicePaster.pasteAtCursor(clean)
        let copiedOnly = (outcome == .copiedOnlyAccessibilityMissing)
        NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .now)

        let preview = clean.count > 26 ? String(clean.prefix(25)) + "…" : clean
        showTransient(.done(preview: preview, latencyMs: latencyMs, copiedOnly: copiedOnly), duration: copiedOnly ? 1.8 : 0.95)
    }

    private func showTransient(_ transient: VoiceUIState, duration: Double) {
        resetWork?.cancel()
        state = transient
        publish()

        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.resetWork = nil
            if !self.isCapturingVisible {
                self.state = .idle
                self.publish()
            }
        }
        resetWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + duration, execute: work)
    }

    private func publish() {
        let snap = VoiceSnapshot(
            enabled: true,
            state: state,
            modelReady: aneEngineStorage != nil,
            modelLoading: isEngineLoading,
            modelError: engineError,
            permissions: VoicePermissionsStatus.current(),
            hotkeyBadge: config.hotkey.badgeLabel,
            languageBadge: config.languageBadge,
            modeLabel: config.mode.rawValue.uppercased(),
            history: history,
            lastCopiedId: lastCopiedId
        )
        onUpdate?(snap)
    }
}
