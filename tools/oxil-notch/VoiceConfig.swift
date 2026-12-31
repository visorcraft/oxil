import AppKit
import ApplicationServices
import AVFoundation
import Foundation

enum VoiceHotkeyKind: String, Sendable {
    case fn = "fn"
    case rightOption = "right_option"
    case rightCommand = "right_command"
    case ctrlSpace = "ctrl_space"

    var badgeLabel: String {
        switch self {
        case .fn: return "FN"
        case .rightOption: return "R-OPT"
        case .rightCommand: return "R-CMD"
        case .ctrlSpace: return "⌃SPC"
        }
    }
}

enum VoiceModeKind: String, Sendable {
    case clean = "clean"
    case verbatim = "verbatim"
}

struct VoiceConfig: Sendable {
    var hotkey: VoiceHotkeyKind = .fn
    var language: String = "auto"
    var mode: VoiceModeKind = .clean
    var modelDirectory: URL

    var languageArg: String? {
        let lower = language.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if lower.isEmpty || lower == "auto" || lower == "unklang" { return nil }
        return lower
    }

    var languageBadge: String {
        let lower = language.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return (lower.isEmpty || lower == "auto" || lower == "unklang") ? "AUTO" : lower.uppercased()
    }

    static func load(explicitModelDir: String? = nil) -> VoiceConfig {
        let home = NSHomeDirectory()
        let configPath = (home as NSString).appendingPathComponent(".config/oxil/config.json")
        var hotkey: VoiceHotkeyKind = .fn
        var language = "auto"
        var mode: VoiceModeKind = .clean
        var cfgModelDir: String?

        if let data = try? Data(contentsOf: URL(fileURLWithPath: configPath)),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let raw = obj["voice_hotkey"] as? String,
               let parsed = VoiceHotkeyKind(rawValue: raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()) {
                hotkey = parsed
            }
            if let raw = obj["voice_language"] as? String, !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                language = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            }
            if let raw = obj["voice_mode"] as? String,
               let parsed = VoiceModeKind(rawValue: raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()) {
                mode = parsed
            }
            if let raw = obj["voice_model_dir"] as? String, !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                cfgModelDir = raw
            }
        }

        let resolved = resolveModelDirectory(explicit: explicitModelDir ?? cfgModelDir)
        return VoiceConfig(hotkey: hotkey, language: language, mode: mode, modelDirectory: resolved)
    }

    static func resolveModelDirectory(explicit: String? = nil) -> URL {
        let home = NSHomeDirectory()
        let fm = FileManager.default
        let envDir = ProcessInfo.processInfo.environment["OXIL_VOICE_MODEL"]
        let candidates: [String] = [
            explicit,
            envDir,
            (home as NSString).appendingPathComponent(".cache/oxil/models/cohere-transcribe-2.0-nano-ane"),
            (home as NSString).appendingPathComponent("models/cohere-transcribe-2.0-nano-ane"),
        ].compactMap { raw in
            guard let r = raw, !r.isEmpty else { return nil }
            return (r as NSString).expandingTildeInPath
        }
        for path in candidates {
            let url = URL(fileURLWithPath: path)
            if fm.fileExists(atPath: url.appendingPathComponent("decoder_meta.json").path) {
                return url
            }
            let nested = url.appendingPathComponent("int8_pure_ane")
            if fm.fileExists(atPath: nested.appendingPathComponent("decoder_meta.json").path) {
                return nested
            }
        }
        let fallback = candidates.first
            ?? (home as NSString).appendingPathComponent(".cache/oxil/models/cohere-transcribe-2.0-nano-ane")
        return URL(fileURLWithPath: fallback)
    }
}

struct VoicePermissionsStatus: Equatable, Sendable {
    let microphoneGranted: Bool
    let microphoneNotDetermined: Bool
    let accessibilityGranted: Bool

    var allReady: Bool { microphoneGranted && accessibilityGranted }

    static func current() -> VoicePermissionsStatus {
        let mic = AVCaptureDevice.authorizationStatus(for: .audio)
        let ax = AXIsProcessTrusted()
        return VoicePermissionsStatus(
            microphoneGranted: mic == .authorized,
            microphoneNotDetermined: mic == .notDetermined,
            accessibilityGranted: ax
        )
    }

    static func requestMicrophone(completion: @escaping @Sendable (Bool) -> Void) {
        AVCaptureDevice.requestAccess(for: .audio) { granted in
            completion(granted)
        }
    }

    static func promptAccessibility() {
        let key = "AXTrustedCheckOptionPrompt" as CFString
        let opts = [key: kCFBooleanTrue as Any] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(opts)
    }

    static func openMicrophoneSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone") {
            NSWorkspace.shared.open(url)
        }
    }

    static func openAccessibilitySettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
    }
}

struct VoiceHistoryItem: Identifiable, Sendable {
    let id = UUID()
    let text: String
    let timestamp: Date
    let latencyMs: Int
}
