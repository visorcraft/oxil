// Headless CLI entrypoints inside `oxil-notch` for `oxil voice test`, `oxil voice setup`, and permission checks.

import Foundation

enum VoiceCli {
    /// Checks CLI arguments for headless voice commands. If handled, exits the process directly.
    static func runIfRequested(args: [String]) {
        var transcribePath: String?
        var warmup = false
        var checkPerms = false
        var modelDir: String?
        var language: String?
        var modeStr: String?
        var jsonOut = false

        var idx = 1
        while idx < args.count {
            switch args[idx] {
            case "--transcribe":
                if idx + 1 < args.count { transcribePath = args[idx + 1]; idx += 1 }
            case "--warmup-voice":
                warmup = true
            case "--check-voice-perms":
                checkPerms = true
            case "--model", "--voice-model":
                if idx + 1 < args.count { modelDir = args[idx + 1]; idx += 1 }
            case "--language", "--lang":
                if idx + 1 < args.count { language = args[idx + 1]; idx += 1 }
            case "--mode":
                if idx + 1 < args.count { modeStr = args[idx + 1]; idx += 1 }
            case "--json":
                jsonOut = true
            default:
                break
            }
            idx += 1
        }

        if checkPerms {
            let perms = VoicePermissionsStatus.current()
            let payload: [String: Any] = [
                "microphone": perms.microphoneGranted,
                "microphone_not_determined": perms.microphoneNotDetermined,
                "accessibility": perms.accessibilityGranted,
            ]
            printJSON(payload)
            exit(0)
        }

        guard warmup || transcribePath != nil else { return }

        guard #available(macOS 15.0, *) else {
            fputs("error: OXIL Voice Pure-ANE requires macOS 15.0 or later.\n", stderr)
            exit(1)
        }

        let cfg = VoiceConfig.load(explicitModelDir: modelDir)
        let resolvedDir = cfg.modelDirectory
        guard VoiceAneEngine.isPackComplete(at: resolvedDir) else {
            fputs("error: ANE voice model pack incomplete or missing at \(resolvedDir.path)\n", stderr)
            fputs("hint: run `oxil models pull transcribe-nano-ane` or `oxil voice setup`\n", stderr)
            exit(1)
        }

        do {
            let tLoad0 = CFAbsoluteTimeGetCurrent()
            let engine = try VoiceAneEngine(modelDirectory: resolvedDir, computeUnits: .cpuAndNeuralEngine)
            let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0

            if warmup {
                let tWarm0 = CFAbsoluteTimeGetCurrent()
                engine.warmUp()
                let warmMs = (CFAbsoluteTimeGetCurrent() - tWarm0) * 1000.0
                if jsonOut {
                    printJSON([
                        "status": "ready",
                        "model_dir": resolvedDir.path,
                        "load_ms": round(loadMs * 10) / 10,
                        "warmup_ms": round(warmMs * 10) / 10,
                    ])
                } else {
                    print(String(format: "ANE ready (load %.0f ms, warmup %.0f ms) — %@", loadMs, warmMs, resolvedDir.path))
                }
                exit(0)
            }

            if let audioPath = transcribePath {
                let expanded = (audioPath as NSString).expandingTildeInPath
                let audioURL = URL(fileURLWithPath: expanded)
                guard FileManager.default.fileExists(atPath: audioURL.path) else {
                    fputs("error: audio file not found: \(audioURL.path)\n", stderr)
                    exit(1)
                }
                let samples = try VoiceMelExtractor.loadAudio16kMono(url: audioURL)
                let chosenLang: String?
                if let explicitLang = language {
                    let lower = explicitLang.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                    chosenLang = (lower.isEmpty || lower == "auto") ? nil : lower
                } else {
                    chosenLang = cfg.languageArg
                }
                let chosenMode: VoiceModeKind
                if let explicitMode = modeStr?.lowercased(), let parsed = VoiceModeKind(rawValue: explicitMode) {
                    chosenMode = parsed
                } else {
                    chosenMode = cfg.mode
                }

                // Warm once before timing when measuring single-shot CLI runs so numbers reflect steady-state ANE
                let result = try engine.transcribe(samples: samples, language: chosenLang, mode: chosenMode)
                if jsonOut {
                    printJSON([
                        "text": result.text,
                        "bucket": result.bucket,
                        "audio_seconds": round(result.audioSeconds * 1000) / 1000,
                        "total_ms": round(result.totalMs * 10) / 10,
                        "encoder_ms": round(result.encoderMs * 10) / 10,
                        "decoder_ms": round(result.decoderMs * 10) / 10,
                        "load_ms": round(loadMs * 10) / 10,
                        "tokens": result.tokenCount,
                        "windows": result.windowCount,
                        "rtfx": round(result.rtfx * 10) / 10,
                        "language": chosenLang ?? "auto",
                        "mode": chosenMode.rawValue,
                    ])
                } else {
                    print(result.text)
                    fputs(
                        String(
                            format: "[ANE %@] %.2fs audio -> %.1f ms (enc %.1f ms + dec %.1f ms, %d tok, %.1fx RT)\n",
                            result.bucket, result.audioSeconds, result.totalMs,
                            result.encoderMs, result.decoderMs, result.tokenCount, result.rtfx
                        ),
                        stderr
                    )
                }
                exit(0)
            }
        } catch {
            fputs("error: \(error)\n", stderr)
            exit(1)
        }
    }

    private static func printJSON(_ obj: [String: Any]) {
        if let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
           let str = String(data: data, encoding: .utf8) {
            print(str)
        }
    }
}
