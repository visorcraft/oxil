# OXIL Voice (`v0.3.12`) — Local ANE Voice Dictation Design

Date: 2026-12-29  
Status: Approved for implementation (`feat/v0312-oxil-voice`)

## 1. Goal

Provide a free, 100% local, macOS-native voice dictation experience (comparable to Superwhisper / Willow) inside `oxil-notch`, running **Cohere Transcribe 2.0 Nano** exclusively on the **Apple Neural Engine (ANE)** so it consumes **0% GPU** (zero contention with active local LLMs like Qwen 4, Mistral 5, or Gemma 4) and operates **24/7 even when `oxil-server` is stopped**.

## 2. Architecture & Data Flow

```text
Global Hotkey (CGEventTap / NSEvent flagsChanged)
  │  Hold Fn (PTT) | Double-tap Fn (Hands-free LOCK) | Esc (Cancel)
  ▼
VoiceAudio (AVAudioEngine, 16 kHz mono Float32)
  │  60 fps 5-band RMS level -> Notch waveform
  │  PCM buffer + silence-boundary chunking (>35s)
  ▼
VoiceAneEngine (CoreML.framework + Accelerate/vDSP, macOS 15+)
  │  Pack: Cohere Transcribe 2.0 Nano `int8_pure_ane` (Apache-2.0, ~442 MB)
  │  MLComputeUnits.cpuAndNeuralEngine -> 100% ANE, 0% GPU, <180 MiB RAM
  │  4 buckets (enc_2s / 6s / 16s / 35s) + stateful MLState decoder + INT8 embeddings
  │  14 languages (FR/EN/ES/DE/IT/PT/NL/PL/JA/KO/ZH/AR/VI/EL), auto-detect, clean/verbatim
  ▼
VoicePaster + In-Memory History (5 latest dictations)
  │  Save NSPasteboard -> write text w/ org.nspasteboard.TransientType -> Cmd+V -> restore (~180 ms)
  │  Keep last 5 dictations in RAM (never written to disk), 1-click copy in expanded notch panel
```

## 3. UX & Notch Integration

- **Rest state**:
  - When `oxil-server` is online: regular OXIL LLM/HYPREX telemetry HUD.
  - When `oxil-server` is offline (`oxil voice start` / LaunchAgent): notch stays cleanly collapsed/invisible until triggered (or hovered to inspect Voice status & 5-item history).
- **Active dictation states**:
  - `listening` (PTT / `LOCK`): morphs out of the notch with live 5-bar waveform, elapsed timer, language pill (`AUTO`/`FR`/`EN`), and `LOCK` badge in double-tap mode.
  - `transcribing`: subtle shimmer on the bottom lip (`ANE…`, ~75–250 ms).
  - `done`: brief `✓` preview flash (~0.9 s), then returns smoothly to previous state.
- **Anti-false-trigger guards**:
  - Any other key pressed while holding `Fn` (e.g. `Fn+Backspace`, `Fn+Arrow`, `Fn+F11`) cancels capture immediately.
  - Utterances shorter than 200 ms or pure silence paste nothing.
- **macOS Permissions**:
  - Microphone (`AVCaptureDevice`) + Accessibility (`AXIsProcessTrusted`, for global hotkey + synthetic `Cmd+V`).
  - Missing permissions surface clear status and 1-click deep links to macOS System Settings.

## 4. CLI & Configuration

- Config keys in `~/.config/oxil/config.json`:
  - `voice_hotkey`: `fn` (default) | `right_option` | `right_command` | `ctrl_space`
  - `voice_language`: `auto` (default) | `fr` | `en` | `es` | `de` | `it` | `pt` | `nl` | `pl` | `ja` | `ko` | `zh` | `ar` | `vi` | `el`
  - `voice_mode`: `clean` (default, punctuated) | `verbatim`
- CLI commands:
  - `oxil models pull transcribe-nano-ane` (downloads core 6 files of `typealias/cohere-transcribe-2.0-nano-CoreML` `int8_pure_ane/`, ~442 MB, Apache-2.0)
  - `oxil voice setup` (downloads pack if missing, checks Microphone/Accessibility, warms ANE cache once)
  - `oxil voice start | stop | status`
  - `oxil voice autostart [on|off]` (macOS LaunchAgent `~/Library/LaunchAgents/dev.oxil.voice.plist`)
  - `oxil voice test <wav> [--language <lang>] [--mode clean|verbatim]` (invokes `oxil-notch --transcribe` directly on ANE and prints text + latency/RTFx)

## 5. Verification Criteria

1. Rust workspace CI green: `cargo fmt --all -- --check`, `scripts/check_line_limits.sh`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`.
2. Swift release build green with `-framework CoreML -framework AVFoundation -framework Accelerate -framework Carbon`.
3. Live end-to-end ANE test on Apple Silicon (`oxil voice test`) with real French & English 16 kHz WAV clips: accurate punctuated transcription, <300 ms latency on short clips, 0% GPU usage.
4. Live notch verification: `oxil voice status` + `oxil-notch --voice` smoke run.
