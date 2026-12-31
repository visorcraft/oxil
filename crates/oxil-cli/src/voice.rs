//! Local Apple Neural Engine voice dictation lifecycle (`oxil voice`).
//!
//! Runs Cohere Transcribe 2.0 Nano Core ML Pure-ANE inside `oxil-notch` (`0%` GPU usage)
//! so global push-to-talk / hands-free dictation works 24/7 even while `oxil-server` is stopped.

use std::fs;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use clap::Subcommand;
use serde::Deserialize;

use crate::discover::{dir_size_bytes, expand_tilde, format_bytes, home_dir, state_dir};
use crate::models::{self, PullOpts};
use crate::notch;
use crate::server::ServerConfig;
use crate::user_config;

/// Hugging Face repository hosting the Apache-2.0 Core ML Pure-ANE pack.
pub(crate) const VOICE_ANE_REPO: &str = "typealias/cohere-transcribe-2.0-nano-CoreML";
/// Canonical folder name inside `~/.cache/oxil/models/`.
pub(crate) const VOICE_ANE_FOLDER: &str = "cohere-transcribe-2.0-nano-ane";
const LAUNCH_AGENT_LABEL: &str = "dev.oxil.voice";

/// Supported language codes for Cohere Transcribe 2.0 Nano (plus `auto` detection).
pub(crate) const VOICE_LANGUAGES: &[&str] = &[
    "auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// Supported global hotkey presets for `voice_hotkey`.
pub(crate) const VOICE_HOTKEYS: &[&str] = &["fn", "right_option", "right_command", "ctrl_space"];

/// Supported transcription styles for `voice_mode`.
pub(crate) const VOICE_MODES: &[&str] = &["clean", "verbatim"];

/// Subcommands for `oxil voice`.
#[derive(Debug, Subcommand)]
pub enum VoiceAction {
    /// Download the Pure-ANE model pack (~442 MB), warm up the ANE cache, and check macOS permissions.
    #[command(
        about = "Download ANE voice pack (~442 MB), warm up Core ML, and check macOS permissions"
    )]
    Setup {
        /// Skip the one-time Core ML ANE warm-up pass after downloading.
        #[arg(long)]
        no_warmup: bool,
    },
    /// Start `oxil-notch` with OXIL Voice enabled (runs 24/7 on ANE even when `oxil-server` is stopped).
    #[command(about = "Start oxil-notch with 24/7 ANE voice dictation enabled")]
    Start {
        /// Keep the notch pill visible at rest instead of hiding until Fn / hover / LLM activity.
        #[arg(long)]
        always_show: bool,
        /// Target display (`auto` follows primary display; `built-in` locks to MacBook physical notch).
        #[arg(long, value_name = "SCREEN")]
        screen: Option<String>,
    },
    /// Stop the running `oxil-notch` / OXIL Voice daemon.
    #[command(about = "Stop the running oxil-notch / OXIL Voice daemon")]
    Stop,
    /// Show OXIL Voice status, ANE model pack, macOS permissions, hotkey/language config, and autostart.
    #[command(about = "Show OXIL Voice status, ANE pack, permissions, and autostart state")]
    Status,
    /// Install or remove the macOS LaunchAgent (`~/Library/LaunchAgents/dev.oxil.voice.plist`).
    #[command(about = "Manage macOS login autostart (`on`, `off`, or omit to inspect)")]
    Autostart {
        /// Desired state (`on` or `off`). Omit to inspect current autostart state.
        #[arg(value_name = "ON|OFF")]
        state: Option<String>,
    },
    /// Transcribe a local audio file (WAV/M4A/MP3/AIFF/CAF) directly on the Apple Neural Engine.
    #[command(about = "Test ANE transcription directly on a local audio file")]
    Test {
        /// Path to a local audio file (auto-resampled to 16 kHz mono).
        audio: PathBuf,
        /// Optional language override (`auto`, `fr`, `en`, `es`, `de`, ...).
        #[arg(long, short = 'l')]
        language: Option<String>,
        /// Optional style override (`clean` or `verbatim`).
        #[arg(long)]
        mode: Option<String>,
        /// Emit raw JSON metrics instead of formatted text.
        #[arg(long)]
        json: bool,
    },
}

/// Dispatches `oxil voice <action>` (defaults to `status` when omitted).
pub fn dispatch(cfg: &ServerConfig, action: Option<VoiceAction>) -> Result<(), String> {
    match action.unwrap_or(VoiceAction::Status) {
        VoiceAction::Setup { no_warmup } => cmd_setup(no_warmup),
        VoiceAction::Start {
            always_show,
            screen,
        } => cmd_start(cfg, !always_show, screen.as_deref()),
        VoiceAction::Stop => {
            cmd_stop();
            Ok(())
        }
        VoiceAction::Status => {
            cmd_status(cfg);
            Ok(())
        }
        VoiceAction::Autostart { state } => cmd_autostart(cfg, state.as_deref()),
        VoiceAction::Test {
            audio,
            language,
            mode,
            json,
        } => cmd_test(&audio, language.as_deref(), mode.as_deref(), json),
    }
}

/// Returns `true` when `raw` matches an OXIL Voice Pure-ANE preset alias.
pub(crate) fn is_voice_ane_preset(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "transcribe-nano-ane"
            | "voice"
            | "voice-ane"
            | "oxil-voice"
            | "cohere-transcribe-ane"
            | "cohere-transcribe-2-nano-ane"
    )
}

/// Default local cache directory for the Pure-ANE pack (`~/.cache/oxil/models/cohere-transcribe-2.0-nano-ane`).
pub(crate) fn default_voice_ane_dir() -> PathBuf {
    home_dir()
        .join(".cache")
        .join("oxil")
        .join("models")
        .join(VOICE_ANE_FOLDER)
}

/// Selective `hf download --include` filters that fetch ONLY the 6 core Pure-ANE files (~442 MB)
/// plus Apache-2.0 `LICENSE` and `NOTICE`.
pub(crate) fn voice_ane_hf_include_args() -> Vec<String> {
    let patterns = [
        "int8_pure_ane/encoder.mlmodelc/*",
        "int8_pure_ane/decoder.mlmodelc/*",
        "int8_pure_ane/embed_tokens_int8.bin",
        "int8_pure_ane/decoder_meta.json",
        "int8_pure_ane/assets/mel_filters.f32.bin",
        "int8_pure_ane/assets/decoder_tokenizer.json",
        "LICENSE",
        "NOTICE",
    ];
    let mut out = Vec::with_capacity(patterns.len() * 2);
    for pat in patterns {
        out.push("--include".to_owned());
        out.push(pat.to_owned());
    }
    out
}

/// Returns `true` if `dir` (or `dir/int8_pure_ane`) contains a complete Pure-ANE voice pack.
pub(crate) fn resolve_complete_ane_dir(dir: &Path) -> Option<PathBuf> {
    let candidates = [dir.to_path_buf(), dir.join("int8_pure_ane")];
    for c in candidates {
        let has_meta = c.join("decoder_meta.json").is_file();
        let has_tok = c.join("assets").join("decoder_tokenizer.json").is_file();
        let has_mel = c.join("assets").join("mel_filters.f32.bin").is_file();
        let has_embed =
            c.join("embed_tokens_int8.bin").is_file() || c.join("embed_tokens.f16.bin").is_file();
        let has_enc = c.join("encoder.mlmodelc").exists() || c.join("encoder.mlpackage").exists();
        let has_dec = c.join("decoder.mlmodelc").exists() || c.join("decoder.mlpackage").exists();
        if has_meta && has_tok && has_mel && has_embed && has_enc && has_dec {
            return Some(c);
        }
    }
    None
}

/// Searches explicit override, `$OXIL_VOICE_MODEL`, `config.json`, `~/.cache/oxil/models/`, and `~/models/`.
pub(crate) fn find_local_voice_ane(extra_dir: Option<&Path>) -> Option<PathBuf> {
    let saved = user_config::load();
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(d) = extra_dir {
        candidates.push(d.to_path_buf());
    }
    if let Ok(env_dir) = std::env::var("OXIL_VOICE_MODEL")
        && !env_dir.trim().is_empty()
    {
        candidates.push(expand_tilde(env_dir.trim()));
    }
    if let Some(ref cfg_dir) = saved.voice_model_dir
        && !cfg_dir.trim().is_empty()
    {
        candidates.push(expand_tilde(cfg_dir.trim()));
    }
    candidates.push(default_voice_ane_dir());
    candidates.push(home_dir().join("models").join(VOICE_ANE_FOLDER));

    for cand in candidates {
        if let Some(valid) = resolve_complete_ane_dir(&cand) {
            return Some(valid);
        }
    }
    None
}

fn voice_marker_file() -> PathBuf {
    state_dir().join("notch.voice")
}

fn launch_agent_plist_path() -> PathBuf {
    home_dir()
        .join("Library")
        .join("LaunchAgents")
        .join(format!("{LAUNCH_AGENT_LABEL}.plist"))
}

#[derive(Debug, Deserialize)]
struct PermsPayload {
    microphone: bool,
    accessibility: bool,
    #[serde(default)]
    microphone_not_determined: bool,
}

#[derive(Debug, Deserialize)]
struct TranscribePayload {
    text: String,
    bucket: String,
    audio_seconds: f64,
    total_ms: f64,
    encoder_ms: f64,
    decoder_ms: f64,
    load_ms: f64,
    tokens: usize,
    windows: usize,
    rtfx: f64,
    language: String,
    mode: String,
}

fn probe_permissions(notch_bin: &Path) -> Option<PermsPayload> {
    let out = Command::new(notch_bin)
        .arg("--check-voice-perms")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    serde_json::from_slice(&out.stdout).ok()
}

fn cmd_setup(no_warmup: bool) -> Result<(), String> {
    println!("OXIL Voice setup (Cohere Transcribe 2.0 Nano · Apple Neural Engine · 0% GPU)\n");

    let model_dir = if let Some(existing) = find_local_voice_ane(None) {
        let size = format_bytes(dir_size_bytes(&existing));
        println!(
            "  [1/3] ANE model pack : installed ({size}) at {}",
            existing.display()
        );
        existing
    } else {
        println!(
            "  [1/3] Downloading Pure-ANE model pack (~442 MB, Apache-2.0) -> {}...",
            default_voice_ane_dir().display()
        );
        models::cmd_pull(
            "transcribe-nano-ane",
            PullOpts {
                dir: None,
                dry_run: false,
                no_use: true,
                no_dflash: true,
                no_vision: true,
                no_audio: true,
            },
        )?;
        find_local_voice_ane(None).ok_or_else(|| {
            format!(
                "download completed, but expected ANE files were not found under {}",
                default_voice_ane_dir().display()
            )
        })?
    };

    let bin = notch::find_notch_bin()?;

    if no_warmup {
        println!("  [2/3] ANE warm-up    : skipped (--no-warmup)");
    } else {
        println!("  [2/3] Warming up Apple Neural Engine (first-run plan compile)...");
        let out = Command::new(&bin)
            .args([
                "--warmup-voice",
                "--model",
                &model_dir.display().to_string(),
            ])
            .output()
            .map_err(|e| format!("failed to run {}: {e}", bin.display()))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            return Err(format!("ANE warm-up failed: {stderr}"));
        }
        let msg = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        println!("        {msg}");
    }

    println!("  [3/3] Checking macOS permissions:");
    if let Some(perms) = probe_permissions(&bin) {
        let mic_txt = if perms.microphone {
            "granted"
        } else if perms.microphone_not_determined {
            "prompt on first dictation"
        } else {
            "DENIED — System Settings > Privacy & Security > Microphone"
        };
        let ax_txt = if perms.accessibility {
            "granted"
        } else {
            "MISSING — System Settings > Privacy & Security > Accessibility (needed for global Fn + auto-paste)"
        };
        println!("        Microphone     : {mic_txt}");
        println!("        Accessibility  : {ax_txt}");
    } else {
        println!("        (unable to query permission status from oxil-notch)");
    }

    let saved = user_config::load();
    let hotkey = saved.voice_hotkey.as_deref().unwrap_or("fn");
    let lang = saved.voice_language.as_deref().unwrap_or("auto");
    let mode = saved.voice_mode.as_deref().unwrap_or("clean");

    println!("\nNext steps:");
    println!("  • Launch 24/7 dictation : `oxil voice start`");
    println!("  • Auto-start at login   : `oxil voice autostart on`");
    println!("  • Test on a WAV file    : `oxil voice test sample.wav`");
    println!(
        "  • Active defaults       : hotkey={hotkey}, language={lang}, mode={mode} (change via `oxil config set voice_<key> <val>`)"
    );
    if hotkey == "fn" {
        println!(
            "  • macOS Fn tip          : if macOS opens Emoji on tap, set System Settings > Keyboard > Press 🌐 key to > Do Nothing (or `oxil config set voice_hotkey right_option`)."
        );
    }
    Ok(())
}

fn cmd_start(cfg: &ServerConfig, active_only: bool, screen: Option<&str>) -> Result<(), String> {
    let model_dir = find_local_voice_ane(None).ok_or_else(|| {
        "ANE voice model pack not installed. Run `oxil voice setup` (downloads ~442 MB, Apache-2.0)."
            .to_owned()
    })?;
    let bin = notch::find_notch_bin()?;

    // If oxil-notch is already running without voice (or being restarted), replace it cleanly.
    if notch::running_notch_pid().is_some() {
        if voice_marker_file().is_file() {
            let pid = notch::running_notch_pid().unwrap_or(0);
            println!(
                "OXIL Voice is already running inside oxil-notch (pid {pid}). Run `oxil voice stop` to stop it."
            );
            return Ok(());
        }
        notch::cmd_stop();
        std::thread::sleep(std::time::Duration::from_millis(180));
    }

    let mut cmd = Command::new(&bin);
    cmd.args([
        "--host",
        &cfg.host,
        "--port",
        &cfg.port.to_string(),
        "--voice",
        "--voice-model",
        &model_dir.display().to_string(),
    ]);
    if active_only {
        cmd.arg("--active-only");
    }
    if let Some(sc) = screen
        && !sc.is_empty()
    {
        cmd.args(["--screen", sc]);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // SAFETY: `setsid()` is async-signal-safe and detaches `oxil-notch` into its own
    // session so closing the launching terminal or subshell never kills OXIL Voice.
    #[allow(unsafe_code)]
    unsafe {
        cmd.pre_exec(|| {
            let _ = libc::setsid();
            Ok(())
        });
    }
    let child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch {}: {e}", bin.display()))?;

    let marker = voice_marker_file();
    if let Some(parent) = marker.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(&marker, format!("{}\n", child.id()));

    let saved = user_config::load();
    let hotkey = saved.voice_hotkey.as_deref().unwrap_or("fn");
    let lang = saved.voice_language.as_deref().unwrap_or("auto");
    let mode = saved.voice_mode.as_deref().unwrap_or("clean");
    println!(
        "Started OXIL Voice in oxil-notch (pid {}, ANE 0% GPU, hotkey={hotkey}, lang={lang}, mode={mode}).",
        child.id()
    );
    println!(
        "Hold [{hotkey}] to dictate · Double-tap [{hotkey}] for hands-free LOCK · Esc cancels."
    );
    Ok(())
}

fn cmd_stop() {
    let _ = fs::remove_file(voice_marker_file());
    notch::cmd_stop();
}

fn cmd_status(cfg: &ServerConfig) {
    let saved = user_config::load();
    let hotkey = saved.voice_hotkey.as_deref().unwrap_or("fn");
    let lang = saved.voice_language.as_deref().unwrap_or("auto");
    let mode = saved.voice_mode.as_deref().unwrap_or("clean");
    let running_pid = notch::running_notch_pid();
    let voice_active = running_pid.is_some() && voice_marker_file().is_file();
    let plist = launch_agent_plist_path();

    println!("oxil voice\n");
    match (running_pid, voice_active) {
        (Some(pid), true) => {
            println!("  Daemon        : running inside oxil-notch (pid {pid}, ANE 0% GPU)");
        }
        (Some(pid), false) => {
            println!(
                "  Daemon        : oxil-notch running (pid {pid}) WITHOUT --voice (run `oxil voice start`)"
            );
        }
        (None, _) => {
            println!("  Daemon        : stopped (launch with `oxil voice start`)");
        }
    }
    if let Some(dir) = find_local_voice_ane(None) {
        let sz = format_bytes(dir_size_bytes(&dir));
        println!("  ANE Model     : installed ({sz}) — {}", dir.display());
    } else {
        println!("  ANE Model     : not installed — run `oxil voice setup`");
    }
    println!("  Settings      : hotkey={hotkey} · language={lang} · mode={mode}");
    println!("  HUD endpoint  : http://{}:{}/health", cfg.host, cfg.port);
    println!(
        "  Autostart     : {}",
        if plist.is_file() {
            format!("enabled ({})", plist.display())
        } else {
            "disabled (`oxil voice autostart on`)".to_owned()
        }
    );
    if let Ok(bin) = notch::find_notch_bin()
        && let Some(perms) = probe_permissions(&bin)
    {
        println!(
            "  Permissions   : Microphone={} · Accessibility={}",
            if perms.microphone { "ok" } else { "missing" },
            if perms.accessibility { "ok" } else { "missing" }
        );
    }
}

fn cmd_autostart(cfg: &ServerConfig, state: Option<&str>) -> Result<(), String> {
    let plist_path = launch_agent_plist_path();
    let Some(raw) = state else {
        if plist_path.is_file() {
            println!("OXIL Voice autostart: enabled ({})", plist_path.display());
        } else {
            println!("OXIL Voice autostart: disabled (enable with `oxil voice autostart on`)");
        }
        return Ok(());
    };

    let uid = unsafe_getuid();
    let domain = format!("gui/{uid}");

    match raw.trim().to_ascii_lowercase().as_str() {
        "on" | "enable" | "true" | "1" => {
            let bin = notch::find_notch_bin()?;
            let model_dir = find_local_voice_ane(None).ok_or_else(|| {
                "ANE voice model pack not installed yet. Run `oxil voice setup` first.".to_owned()
            })?;
            let plist_xml = render_launch_agent_plist(&bin, &model_dir, &cfg.host, cfg.port);
            if let Some(parent) = plist_path.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
            }
            // Unload previous agent if already registered, then write & bootstrap cleanly.
            let _ = Command::new("launchctl")
                .args(["bootout", &domain, &plist_path.display().to_string()])
                .status();
            fs::write(&plist_path, plist_xml)
                .map_err(|e| format!("cannot write {}: {e}", plist_path.display()))?;
            let status = Command::new("launchctl")
                .args(["bootstrap", &domain, &plist_path.display().to_string()])
                .status()
                .map_err(|e| format!("failed to run launchctl bootstrap: {e}"))?;
            if !status.success() {
                return Err(format!(
                    "launchctl bootstrap exited with {status} (plist written to {})",
                    plist_path.display()
                ));
            }
            let _ = fs::write(voice_marker_file(), "launchd\n");
            println!(
                "Enabled OXIL Voice autostart at login ({}).",
                plist_path.display()
            );
            Ok(())
        }
        "off" | "disable" | "false" | "0" => {
            if plist_path.is_file() {
                let _ = Command::new("launchctl")
                    .args(["bootout", &domain, &plist_path.display().to_string()])
                    .status();
                fs::remove_file(&plist_path)
                    .map_err(|e| format!("cannot remove {}: {e}", plist_path.display()))?;
                let _ = fs::remove_file(voice_marker_file());
                println!(
                    "Disabled OXIL Voice autostart and removed {}.",
                    plist_path.display()
                );
            } else {
                println!("OXIL Voice autostart is already disabled.");
            }
            Ok(())
        }
        other => Err(format!(
            "invalid autostart state '{other}' (expected `on` or `off`)"
        )),
    }
}

fn cmd_test(
    audio: &Path,
    language: Option<&str>,
    mode: Option<&str>,
    json: bool,
) -> Result<(), String> {
    let audio_path = expand_tilde(&audio.display().to_string());
    if !audio_path.is_file() {
        return Err(format!("audio file not found: {}", audio_path.display()));
    }
    let model_dir = find_local_voice_ane(None).ok_or_else(|| {
        "ANE voice model pack not installed. Run `oxil voice setup` first.".to_owned()
    })?;
    let bin = notch::find_notch_bin()?;

    let mut args = vec![
        "--transcribe".to_owned(),
        audio_path.display().to_string(),
        "--model".to_owned(),
        model_dir.display().to_string(),
        "--json".to_owned(),
    ];
    if let Some(lang) = language {
        args.push("--language".to_owned());
        args.push(lang.to_owned());
    }
    if let Some(m) = mode {
        args.push("--mode".to_owned());
        args.push(m.to_owned());
    }

    let out = Command::new(&bin)
        .args(&args)
        .output()
        .map_err(|e| format!("failed to run {}: {e}", bin.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        return Err(format!("ANE transcription failed: {stderr}"));
    }

    if json {
        print!("{}", String::from_utf8_lossy(&out.stdout));
        return Ok(());
    }

    let res: TranscribePayload = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("unexpected JSON from oxil-notch --transcribe: {e}"))?;
    println!("{}", res.text);
    eprintln!(
        "\n[OXIL Voice ANE · {} · lang={} · mode={}] {:.2}s audio -> {:.1} ms (enc {:.1} ms + dec {:.1} ms, load {:.0} ms, {} tok, {} win, {:.1}x RT, 0% GPU)",
        res.bucket,
        res.language,
        res.mode,
        res.audio_seconds,
        res.total_ms,
        res.encoder_ms,
        res.decoder_ms,
        res.load_ms,
        res.tokens,
        res.windows,
        res.rtfx
    );
    Ok(())
}

#[allow(unsafe_code)]
fn unsafe_getuid() -> u32 {
    // SAFETY: `libc::getuid` is a thread-safe POSIX syscall with no preconditions.
    unsafe { libc::getuid() }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

pub(crate) fn render_launch_agent_plist(
    notch_bin: &Path,
    model_dir: &Path,
    host: &str,
    port: u16,
) -> String {
    let bin_s = xml_escape(&notch_bin.display().to_string());
    let model_s = xml_escape(&model_dir.display().to_string());
    let host_s = xml_escape(host);
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>{LAUNCH_AGENT_LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>{bin_s}</string>
    <string>--host</string>
    <string>{host_s}</string>
    <string>--port</string>
    <string>{port}</string>
    <string>--voice</string>
    <string>--active-only</string>
    <string>--voice-model</string>
    <string>{model_s}</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <dict>
    <key>SuccessfulExit</key>
    <false/>
  </dict>
  <key>ProcessType</key>
  <string>Interactive</string>
</dict>
</plist>
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_ane_preset_and_include_filters() {
        assert!(is_voice_ane_preset("transcribe-nano-ane"));
        assert!(is_voice_ane_preset("VOICE"));
        assert!(is_voice_ane_preset("oxil-voice"));
        assert!(!is_voice_ane_preset("transcribe-nano"));

        let args = voice_ane_hf_include_args();
        assert!(args.iter().any(|a| a == "int8_pure_ane/encoder.mlmodelc/*"));
        assert!(args.iter().any(|a| a == "int8_pure_ane/decoder.mlmodelc/*"));
        assert!(
            args.iter()
                .any(|a| a == "int8_pure_ane/embed_tokens_int8.bin")
        );
        assert!(args.iter().any(|a| a == "LICENSE"));
        assert!(!args.iter().any(|a| a.contains("ctc_head")));
    }

    #[test]
    fn resolve_complete_ane_dir_handles_flat_and_nested_pack() {
        let root = std::env::temp_dir().join(format!("oxil_voice_pack_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let nested = root.join("int8_pure_ane");
        assert!(fs::create_dir_all(nested.join("assets")).is_ok());
        assert!(fs::create_dir_all(nested.join("encoder.mlmodelc")).is_ok());
        assert!(fs::create_dir_all(nested.join("decoder.mlmodelc")).is_ok());
        assert!(fs::write(nested.join("decoder_meta.json"), "{}").is_ok());
        assert!(fs::write(nested.join("embed_tokens_int8.bin"), [0u8; 4]).is_ok());
        assert!(fs::write(nested.join("assets/decoder_tokenizer.json"), "{}").is_ok());
        assert!(fs::write(nested.join("assets/mel_filters.f32.bin"), [0u8; 4]).is_ok());

        assert_eq!(resolve_complete_ane_dir(&root), Some(nested.clone()));
        assert_eq!(resolve_complete_ane_dir(&nested), Some(nested));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn launch_agent_plist_renders_expected_arguments_and_escapes_xml() {
        let xml = render_launch_agent_plist(
            Path::new("/opt/homebrew/bin/oxil-notch"),
            Path::new("/Users/me/.cache/oxil/models/cohere&ane"),
            "127.0.0.1",
            8080,
        );
        assert!(xml.contains("<string>dev.oxil.voice</string>"));
        assert!(xml.contains("<string>--voice</string>"));
        assert!(xml.contains("<string>--active-only</string>"));
        assert!(xml.contains("cohere&amp;ane"));
    }

    #[test]
    fn voice_config_keys_validate_and_roundtrip() {
        let _env_lock = crate::tests::ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = std::env::temp_dir().join(format!("oxil_voice_cfg_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cfg_file = root.join("config.json");
        let prev = std::env::var_os("OXIL_CONFIG_PATH");
        #[allow(unsafe_code)]
        unsafe {
            std::env::set_var("OXIL_CONFIG_PATH", &cfg_file);
        }

        assert!(user_config::cmd_set("voice_hotkey", "invalid").is_err());
        assert!(user_config::cmd_set("voice_language", "klingon").is_err());
        assert!(user_config::cmd_set("voice_mode", "poetic").is_err());

        assert!(user_config::cmd_set("voice_hotkey", "right_option").is_ok());
        assert!(user_config::cmd_set("voice_language", "fr").is_ok());
        assert!(user_config::cmd_set("voice_mode", "verbatim").is_ok());

        let loaded = user_config::load();
        assert_eq!(loaded.voice_hotkey.as_deref(), Some("right_option"));
        assert_eq!(loaded.voice_language.as_deref(), Some("fr"));
        assert_eq!(loaded.voice_mode.as_deref(), Some("verbatim"));

        assert!(user_config::cmd_unset("voice_hotkey").is_ok());
        assert!(user_config::cmd_unset("voice_language").is_ok());
        assert!(user_config::cmd_unset("voice_mode").is_ok());
        let cleared = user_config::load();
        assert_eq!(cleared.voice_hotkey, None);
        assert_eq!(cleared.voice_language, None);
        assert_eq!(cleared.voice_mode, None);

        #[allow(unsafe_code)]
        unsafe {
            match prev {
                Some(v) => std::env::set_var("OXIL_CONFIG_PATH", v),
                None => std::env::remove_var("OXIL_CONFIG_PATH"),
            }
        }
        let _ = fs::remove_dir_all(&root);
    }
}
