//! User-facing `oxil merge` CLI — canonical LoRA checkpoint merge (`oxil_zap`).
//!
//! Keeps `oxil` lean (zero `libmlx` link dependency) by delegating actual tensor merging to
//! `oxil-server --merge ...` (same pattern as `oxil quantize`).

use std::path::PathBuf;
use std::process::Command;

use crate::discover::{expand_tilde, find_server_bin};
use crate::mlx::inject_mlx_library_path;

/// CLI options for `oxil merge`.
#[derive(Debug, Clone)]
pub struct MergeOpts {
    /// Base checkpoint directory (`~/models/...`).
    pub base: PathBuf,
    /// LoRA adapter directory or `.safetensors` file.
    pub adapter: PathBuf,
    /// Destination directory for the merged checkpoint.
    pub output: PathBuf,
    /// Extra scale multiplier applied to the adapter delta (`0.0` = byte-exact pass-through).
    pub scale: f32,
    /// Print resolved plan without writing files.
    pub dry_run: bool,
}

/// Builds the argument vector passed to `oxil-server --merge ...`.
#[must_use]
pub fn build_merge_args(opts: &MergeOpts) -> Vec<String> {
    let mut args = vec![
        "--merge".to_owned(),
        "--base".to_owned(),
        opts.base.display().to_string(),
        "--adapter".to_owned(),
        opts.adapter.display().to_string(),
        "--output".to_owned(),
        opts.output.display().to_string(),
        "--scale".to_owned(),
        opts.scale.to_string(),
    ];
    if opts.dry_run {
        args.push("--dry-run".to_owned());
    }
    args
}

/// Runs `oxil merge`.
pub fn cmd_merge(opts: &MergeOpts) -> Result<(), String> {
    if !opts.scale.is_finite() {
        return Err("--scale must be a finite number".to_owned());
    }
    let base = expand_tilde(&opts.base.display().to_string());
    let adapter = expand_tilde(&opts.adapter.display().to_string());
    let output = expand_tilde(&opts.output.display().to_string());
    let resolved = MergeOpts {
        base: base.clone(),
        adapter: adapter.clone(),
        output: output.clone(),
        scale: opts.scale,
        dry_run: opts.dry_run,
    };
    let args = build_merge_args(&resolved);
    let server_bin = find_server_bin();

    if opts.dry_run {
        let bin_disp = server_bin
            .as_ref()
            .map_or_else(|_| "oxil-server".to_owned(), |p| p.display().to_string());
        println!("Base    : {}", base.display());
        println!("Adapter : {}", adapter.display());
        println!("Output  : {}", output.display());
        println!("Scale   : {}", opts.scale);
        println!("Cmd     : {bin_disp} {}", args.join(" "));
        return Ok(());
    }

    let Ok(bin) = server_bin else {
        return Err(
            "could not locate `oxil-server` binary (install via `brew install zach0028/oxil/oxil` or `cargo build --release`)"
                .to_owned(),
        );
    };

    println!(
        "Merging LoRA {} into {} (scale={}) -> {}...",
        adapter.display(),
        base.display(),
        opts.scale,
        output.display()
    );
    let mut cmd = Command::new(&bin);
    inject_mlx_library_path(&mut cmd);
    let status = cmd
        .args(&args)
        .status()
        .map_err(|e| format!("failed to launch {}: {e}", bin.display()))?;
    if !status.success() {
        return Err(format!("oxil merge failed with exit status {status}"));
    }
    println!("\nMerged checkpoint ready at: {}", output.display());
    println!(
        "Serve it with: `oxil models use {} && oxil start`",
        output.display()
    );
    Ok(())
}
