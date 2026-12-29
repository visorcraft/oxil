//! Offline LoRA checkpoint merge entrypoint (`oxil-server --merge ...`).
//!
//! Invoked by `oxil merge` so the lean `oxil` CLI stays zero-`libmlx` while reusing OXIL's
//! pure-Rust streaming `oxil_zap` merger in `oxil_models::lora`.

use std::error::Error;
use std::path::PathBuf;

use oxil_models::lora::{LoraMergeOpts, merge_lora_checkpoint};

#[derive(Debug, PartialEq)]
struct MergeCmd {
    base: PathBuf,
    adapter: PathBuf,
    output: PathBuf,
    scale: f32,
    dry_run: bool,
}

fn parse_merge_args(args: &[String]) -> Result<MergeCmd, String> {
    let mut base: Option<PathBuf> = None;
    let mut adapter: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut scale = 1.0f32;
    let mut dry_run = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--merge" => {}
            "--base" => {
                i += 1;
                base = args.get(i).map(PathBuf::from);
            }
            "--adapter" => {
                i += 1;
                adapter = args.get(i).map(PathBuf::from);
            }
            "--output" => {
                i += 1;
                output = args.get(i).map(PathBuf::from);
            }
            "--scale" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "--scale requires a numeric value".to_owned())?;
                scale = raw
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --scale '{raw}'"))?;
                if !scale.is_finite() {
                    return Err("--scale must be finite".to_owned());
                }
            }
            "--dry-run" => dry_run = true,
            other => return Err(format!("unknown --merge flag: {other}")),
        }
        i += 1;
    }

    let base = base.ok_or_else(|| "--merge requires --base <DIR>".to_owned())?;
    let adapter = adapter.ok_or_else(|| "--merge requires --adapter <PATH>".to_owned())?;
    let output = output.ok_or_else(|| "--merge requires --output <DIR>".to_owned())?;
    Ok(MergeCmd {
        base,
        adapter,
        output,
        scale,
        dry_run,
    })
}

/// Runs `oxil-server --merge ...` synchronously before HTTP server startup.
pub fn run_merge_cli(args: &[String]) -> Result<(), Box<dyn Error>> {
    let cmd = parse_merge_args(args)?;
    if cmd.dry_run {
        println!(
            "{}",
            serde_json::json!({
                "base": cmd.base,
                "adapter": cmd.adapter,
                "output": cmd.output,
                "scale": cmd.scale,
                "dry_run": true,
            })
        );
        return Ok(());
    }
    let report = merge_lora_checkpoint(&LoraMergeOpts {
        base_dir: cmd.base,
        adapter_path: cmd.adapter,
        output_dir: cmd.output,
        scale: cmd.scale,
    })?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_merge_sub_invocation_flags() -> Result<(), String> {
        let args: Vec<String> = [
            "--merge",
            "--base",
            "/tmp/base",
            "--adapter",
            "/tmp/lora",
            "--output",
            "/tmp/out",
            "--scale",
            "0.75",
            "--dry-run",
        ]
        .into_iter()
        .map(ToOwned::to_owned)
        .collect();
        let parsed = parse_merge_args(&args)?;
        assert_eq!(parsed.base, PathBuf::from("/tmp/base"));
        assert_eq!(parsed.adapter, PathBuf::from("/tmp/lora"));
        assert_eq!(parsed.output, PathBuf::from("/tmp/out"));
        assert!((parsed.scale - 0.75).abs() < 1e-6);
        assert!(parsed.dry_run);
        Ok(())
    }
}
