//! Reversible YAML config setup and inspection for `Oh My Pi` (`~/.omp/agent/models.yml`).
//!
//! Preserves all existing user providers, comments, `equivalence:` overrides, and settings
//! while managing the `oxil` OpenAI-compatible provider (`api: openai-completions`,
//! `baseUrl: "<server>/v1"`).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::client::ServerEndpoint;
use crate::configs::{backup_once, backup_path};
use crate::discover::{expand_tilde, home_dir};

/// Returns the canonical `Oh My Pi` models config path (`$OMP_CODING_AGENT_DIR/models.yml` or `~/.omp/agent/models.yml`).
pub fn omp_models_path() -> PathBuf {
    if let Ok(dir) = std::env::var("OMP_CODING_AGENT_DIR")
        && !dir.trim().is_empty()
    {
        return expand_tilde(dir.trim()).join("models.yml");
    }
    home_dir().join(".omp").join("agent").join("models.yml")
}

/// Inspects `Oh My Pi`'s current connection state to `oxil`.
pub fn inspect_omp(base_url: &str, running_model: Option<&str>) -> (&'static str, String) {
    inspect_omp_at(&omp_models_path(), base_url, running_model)
}

fn inspect_omp_at(
    path: &Path,
    base_url: &str,
    running_model: Option<&str>,
) -> (&'static str, String) {
    let Ok(raw) = fs::read_to_string(path) else {
        return ("not connected", "oxil omp connects it".to_owned());
    };
    let lines: Vec<&str> = raw.lines().collect();
    let Some((start, end)) = find_oxil_provider_span(&lines) else {
        return ("not connected", "oxil omp connects it".to_owned());
    };
    let block = &lines[start..end];
    let want_url = format!("{base_url}/v1");
    let got_url = extract_yaml_scalar(block, "baseUrl").unwrap_or_default();
    if got_url != want_url {
        return (
            "needs repair",
            format!("points at {got_url} (server is {want_url})"),
        );
    }
    let configured_model = extract_first_model_id(block).unwrap_or_default();
    if let Some(live) = running_model
        && !configured_model.is_empty()
        && configured_model != live
    {
        return (
            "needs repair",
            format!("configured for {configured_model}, server runs {live}"),
        );
    }
    let label = if configured_model.is_empty() {
        "oxil".to_owned()
    } else {
        configured_model
    };
    ("connected", format!("provider oxil ({label})"))
}

/// Registers or updates the `oxil` provider in `Oh My Pi`'s `models.yml` with a one-time backup.
pub fn setup_omp(ep: &ServerEndpoint) -> Result<(), String> {
    let path = omp_models_path();
    setup_omp_at(&path, ep, true)
}

fn setup_omp_at(path: &Path, ep: &ServerEndpoint, create_backup: bool) -> Result<(), String> {
    let raw = if path.is_file() {
        fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?
    } else {
        String::new()
    };
    let lines: Vec<&str> = raw.lines().collect();
    let existing = find_oxil_provider_span(&lines);
    if create_backup && path.is_file() && existing.is_none() {
        backup_once("omp", path)?;
    }

    let rendered = upsert_oxil_provider_yaml(&raw, ep);
    write_text_atomic(path, &rendered)
}

/// Removes the `oxil` provider from `Oh My Pi`'s `models.yml` while keeping all other settings intact.
pub fn disconnect_omp() -> Result<Vec<String>, String> {
    let path = omp_models_path();
    let changed = disconnect_omp_at(&path)?;
    let _ = fs::remove_file(backup_path("omp"));
    Ok(changed)
}

fn disconnect_omp_at(path: &Path) -> Result<Vec<String>, String> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let raw =
        fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let lines: Vec<&str> = raw.lines().collect();
    let Some((start, end)) = find_oxil_provider_span(&lines) else {
        return Ok(Vec::new());
    };

    let mut out_lines: Vec<&str> = Vec::with_capacity(lines.len());
    out_lines.extend_from_slice(&lines[..start]);
    out_lines.extend_from_slice(&lines[end..]);

    // If `providers:` now has no remaining child keys, drop the empty `providers:` header too.
    if let Some(prov_idx) = find_top_level_key(&out_lines, "providers") {
        let has_children = out_lines[prov_idx + 1..]
            .iter()
            .take_while(|l| {
                let t = l.trim();
                t.is_empty() || t.starts_with('#') || leading_spaces(l) > 0
            })
            .any(|l| {
                let t = l.trim();
                !t.is_empty() && !t.starts_with('#') && leading_spaces(l) > 0
            });
        if !has_children {
            out_lines.remove(prov_idx);
        }
    }

    let mut rendered = out_lines.join("\n");
    while rendered.ends_with("\n\n") {
        rendered.pop();
    }
    if !rendered.is_empty() && !rendered.ends_with('\n') {
        rendered.push('\n');
    }
    write_text_atomic(path, &rendered)?;
    Ok(vec![format!("removed oxil provider ({})", path.display())])
}

fn leading_spaces(line: &str) -> usize {
    line.bytes().take_while(|&b| b == b' ').count()
}

fn is_yaml_key(trimmed: &str, key: &str) -> bool {
    let Some(after) = trimmed.strip_prefix(key) else {
        return false;
    };
    let rest = after.trim_start();
    if !rest.starts_with(':') {
        return false;
    }
    let after_colon = rest[1..].trim();
    after_colon.is_empty() || after_colon.starts_with('#')
}

fn find_top_level_key(lines: &[&str], key: &str) -> Option<usize> {
    lines.iter().enumerate().find_map(|(idx, line)| {
        let trimmed = line.trim();
        (leading_spaces(line) == 0 && is_yaml_key(trimmed, key)).then_some(idx)
    })
}

fn providers_section_end(lines: &[&str], prov_idx: usize) -> usize {
    for (offset, line) in lines[prov_idx + 1..].iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if leading_spaces(line) == 0 {
            return prov_idx + 1 + offset;
        }
    }
    lines.len()
}

fn find_oxil_provider_span(lines: &[&str]) -> Option<(usize, usize)> {
    let prov_idx = find_top_level_key(lines, "providers")?;
    let sec_end = providers_section_end(lines, prov_idx);
    let mut oxil_start = None;
    let mut oxil_indent = 0usize;
    for (idx, line) in lines.iter().enumerate().take(sec_end).skip(prov_idx + 1) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = leading_spaces(line);
        if oxil_start.is_none() {
            if is_yaml_key(trimmed, "oxil") {
                oxil_start = Some(idx);
                oxil_indent = indent;
            }
        } else if indent <= oxil_indent {
            return Some((oxil_start?, idx));
        }
    }
    oxil_start.map(|s| (s, sec_end))
}

fn unquote_yaml(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        return serde_json::from_str::<String>(s).unwrap_or_else(|_| s[1..s.len() - 1].to_owned());
    }
    if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        return s[1..s.len() - 1].replace("''", "'");
    }
    s.to_owned()
}

fn extract_yaml_scalar(block: &[&str], key: &str) -> Option<String> {
    let prefix = format!("{key}:");
    for line in block {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix(&prefix) {
            return Some(unquote_yaml(rest));
        }
    }
    None
}

fn extract_first_model_id(block: &[&str]) -> Option<String> {
    for line in block {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("- id:") {
            return Some(unquote_yaml(rest));
        }
        if let Some(rest) = t.strip_prefix("id:") {
            return Some(unquote_yaml(rest));
        }
    }
    None
}

fn yaml_str(val: &str) -> String {
    serde_json::to_string(val).unwrap_or_else(|_| format!("\"{val}\""))
}

fn render_oxil_provider_block(ep: &ServerEndpoint, indent: usize) -> String {
    let p0 = " ".repeat(indent);
    let p1 = " ".repeat(indent + 2);
    let p2 = " ".repeat(indent + 4);
    let p3 = " ".repeat(indent + 6);
    let base_v1 = format!("{}/v1", ep.base_url);
    let friendly = format!("{} (oxil)", ep.model_id);
    let inputs = if ep.vision_loaded {
        "[text, image]"
    } else {
        "[text]"
    };
    let max_tokens = (ep.context_length / 4).clamp(4096, 16_384);
    let mut out = String::new();
    let _ = writeln!(out, "{p0}oxil:");
    let _ = writeln!(out, "{p1}baseUrl: {}", yaml_str(&base_v1));
    let _ = writeln!(out, "{p1}api: openai-completions");
    let _ = writeln!(out, "{p1}apiKey: oxil");
    let _ = writeln!(out, "{p1}models:");
    let _ = writeln!(out, "{p2}- id: {}", yaml_str(&ep.model_id));
    let _ = writeln!(out, "{p3}name: {}", yaml_str(&friendly));
    let _ = writeln!(out, "{p3}reasoning: true");
    let _ = writeln!(out, "{p3}input: {inputs}");
    let _ = writeln!(out, "{p3}contextWindow: {}", ep.context_length);
    let _ = write!(out, "{p3}maxTokens: {max_tokens}");
    out
}

fn detect_provider_indent(lines: &[&str], prov_idx: usize, sec_end: usize) -> usize {
    for line in &lines[prov_idx + 1..sec_end] {
        let t = line.trim();
        if !t.is_empty() && !t.starts_with('#') {
            let sp = leading_spaces(line);
            if sp > 0 {
                return sp;
            }
        }
    }
    2
}

fn upsert_oxil_provider_yaml(raw: &str, ep: &ServerEndpoint) -> String {
    let lines: Vec<&str> = raw.lines().collect();
    if let Some((start, end)) = find_oxil_provider_span(&lines) {
        let indent = leading_spaces(lines[start]).max(2);
        let block = render_oxil_provider_block(ep, indent);
        let mut out: Vec<String> = Vec::with_capacity(lines.len() + 12);
        out.extend(lines[..start].iter().map(|s| (*s).to_owned()));
        out.push(block);
        out.extend(lines[end..].iter().map(|s| (*s).to_owned()));
        let mut s = out.join("\n");
        if !s.ends_with('\n') {
            s.push('\n');
        }
        return s;
    }

    if let Some(prov_idx) = find_top_level_key(&lines, "providers") {
        let sec_end = providers_section_end(&lines, prov_idx);
        let indent = detect_provider_indent(&lines, prov_idx, sec_end);
        let block = render_oxil_provider_block(ep, indent);
        let mut insert_at = sec_end;
        while insert_at > prov_idx + 1 && lines[insert_at - 1].trim().is_empty() {
            insert_at -= 1;
        }
        let mut out: Vec<String> = Vec::with_capacity(lines.len() + 12);
        out.extend(lines[..insert_at].iter().map(|s| (*s).to_owned()));
        out.push(block);
        out.extend(lines[insert_at..].iter().map(|s| (*s).to_owned()));
        let mut s = out.join("\n");
        if !s.ends_with('\n') {
            s.push('\n');
        }
        return s;
    }

    let mut s = raw.trim_end_matches('\n').to_owned();
    if !s.is_empty() {
        s.push_str("\n\n");
    }
    s.push_str("providers:\n");
    s.push_str(&render_oxil_provider_block(ep, 2));
    s.push('\n');
    s
}

fn write_text_atomic(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension("yml.oxil.tmp");
    fs::write(&tmp, content).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("cannot replace {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ep(model: &str, vision: bool) -> ServerEndpoint {
        ServerEndpoint {
            base_url: "http://127.0.0.1:8080".to_owned(),
            model_id: model.to_owned(),
            context_length: 1_048_576,
            vision_loaded: vision,
        }
    }

    fn temp_models_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("oxil_omp_test_{}_{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir.join("models.yml")
    }

    #[test]
    fn omp_setup_preserves_existing_providers_and_disconnects_cleanly() -> Result<(), String> {
        let path = temp_models_path("roundtrip");
        let existing = "\
# Custom OMP providers
providers:
  ollama:
    baseUrl: http://127.0.0.1:11434/v1
    api: openai-completions
    apiKey: ollama
    models:
      - id: llama3

equivalence:
  overrides:
    ollama/llama3: meta-llama/llama-3
";
        write_text_atomic(&path, existing)?;

        let e1 = ep("Qwen4-35B-A3B-oQ2.5e-mtp", true);
        setup_omp_at(&path, &e1, false)?;
        let after1 = fs::read_to_string(&path).map_err(|e| e.to_string())?;
        assert!(after1.contains("ollama:"));
        assert!(after1.contains("equivalence:"));
        assert!(after1.contains("oxil:"));
        assert!(after1.contains("input: [text, image]"));
        assert_eq!(
            inspect_omp_at(&path, &e1.base_url, Some(&e1.model_id)),
            (
                "connected",
                "provider oxil (Qwen4-35B-A3B-oQ2.5e-mtp)".to_owned()
            )
        );
        assert_eq!(
            inspect_omp_at(&path, &e1.base_url, Some("Mistral-5-95B")).0,
            "needs repair"
        );

        let e2 = ep("Mistral-5-95B", false);
        setup_omp_at(&path, &e2, false)?;
        let after2 = fs::read_to_string(&path).map_err(|e| e.to_string())?;
        assert_eq!(after2.matches("\n  oxil:\n").count(), 1);
        assert!(after2.contains("input: [text]"));
        assert!(after2.contains("ollama:"));
        assert!(after2.contains("equivalence:"));

        let changed = disconnect_omp_at(&path)?;
        assert_eq!(changed.len(), 1);
        let after_disc = fs::read_to_string(&path).map_err(|e| e.to_string())?;
        assert!(!after_disc.contains("oxil:"));
        assert!(after_disc.contains("ollama:"));
        assert!(after_disc.contains("equivalence:"));
        assert_eq!(inspect_omp_at(&path, &e2.base_url, None).0, "not connected");
        if let Some(dir) = path.parent() {
            let _ = fs::remove_dir_all(dir);
        }
        Ok(())
    }

    #[test]
    fn omp_setup_creates_fresh_models_yml_and_cleans_empty_providers_on_disconnect()
    -> Result<(), String> {
        let path = temp_models_path("fresh");
        let e = ep("Qwen4-35B-A3B-oQ6e-mtp", false);
        setup_omp_at(&path, &e, false)?;
        assert_eq!(
            inspect_omp_at(&path, &e.base_url, Some(&e.model_id)).0,
            "connected"
        );
        let _ = disconnect_omp_at(&path)?;
        let rem = fs::read_to_string(&path).map_err(|err| err.to_string())?;
        assert_eq!(rem.trim(), "");
        if let Some(dir) = path.parent() {
            let _ = fs::remove_dir_all(dir);
        }
        Ok(())
    }
}
