//! Surgical recovery for malformed `[TOOL_CALLS]name[ARGS]{...}` JSON objects (Issue #88).
//!
//! Stochastic sampling in quantized Mistral 5 models occasionally drops a single `:` or `:"`
//! separator right after a JSON object key (for example:
//! `[TOOL_CALLS]read[ARGS]{"path"/Users/me/file.md", "limit": 300}`).
//! This module repairs ONLY bounded (`<= 4`) missing `:` / opening-`"` separators inside an
//! explicit `[TOOL_CALLS]` JSON object and accepts the result ONLY if `serde_json` parses it into
//! a valid JSON object. Valid JSON never hits this path.

const MAX_REPAIR_SCAN_BYTES: usize = 64 * 1024;
const MAX_REPAIRS: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Container {
    Object(ObjState),
    Array(ArrState),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ObjState {
    KeyOrEnd,
    Colon,
    Value,
    CommaOrEnd,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArrState {
    ValueOrEnd,
    CommaOrEnd,
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

fn is_value_starter(b: u8) -> bool {
    matches!(
        b,
        b'"' | b'{' | b'[' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n'
    )
}

/// UTF-8-aware JSON string scanner starting at `src[start..]` (`"` when `!assume_open`,
/// or right after a dropped opening `"` when `assume_open`). Returns byte index after closing `"`.
fn scan_json_string_str(
    src: &str,
    start: usize,
    assume_open: bool,
    out: &mut String,
) -> Option<usize> {
    let bytes = src.as_bytes();
    let mut i = start;
    if !assume_open {
        if *bytes.get(i)? != b'"' {
            return None;
        }
        out.push('"');
        i += 1;
    }
    let content_start = i;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            let next_idx = i + 1;
            if next_idx >= bytes.len() {
                return None;
            }
            // Advance past escaped character (handle multi-byte defensively).
            let ch = src[next_idx..].chars().next()?;
            i = next_idx + ch.len_utf8();
            continue;
        }
        if b == b'"' {
            out.push_str(&src[content_start..=i]);
            return Some(i + 1);
        }
        if b == b'\n' || b == b'\r' {
            return None;
        }
        i += 1;
    }
    None
}

/// Checks whether `src[start..]` looks like an unquoted string value whose opening `"` was
/// dropped (contains an unescaped closing `"` on the same line followed by `,` or `}`).
fn has_matching_dropped_quote(src: &str, start: usize) -> bool {
    let bytes = src.as_bytes();
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i += 2;
            continue;
        }
        if b == b'\n' || b == b'\r' {
            return false;
        }
        if b == b'"' {
            let mut j = i + 1;
            while j < bytes.len() && is_ws(bytes[j]) {
                j += 1;
            }
            return matches!(bytes.get(j), Some(b',' | b'}'));
        }
        i += 1;
    }
    false
}

fn scan_primitive(src: &str, start: usize, out: &mut String) -> Option<usize> {
    let rest = &src[start..];
    for kw in ["true", "false", "null"] {
        if rest.starts_with(kw) {
            let end = start + kw.len();
            if src
                .as_bytes()
                .get(end)
                .is_none_or(|b| is_ws(*b) || matches!(*b, b',' | b'}' | b']'))
            {
                out.push_str(kw);
                return Some(end);
            }
        }
    }
    let bytes = src.as_bytes();
    let first = *bytes.get(start)?;
    if !(first == b'-' || first.is_ascii_digit()) {
        return None;
    }
    let mut i = start;
    while i < bytes.len()
        && (bytes[i].is_ascii_digit() || matches!(bytes[i], b'-' | b'+' | b'.' | b'e' | b'E'))
    {
        i += 1;
    }
    out.push_str(&src[start..i]);
    Some(i)
}

fn advance_parent_after_value(stack: &mut [Container]) {
    match stack.last_mut() {
        Some(Container::Object(st)) => *st = ObjState::CommaOrEnd,
        Some(Container::Array(st)) => *st = ArrState::CommaOrEnd,
        None => {}
    }
}

/// Attempts surgical repair of a malformed JSON object immediately following `[TOOL_CALLS]name[ARGS]`.
/// Returns `Some((parsed_object, bytes_consumed_in_slice, repaired_json_string))` ONLY when at
/// least one bounded repair succeeds and `serde_json::from_str` validates the result as an object.
pub(super) fn try_repair_m5_tool_args(
    json_slice: &str,
) -> Option<(serde_json::Value, usize, String)> {
    let limit = json_slice
        .find("[TOOL_CALLS]")
        .unwrap_or(json_slice.len())
        .min(MAX_REPAIR_SCAN_BYTES);
    let mut bounded_limit = limit;
    while bounded_limit > 0 && !json_slice.is_char_boundary(bounded_limit) {
        bounded_limit -= 1;
    }
    let src = &json_slice[..bounded_limit];
    let bytes = src.as_bytes();
    if bytes.first() != Some(&b'{') {
        return None;
    }

    let mut out = String::with_capacity(src.len() + 8);
    let mut stack = vec![Container::Object(ObjState::KeyOrEnd)];
    out.push('{');
    let mut i = 1usize;
    let mut repairs = 0usize;

    while i < bytes.len() {
        let Some(&top) = stack.last() else {
            break;
        };
        let ws_start = i;
        while i < bytes.len() && is_ws(bytes[i]) {
            i += 1;
        }
        out.push_str(&src[ws_start..i]);
        if i >= bytes.len() {
            return None;
        }
        let b = bytes[i];

        match top {
            Container::Object(ObjState::KeyOrEnd) => {
                if b == b'}' {
                    out.push('}');
                    i += 1;
                    stack.pop();
                    advance_parent_after_value(&mut stack);
                    if stack.is_empty() {
                        break;
                    }
                } else if b == b'"' {
                    i = scan_json_string_str(src, i, false, &mut out)?;
                    if let Some(Container::Object(st)) = stack.last_mut() {
                        *st = ObjState::Colon;
                    }
                } else {
                    return None;
                }
            }
            Container::Object(ObjState::Colon) => {
                if b == b':' {
                    out.push(':');
                    i += 1;
                    if let Some(Container::Object(st)) = stack.last_mut() {
                        *st = ObjState::Value;
                    }
                } else if is_value_starter(b) {
                    repairs += 1;
                    if repairs > MAX_REPAIRS {
                        return None;
                    }
                    out.push(':');
                    if let Some(Container::Object(st)) = stack.last_mut() {
                        *st = ObjState::Value;
                    }
                } else if !matches!(b, b',' | b'}' | b']') && has_matching_dropped_quote(src, i) {
                    repairs += 1;
                    if repairs > MAX_REPAIRS {
                        return None;
                    }
                    out.push_str(":\"");
                    i = scan_json_string_str(src, i, true, &mut out)?;
                    if let Some(Container::Object(st)) = stack.last_mut() {
                        *st = ObjState::CommaOrEnd;
                    }
                } else {
                    return None;
                }
            }
            Container::Object(ObjState::Value) | Container::Array(ArrState::ValueOrEnd) => {
                if matches!(top, Container::Array(ArrState::ValueOrEnd)) && b == b']' {
                    out.push(']');
                    i += 1;
                    stack.pop();
                    advance_parent_after_value(&mut stack);
                    continue;
                }
                if b == b'{' {
                    out.push('{');
                    i += 1;
                    stack.push(Container::Object(ObjState::KeyOrEnd));
                } else if b == b'[' {
                    out.push('[');
                    i += 1;
                    stack.push(Container::Array(ArrState::ValueOrEnd));
                } else if b == b'"' {
                    i = scan_json_string_str(src, i, false, &mut out)?;
                    advance_parent_after_value(&mut stack);
                } else if let Some(next_i) = scan_primitive(src, i, &mut out) {
                    i = next_i;
                    advance_parent_after_value(&mut stack);
                } else if matches!(top, Container::Object(ObjState::Value))
                    && !matches!(b, b',' | b'}' | b']')
                    && has_matching_dropped_quote(src, i)
                {
                    repairs += 1;
                    if repairs > MAX_REPAIRS {
                        return None;
                    }
                    out.push('"');
                    i = scan_json_string_str(src, i, true, &mut out)?;
                    advance_parent_after_value(&mut stack);
                } else {
                    return None;
                }
            }
            Container::Object(ObjState::CommaOrEnd) => {
                if b == b',' {
                    out.push(',');
                    i += 1;
                    if let Some(Container::Object(st)) = stack.last_mut() {
                        *st = ObjState::KeyOrEnd;
                    }
                } else if b == b'}' {
                    out.push('}');
                    i += 1;
                    stack.pop();
                    advance_parent_after_value(&mut stack);
                    if stack.is_empty() {
                        break;
                    }
                } else {
                    return None;
                }
            }
            Container::Array(ArrState::CommaOrEnd) => {
                if b == b',' {
                    out.push(',');
                    i += 1;
                    if let Some(Container::Array(st)) = stack.last_mut() {
                        *st = ArrState::ValueOrEnd;
                    }
                } else if b == b']' {
                    out.push(']');
                    i += 1;
                    stack.pop();
                    advance_parent_after_value(&mut stack);
                } else {
                    return None;
                }
            }
        }
    }

    if !stack.is_empty() || repairs == 0 {
        return None;
    }
    let val: serde_json::Value = serde_json::from_str(&out).ok()?;
    if !val.is_object() {
        return None;
    }
    Some((val, i, out))
}

#[cfg(test)]
mod tests {
    use super::super::parse_mistral5_completion;

    #[test]
    fn recovers_issue_88_missing_colon_and_opening_quote_in_tool_args() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {"name": "read"}
        })];
        // Exact malformed pattern reported in GitHub Issue #88 (@itrejomx).
        let raw = r#"[THINK]Read the guide.[/THINK][TOOL_CALLS]read[ARGS]{"path"/Users/alice/docs/guide.md", "limit": 300}</s>"#;
        let (think, text, calls) = parse_mistral5_completion(raw, &tools);
        assert_eq!(think.as_deref(), Some("Read the guide."));
        assert_eq!(text, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].arguments["path"], "/Users/alice/docs/guide.md");
        assert_eq!(calls[0].arguments["limit"], 300);
        // Repaired `arguments_json` must be strictly valid JSON for downstream clients.
        let reparsed: serde_json::Value =
            serde_json::from_str(&calls[0].arguments_json).unwrap_or(serde_json::Value::Null);
        assert_eq!(reparsed["path"], "/Users/alice/docs/guide.md");
    }

    #[test]
    fn recovers_missing_colon_before_number_or_quoted_string_and_chained_calls() {
        let tools = vec![
            serde_json::json!({"type": "function", "function": {"name": "read"}}),
            serde_json::json!({"type": "function", "function": {"name": "grep"}}),
        ];
        let raw = concat!(
            r#"[TOOL_CALLS]read[ARGS]{"path":/tmp/a.rs", "limit"120}"#,
            r#"[TOOL_CALLS]grep[ARGS]{"pattern""TODO", "nested": {"k"true}}"#
        );
        let (_, text, calls) = parse_mistral5_completion(raw, &tools);
        assert_eq!(text, "");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments["path"], "/tmp/a.rs");
        assert_eq!(calls[0].arguments["limit"], 120);
        assert_eq!(calls[1].arguments["pattern"], "TODO");
        assert_eq!(calls[1].arguments["nested"]["k"], true);
    }

    #[test]
    fn rejects_unrecoverable_garbage_and_leaves_valid_json_unchanged() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {"name": "read"}
        })];
        let garbage = "[TOOL_CALLS]read[ARGS]{not valid json at all";
        let (_, text, calls) = parse_mistral5_completion(garbage, &tools);
        assert_eq!(calls.len(), 0);
        assert_eq!(text, garbage);

        // Valid JSON must retain its exact raw formatting (zero repair path touched).
        let valid = r#"[TOOL_CALLS]read[ARGS]{"b": 2, "a": "/x/y"}"#;
        let (_, _, ok_calls) = parse_mistral5_completion(valid, &tools);
        assert_eq!(ok_calls.len(), 1);
        assert_eq!(ok_calls[0].arguments_json, r#"{"b": 2, "a": "/x/y"}"#);
    }
}
