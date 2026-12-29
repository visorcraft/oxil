//! Official Google Gemma 4 chat template rendering (`<|turn>`, `<|think|>`, `<|channel>thought`,
//! `<|tool>`, `<|tool_call>`, `<|tool_response>`) and completion parser.

use std::fmt::Write as _;

use serde_json::{Map, Value};

use crate::univ::template::UnivParsedCompletion;
use crate::{ChatMessage, ChatRole, ParsedToolCall};

fn format_gemma4_arg(val: &Value, escape_keys: bool) -> String {
    match val {
        Value::String(s) => format!("<|\"|>{s}<|\"|>"),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_owned(),
        Value::Null => "null".to_owned(),
        Value::Number(n) => n.to_string(),
        Value::Array(items) => {
            let inner: Vec<String> = items
                .iter()
                .map(|v| format_gemma4_arg(v, escape_keys))
                .collect();
            format!("[{}]", inner.join(","))
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut parts = Vec::with_capacity(keys.len());
            for k in keys {
                let k_str = if escape_keys {
                    format!("<|\"|>{k}<|\"|>")
                } else {
                    k.clone()
                };
                parts.push(format!(
                    "{k_str}:{}",
                    format_gemma4_arg(&map[k], escape_keys)
                ));
            }
            format!("{{{}}}", parts.join(","))
        }
    }
}

fn format_gemma4_params(props: &Map<String, Value>) -> String {
    let mut keys: Vec<&String> = props.keys().collect();
    keys.sort();
    let mut out = String::new();
    for (idx, key) in keys.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let val = &props[*key];
        let _ = write!(out, "{key}:{{");
        let mut need_comma = false;
        if let Some(desc) = val.get("description").and_then(Value::as_str)
            && !desc.is_empty()
        {
            let _ = write!(out, "description:<|\"|>{desc}<|\"|>");
            need_comma = true;
        }
        let ty = val
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("STRING")
            .to_ascii_uppercase();
        if ty == "STRING"
            && let Some(en) = val.get("enum")
        {
            if need_comma {
                out.push(',');
            }
            let _ = write!(out, "enum:{}", format_gemma4_arg(en, true));
            need_comma = true;
        }
        if ty == "OBJECT"
            && let Some(sub) = val.get("properties").and_then(Value::as_object)
        {
            if need_comma {
                out.push(',');
            }
            let _ = write!(out, "properties:{{{}}}", format_gemma4_params(sub));
            need_comma = true;
        }
        if need_comma {
            out.push(',');
        }
        let _ = write!(out, "type:<|\"|>{ty}<|\"|>}}");
    }
    out
}

fn format_gemma4_tool_decl(tool: &Value) -> String {
    let f = tool.get("function").unwrap_or(tool);
    let name = f.get("name").and_then(Value::as_str).unwrap_or("");
    let desc = f.get("description").and_then(Value::as_str).unwrap_or("");
    let mut out = format!("declaration:{name}{{description:<|\"|>{desc}<|\"|>");
    if let Some(params) = f.get("parameters").or_else(|| f.get("input_schema")) {
        out.push_str(",parameters:{");
        let mut need_comma = false;
        if let Some(props) = params.get("properties").and_then(Value::as_object) {
            let _ = write!(out, "properties:{{{}}}", format_gemma4_params(props));
            need_comma = true;
        }
        if let Some(req) = params.get("required").and_then(Value::as_array)
            && !req.is_empty()
        {
            if need_comma {
                out.push(',');
            }
            out.push_str("required:[");
            for (i, item) in req.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let s = item.as_str().unwrap_or("");
                let _ = write!(out, "<|\"|>{s}<|\"|>");
            }
            out.push(']');
            need_comma = true;
        }
        if let Some(ty) = params.get("type").and_then(Value::as_str) {
            if need_comma {
                out.push(',');
            }
            let _ = write!(out, "type:<|\"|>{}<|\"|>", ty.to_ascii_uppercase());
        }
        out.push('}');
    }
    out.push('}');
    out
}

fn strip_gemma4_thinking(text: &str) -> String {
    let mut out = String::new();
    for part in text.split("<channel|>") {
        if let Some((before, _)) = part.split_once("<|channel>") {
            out.push_str(before);
        } else {
            out.push_str(part);
        }
    }
    out.trim().to_owned()
}

/// Renders a Gemma 4 multi-turn chat prompt matching Google's official `chat_template.jinja`.
#[must_use]
pub fn render_gemma4_prompt(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    enable_thinking: bool,
) -> String {
    let mut out = String::from("<bos>");
    let has_tools = tools.is_some_and(|t| !t.is_empty());
    let first_is_sys = messages
        .first()
        .is_some_and(|m| matches!(m.role, ChatRole::System | ChatRole::Developer));
    let mut start_idx = 0usize;

    if enable_thinking || has_tools || first_is_sys {
        out.push_str("<|turn>system\n");
        if enable_thinking {
            out.push_str("<|think|>\n");
        }
        if first_is_sys {
            out.push_str(messages[0].content.trim());
            start_idx = 1;
        }
        if let Some(ts) = tools {
            for tool in ts {
                let _ = write!(out, "<|tool>{}<tool|>", format_gemma4_tool_decl(tool));
            }
        }
        out.push_str("<turn|>\n");
    }

    let loop_msgs = &messages[start_idx..];
    for (idx, m) in loop_msgs.iter().enumerate() {
        match m.role {
            ChatRole::System | ChatRole::Developer => {
                let _ = write!(out, "<|turn>system\n{}<turn|>\n", m.content.trim());
            }
            ChatRole::User => {
                let _ = write!(out, "<|turn>user\n{}<turn|>\n", m.content.trim());
            }
            ChatRole::Assistant => {
                out.push_str("<|turn>model\n");
                if m.tool_calls.is_empty() {
                    let visible = strip_gemma4_thinking(&m.content);
                    let _ = writeln!(out, "{visible}<turn|>");
                } else {
                    for tc in &m.tool_calls {
                        let _ = write!(out, "<|tool_call>call:{}{{", tc.name);
                        if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&tc.arguments)
                        {
                            let mut keys: Vec<&String> = obj.keys().collect();
                            keys.sort();
                            for (i, k) in keys.iter().enumerate() {
                                if i > 0 {
                                    out.push(',');
                                }
                                let _ = write!(out, "{k}:{}", format_gemma4_arg(&obj[*k], false));
                            }
                        } else if !tc.arguments.is_empty() {
                            out.push_str(&tc.arguments);
                        }
                        out.push_str("}<tool_call|>");
                    }
                    // Inline consecutive tool responses inside the model turn (Gemma 4 convention).
                    let mut saw_resp = false;
                    for follow in &loop_msgs[idx + 1..] {
                        if follow.role != ChatRole::Tool {
                            break;
                        }
                        let tname = follow
                            .tool_call_id
                            .as_deref()
                            .and_then(|cid| m.tool_calls.iter().find(|tc| tc.id == cid))
                            .or_else(|| m.tool_calls.first())
                            .map_or("unknown", |tc| tc.name.as_str());
                        let _ = write!(
                            out,
                            "<|tool_response>response:{tname}{{value:{}}}<tool_response|>",
                            format_gemma4_arg(&Value::String(follow.content.clone()), false)
                        );
                        saw_resp = true;
                    }
                    let visible = strip_gemma4_thinking(&m.content);
                    out.push_str(&visible);
                    if !saw_resp || !visible.is_empty() {
                        out.push_str("<turn|>\n");
                    }
                }
            }
            ChatRole::Tool => {
                // Already emitted inline after the preceding assistant tool_call turn.
            }
        }
    }

    let ends_with_open_tool_resp = loop_msgs.last().is_some_and(|m| m.role == ChatRole::Tool);
    if !ends_with_open_tool_resp {
        out.push_str("<|turn>model\n");
        if !enable_thinking {
            out.push_str("<|channel>thought\n<channel|>");
        }
    }
    out
}

/// Parses a Gemma 4 `<|channel>thought\n...<channel|>` and `<|tool_call>call:NAME{...}<tool_call|>`
/// completion into structured `(reasoning, content, tool_calls)`.
#[must_use]
pub fn parse_gemma4_completion(raw: &str) -> UnivParsedCompletion {
    let mut res = UnivParsedCompletion::default();
    let cleaned = raw
        .trim_end_matches("<eos>")
        .trim_end_matches("<turn|>")
        .trim();

    let mut body = String::with_capacity(cleaned.len());
    let mut rest = cleaned;
    while let Some(open) = rest.find("<|channel>") {
        body.push_str(&rest[..open]);
        let after = &rest[open + 10..];
        let Some(close) = after.find("<channel|>") else {
            // Truncated mid-thought: preserve in reasoning.
            let thought = after.strip_prefix("thought").unwrap_or(after).trim();
            if !res.reasoning.is_empty() && !thought.is_empty() {
                res.reasoning.push('\n');
            }
            res.reasoning.push_str(thought);
            rest = "";
            break;
        };
        let inner = &after[..close];
        let thought = inner.strip_prefix("thought").unwrap_or(inner).trim();
        if !thought.is_empty() {
            if !res.reasoning.is_empty() {
                res.reasoning.push('\n');
            }
            res.reasoning.push_str(thought);
        }
        rest = &after[close + 10..];
    }
    body.push_str(rest);

    let mut visible = String::with_capacity(body.len());
    let mut rem = body.as_str();
    while let Some(open) = rem.find("<|tool_call>") {
        visible.push_str(&rem[..open]);
        let after = &rem[open + 12..];
        let Some(close) = after.find("<tool_call|>") else {
            visible.push_str(&rem[open..]);
            rem = "";
            break;
        };
        let inner = after[..close].trim();
        if let Some(tc) = parse_gemma4_call(inner, res.tool_calls.len()) {
            res.tool_calls.push(tc);
        }
        rem = &after[close + 12..];
    }
    visible.push_str(rem);
    visible.trim().clone_into(&mut res.content);
    res
}

fn parse_gemma4_call(inner: &str, idx: usize) -> Option<ParsedToolCall> {
    let body = inner.strip_prefix("call:")?;
    let brace = body.find('{')?;
    let name = body[..brace].trim().to_owned();
    if name.is_empty() {
        return None;
    }
    let arg_src = body[brace..].trim();
    let json_like = gemma4_object_to_json(arg_src);
    let arguments =
        serde_json::from_str::<Value>(&json_like).unwrap_or_else(|_| Value::Object(Map::new()));
    let arguments_json = serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".to_owned());
    Some(ParsedToolCall {
        id: format!("call_oxil_g4_{idx}"),
        name,
        arguments,
        arguments_json,
    })
}

/// Converts Gemma 4's `{key:<|"|>val<|"|>,n:42}` argument notation into strict JSON.
fn gemma4_object_to_json(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len() + 16);
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        if src[i..].starts_with("<|\"|>") {
            out.push('"');
            in_str = !in_str;
            i += 5;
            continue;
        }
        if in_str {
            let ch = src[i..].chars().next().unwrap_or(' ');
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                _ => out.push(ch),
            }
            i += ch.len_utf8();
            continue;
        }
        let ch = src[i..].chars().next().unwrap_or(' ');
        // Quote unquoted object keys before `:`.
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
            {
                i += 1;
            }
            let ident = &src[start..i];
            let next_non_ws = src[i..].trim_start().as_bytes().first().copied();
            if next_non_ws == Some(b':') {
                let _ = write!(out, "\"{ident}\"");
            } else {
                out.push_str(ident);
            }
            continue;
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_and_parses_gemma4_thinking_and_tool_calls() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Lookup city weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "description": "City name"}},
                    "required": ["city"]
                }
            }
        })];
        let msgs = vec![
            ChatMessage::text(ChatRole::System, "Be concise."),
            ChatMessage::text(ChatRole::User, "Weather in Paris?"),
        ];
        let p_think = render_gemma4_prompt(&msgs, Some(&tools), true);
        assert!(p_think.starts_with(
            "<bos><|turn>system\n<|think|>\nBe concise.<|tool>declaration:get_weather{"
        ));
        assert!(p_think.ends_with("<|turn>user\nWeather in Paris?<turn|>\n<|turn>model\n"));

        let p_nothink = render_gemma4_prompt(&msgs, None, false);
        assert!(p_nothink.ends_with("<|turn>model\n<|channel>thought\n<channel|>"));

        let raw = "<|channel>thought\nNeed weather for Paris.\n<channel|><|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:3}<tool_call|><turn|>";
        let parsed = parse_gemma4_completion(raw);
        assert_eq!(parsed.reasoning, "Need weather for Paris.");
        assert_eq!(parsed.content, "");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(parsed.tool_calls[0].arguments["city"], "Paris");
        assert_eq!(parsed.tool_calls[0].arguments["days"], 3);
    }
}
