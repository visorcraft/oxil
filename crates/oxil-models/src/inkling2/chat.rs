//! Inkling 2 chat-template renderer (text-only subset of `chat_template.jinja`).

use serde_json::Value;

use crate::ModelError;
use crate::chat_template::{ChatMessage, ChatRole, EncodeSegment, ReasoningEffort};
use crate::tokenizer::Qwen4Tokenizer;
use crate::tool_call::normalize_tool_schema;

fn canonical_json(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_owned()),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(canonical_json).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys
                .into_iter()
                .map(|k| {
                    let key = serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_owned());
                    format!("{key}:{}", canonical_json(&map[k]))
                })
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

fn effort_number(effort: ReasoningEffort) -> f32 {
    match effort {
        ReasoningEffort::Off => 0.0,
        ReasoningEffort::Low => 0.2,
        ReasoningEffort::High => 0.9,
        ReasoningEffort::XHigh => 0.99,
    }
}

fn format_effort(effort: ReasoningEffort) -> String {
    let num = effort_number(effort);
    if num == 0.0 {
        "0".to_owned()
    } else {
        format!("{num}")
    }
}

fn emit_effort(segs: &mut Vec<EncodeSegment>, effort: ReasoningEffort) {
    segs.push(EncodeSegment::special(
        "<|message_system|><|content_text|>Thinking effort level: ",
    ));
    segs.push(EncodeSegment::data(format_effort(effort)));
    segs.push(EncodeSegment::special("<|end_message|>"));
}

fn role_token(role: ChatRole) -> &'static str {
    match role {
        ChatRole::System | ChatRole::Developer => "<|message_system|>",
        ChatRole::User => "<|message_user|>",
        ChatRole::Assistant => "<|message_model|>",
        ChatRole::Tool => "<|message_tool|>",
    }
}

fn message_text(msg: &ChatMessage) -> String {
    if !msg.content.is_empty() {
        return msg.content.clone();
    }
    let mut out = String::new();
    for part in &msg.parts {
        if let crate::media::ContentPart::Text(t) = part {
            out.push_str(t);
        }
    }
    out
}

fn tool_name_for_id(messages: &[ChatMessage], upto: usize, tool_call_id: &str) -> Option<String> {
    for msg in &messages[..upto] {
        if msg.role == ChatRole::Assistant {
            for tc in &msg.tool_calls {
                if tc.id == tool_call_id {
                    return Some(tc.name.clone());
                }
            }
        }
    }
    None
}

fn render_tools(tools: &[Value]) -> Result<String, ModelError> {
    let mut specs = Vec::with_capacity(tools.len());
    for raw in tools {
        let norm = normalize_tool_schema(raw)
            .ok_or_else(|| ModelError::InvalidShape("invalid Inkling tool schema".into()))?;
        let func = norm
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| ModelError::InvalidShape("Inkling tool missing function".into()))?;
        let name = func
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| ModelError::InvalidShape("Inkling tool missing name".into()))?;
        let description = func
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("");
        let parameters = func
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
        let kind = norm
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("function");
        let mut obj = serde_json::Map::new();
        obj.insert(
            "description".to_owned(),
            Value::String(description.to_owned()),
        );
        obj.insert("name".to_owned(), Value::String(name.to_owned()));
        obj.insert("parameters".to_owned(), parameters);
        obj.insert("type".to_owned(), Value::String(kind.to_owned()));
        specs.push(Value::Object(obj));
    }
    Ok(canonical_json(&Value::Array(specs)))
}

fn render_tool_call(tc: &crate::tool_call::ChatToolCall) -> Result<String, ModelError> {
    let raw = if tc.arguments.trim().is_empty() {
        "{}"
    } else {
        tc.arguments.as_str()
    };
    let parsed: Value = serde_json::from_str(raw).map_err(|_| {
        ModelError::InvalidShape(format!(
            "Inkling tool call `{}` arguments are not valid JSON",
            tc.name
        ))
    })?;
    if !parsed.is_object() {
        return Err(ModelError::InvalidShape(format!(
            "Inkling tool call `{}` arguments must be a JSON object",
            tc.name
        )));
    }
    Ok(format!(
        "{{\"name\":{},\"args\":{}}}",
        canonical_json(&Value::String(tc.name.clone())),
        canonical_json(&parsed)
    ))
}

/// Renders `messages` into Inkling `EncodeSegment` chunks.
pub fn render_inkling_turn_segments(
    messages: &[ChatMessage],
    tools: &[Value],
    effort: ReasoningEffort,
) -> Result<Vec<EncodeSegment>, ModelError> {
    let mut segs = Vec::new();
    if !tools.is_empty() {
        segs.push(EncodeSegment::special(
            "<|message_system|>tool_declare<|content_xml|>",
        ));
        segs.push(EncodeSegment::data(render_tools(tools)?));
        segs.push(EncodeSegment::special("<|end_message|>"));
    }
    let mut effort_emitted = false;
    for (i, msg) in messages.iter().enumerate() {
        let is_system = matches!(msg.role, ChatRole::System | ChatRole::Developer);
        if !effort_emitted && !is_system {
            emit_effort(&mut segs, effort);
            effort_emitted = true;
        }
        let mut header = role_token(msg.role).to_owned();
        if msg.role == ChatRole::Tool
            && let Some(id) = msg.tool_call_id.as_deref()
            && let Some(name) = tool_name_for_id(messages, i, id)
        {
            header.push_str(&name);
        }
        let reasoning = msg.reasoning_content.as_deref().filter(|s| !s.is_empty());
        if msg.role == ChatRole::Assistant
            && let Some(reasoning) = reasoning
        {
            segs.push(EncodeSegment::special(header.clone()));
            segs.push(EncodeSegment::special("<|content_thinking|>"));
            segs.push(EncodeSegment::data(reasoning.to_owned()));
            segs.push(EncodeSegment::special("<|end_message|>"));
        }
        let text = message_text(msg);
        let skip_empty_assistant = msg.role == ChatRole::Assistant
            && text.is_empty()
            && (!msg.tool_calls.is_empty() || reasoning.is_some());
        if !text.is_empty() || !skip_empty_assistant {
            segs.push(EncodeSegment::special(header));
            segs.push(EncodeSegment::special("<|content_text|>"));
            segs.push(EncodeSegment::data(text));
            segs.push(EncodeSegment::special("<|end_message|>"));
        }
        if msg.role == ChatRole::Assistant {
            for tc in &msg.tool_calls {
                segs.push(EncodeSegment::special("<|message_model|>"));
                segs.push(EncodeSegment::data(tc.name.clone()));
                segs.push(EncodeSegment::special("<|content_invoke_tool_json|>"));
                segs.push(EncodeSegment::data(render_tool_call(tc)?));
                segs.push(EncodeSegment::special("<|end_message|>"));
            }
            segs.push(EncodeSegment::special("<|content_model_end_sampling|>"));
        }
    }
    if !effort_emitted {
        emit_effort(&mut segs, effort);
    }
    Ok(segs)
}

/// Encodes a text-only Inkling chat conversation into token IDs.
pub fn encode_inkling_chat(
    tokenizer: &Qwen4Tokenizer,
    messages: &[ChatMessage],
    tools: &[Value],
    effort: ReasoningEffort,
) -> Result<Vec<oxil_backend::TokenId>, ModelError> {
    let segs = render_inkling_turn_segments(messages, tools, effort)?;
    let mut ids = Vec::new();
    for seg in &segs {
        tokenizer.encode_segment_into(&seg.text, seg.allow_special, &mut ids);
    }
    Ok(ids)
}
