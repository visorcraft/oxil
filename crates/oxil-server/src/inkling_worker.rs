//! Single-stream Inkling 2 worker thread (model load, tokenization, prefill, decode, SSE events).

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;
use std::thread;
use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend};
use oxil_engine::{
    EngineError, FinishReason, GenerationEvent, InferenceMetrics, RequestId, SamplingParams,
    StopSequenceFilter, TokenSampler, UsageStats,
};
use oxil_models::{
    Inkling2Model, ParsedToolCall, Qwen4Tokenizer, Utf8StreamDecoder, apply_preserve_thinking,
    encode_inkling_chat,
};
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Metadata for a loaded Inkling 2 server worker.
#[derive(Debug, Clone)]
pub struct InklingWorkerInfo {
    pub model_id: String,
    pub architecture: String,
    pub max_context_tokens: usize,
    pub mlx_version: String,
    pub load_secs: f64,
    pub eos_ids: Vec<u32>,
}

/// One normalized generation request submitted to the Inkling worker.
pub struct InklingGenRequest {
    pub id: RequestId,
    pub messages: Vec<oxil_models::ChatMessage>,
    pub tools: Vec<Value>,
    pub effort: oxil_models::ReasoningEffort,
    pub preserve_thinking: bool,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub cancel: CancellationToken,
}

enum InklingCmd {
    Generate {
        req: Box<InklingGenRequest>,
        events_tx: mpsc::UnboundedSender<GenerationEvent>,
    },
}

/// Live request and prefill telemetry counters polled by `GET /health` (`oxil notch`).
#[derive(Default)]
pub struct InklingLiveStats {
    pub active_requests: AtomicUsize,
    pub queued_requests: AtomicUsize,
    pub prefill_tokens_done: AtomicUsize,
    pub prefill_tokens_total: AtomicUsize,
}

/// Cloneable handle to the dedicated Inkling worker thread.
#[derive(Clone)]
pub struct InklingWorker {
    tx: mpsc::UnboundedSender<InklingCmd>,
    info: InklingWorkerInfo,
    stats: Arc<InklingLiveStats>,
}

impl InklingWorker {
    /// Spawns the worker thread and loads the checkpoint + tokenizer inside it.
    pub fn start(model_dir: &Path) -> Result<Self, EngineError> {
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<InklingCmd>();
        let (init_tx, init_rx) =
            std_mpsc::sync_channel::<Result<InklingWorkerInfo, EngineError>>(1);
        let dir = model_dir.to_path_buf();
        let stats = Arc::new(InklingLiveStats::default());
        let stats_worker = Arc::clone(&stats);
        let _handle = thread::Builder::new()
            .name("oxil-inkling-worker".into())
            .spawn(move || worker_main(&dir, cmd_rx, &init_tx, &stats_worker))
            .map_err(|e| {
                EngineError::Model(oxil_models::ModelError::InvalidShape(e.to_string()))
            })?;
        let info = init_rx.recv().map_err(|_| {
            EngineError::Model(oxil_models::ModelError::InvalidShape(
                "Inkling worker terminated during startup".into(),
            ))
        })??;
        Ok(Self {
            tx: cmd_tx,
            info,
            stats,
        })
    }

    /// Returns static loaded-model metadata.
    #[must_use]
    pub const fn info(&self) -> &InklingWorkerInfo {
        &self.info
    }

    /// Returns live atomic request and prefill counters for `/health`.
    #[must_use]
    pub fn live_stats(&self) -> &InklingLiveStats {
        &self.stats
    }

    /// Enqueues one single-stream generation request.
    pub fn submit(
        &self,
        req: InklingGenRequest,
    ) -> Result<mpsc::UnboundedReceiver<GenerationEvent>, EngineError> {
        let (events_tx, events_rx) = mpsc::unbounded_channel();
        self.stats.queued_requests.fetch_add(1, Ordering::Relaxed);
        if self
            .tx
            .send(InklingCmd::Generate {
                req: Box::new(req),
                events_tx,
            })
            .is_err()
        {
            self.stats.queued_requests.fetch_sub(1, Ordering::Relaxed);
            return Err(EngineError::Cancelled(RequestId(0)));
        }
        Ok(events_rx)
    }
}

fn read_eos_ids(model_dir: &Path, tokenizer: &Qwen4Tokenizer) -> Vec<u32> {
    let mut out = Vec::new();
    if let Ok(raw) = std::fs::read_to_string(model_dir.join("config.json"))
        && let Ok(val) = serde_json::from_str::<Value>(&raw)
        && let Some(eos) = val.get("eos_token_id")
    {
        match eos {
            Value::Number(n) => {
                if let Some(id) = n.as_u64().and_then(|v| u32::try_from(v).ok()) {
                    out.push(id);
                }
            }
            Value::Array(items) => {
                for item in items {
                    if let Some(id) = item.as_u64().and_then(|v| u32::try_from(v).ok()) {
                        out.push(id);
                    }
                }
            }
            _ => {}
        }
    }
    if out.is_empty() {
        out.push(200_006);
    }
    for id in tokenizer.eos_ids() {
        if !out.contains(&id.0) {
            out.push(id.0);
        }
    }
    out
}

fn worker_main(
    model_dir: &Path,
    mut cmd_rx: mpsc::UnboundedReceiver<InklingCmd>,
    init_tx: &std_mpsc::SyncSender<Result<InklingWorkerInfo, EngineError>>,
    stats: &InklingLiveStats,
) {
    let started = Instant::now();
    let init = (|| -> Result<(Inkling2Model, Qwen4Tokenizer, InklingWorkerInfo), EngineError> {
        let backend = MlxBackend::new()?;
        let model = Inkling2Model::load(model_dir)?;
        model.warmup()?;
        let tokenizer = Qwen4Tokenizer::load(model_dir)?;
        let eos_ids = read_eos_ids(model_dir, &tokenizer);
        let model_id = model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .map_or_else(|| "inkling2".to_owned(), ToOwned::to_owned);
        let info = InklingWorkerInfo {
            model_id,
            architecture: model.config().architecture_name().to_owned(),
            max_context_tokens: model.config().max_position_embeddings,
            mlx_version: backend.version(),
            load_secs: started.elapsed().as_secs_f64(),
            eos_ids,
        };
        Ok((model, tokenizer, info))
    })();
    let (model, tokenizer, info) = match init {
        Ok(v) => v,
        Err(err) => {
            let _ = init_tx.send(Err(err));
            return;
        }
    };
    let _ = init_tx.send(Ok(info.clone()));
    while let Some(cmd) = cmd_rx.blocking_recv() {
        match cmd {
            InklingCmd::Generate { req, events_tx } => {
                stats.queued_requests.fetch_sub(1, Ordering::Relaxed);
                stats.active_requests.store(1, Ordering::Relaxed);
                let res = run_generation(&model, &tokenizer, &info, &req, &events_tx, stats);
                stats.prefill_tokens_done.store(0, Ordering::Relaxed);
                stats.prefill_tokens_total.store(0, Ordering::Relaxed);
                stats.active_requests.store(0, Ordering::Relaxed);
                if let Err(err) = res {
                    let _ = events_tx.send(GenerationEvent::Error(err));
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Channel {
    None,
    Text,
    Thinking,
    ToolJson,
    ToolText,
}

struct StreamState {
    req_id: RequestId,
    events_tx: mpsc::UnboundedSender<GenerationEvent>,
    channel: Channel,
    decoder: Utf8StreamDecoder,
    tool_buf: String,
    tool_index: usize,
    tool_calls: usize,
    stop: StopSequenceFilter,
    stop_reason: Option<FinishReason>,
    completion_tokens: usize,
}

impl StreamState {
    fn new(
        req_id: RequestId,
        events_tx: mpsc::UnboundedSender<GenerationEvent>,
        stop_sequences: &[String],
    ) -> Self {
        Self {
            req_id,
            events_tx,
            channel: Channel::None,
            decoder: Utf8StreamDecoder::new(),
            tool_buf: String::new(),
            tool_index: 0,
            tool_calls: 0,
            stop: StopSequenceFilter::new(stop_sequences),
            stop_reason: None,
            completion_tokens: 0,
        }
    }

    fn emit_delta(&self, content: String, reasoning: String) {
        if content.is_empty() && reasoning.is_empty() {
            return;
        }
        let _ = self
            .events_tx
            .send(GenerationEvent::Delta { content, reasoning });
    }

    fn push_text(&mut self, text: String) {
        if text.is_empty() {
            return;
        }
        match self.channel {
            Channel::Thinking => self.emit_delta(String::new(), text),
            Channel::ToolJson | Channel::ToolText => self.tool_buf.push_str(&text),
            Channel::None | Channel::Text => {
                let (safe, matched) = self.stop.push(&text);
                self.emit_delta(safe, String::new());
                if let Some(seq) = matched {
                    self.stop_reason = Some(FinishReason::StopSequence(seq));
                }
            }
        }
    }

    fn finish_tool(&mut self) {
        if self.channel != Channel::ToolJson && self.channel != Channel::ToolText {
            return;
        }
        let raw = std::mem::take(&mut self.tool_buf);
        if let Ok(val) = serde_json::from_str::<Value>(&raw) {
            let name = val
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("tool")
                .to_owned();
            let args = val
                .get("args")
                .cloned()
                .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
            let arguments_json = serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_owned());
            let id = format!("call_oxil_{}_{}", self.req_id.0, self.tool_index);
            self.tool_index += 1;
            self.tool_calls += 1;
            let _ = self
                .events_tx
                .send(GenerationEvent::ToolCall(ParsedToolCall {
                    id,
                    name,
                    arguments: args,
                    arguments_json,
                }));
        }
        self.channel = Channel::None;
    }

    fn handle_special(&mut self, marker: &[u8]) -> Option<FinishReason> {
        match marker {
            b"<|content_text|>" => {
                self.channel = Channel::Text;
                None
            }
            b"<|content_thinking|>" => {
                self.channel = Channel::Thinking;
                None
            }
            b"<|content_invoke_tool_json|>" => {
                self.tool_buf.clear();
                self.channel = Channel::ToolJson;
                None
            }
            b"<|content_invoke_tool_text|>" => {
                self.tool_buf.clear();
                self.channel = Channel::ToolText;
                None
            }
            b"<|end_message|>" => {
                self.finish_tool();
                self.channel = Channel::None;
                None
            }
            b"<|content_model_end_sampling|>" => Some(FinishReason::Stop),
            _ => None,
        }
    }

    fn feed(&mut self, tokenizer: &Qwen4Tokenizer, tok: u32) -> Option<FinishReason> {
        self.completion_tokens += 1;
        let bytes = tokenizer.token_bytes(oxil_backend::TokenId(tok));
        if tokenizer.is_special(oxil_backend::TokenId(tok)) {
            if let Some(reason) = self.handle_special(bytes) {
                return Some(reason);
            }
            return self.stop_reason.clone();
        }
        let text = self.decoder.push_bytes(bytes);
        self.push_text(text);
        self.stop_reason.clone()
    }
}

#[allow(clippy::too_many_lines)]
fn run_generation(
    model: &Inkling2Model,
    tokenizer: &Qwen4Tokenizer,
    info: &InklingWorkerInfo,
    req: &InklingGenRequest,
    events_tx: &mpsc::UnboundedSender<GenerationEvent>,
    stats: &InklingLiveStats,
) -> Result<(), EngineError> {
    if req.cancel.is_cancelled() {
        return Err(EngineError::Cancelled(req.id));
    }
    let started = Instant::now();
    let stripped = (!req.preserve_thinking).then(|| apply_preserve_thinking(&req.messages, false));
    let messages = stripped.as_deref().unwrap_or(&req.messages);
    let prompt_ids: Vec<u32> = encode_inkling_chat(tokenizer, messages, &req.tools, req.effort)
        .map_err(EngineError::Model)?
        .into_iter()
        .map(|t| t.0)
        .collect();
    if prompt_ids.is_empty() {
        return Err(EngineError::InvalidRequest("empty Inkling prompt".into()));
    }
    let max_tokens = req.max_tokens.max(1);
    if prompt_ids.len().saturating_add(max_tokens) > info.max_context_tokens {
        return Err(EngineError::ContextOverflow {
            requested: prompt_ids.len().saturating_add(max_tokens),
            limit: info.max_context_tokens,
        });
    }
    let mut cache = model.new_cache().map_err(EngineError::Model)?;
    let backend = model.backend();
    let chunk_size = 512usize;
    let mut last_hidden = None;
    let chunk_count = prompt_ids.len().div_ceil(chunk_size);
    stats
        .prefill_tokens_total
        .store(prompt_ids.len(), Ordering::Relaxed);
    stats.prefill_tokens_done.store(0, Ordering::Relaxed);
    let mut prefill_done = 0usize;
    for (chunk_index, chunk) in prompt_ids.chunks(chunk_size).enumerate() {
        if req.cancel.is_cancelled() {
            return Err(EngineError::Cancelled(req.id));
        }
        let hidden = model
            .forward_hidden_ids(chunk, &mut cache)
            .map_err(EngineError::Model)?;
        prefill_done += chunk.len();
        stats
            .prefill_tokens_done
            .store(prefill_done, Ordering::Relaxed);
        if chunk_index + 1 < chunk_count {
            backend.eval(&hidden)?;
        } else {
            last_hidden = Some(hidden);
        }
    }
    let last_hidden =
        last_hidden.ok_or_else(|| EngineError::InvalidRequest("empty Inkling prompt".into()))?;
    let first_logits = model
        .logits_from_last_hidden(&last_hidden)
        .map_err(EngineError::Model)?;
    let mut sampler = TokenSampler::new(req.sampling.clone());
    let first_tok = sampler.sample_logits(backend, &first_logits)?;
    stats.prefill_tokens_total.store(0, Ordering::Relaxed);
    stats.prefill_tokens_done.store(0, Ordering::Relaxed);
    crate::health_diag::record_live_token(1);
    let ttft_ms = started.elapsed().as_secs_f64() * 1000.0;
    let mut stream = StreamState::new(req.id, events_tx.clone(), &req.sampling.stop_sequences);
    let mut finish_reason: Option<FinishReason> = None;
    let mut prev_tok = first_tok.0;
    if info.eos_ids.contains(&prev_tok) {
        finish_reason = Some(FinishReason::Stop);
    } else if let Some(reason) = stream.feed(tokenizer, prev_tok) {
        finish_reason = Some(reason);
    }
    let mut decode_start = Instant::now();
    let mut first_decode = true;
    while finish_reason.is_none() && stream.completion_tokens < max_tokens {
        if req.cancel.is_cancelled() {
            return Err(EngineError::Cancelled(req.id));
        }
        let logits = model
            .last_token_logits_tensor(&[prev_tok], &mut cache)
            .map_err(EngineError::Model)?;
        let tok = sampler.sample_logits(backend, &logits)?;
        crate::health_diag::record_live_token(1);
        if first_decode {
            decode_start = Instant::now();
            first_decode = false;
        }
        prev_tok = tok.0;
        if info.eos_ids.contains(&prev_tok) {
            finish_reason = Some(FinishReason::Stop);
            break;
        }
        if let Some(reason) = stream.feed(tokenizer, prev_tok) {
            finish_reason = Some(reason);
        }
    }
    let mut finish_reason = finish_reason.unwrap_or(FinishReason::Length);
    let flushed = stream.stop.finish();
    if !flushed.is_empty() {
        stream.emit_delta(flushed, String::new());
    }
    if stream.tool_calls > 0 && matches!(finish_reason, FinishReason::Stop) {
        finish_reason = FinishReason::ToolCalls;
    }
    let decode_secs = decode_start.elapsed().as_secs_f64();
    let decode_tok_s = if stream.completion_tokens > 1 && decode_secs > 0.0 {
        let decoded = u32::try_from(stream.completion_tokens - 1).unwrap_or(u32::MAX);
        f64::from(decoded) / decode_secs
    } else {
        0.0
    };
    crate::health_diag::record_request_summary(
        None,
        prompt_ids.len(),
        0,
        ttft_ms,
        decode_tok_s,
        prompt_ids.len(),
        "cold",
    );
    let usage = UsageStats {
        prompt_tokens: prompt_ids.len(),
        cached_tokens: 0,
        completion_tokens: stream.completion_tokens,
    };
    let metrics = InferenceMetrics {
        ttft_ms,
        decode_tok_s,
        mtp_enabled: false,
        ..InferenceMetrics::default()
    };
    let _ = events_tx.send(GenerationEvent::Finished {
        finish_reason,
        usage,
        metrics,
    });
    Ok(())
}
