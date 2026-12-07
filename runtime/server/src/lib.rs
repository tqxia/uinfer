pub mod api;

use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use uinfer_core::Error;
use uinfer_engine::{ChatMessage, EngineHandle, FinishReason, GenerateEvent, GenerateRequest, Usage};

use crate::api::{
    sampling_from_openai, ApiError, ChatCompletionChoice, ChatCompletionChunk,
    ChatCompletionRequest, ChatCompletionResponse, ChatDelta, ChatStreamChoice, CompletionChoice,
    CompletionRequest, CompletionResponse, ModelCard, ModelListResponse, UsageResponse,
};

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn next_id(prefix: &str) -> String {
    let seq = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{seq}", unix_secs())
}

pub fn build_router(handle: Arc<EngineHandle>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/ready", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(handle)
}

async fn health() -> &'static str {
    "ok\n"
}

async fn metrics(State(handle): State<Arc<EngineHandle>>) -> String {
    handle.metrics().render_prometheus()
}

async fn list_models(State(handle): State<Arc<EngineHandle>>) -> Json<ModelListResponse> {
    let info = handle.model_info();
    Json(ModelListResponse {
        object: "list",
        data: vec![ModelCard {
            id: info.model_id.clone(),
            object: "model",
            created: unix_secs(),
            owned_by: "uinfer",
            max_model_len: info.max_context,
        }],
    })
}

async fn collect_all(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<GenerateEvent>,
) -> Result<(String, FinishReason, Usage), ApiError> {
    let mut text = String::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            GenerateEvent::Delta { text: d, .. } => text.push_str(&d),
            GenerateEvent::Finished {
                text: tail,
                finish_reason,
                usage,
            } => {
                text.push_str(&tail);
                return Ok((text, finish_reason, usage));
            }
            GenerateEvent::Error(e) => return Err(ApiError(e)),
        }
    }
    Err(ApiError(Error::new("Generation stream closed unexpectedly")))
}

async fn completions(
    State(handle): State<Arc<EngineHandle>>,
    Json(req): Json<CompletionRequest>,
) -> Result<Response, ApiError> {
    let prompt_tokens = handle.tokenizer().encode(&req.prompt, false)?;
    let max_ctx = handle.model_info().max_context;
    let max_tokens = req
        .max_tokens
        .unwrap_or_else(|| max_ctx.saturating_sub(prompt_tokens.len()).min(256).max(1));
    let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
    let model = req
        .model
        .unwrap_or_else(|| handle.model_info().model_id.clone());

    let rx = handle.submit(GenerateRequest {
        prompt_tokens,
        max_tokens,
        sampling: sampling_from_openai(req.temperature, req.top_p, req.top_k, req.seed),
        stop_strings: req.stop.map_or_else(Vec::new, api::StopParam::into_vec),
        stop_token_ids: req.stop_token_ids.unwrap_or_default(),
        ignore_eos: req.ignore_eos,
    })?;

    let id = next_id("cmpl");
    let created = unix_secs();

    if !req.stream {
        let (text, finish_reason, usage) = collect_all(rx).await?;
        return Ok(Json(CompletionResponse {
            id,
            object: "text_completion",
            created,
            model,
            choices: vec![CompletionChoice {
                index: 0,
                text,
                finish_reason: Some(finish_reason.as_str()),
            }],
            usage: Some(usage.into()),
        })
        .into_response());
    }

    let sse_stream = stream::unfold(
        (rx, id, created, model, include_usage, false),
        |(mut rx, id, created, model, include_usage, done)| async move {
            if done {
                return None;
            }
            match rx.recv().await {
                Some(GenerateEvent::Delta { text, .. }) => {
                    let payload = serde_json::to_string(&CompletionResponse {
                        id: id.clone(),
                        object: "text_completion",
                        created,
                        model: model.clone(),
                        choices: vec![CompletionChoice {
                            index: 0,
                            text,
                            finish_reason: None,
                        }],
                        usage: None,
                    })
                    .unwrap();
                    Some((
                        Ok::<Event, Infallible>(Event::default().data(payload)),
                        (rx, id, created, model, include_usage, false),
                    ))
                }
                Some(GenerateEvent::Finished {
                    text,
                    finish_reason,
                    usage,
                }) => {
                    let payload = serde_json::to_string(&CompletionResponse {
                        id: id.clone(),
                        object: "text_completion",
                        created,
                        model: model.clone(),
                        choices: vec![CompletionChoice {
                            index: 0,
                            text,
                            finish_reason: Some(finish_reason.as_str()),
                        }],
                        usage: include_usage.then(|| UsageResponse::from(usage)),
                    })
                    .unwrap();
                    Some((
                        Ok(Event::default().data(payload)),
                        (rx, id, created, model, include_usage, true),
                    ))
                }
                _ => Some((
                    Ok(Event::default().data("[DONE]")),
                    (rx, id, created, model, include_usage, true),
                )),
            }
        },
    );

    Ok(Sse::new(sse_stream).keep_alive(KeepAlive::default()).into_response())
}

async fn chat_completions(
    State(handle): State<Arc<EngineHandle>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    let enable_thinking = req.chat_template_kwargs.as_ref().and_then(|k| k.enable_thinking);
    let rendered = handle
        .tokenizer()
        .render_chat(&req.messages, true, enable_thinking)?;
    let prompt_tokens = handle.tokenizer().encode(&rendered, false)?;
    let max_ctx = handle.model_info().max_context;
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or_else(|| max_ctx.saturating_sub(prompt_tokens.len()).min(256).max(1));
    let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
    let model = req
        .model
        .unwrap_or_else(|| handle.model_info().model_id.clone());

    let rx = handle.submit(GenerateRequest {
        prompt_tokens,
        max_tokens,
        sampling: sampling_from_openai(req.temperature, req.top_p, req.top_k, req.seed),
        stop_strings: req.stop.map_or_else(Vec::new, api::StopParam::into_vec),
        stop_token_ids: req.stop_token_ids.unwrap_or_default(),
        ignore_eos: req.ignore_eos,
    })?;

    let id = next_id("chatcmpl");
    let created = unix_secs();

    if !req.stream {
        let (content, finish_reason, usage) = collect_all(rx).await?;
        return Ok(Json(ChatCompletionResponse {
            id,
            object: "chat.completion",
            created,
            model,
            choices: vec![ChatCompletionChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content,
                },
                finish_reason: finish_reason.as_str(),
            }],
            usage: usage.into(),
        })
        .into_response());
    }

    let sse_stream = stream::unfold(
        (rx, id, created, model, include_usage, true, false),
        |(mut rx, id, created, model, include_usage, first, done)| async move {
            if done {
                return None;
            }
            match rx.recv().await {
                Some(GenerateEvent::Delta { text, .. }) => {
                    let payload = serde_json::to_string(&ChatCompletionChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![ChatStreamChoice {
                            index: 0,
                            delta: ChatDelta {
                                role: first.then_some("assistant"),
                                content: Some(text),
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    })
                    .unwrap();
                    Some((
                        Ok::<Event, Infallible>(Event::default().data(payload)),
                        (rx, id, created, model, include_usage, false, false),
                    ))
                }
                Some(GenerateEvent::Finished {
                    text,
                    finish_reason,
                    usage,
                }) => {
                    let payload = serde_json::to_string(&ChatCompletionChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![ChatStreamChoice {
                            index: 0,
                            delta: ChatDelta {
                                role: first.then_some("assistant"),
                                content: (!text.is_empty()).then_some(text),
                            },
                            finish_reason: Some(finish_reason.as_str()),
                        }],
                        usage: include_usage.then(|| UsageResponse::from(usage)),
                    })
                    .unwrap();
                    Some((
                        Ok(Event::default().data(payload)),
                        (rx, id, created, model, include_usage, false, true),
                    ))
                }
                _ => Some((
                    Ok(Event::default().data("[DONE]")),
                    (rx, id, created, model, include_usage, false, true),
                )),
            }
        },
    );

    Ok(Sse::new(sse_stream).keep_alive(KeepAlive::default()).into_response())
}
