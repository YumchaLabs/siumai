//! Bounded server projections over Siumai's provider-neutral runtime.
//!
//! This crate owns the downstream trust boundary, finite ingress limits, safe
//! HTTP responses, and canonical stream projection. It does not own a second
//! tool loop or provider-native protocol codec.
//!
//! `ui-stream` converts Vercel AI SDK `useChat` history into model messages and
//! projects runtime streams into UI Message Stream Protocol v1. `openai-sse`
//! projects canonical language streams through the OpenAI Chat Completions
//! codec. `anthropic-sse` projects canonical language responses and streams
//! through the Anthropic Messages codec. These features work independently of
//! the `axum` response helpers.
//!
//! Rust callers that construct `UiMessagePart::Tool` can set `approval: None`
//! for tools that do not require approval. Exhaustive `UiToolState` matches
//! should handle `ApprovalRequested` and `ApprovalResponded`. Existing UI JSON
//! without approval metadata needs no changes.

#![deny(unsafe_code)]

#[cfg(feature = "anthropic-sse")]
pub mod anthropic_sse;
#[cfg(feature = "axum")]
pub mod axum;
#[cfg(feature = "openai-sse")]
pub mod openai_sse;
#[cfg(feature = "ui-stream")]
pub mod ui_stream;

mod event;
mod gateway;
#[cfg(any(
    feature = "ui-stream",
    all(feature = "anthropic-sse", feature = "axum")
))]
mod json;
mod policy;
mod trust;

pub use event::{GatewayEvent, GatewayLoss, GatewayProjectionError};
pub use gateway::{ServerGateway, ServerGatewayError, TrustedApprovalDecider};
pub use policy::{
    DEFAULT_JSON_RESPONSE_LIMIT_BYTES, DEFAULT_REQUEST_BODY_LIMIT_BYTES,
    DEFAULT_SSE_EVENT_LIMIT_BYTES, DEFAULT_UPSTREAM_BODY_LIMIT_BYTES, GatewayErrorDetail,
    GatewayHeaderPolicy, GatewayLimits, GatewayLossPolicy, GatewayPolicy, GatewayPolicyError,
    GatewayStreamPolicy, MAX_RESPONSE_HEADER_RULES, MAX_SERVER_BODY_LIMIT_BYTES,
    MIN_SERVER_RESPONSE_LIMIT_BYTES,
};
pub use trust::ServerTrustContext;

#[cfg(feature = "anthropic-sse")]
pub use anthropic_sse::{
    encode_language_response_as_anthropic_json, encode_language_stream_as_anthropic_sse,
};
#[cfg(all(feature = "anthropic-sse", feature = "axum"))]
pub use anthropic_sse::{
    into_anthropic_messages_json_response, into_anthropic_messages_sse_response,
};
#[cfg(feature = "openai-sse")]
pub use openai_sse::encode_language_stream_as_openai_sse;
#[cfg(all(feature = "openai-sse", feature = "axum"))]
pub use openai_sse::into_openai_chat_sse_response;
#[cfg(feature = "ui-stream")]
pub use ui_stream::{
    UI_MESSAGE_STREAM_DONE, UI_MESSAGE_STREAM_HEADER, UI_MESSAGE_STREAM_VERSION,
    UiApprovalDecision, UiMessage, UiMessageChunk, UiMessageError, UiMessagePart, UiMessageRole,
    UiStreamOptions, UiToolApproval, UiToolState, convert_ui_messages_to_model_messages,
    encode_ui_message_chunk_sse, extract_ui_approval_decisions, project_run_stream_to_ui_chunks,
    project_stream_text_to_ui_chunks,
};
#[cfg(all(feature = "ui-stream", feature = "axum"))]
pub use ui_stream::{
    into_run_ui_message_sse_response, into_ui_message_sse_response,
    into_ui_message_sse_response_with_options,
};
