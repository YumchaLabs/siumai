//! Bounded server projections over Siumai's provider-neutral runtime.
//!
//! This crate owns the downstream trust boundary, finite ingress limits, safe
//! HTTP responses, and canonical stream projection. It does not own a second
//! tool loop or provider-native protocol codec.
//!
//! `ui-stream` converts Vercel AI SDK `useChat` history into model messages and
//! projects runtime streams into UI Message Stream Protocol v1. `openai-sse`
//! projects canonical language streams through the OpenAI Chat Completions
//! codec. Both features work independently of the `axum` response helpers.

#![deny(unsafe_code)]

#[cfg(feature = "axum")]
pub mod axum;
#[cfg(feature = "openai-sse")]
pub mod openai_sse;
#[cfg(feature = "ui-stream")]
pub mod ui_stream;

mod event;
mod gateway;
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

#[cfg(feature = "openai-sse")]
pub use openai_sse::encode_language_stream_as_openai_sse;
#[cfg(all(feature = "openai-sse", feature = "axum"))]
pub use openai_sse::into_openai_chat_sse_response;
#[cfg(feature = "ui-stream")]
pub use ui_stream::{
    UI_MESSAGE_STREAM_DONE, UI_MESSAGE_STREAM_HEADER, UI_MESSAGE_STREAM_VERSION, UiMessage,
    UiMessageChunk, UiMessageError, UiMessagePart, UiMessageRole, UiStreamOptions, UiToolState,
    convert_ui_messages_to_model_messages, encode_ui_message_chunk_sse,
    project_stream_text_to_ui_chunks,
};
#[cfg(all(feature = "ui-stream", feature = "axum"))]
pub use ui_stream::{into_ui_message_sse_response, into_ui_message_sse_response_with_options};
