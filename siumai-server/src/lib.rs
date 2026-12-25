//! Bounded request decoding and response projection over Siumai's provider-neutral runtime.
//!
//! Decode incoming wire requests into `LanguageRequest`, run them on a model
//! selected by the host, and project canonical responses back to the client.
//! The host owns routing, authentication, and any provider-specific request
//! controls returned by the decoders.
//!
//! - `openai-sse` handles OpenAI Chat Completions requests, JSON responses, and SSE.
//! - `openai-responses-sse` handles OpenAI Responses requests, JSON responses, and SSE.
//! - `anthropic-sse` handles Anthropic Messages requests, JSON responses, and SSE.
//! - `gemini-sse` handles Gemini GenerateContent requests, JSON responses, and SSE.
//! - `ui-stream` converts Vercel AI SDK `useChat` history into model messages and
//!   projects runtime streams into UI Message Stream Protocol v1.
//! - `axum` adds bounded HTTP body readers, a JSON extractor, and response helpers.
//!
//! The protocol adapters apply the default request body, serialized JSON, and
//! complete SSE frame limits. Anthropic Messages defaults to strict projection.
//! The mode-aware helpers let callers opt into omitting unsigned reasoning and
//! standalone foreign replay items on cross-protocol routes.
//!
//! Both text and structured runs use `project_run_stream_to_ui_chunks` or
//! `into_ui_message_sse_response`. For external approvals, project a borrowed
//! run stream and take its typed suspension with `RunStream::finish`.

#![deny(unsafe_code)]

#[cfg(feature = "anthropic-sse")]
pub mod anthropic_sse;
#[cfg(feature = "axum")]
pub mod axum;
#[cfg(feature = "gemini-sse")]
pub mod gemini_sse;
#[cfg(feature = "openai-responses-sse")]
pub mod openai_responses_sse;
#[cfg(feature = "openai-sse")]
pub mod openai_sse;
#[cfg(feature = "ui-stream")]
pub mod ui_stream;

mod event;
mod gateway;
mod json;
mod policy;
#[cfg(any(
    feature = "anthropic-sse",
    feature = "gemini-sse",
    feature = "openai-responses-sse",
    feature = "openai-sse"
))]
mod protocol;
mod trust;

pub use event::{GatewayEvent, GatewayLoss, GatewayProjectionError};
pub use gateway::{ServerGateway, ServerGatewayError, TrustedApprovalDecider};
pub use json::JsonEncodingError;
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
    DecodedMessagesRequest, MessagesProjectionMode, decode_anthropic_messages_request,
    encode_language_response_as_anthropic_json,
    encode_language_response_as_anthropic_json_with_mode, encode_language_stream_as_anthropic_sse,
    encode_language_stream_as_anthropic_sse_with_mode,
};
#[cfg(all(feature = "anthropic-sse", feature = "axum"))]
pub use anthropic_sse::{
    into_anthropic_messages_json_response, into_anthropic_messages_json_response_with_mode,
    into_anthropic_messages_sse_response, into_anthropic_messages_sse_response_with_mode,
    into_anthropic_messages_sse_response_with_policy,
};
#[cfg(feature = "gemini-sse")]
pub use gemini_sse::{
    DecodedGenerateContentRequest, GenerateContentFunctionCallingMode, GenerateContentServiceTier,
    decode_gemini_generate_content_request, encode_language_response_as_gemini_json,
    encode_language_stream_as_gemini_sse,
};
#[cfg(all(feature = "gemini-sse", feature = "axum"))]
pub use gemini_sse::{
    into_gemini_json_response, into_gemini_sse_response, into_gemini_sse_response_with_policy,
};
#[cfg(feature = "openai-responses-sse")]
pub use openai_responses_sse::{
    DecodedResponsesRequest, decode_openai_responses_request,
    encode_language_response_as_openai_responses_json,
    encode_language_stream_as_openai_responses_sse,
};
#[cfg(all(feature = "openai-responses-sse", feature = "axum"))]
pub use openai_responses_sse::{
    into_openai_responses_json_response, into_openai_responses_sse_response,
    into_openai_responses_sse_response_with_policy,
};
#[cfg(feature = "openai-sse")]
pub use openai_sse::{
    DecodedChatCompletionsRequest, OpenAiChatSseOptions, decode_openai_chat_request,
    encode_language_response_as_openai_chat_json, encode_language_stream_as_openai_sse,
    encode_language_stream_as_openai_sse_with_options,
};
#[cfg(all(feature = "openai-sse", feature = "axum"))]
pub use openai_sse::{
    into_openai_chat_json_response, into_openai_chat_sse_response,
    into_openai_chat_sse_response_with_options, into_openai_chat_sse_response_with_policy,
};
#[cfg(feature = "ui-stream")]
pub use ui_stream::{
    UI_MESSAGE_STREAM_DONE, UI_MESSAGE_STREAM_HEADER, UI_MESSAGE_STREAM_VERSION,
    UiApprovalDecision, UiMessage, UiMessageChunk, UiMessageError, UiMessageMetadataEvent,
    UiMessageMetadataHook, UiMessagePart, UiMessageRole, UiResumeReplayMode, UiSteeringPart,
    UiStreamErrorHook, UiStreamOptions, UiStreamProjectionOptions, UiStreamResumeState,
    UiStreamStateHandle, UiToolApproval, UiToolInputEncoding, UiToolState,
    convert_ui_messages_to_model_messages, encode_ui_message_chunk_sse,
    extract_ui_approval_decisions, project_run_stream_to_ui_chunks,
    project_run_stream_to_ui_chunks_with_state,
};
#[cfg(all(feature = "ui-stream", feature = "axum"))]
pub use ui_stream::{
    into_ui_message_sse_response, into_ui_message_sse_response_with_options,
    into_ui_message_sse_response_with_policy,
};
