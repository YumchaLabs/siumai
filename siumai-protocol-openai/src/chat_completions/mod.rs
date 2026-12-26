//! OpenAI-compatible Chat Completions wire codec for the canonical core.

mod dialect;
mod inbound;
mod reasoning;
mod request;
mod response;
mod sse;
mod stream;
mod wire;

pub use crate::inbound::{AssistantRefusal, FunctionToolStrict, MAX_INBOUND_REQUEST_BYTES};
pub use dialect::{
    ChatCompletionsAudioInput, ChatCompletionsDialect, ChatCompletionsStreamEndPolicy,
    ChatCompletionsStreamIdentityPolicy, ContentThinkingMode, DialectError, MaxOutputTokensField,
    ReasoningTokenAccounting, WireFieldName,
};
pub use inbound::{DecodedChatCompletionsRequest, decode_chat_completions_request};
pub use reasoning::{REASONING_DETAILS_OPAQUE_KIND, TOOL_CALL_EXTRA_CONTENT_OPAQUE_KIND};
pub use request::{
    CHAT_COMPLETIONS_TARGET, ChatRequestEncodingOptions, encode_request,
    encode_request_with_options, encode_request_with_options_and_resolver,
    is_protected_option_field,
};
pub use response::decode_response;
pub use sse::{ChatCompletionsSseEncoder, encode_chat_completions_response};
pub use stream::ChatCompletionsStreamDecoder;

/// Stable protocol identity used by configured-provider scopes.
pub const PROTOCOL_ID: &str = "openai";

/// Stable API-mode identity for the Chat Completions operation.
pub const API_MODE_ID: &str = "chat-completions";
