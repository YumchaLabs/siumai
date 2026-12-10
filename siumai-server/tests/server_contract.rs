#![deny(unsafe_code)]

#[cfg(feature = "anthropic-sse")]
#[path = "server_contract/anthropic_sse.rs"]
mod anthropic_sse;
#[cfg(all(
    feature = "anthropic-sse",
    feature = "gemini-sse",
    feature = "openai-responses-sse",
    feature = "openai-sse"
))]
#[path = "server_contract/gateway_protocols.rs"]
mod gateway_protocols;
#[cfg(feature = "gemini-sse")]
#[path = "server_contract/gemini_sse.rs"]
mod gemini_sse;
#[cfg(feature = "openai-responses-sse")]
#[path = "server_contract/openai_responses_sse.rs"]
mod openai_responses_sse;
#[cfg(feature = "openai-sse")]
#[path = "server_contract/openai_sse.rs"]
mod openai_sse;
#[cfg(any(feature = "gemini-sse", feature = "openai-responses-sse"))]
mod support;
#[cfg(all(feature = "ui-stream", feature = "axum"))]
#[path = "server_contract/ui_stream.rs"]
mod ui_stream;
