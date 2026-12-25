//! Axum ingress and canonical response projection.

mod body;
mod extract;
mod response;
mod sse;

pub use body::{
    GatewayBodyReadError, GatewayBodyRole, read_request_body, read_request_json,
    read_upstream_body, read_upstream_json,
};
pub use extract::BoundedJson;
pub use response::{gateway_error_response, language_response, run_response};
pub use sse::{language_sse, language_sse_with_policy, run_sse, run_sse_with_policy};

#[cfg(feature = "ui-stream")]
pub(crate) use response::apply_gateway_headers;
#[cfg(any(feature = "gemini-sse", feature = "openai-sse"))]
pub(crate) use response::invalid_public_model_response_with_policy;
#[cfg(any(feature = "openai-responses-sse", feature = "openai-sse"))]
pub(crate) use response::openai_json_response;
#[cfg(any(feature = "anthropic-sse", feature = "gemini-sse"))]
pub(crate) use response::protocol_json_response;
#[cfg(any(
    feature = "anthropic-sse",
    feature = "gemini-sse",
    feature = "openai-responses-sse",
    feature = "openai-sse"
))]
pub(crate) use sse::protocol_sse_response_with_policy;
#[cfg(feature = "ui-stream")]
pub(crate) use sse::{data_sse_response, wrap_sse_keep_alive};
