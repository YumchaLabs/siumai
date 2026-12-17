//! Google Gemini protocol codecs.
#![deny(unsafe_code)]

mod output;

#[doc(hidden)]
pub use output::partial_output;

/// Bounded Google RPC error-envelope decoding (`error.status` and `google.rpc.RetryInfo`).
pub mod error;

/// Stable Gemini v1 embedding request and response codecs.
pub mod embedding;

/// Stable-v1 Generate Content request, response, and SSE codecs.
pub mod generate_content;

/// Gemini Interactions request and response codecs.
pub mod interactions;

/// Gemini v1beta multimodal embedding request and response codecs.
pub mod multimodal_embedding;
