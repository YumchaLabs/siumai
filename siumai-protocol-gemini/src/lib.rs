//! Vendor-neutral Google Gemini wire codecs for Siumai.
//!
//! `siumai-protocol-gemini` maps Siumai's canonical `siumai-core` contracts to and from Google
//! Gemini JSON and SSE payloads without any HTTP client dependency. It is shared by the Google
//! Gemini Developer API provider, Vertex AI Gemini, and downstream Gemini-compatible gateways.
//!
//! # Modules
//!
//! - [`interactions`] — Gemini Interactions API request/response codecs for language, image, and
//!   speech generation, hosted tools, and [`interactions::InteractionsStreamDecoder`].
//! - [`generate_content`] — bidirectional Gemini v1/v1beta Generate Content codecs, inbound
//!   gateway decoding, [`generate_content::GenerateContentStreamDecoder`], and downstream
//!   [`generate_content::GenerateContentSseEncoder`] /
//!   [`generate_content::encode_generate_content_response`].
//! - [`embedding`] — stable Gemini text embedding request and response codecs.
//! - [`multimodal_embedding`] — Gemini v1beta multimodal embedding request and response codecs.
//! - [`error`] — bounded Google RPC error-envelope decoding (`error.status` and
//!   `google.rpc.RetryInfo`).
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
