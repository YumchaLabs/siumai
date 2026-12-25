//! Vendor-neutral Anthropic Messages wire protocol codec for Siumai.
//!
//! `siumai-protocol-anthropic` translates between Siumai's canonical `siumai-core` contracts and
//! the Anthropic Messages HTTP/SSE wire format without depending on an HTTP client, serving both
//! native Anthropic/Vertex providers and downstream Anthropic-compatible gateways.
//!
//! # Capabilities
//!
//! - **Bidirectional Messages codec** ([`messages`]): encodes canonical language requests (including
//!   extended/adaptive thinking, prompt-cache breakpoints, context-management edits, hosted tools,
//!   MCP toolsets, and server fallbacks) and decodes inbound gateway requests via
//!   [`messages::decode_messages_request`].
//! - **SSE stream state machine**: [`messages::MessagesStreamDecoder`] turns Anthropic SSE frames
//!   into canonical [`siumai_core::LanguageStreamEvent`] items with strict lifecycle validation,
//!   while [`messages::MessagesSseEncoder`] and [`encode_messages_response`] project canonical
//!   streams and responses back onto the Anthropic wire format.
//! - **Vendor isolation**: provider-specific endpoints, beta headers, authentication, and native
//!   resource APIs live in `siumai-provider-anthropic` and compatible engines rather than here.
#![deny(unsafe_code)]

/// Canonical-core codec for the Anthropic Messages wire protocol.
pub mod messages;

pub use messages::{MessagesSseEncoder, encode_messages_response};
