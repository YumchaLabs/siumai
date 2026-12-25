//! Vendor-neutral OpenAI Chat Completions, Responses, and Realtime wire codecs for Siumai.
//!
//! `siumai-protocol-openai` translates between Siumai's canonical `siumai-core` contracts and
//! OpenAI-family JSON/SSE wire formats with zero HTTP client dependencies, making it reusable by
//! native providers, compatible engines, and downstream server gateways alike.
//!
//! # Core Modules
//!
//! - [`chat_completions`] — bidirectional Chat Completions request/response codecs, pluggable
//!   wire dialects (reasoning fields, strict tools, audio/media), [`chat_completions::ChatCompletionsStreamDecoder`],
//!   and downstream [`chat_completions::ChatCompletionsSseEncoder`].
//! - [`embedding`], [`image`], [`speech`], [`transcription`] — wire request and response codecs for
//!   OpenAI embeddings, image generation, buffered text-to-speech, and audio transcription.
//! - [`openai_error`] — shared OpenAI-style error envelope parsing and [`siumai_core::ErrorKind`]
//!   classification.
//! - [`resources`] and [`experimental`] — typed JSON wire contracts for OpenAI-native resources
//!   (files, batches, vector stores, conversations, and skills).
//! - [`PromptCacheAnnotationResolver`] — hook for mapping provider-scoped prompt-cache annotations
//!   onto wire fields.
//!
//! # Optional Features
//!
//! - `openai-responses` — enables the bidirectional `responses` module (Responses API request and
//!   response codecs, replay/opaque-item mapping, SSE stream decoder, and downstream SSE encoder).
//! - `openai-realtime` — enables the experimental `realtime` module for OpenAI Realtime and
//!   Realtime Translation WebSocket session frames.
#![deny(unsafe_code)]

mod bounds;
mod inbound;
mod outbound;
mod prompt_cache;
mod usage;

pub use prompt_cache::{
    NoPromptCacheAnnotations, PromptCacheAnnotationResolver, PromptCacheNodeOptions,
};

/// Bidirectional Chat Completions codec for providers and gateways.
pub mod chat_completions;

/// OpenAI text embedding request and response codecs.
pub mod embedding;

/// OpenAI non-streaming image-generation codecs.
pub mod image;

/// Shared OpenAI-family error-envelope decoding and classification.
pub mod openai_error;

/// Provider-native resource JSON contracts.
pub mod resources;

/// OpenAI buffered text-to-speech codecs.
pub mod speech;

/// OpenAI final-result audio transcription codecs.
pub mod transcription;

/// Bidirectional Responses codec for providers and gateways.
#[cfg(feature = "openai-responses")]
pub mod responses;

/// Experimental provider-native wire contracts.
pub mod experimental {
    /// OpenAI Skills directory and version resources.
    pub mod skills {
        pub use crate::resources::skills::{
            OpenAiDeletedSkill, OpenAiDeletedSkillVersion, OpenAiSkill, OpenAiSkillUpdateRequest,
            OpenAiSkillVersion,
        };
    }
}

/// Experimental Realtime and Realtime Translation wire codecs.
#[cfg(feature = "openai-realtime")]
pub mod realtime;

fn null_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de> + Default,
{
    <Option<T> as serde::Deserialize>::deserialize(deserializer).map(Option::unwrap_or_default)
}
