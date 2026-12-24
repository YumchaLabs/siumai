//! siumai-protocol-openai
//!
//! OpenAI Chat Completions, Responses, and Realtime wire codecs.
//!
//! Gateways can decode incoming requests and encode canonical JSON responses and SSE without
//! depending on an HTTP implementation. The `openai-responses` feature enables Responses.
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
