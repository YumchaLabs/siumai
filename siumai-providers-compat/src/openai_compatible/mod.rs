//! Reusable OpenAI-compatible provider runtime for Siumai.
//!
//! This module composes `siumai-protocol-openai` and `siumai-transport` into a configurable
//! execution engine. It owns explicit generic/custom provider construction and a bounded,
//! versioned codec seam. Branded provider crates own their profiles, options, evidence, and model
//! advisories while reusing this engine for protocol execution.

mod configured;

#[cfg(feature = "alibaba")]
pub(crate) use configured::instance_replay_domain;
#[cfg(any(
    feature = "ollama",
    feature = "openrouter",
    feature = "azure-openai",
    feature = "mistral",
    feature = "together",
    feature = "fireworks",
    feature = "perplexity",
    feature = "cerebras",
    feature = "deepinfra",
    feature = "siliconflow",
    feature = "nvidia",
    feature = "lmstudio",
    feature = "vllm",
))]
pub(crate) use configured::{endpoint_for_url, instance_profile};

pub use configured::{
    BearerCredential, CredentialRequest, CredentialSourceError, DynamicCredentialSource,
    OpenAiCompatibleApiMode, OpenAiCompatibleConfigError, OpenAiCompatibleCredential,
    OpenAiCompatibleLanguageModel, OpenAiCompatibleProfile, OpenAiCompatibleProvider,
    OpenAiCompatibleProviderBuilder, ResponsesWireDialect,
};

/// Versioned, provider-neutral composition hooks for branded provider crates.
///
/// These hooks may shape and decode protocol payloads, but they cannot replace endpoint,
/// authentication, transport, retry, identity, or stream lifecycle policy. Application code
/// should use a branded provider crate or the configured compatible provider instead.
pub mod extension {
    /// First version of the bounded compatible-provider composition contract.
    pub mod v1 {
        pub use crate::openai_compatible::configured::{
            ChatCodecPolicy, CompatibleStreamDecoder, PreparedChatCall, PreparedResponsesCall,
            ResponsesCodecPolicy,
        };
    }

    /// Stateless OpenAI-family HTTP and SSE execution contract for provider authors.
    ///
    /// This API is covered by semver for direct users of `siumai-providers-compat`. It accepts
    /// provider-prepared relative targets, JSON bodies, non-credential headers, replay proof,
    /// warnings, sanitized diagnostics context, and provider-owned decoders. Transport applies
    /// the configured endpoint, credentials, signing, retry policy, timeout, admission, and
    /// resource limits.
    ///
    /// Direct setup failures are returned by [`crate::openai_compatible::extension::v2::execute_direct`]. SSE setup
    /// failures are returned by [`crate::openai_compatible::extension::v2::execute_sse`]; after establishment,
    /// [`crate::openai_compatible::extension::v2::SseStream`] emits decoded events or one final error and then EOF.
    /// Dropping the stream cancels only its child operation.
    pub mod v2 {
        pub use crate::openai_compatible::configured::execution::{
            DirectDecoder, DirectResponse, ExecutionContext, PreparedCall, PreparedJsonBody,
            SseStream, SseStreamDecoder, StreamResponseContext, execute_direct, execute_sse,
        };
    }
}
