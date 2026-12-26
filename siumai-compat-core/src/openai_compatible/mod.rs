//! Reusable OpenAI-compatible provider runtime for Siumai.
//!
//! This module composes `siumai-protocol-openai` and `siumai-transport` into a configurable
//! execution engine. It owns explicit generic/custom provider construction and a bounded,
//! versioned codec seam. Branded provider crates own their profiles, options, evidence, and model
//! advisories while reusing this engine for protocol execution.

mod configured;

use rand::{TryRng, rngs::SysRng};
use siumai_core::{ProviderId, ReplayDomain, ReplayDomainId};
use siumai_transport::EndpointConfig;

pub use siumai_protocol_openai::chat_completions::{
    ChatCompletionsAudioInput, ChatCompletionsDialect, ChatCompletionsStreamEndPolicy,
    ChatCompletionsStreamIdentityPolicy, ContentThinkingMode, DialectError, MaxOutputTokensField,
    ReasoningTokenAccounting, WireFieldName,
};

pub use configured::{
    BearerCredential, CredentialRequest, CredentialSourceError, DynamicCredentialSource,
    OpenAiCompatibleApiMode, OpenAiCompatibleConfigError, OpenAiCompatibleCredential,
    OpenAiCompatibleEmbeddingModel, OpenAiCompatibleImageModel, OpenAiCompatibleLanguageModel,
    OpenAiCompatibleProfile, OpenAiCompatibleProvider, OpenAiCompatibleProviderBuilder,
    ResponsesWireDialect,
};

#[doc(hidden)]
pub fn instance_profile(
    name: &str,
    endpoint: EndpointConfig,
    mode: OpenAiCompatibleApiMode,
) -> Result<OpenAiCompatibleProfile, OpenAiCompatibleConfigError> {
    let provider = ProviderId::new(name)?;
    OpenAiCompatibleProfile::custom_endpoint(provider, endpoint, instance_replay_domain()?, mode)
}

#[doc(hidden)]
pub fn instance_replay_domain() -> Result<ReplayDomain, OpenAiCompatibleConfigError> {
    let mut bytes = [0; 16];
    SysRng
        .try_fill_bytes(&mut bytes)
        .map_err(OpenAiCompatibleConfigError::ReplayIdentityUnavailable)?;
    let audience = ReplayDomainId::new(format!("instance-{:032x}", u128::from_be_bytes(bytes)))?;
    Ok(ReplayDomain::custom(audience))
}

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
    /// This API is covered by semver for direct users of `siumai-compat-core`. It accepts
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
