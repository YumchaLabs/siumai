//! Curated OpenAI-compatible provider facade.
//!
//! Generic compatible endpoints decode `reasoning_content` (with `reasoning` fallback)
//! and replay assistant `reasoning_content` by default. Customize dialect behavior with
//! [`OpenAiCompatibleProviderBuilder::with_chat_dialect`] or
//! [`OpenAiCompatibleProfile::with_chat_dialect`].

pub use siumai_providers_compat::openai_compatible::{
    BearerCredential, ChatCompletionsAudioInput, ChatCompletionsDialect,
    ChatCompletionsStreamEndPolicy, ChatCompletionsStreamIdentityPolicy, ContentThinkingMode,
    CredentialRequest, CredentialSourceError, DialectError, DynamicCredentialSource,
    MaxOutputTokensField, OpenAiCompatibleApiMode, OpenAiCompatibleConfigError,
    OpenAiCompatibleCredential, OpenAiCompatibleEmbeddingModel, OpenAiCompatibleImageModel,
    OpenAiCompatibleLanguageModel, OpenAiCompatibleProfile, OpenAiCompatibleProvider,
    OpenAiCompatibleProviderBuilder, ReasoningTokenAccounting, ResponsesWireDialect, WireFieldName,
};
