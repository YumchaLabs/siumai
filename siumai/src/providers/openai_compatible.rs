//! Curated OpenAI-compatible provider facade.

pub use siumai_providers_compat::openai_compatible::{
    BearerCredential, ChatCompletionsAudioInput, ChatCompletionsDialect,
    ChatCompletionsStreamEndPolicy, CredentialRequest, CredentialSourceError, DialectError,
    DynamicCredentialSource, MaxOutputTokensField, OpenAiCompatibleApiMode,
    OpenAiCompatibleConfigError, OpenAiCompatibleCredential, OpenAiCompatibleLanguageModel,
    OpenAiCompatibleProfile, OpenAiCompatibleProvider, OpenAiCompatibleProviderBuilder,
    ResponsesWireDialect, WireFieldName,
};

#[cfg(test)]
#[path = "../../tests/siumai_builder_contract/openai_compatible.rs"]
mod tests;
