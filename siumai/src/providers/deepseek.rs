//! Curated DeepSeek language provider facade.

pub use siumai_providers_compat::deepseek::{
    CredentialSourceError, DeepSeekAssistantPrefix, DeepSeekConfigError, DeepSeekCredential,
    DeepSeekLanguageApi, DeepSeekLanguageModel, DeepSeekProfileError, DeepSeekProvider,
    DeepSeekProviderBuilder, DynamicCredentialSource,
};
pub use siumai_providers_compat::{BearerCredential, CredentialRequest};

/// Known DeepSeek model identifier constants and catalog verification metadata.
pub mod models {
    pub use siumai_providers_compat::deepseek::models::{
        ALL, ALL_CHAT, ALL_RESPONSES, DEEPSEEK_CHAT, DEEPSEEK_FLASH, DEEPSEEK_REASONER,
        DEEPSEEK_V4_FLASH, DEEPSEEK_V4_FLASH_VISION_EXP, DEEPSEEK_V4_PRO,
        LEGACY_MODEL_RETIREMENT_SOURCE, MODEL_CATALOG_SOURCE, MODEL_CATALOG_VERIFIED_ON,
        MODEL_LIFECYCLE_VERIFIED_ON, RESPONSES_CATALOG_SOURCE, RESPONSES_CATALOG_VERIFIED_ON,
    };
}

/// Typed DeepSeek options for Chat Completions, Responses, and Anthropic Messages modes.
pub mod options {
    pub use siumai_providers_compat::deepseek::{
        DeepSeekChatOptions, DeepSeekMessagesEffort, DeepSeekMessagesOptions,
        DeepSeekMessagesThinking, DeepSeekReasoningEffort, DeepSeekResponsesOptions,
        DeepSeekResponsesTool, DeepSeekThinkingConfig, DeepSeekThinkingType,
    };
}
