//! Feature-gated compatible execution engines, provider presets, and focused vendor APIs.
//!
//! Enable a vendor feature to use its provider directly. For an independently configured
//! endpoint, enable `openai-compatible` or `anthropic-compatible` and use the corresponding
//! engine. Provider construction and model acquisition are synchronous and network-free.
#![deny(unsafe_code)]

mod internal;

#[cfg(any(
    feature = "alibaba",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai"
))]
pub use internal::video::wait_for_video;

#[cfg(feature = "openai-compatible")]
pub use openai_compatible::{
    BearerCredential, ContentThinkingMode, CredentialRequest, CredentialSourceError,
    DynamicCredentialSource, OpenAiCompatibleApiMode, OpenAiCompatibleConfigError,
    OpenAiCompatibleCredential, OpenAiCompatibleEmbeddingModel, OpenAiCompatibleImageModel,
    OpenAiCompatibleLanguageModel, OpenAiCompatibleProfile, OpenAiCompatibleProvider,
    OpenAiCompatibleProviderBuilder, ReasoningTokenAccounting, ResponsesWireDialect, extension,
};
#[cfg(feature = "openai-compatible")]
pub use siumai_compat_core::openai_compatible;

#[cfg(feature = "anthropic-compatible")]
pub use anthropic_compatible::{
    AnthropicCompatibleConfigError, AnthropicCompatibleCredential,
    AnthropicCompatibleLanguageModel, AnthropicCompatibleProfile, AnthropicCompatibleProvider,
    AnthropicCompatibleProviderBuilder, CacheControl, CacheControlWireStyle, CacheTtl,
    ClearThinkingEdit, ClearThinkingKeep, ClearToolInputs, ClearToolUsesEdit, CompactionEdit,
    ContainerSkill, ContainerSkillType, ContextManagement, ContextManagementEdit,
    ContextManagementTrigger, CredentialError, InferenceGeo, InferenceSpeed, McpAuthorizationToken,
    McpServer, MessagesAssignedServiceTier, MessagesCallOptions, MessagesContainer,
    MessagesDecodeMode, MessagesEncodingRuleError, MessagesEncodingRules, MessagesRequestPolicy,
    MessagesRequestProjection, MessagesRequestProjectionContext, MessagesRequestRequirements,
    MessagesServiceTierPreference, MessagesTokenCountOptions, MidConversationSystemEncoding,
    NativeMessagesRequestProjection, NoMessagesRequestPolicy, ProjectedMessagesRequest,
    TemperatureEncodingRule, TokenTaskBudget,
};
#[cfg(feature = "anthropic-compatible")]
pub use siumai_compat_core::anthropic_compatible;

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
pub mod presets;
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
pub use presets::*;

#[cfg(feature = "alibaba")]
pub mod alibaba;
#[cfg(feature = "deepseek")]
pub mod deepseek;
#[cfg(feature = "groq")]
pub mod groq;
#[cfg(feature = "minimax")]
pub mod minimax;
#[cfg(feature = "moonshotai")]
pub mod moonshotai;
#[cfg(feature = "volcengine")]
pub mod volcengine;
#[cfg(feature = "xai")]
pub mod xai;

#[cfg(feature = "alibaba")]
pub use alibaba::{AlibabaConfigError, AlibabaProvider, AlibabaProviderBuilder};
#[cfg(feature = "deepseek")]
pub use deepseek::{DeepSeekConfigError, DeepSeekProvider, DeepSeekProviderBuilder};
#[cfg(feature = "groq")]
pub use groq::{GroqConfigError, GroqProvider, GroqProviderBuilder};
#[cfg(feature = "minimax")]
pub use minimax::{MinimaxConfigError, MinimaxProvider, MinimaxProviderBuilder};
#[cfg(feature = "moonshotai")]
pub use moonshotai::{MoonshotConfigError, MoonshotProvider, MoonshotProviderBuilder};
#[cfg(feature = "volcengine")]
pub use volcengine::{VolcengineConfigError, VolcengineProvider, VolcengineProviderBuilder};
#[cfg(feature = "xai")]
pub use xai::{XaiConfigError, XaiProvider, XaiProviderBuilder};
