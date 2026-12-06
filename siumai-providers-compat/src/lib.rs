//! Feature-gated compatible execution engines, provider presets, and focused vendor APIs.
//!
//! Enable a vendor feature to use its provider directly. For an independently configured
//! endpoint, enable `openai-compatible` or `anthropic-compatible` and use the corresponding
//! engine. Provider construction and model acquisition are synchronous and network-free.
#![deny(unsafe_code)]

#[cfg(feature = "openai-compatible")]
pub mod openai_compatible;
#[cfg(feature = "openai-compatible")]
pub use openai_compatible::{
    BearerCredential, CredentialRequest, CredentialSourceError, DynamicCredentialSource,
    OpenAiCompatibleApiMode, OpenAiCompatibleConfigError, OpenAiCompatibleCredential,
    OpenAiCompatibleLanguageModel, OpenAiCompatibleProfile, OpenAiCompatibleProvider,
    OpenAiCompatibleProviderBuilder, ResponsesWireDialect, extension,
};

#[cfg(feature = "anthropic-compatible")]
pub mod anthropic_compatible;
#[cfg(feature = "anthropic-compatible")]
pub use anthropic_compatible::{
    AnthropicCompatibleConfigError, AnthropicCompatibleCredential,
    AnthropicCompatibleLanguageModel, AnthropicCompatibleProfile, AnthropicCompatibleProvider,
    AnthropicCompatibleProviderBuilder, CacheControl, CacheControlWireStyle, CacheTtl,
    ClearThinkingEdit, ClearThinkingKeep, ClearToolInputs, ClearToolUsesEdit, CompactionEdit,
    ContainerSkill, ContainerSkillType, ContextManagement, ContextManagementEdit,
    ContextManagementTrigger, CredentialError, InferenceGeo, InferenceSpeed, McpAuthorizationToken,
    McpServer, MessagesAssignedServiceTier, MessagesCallOptions, MessagesContainer,
    MessagesEncodingRuleError, MessagesEncodingRules, MessagesRequestPolicy,
    MessagesRequestProjection, MessagesRequestProjectionContext, MessagesRequestRequirements,
    MessagesServiceTierPreference, MessagesTokenCountOptions, MidConversationSystemEncoding,
    NativeMessagesRequestProjection, NoMessagesRequestPolicy, ProjectedMessagesRequest,
    TemperatureEncodingRule, TokenTaskBudget,
};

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
#[cfg(feature = "cohere")]
pub mod cohere;
#[cfg(feature = "deepgram")]
pub mod deepgram;
#[cfg(feature = "deepseek")]
pub mod deepseek;
#[cfg(feature = "elevenlabs")]
pub mod elevenlabs;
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
#[cfg(feature = "cohere")]
pub use cohere::{CohereConfigError, CohereProvider, CohereProviderBuilder};
#[cfg(feature = "deepgram")]
pub use deepgram::{DeepgramConfigError, DeepgramProvider, DeepgramProviderBuilder};
#[cfg(feature = "deepseek")]
pub use deepseek::{DeepSeekConfigError, DeepSeekProvider, DeepSeekProviderBuilder};
#[cfg(feature = "elevenlabs")]
pub use elevenlabs::{ElevenLabsConfigError, ElevenLabsProvider, ElevenLabsProviderBuilder};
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

#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepseek",
    feature = "elevenlabs",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
fn nonblank_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty())
}
