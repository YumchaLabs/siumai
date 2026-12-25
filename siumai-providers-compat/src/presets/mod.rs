//! Preconfigured providers for OpenAI-compatible endpoints and vendor-native operations.

use thiserror::Error;

use crate::OpenAiCompatibleConfigError;

/// A configuration failure while constructing a compatible provider preset.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PresetConfigError {
    #[error("{0} is required and must be non-empty")]
    MissingSetting(&'static str),
    #[error("{0} must contain valid Unicode")]
    InvalidEnvironmentVariable(&'static str),
    #[error(transparent)]
    Endpoint(#[from] siumai_transport::EndpointError),
    #[error(transparent)]
    Compatible(#[from] OpenAiCompatibleConfigError),
    #[cfg(feature = "openrouter")]
    #[error("invalid OpenRouter {name} header")]
    InvalidAttributionHeader {
        name: &'static str,
        #[source]
        source: http::header::InvalidHeaderValue,
    },
    #[cfg(any(feature = "openrouter", feature = "azure-openai"))]
    #[error("invalid preset request headers")]
    RequestHeaders(#[from] siumai_transport::RequestBuildError),
    #[cfg(feature = "azure-openai")]
    #[error(
        "Azure OpenAI requires a resource origin, an /openai/v1 base URL, or a deployment base URL"
    )]
    InvalidAzureEndpoint,
    #[cfg(feature = "azure-openai")]
    #[error("Azure OpenAI API key is empty, malformed, or too large")]
    InvalidAzureApiKey,
}

fn optional_env(name: &'static str) -> Result<Option<String>, PresetConfigError> {
    siumai_compat_core::env::read_nonblank(name)
        .map_err(|_| PresetConfigError::InvalidEnvironmentVariable(name))
}

#[cfg(any(
    feature = "ollama",
    feature = "openrouter",
    feature = "together",
    feature = "fireworks",
    feature = "cerebras",
    feature = "deepinfra",
    feature = "siliconflow",
    feature = "nvidia",
    feature = "lmstudio",
    feature = "vllm",
))]
macro_rules! preset_provider {
    ($(#[$doc:meta])* $provider:ident, $builder:ident) => {
        $(#[$doc])*
        #[derive(Clone, Debug)]
        pub struct $provider(crate::OpenAiCompatibleProvider);

        impl $provider {
            /// Configure the provider before constructing its shared runtime.
            pub fn builder() -> $builder {
                $builder::default()
            }

            /// Read the preset's configuration from the process environment.
            pub fn from_env() -> Result<Self, super::PresetConfigError> {
                $builder::from_env()?.build()
            }

            /// Create a lightweight Chat Completions model from an open model ID.
            pub fn language_model(
                &self,
                model_id: impl Into<String>,
            ) -> Result<crate::OpenAiCompatibleLanguageModel, siumai_core::ModelLookupError> {
                self.0.language(model_id)
            }

            /// Capture the preset's configured language model binding for Registry.
            pub fn registration(&self) -> siumai_core::ProviderRegistration {
                self.0.registration()
            }
        }

        impl siumai_core::Provider for $provider {
            fn provider_id(&self) -> &siumai_core::ProviderId {
                self.0.provider_id()
            }
        }

        #[async_trait::async_trait]
        impl siumai_core::RemoteModelCatalog for $provider {
            async fn list_models_page(
                &self,
                request: siumai_core::ModelListRequest,
                options: siumai_core::CallOptions,
            ) -> Result<siumai_core::ModelListPage, siumai_core::Error> {
                self.0.list_models_page(request, options).await
            }
        }

        impl siumai_core::LanguageModelProvider for $provider {
            type Model = crate::OpenAiCompatibleLanguageModel;

            fn language_model(
                &self,
                model: siumai_core::ModelId,
            ) -> Result<Self::Model, siumai_core::ModelLookupError> {
                self.0.language_model(model)
            }
        }
    };
}

#[cfg(any(
    feature = "mistral",
    feature = "together",
    feature = "fireworks",
    feature = "cerebras",
    feature = "deepinfra",
    feature = "siliconflow",
    feature = "nvidia",
))]
#[macro_use]
mod bearer;

#[cfg(any(feature = "lmstudio", feature = "vllm"))]
#[macro_use]
mod local;

#[cfg(any(feature = "openrouter", feature = "mistral", feature = "perplexity"))]
mod chat;
#[cfg(any(feature = "azure-openai", feature = "mistral", feature = "perplexity"))]
mod native;

#[cfg(feature = "azure-openai")]
pub mod azure_openai;
#[cfg(feature = "cerebras")]
pub mod cerebras;
#[cfg(feature = "deepinfra")]
pub mod deepinfra;
#[cfg(feature = "fireworks")]
pub mod fireworks;
#[cfg(feature = "lmstudio")]
pub mod lmstudio;
#[cfg(feature = "mistral")]
pub mod mistral;
#[cfg(feature = "nvidia")]
pub mod nvidia;
#[cfg(feature = "ollama")]
pub mod ollama;
#[cfg(feature = "openrouter")]
pub mod openrouter;
#[cfg(feature = "perplexity")]
pub mod perplexity;
#[cfg(feature = "siliconflow")]
pub mod siliconflow;
#[cfg(feature = "together")]
pub mod together;
#[cfg(feature = "vllm")]
pub mod vllm;

#[cfg(feature = "azure-openai")]
pub use azure_openai::{
    AzureCredential, AzureEndpoint, AzureOpenAiEmbeddingModel, AzureOpenAiImageModel,
    AzureOpenAiProvider, AzureOpenAiProviderBuilder, AzureOpenAiSpeechModel,
    AzureOpenAiTranscriptionModel, AzureTokenProvider,
};
#[cfg(feature = "cerebras")]
pub use cerebras::{CerebrasProvider, CerebrasProviderBuilder};
#[cfg(feature = "deepinfra")]
pub use deepinfra::{DeepInfraProvider, DeepInfraProviderBuilder};
#[cfg(feature = "fireworks")]
pub use fireworks::{FireworksProvider, FireworksProviderBuilder};
#[cfg(feature = "lmstudio")]
pub use lmstudio::{LmStudioProvider, LmStudioProviderBuilder};
#[cfg(feature = "mistral")]
pub use mistral::{
    MistralEmbeddingDtype, MistralEmbeddingModel, MistralEmbeddingOptions, MistralOptions,
    MistralPromptMode, MistralProvider, MistralProviderBuilder, MistralTranscriptionModel,
    MistralTranscriptionOptions,
};
#[cfg(feature = "nvidia")]
pub use nvidia::{NvidiaProvider, NvidiaProviderBuilder};
#[cfg(feature = "ollama")]
pub use ollama::{OllamaProvider, OllamaProviderBuilder};
#[cfg(feature = "openrouter")]
pub use openrouter::{
    OpenRouterDataCollection, OpenRouterMaxPrice, OpenRouterOptions, OpenRouterProvider,
    OpenRouterProviderBuilder, OpenRouterProviderPreferences, OpenRouterProviderSort,
    OpenRouterQuantization, OpenRouterReasoningConfig, OpenRouterSortBy, OpenRouterSortPartition,
};
#[cfg(feature = "perplexity")]
pub use perplexity::{
    PerplexityAgentOptions, PerplexityAgentReasoning, PerplexityApiMode,
    PerplexityEmbeddingEncodingFormat, PerplexityEmbeddingModel, PerplexityEmbeddingOptions,
    PerplexityLanguageModel, PerplexityOptions, PerplexityProvider, PerplexityProviderBuilder,
    PerplexitySearchContextSize, PerplexitySearchMode, PerplexitySearchRecency,
    PerplexityUserLocation, PerplexityWebSearchOptions,
};
#[cfg(feature = "siliconflow")]
pub use siliconflow::{SiliconFlowProvider, SiliconFlowProviderBuilder};
#[cfg(feature = "together")]
pub use together::{TogetherProvider, TogetherProviderBuilder};
#[cfg(feature = "vllm")]
pub use vllm::{VllmProvider, VllmProviderBuilder};
