//! Optional immutable routing plus facade-owned provider integration.

use std::fmt;

pub use siumai_registry::{
    ModelReference, ModelReferenceError, ProviderRegistration, Registry, RegistryBuildError,
    RegistryBuilder, RegistryModelContext, RegistryResolveError, RegistrySnapshot, RouteId,
    TryIntoModelReference,
};

/// A configured provider that exposes one recommended Registry registration.
pub trait ProviderRegistrationSource {
    /// Produce the provider's recommended [`ProviderRegistration`] for local routing.
    fn provider_registration(&self) -> Result<ProviderRegistration, RegisterProviderError>;
}

/// Failure to obtain or add a provider's recommended Registry registration.
#[derive(Debug)]
#[non_exhaustive]
pub enum RegisterProviderError {
    /// The configured provider exposes only provider-native resources or jobs.
    NoPortableFamilyRegistration { provider: siumai_core::ProviderId },
    /// Registry rejected the caller-owned route or registration.
    Registry(RegistryBuildError),
}

impl fmt::Display for RegisterProviderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoPortableFamilyRegistration { provider } => write!(
                formatter,
                "configured provider `{provider}` exposes no portable model-family registration"
            ),
            Self::Registry(source) => source.fmt(formatter),
        }
    }
}

impl std::error::Error for RegisterProviderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NoPortableFamilyRegistration { .. } => None,
            Self::Registry(source) => Some(source),
        }
    }
}

impl From<RegistryBuildError> for RegisterProviderError {
    fn from(source: RegistryBuildError) -> Self {
        Self::Registry(source)
    }
}

/// Ergonomic facade integration for configured providers.
pub trait RegistryBuilderExt {
    /// Register a configured provider under the given caller-chosen `route` name.
    fn register_provider<S>(
        &mut self,
        route: impl AsRef<str>,
        provider: &S,
    ) -> Result<&mut Self, RegisterProviderError>
    where
        S: ProviderRegistrationSource;
}

impl RegistryBuilderExt for RegistryBuilder {
    fn register_provider<S>(
        &mut self,
        route: impl AsRef<str>,
        provider: &S,
    ) -> Result<&mut Self, RegisterProviderError>
    where
        S: ProviderRegistrationSource,
    {
        let registration = provider.provider_registration()?;
        self.register_named(route, registration)
            .map_err(RegisterProviderError::from)
    }
}

macro_rules! impl_direct_registration {
    ($feature:literal, $ty:path) => {
        #[cfg(feature = $feature)]
        impl ProviderRegistrationSource for $ty {
            fn provider_registration(&self) -> Result<ProviderRegistration, RegisterProviderError> {
                Ok(self.registration())
            }
        }
    };
}

impl_direct_registration!("openai", siumai_provider_openai::OpenAiProvider);
impl_direct_registration!("anthropic", siumai_provider_anthropic::AnthropicProvider);
impl_direct_registration!(
    "google-vertex-anthropic",
    siumai_provider_anthropic::vertex::GoogleVertexAnthropicProvider
);
impl_direct_registration!("google", siumai_provider_gemini::GeminiProvider);
impl_direct_registration!(
    "google-vertex-gemini",
    siumai_provider_gemini::vertex::VertexGeminiProvider
);

#[cfg(feature = "aws-bedrock")]
impl ProviderRegistrationSource for siumai_provider_bedrock::BedrockProvider {
    fn provider_registration(&self) -> Result<ProviderRegistration, RegisterProviderError> {
        Ok(self
            .registration()
            .expect("Bedrock family scopes share one provider ID"))
    }
}
impl_direct_registration!(
    "openai-compatible",
    siumai_providers_compat::OpenAiCompatibleProvider
);
impl_direct_registration!(
    "anthropic-compatible",
    siumai_providers_compat::AnthropicCompatibleProvider
);
impl_direct_registration!("ollama", siumai_providers_compat::OllamaProvider);
impl_direct_registration!("openrouter", siumai_providers_compat::OpenRouterProvider);
impl_direct_registration!("azure-openai", siumai_providers_compat::AzureOpenAiProvider);
impl_direct_registration!("mistral", siumai_providers_compat::MistralProvider);
impl_direct_registration!("together", siumai_providers_compat::TogetherProvider);
impl_direct_registration!("fireworks", siumai_providers_compat::FireworksProvider);
impl_direct_registration!("perplexity", siumai_providers_compat::PerplexityProvider);
impl_direct_registration!("cerebras", siumai_providers_compat::CerebrasProvider);
impl_direct_registration!("deepinfra", siumai_providers_compat::DeepInfraProvider);
impl_direct_registration!("siliconflow", siumai_providers_compat::SiliconFlowProvider);
impl_direct_registration!("nvidia", siumai_providers_compat::NvidiaProvider);
impl_direct_registration!("lmstudio", siumai_providers_compat::LmStudioProvider);
impl_direct_registration!("vllm", siumai_providers_compat::VllmProvider);
impl_direct_registration!("cohere", siumai_provider_cohere::CohereProvider);
impl_direct_registration!(
    "elevenlabs",
    siumai_provider_audio::elevenlabs::ElevenLabsProvider
);
impl_direct_registration!(
    "deepgram",
    siumai_provider_audio::deepgram::DeepgramProvider
);
impl_direct_registration!("deepseek", siumai_providers_compat::DeepSeekProvider);
impl_direct_registration!("minimax", siumai_providers_compat::MinimaxProvider);
impl_direct_registration!("moonshotai", siumai_providers_compat::MoonshotProvider);
impl_direct_registration!("groq", siumai_providers_compat::GroqProvider);
impl_direct_registration!("xai", siumai_providers_compat::XaiProvider);
impl_direct_registration!("volcengine", siumai_providers_compat::VolcengineProvider);

#[cfg(feature = "alibaba")]
impl ProviderRegistrationSource for siumai_providers_compat::AlibabaProvider {
    fn provider_registration(&self) -> Result<ProviderRegistration, RegisterProviderError> {
        self.registration()
            .ok_or_else(|| RegisterProviderError::NoPortableFamilyRegistration {
                provider: siumai_core::Provider::provider_id(self).clone(),
            })
    }
}
