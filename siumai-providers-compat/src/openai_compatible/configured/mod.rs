mod codec_policy;
mod credentials;
pub(crate) mod execution;
mod mode;
mod model;
mod profile;
mod provider;

#[doc(hidden)]
pub use codec_policy::{
    ChatCodecPolicy, CompatibleStreamDecoder, PreparedChatCall, PreparedResponsesCall,
    ResponsesCodecPolicy,
};
pub use credentials::{
    BearerCredential, CredentialRequest, CredentialSourceError, DynamicCredentialSource,
    OpenAiCompatibleCredential,
};
pub use mode::OpenAiCompatibleApiMode;
pub use model::OpenAiCompatibleLanguageModel;
pub use profile::OpenAiCompatibleProfile;
#[cfg(feature = "alibaba")]
pub(crate) use provider::instance_replay_domain;
pub use provider::{
    OpenAiCompatibleConfigError, OpenAiCompatibleProvider, OpenAiCompatibleProviderBuilder,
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
pub(crate) use provider::{endpoint_for_url, instance_profile};
pub use siumai_protocol_openai::responses::ResponsesWireDialect;
