use std::env::{self, VarError};
use std::fmt;
use std::hash::{BuildHasher, RandomState};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use siumai_core::{
    EmbeddingModelProvider, ImageEditModelProvider, ImageModelProvider, InvalidId,
    LanguageModelProvider, ModelDescriptor, ModelFamily, ModelId, ModelLookupError, ProfileError,
    Provider, ProviderId, ProviderInstanceId, ProviderProfile, ProviderRegistration,
    ProviderRegistrationError, ProviderScope, ReplayDomain, ReplayDomainId, RerankModelProvider,
};
use siumai_transport::{
    EndpointConfig, EndpointError, ProviderHttpTransportSettings, ProviderTransport,
    TransportConfigError,
};
use thiserror::Error;

use crate::endpoint::{
    env_endpoint, is_aws_bedrock_endpoint, is_aws_rerank_endpoint, official_endpoint,
    official_rerank_endpoint, rerank_model_arn, validate_model, validate_region,
};
use crate::http::BedrockRetryClassifier;
use crate::models::{base_model, is_known_non_anthropic};
use crate::profile::BedrockProfile;
use crate::{
    BedrockCredential, BedrockCredentialError, BedrockEmbeddingDialect, BedrockEmbeddingModel,
    BedrockImageEditModel, BedrockImageModel, BedrockLanguageModel, BedrockModelFamily,
    BedrockRerankModel,
};

/// Configured Amazon Bedrock client. Clones share the transport and provider identity.
#[derive(Clone)]
pub struct BedrockProvider(Arc<Runtime>);

struct Runtime {
    transport: ProviderTransport,
    rerank_transport: Option<ProviderTransport>,
    rerank_call_timeout: std::time::Duration,
    region: Option<String>,
    profile: BedrockProfile,
    instance: ProviderInstanceId,
}

impl BedrockProvider {
    pub fn builder() -> BedrockProviderBuilder {
        BedrockProviderBuilder::default()
    }

    /// Read AWS environment variables and construct the provider locally.
    pub fn from_env() -> Result<Self, BedrockConfigError> {
        BedrockProviderBuilder::from_env()?.build()
    }

    pub fn endpoint(&self) -> &EndpointConfig {
        self.0.transport.endpoint()
    }

    pub fn profile(&self) -> &ProviderProfile {
        &self.0.profile.support
    }

    /// Acquire a Converse and ConverseStream language model.
    pub fn language(
        &self,
        model: impl Into<String>,
    ) -> Result<BedrockLanguageModel, ModelLookupError> {
        self.language_model(ModelId::new(model)?)
    }

    /// Acquire a Converse and ConverseStream language model with an explicit
    /// foundation model family hint, for example for an Application Inference
    /// Profile ARN whose ID does not embed its target model.
    pub fn language_with_family(
        &self,
        model: impl Into<String>,
        family: BedrockModelFamily,
    ) -> Result<BedrockLanguageModel, ModelLookupError> {
        self.language_handle(ModelId::new(model)?, Some(family))
    }

    fn language_handle(
        &self,
        model: ModelId,
        family: Option<BedrockModelFamily>,
    ) -> Result<BedrockLanguageModel, ModelLookupError> {
        if let Some(hint) = family {
            let base = base_model(model.as_str());
            let contradicts = match hint {
                BedrockModelFamily::Anthropic => is_known_non_anthropic(base),
                BedrockModelFamily::AmazonNova => base.starts_with("anthropic.claude-"),
            };
            if contradicts {
                return Err(ModelLookupError::InvalidModelReference {
                    source: siumai_core::Error::invalid_input(
                        "Bedrock model family hint contradicts the foundation model ID",
                    ),
                });
            }
        }
        let descriptor = self.descriptor(&self.0.profile.language, model, ModelFamily::Language)?;
        Ok(BedrockLanguageModel::new(
            self.0.transport.clone(),
            descriptor,
            family,
        ))
    }

    /// Acquire a text embedding model using InvokeModel.
    pub fn embedding(
        &self,
        model: impl Into<String>,
    ) -> Result<BedrockEmbeddingModel, ModelLookupError> {
        self.embedding_model(ModelId::new(model)?)
    }

    /// Acquire an embedding model with an explicit codec, for example for an
    /// application inference profile ARN that does not name its target model.
    pub fn embedding_with_dialect(
        &self,
        model: impl Into<String>,
        dialect: BedrockEmbeddingDialect,
    ) -> Result<BedrockEmbeddingModel, ModelLookupError> {
        self.embedding_handle(ModelId::new(model)?, Some(dialect))
    }

    fn embedding_handle(
        &self,
        model: ModelId,
        dialect: Option<BedrockEmbeddingDialect>,
    ) -> Result<BedrockEmbeddingModel, ModelLookupError> {
        let descriptor = self.descriptor(&self.0.profile.invoke, model, ModelFamily::Embedding)?;
        Ok(BedrockEmbeddingModel::new(
            self.0.transport.clone(),
            descriptor,
            dialect,
        ))
    }

    /// Acquire a TEXT_IMAGE model using InvokeModel.
    pub fn image(&self, model: impl Into<String>) -> Result<BedrockImageModel, ModelLookupError> {
        self.image_model(ModelId::new(model)?)
    }

    /// Acquire an inpainting or outpainting model using InvokeModel.
    pub fn image_edit(
        &self,
        model: impl Into<String>,
    ) -> Result<BedrockImageEditModel, ModelLookupError> {
        self.image_edit_model(ModelId::new(model)?)
    }

    /// Acquire an image-edit model for an open Bedrock model ID.
    pub fn image_edit_model(
        &self,
        model: ModelId,
    ) -> Result<BedrockImageEditModel, ModelLookupError> {
        ImageEditModelProvider::image_edit_model(self, model)
    }

    /// Acquire a text reranker by foundation model ID or explicit model ARN.
    ///
    /// AWS Agent Runtime uses SigV4. A caller-selected compatible gateway can
    /// use the credential chosen for that gateway.
    pub fn rerank(&self, model: impl Into<String>) -> Result<BedrockRerankModel, ModelLookupError> {
        self.rerank_model(ModelId::new(model)?)
    }

    /// Build a local family registration for this configured provider.
    pub fn registration(&self) -> Result<ProviderRegistration, ProviderRegistrationError> {
        let language = self.clone();
        let embedding = self.clone();
        let image = self.clone();
        let image_edit = self.clone();
        let registration = ProviderRegistration::from_language(
            self.0.profile.language.clone(),
            Arc::new(move |model| Ok(Arc::new(language.language_model(model)?))),
        )
        .bind_embedding(
            self.0.profile.invoke.clone(),
            Arc::new(move |model| Ok(Arc::new(embedding.embedding_model(model)?))),
        )?
        .bind_image(
            self.0.profile.invoke.clone(),
            Arc::new(move |model| Ok(Arc::new(image.image_model(model)?))),
        )?
        .bind_image_edit(
            self.0.profile.invoke.clone(),
            Arc::new(move |model| Ok(Arc::new(image_edit.image_edit_model(model)?))),
        )?;
        if self.0.rerank_transport.is_some() {
            let rerank = self.clone();
            registration.bind_rerank(
                self.0.profile.rerank.clone(),
                Arc::new(move |model| Ok(Arc::new(rerank.rerank_model(model)?))),
            )
        } else {
            Ok(registration)
        }
    }

    fn descriptor(
        &self,
        scope: &Arc<ProviderScope>,
        model: ModelId,
        family: ModelFamily,
    ) -> Result<ModelDescriptor, ModelLookupError> {
        validate_model(&model)?;
        Ok(ModelDescriptor::from_scope(
            scope.clone(),
            model,
            family,
            self.0.instance.clone(),
        ))
    }
}

impl fmt::Debug for BedrockProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BedrockProvider")
            .finish_non_exhaustive()
    }
}

impl Provider for BedrockProvider {
    fn provider_id(&self) -> &ProviderId {
        self.profile().provider_id()
    }
}

impl LanguageModelProvider for BedrockProvider {
    type Model = BedrockLanguageModel;

    fn language_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.language_handle(model, None)
    }
}

impl EmbeddingModelProvider for BedrockProvider {
    type Model = BedrockEmbeddingModel;

    fn embedding_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.embedding_handle(model, None)
    }
}

impl ImageModelProvider for BedrockProvider {
    type Model = BedrockImageModel;

    fn image_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        let descriptor = self.descriptor(&self.0.profile.invoke, model, ModelFamily::Image)?;
        Ok(BedrockImageModel::new(self.0.transport.clone(), descriptor))
    }
}

impl ImageEditModelProvider for BedrockProvider {
    type Model = BedrockImageEditModel;

    fn image_edit_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        let descriptor = self.descriptor(&self.0.profile.invoke, model, ModelFamily::ImageEdit)?;
        Ok(BedrockImageEditModel::new(
            self.0.transport.clone(),
            descriptor,
        ))
    }
}

impl RerankModelProvider for BedrockProvider {
    type Model = BedrockRerankModel;

    fn rerank_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        let transport = self.0.rerank_transport.as_ref().ok_or_else(|| {
            ModelLookupError::Construction {
                source: siumai_core::Error::configuration(
                    "Bedrock Rerank requires an AWS Agent Runtime endpoint with SigV4 or a compatible gateway",
                ),
            }
        })?;
        let model_arn = rerank_model_arn(&model, self.0.region.as_deref())?;
        let descriptor = self.descriptor(&self.0.profile.rerank, model, ModelFamily::Rerank)?;
        Ok(BedrockRerankModel::new(
            transport.clone(),
            descriptor,
            model_arn,
            self.0.rerank_call_timeout,
        ))
    }
}

/// Builder for one immutable Amazon Bedrock Runtime configuration.
#[derive(Default)]
pub struct BedrockProviderBuilder {
    region: Option<String>,
    credential: Option<BedrockCredential>,
    custom_endpoint: Option<EndpointConfig>,
    env_runtime_endpoint: Option<(EndpointConfig, bool)>,
    env_agent_runtime_endpoint: Option<(EndpointConfig, bool)>,
    custom_replay: Option<ReplayDomain>,
    official_replay_scope: Option<ReplayDomainId>,
    settings: ProviderHttpTransportSettings,
}

impl fmt::Debug for BedrockProviderBuilder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BedrockProviderBuilder")
            .finish_non_exhaustive()
    }
}

impl BedrockProviderBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Select the AWS region used for endpoint resolution and SigV4.
    pub fn with_region(mut self, region: impl Into<String>) -> Self {
        self.region = Some(region.into());
        self
    }

    pub fn with_credential(mut self, credential: BedrockCredential) -> Self {
        self.credential = Some(credential);
        self
    }

    /// Select an explicitly trusted custom endpoint. Supply a custom replay domain
    /// and choose the credential to send to that endpoint.
    pub fn with_endpoint(mut self, endpoint: EndpointConfig) -> Self {
        self.custom_endpoint = Some(endpoint);
        self
    }

    pub fn with_replay_domain(mut self, replay: ReplayDomain) -> Self {
        self.custom_replay = Some(replay);
        self
    }

    /// Share replay state between official providers using the same account and region.
    /// By default, each independently configured provider has its own replay scope.
    pub fn with_replay_scope(mut self, scope: ReplayDomainId) -> Self {
        self.official_replay_scope = Some(scope);
        self
    }

    pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
        self.settings = settings;
        self
    }

    /// Read `AWS_REGION`, falling back to `AWS_DEFAULT_REGION` when absent.
    /// A nonempty `AWS_BEARER_TOKEN_BEDROCK` takes precedence over the access key,
    /// secret access key, and optional session token.
    pub fn from_env() -> Result<Self, BedrockConfigError> {
        Self::read_environment(|name| match env::var(name) {
            Ok(value) => Ok(Some(value)),
            Err(VarError::NotPresent) => Ok(None),
            Err(VarError::NotUnicode(_)) => {
                Err(BedrockConfigError::InvalidEnvironmentVariable(name))
            }
        })
    }

    fn read_environment(
        read: impl Fn(&'static str) -> Result<Option<String>, BedrockConfigError>,
    ) -> Result<Self, BedrockConfigError> {
        let region = match read("AWS_REGION")? {
            Some(region) => region,
            None => read("AWS_DEFAULT_REGION")?.ok_or(BedrockConfigError::MissingRegion)?,
        };
        let credential = match read("AWS_BEARER_TOKEN_BEDROCK")?.filter(|token| !token.is_empty()) {
            Some(token) => BedrockCredential::api_key(token),
            None => match (
                read("AWS_ACCESS_KEY_ID")?,
                read("AWS_SECRET_ACCESS_KEY")?,
                read("AWS_SESSION_TOKEN")?.filter(|token| !token.is_empty()),
            ) {
                (Some(access), Some(secret), session) => {
                    let credential = BedrockCredential::sigv4(access, secret);
                    if let Some(token) = session {
                        credential.with_session_token(token)?
                    } else {
                        credential
                    }
                }
                (None, None, None) => return Err(BedrockConfigError::MissingCredential),
                _ => return Err(BedrockConfigError::PartialEnvironmentCredential),
            },
        };
        let runtime_url = match read("AWS_ENDPOINT_URL_BEDROCK_RUNTIME")?
            .filter(|value| !value.trim().is_empty())
        {
            Some(url) => Some(url),
            None => read("AWS_ENDPOINT_URL")?.filter(|value| !value.trim().is_empty()),
        };
        let agent_runtime_url = match read("AWS_ENDPOINT_URL_BEDROCK_AGENT_RUNTIME")?
            .filter(|value| !value.trim().is_empty())
        {
            Some(url) => Some(url),
            None => read("AWS_ENDPOINT_URL")?.filter(|value| !value.trim().is_empty()),
        };
        let mut builder = Self::new().with_region(region).with_credential(credential);
        if let Some(url) = runtime_url {
            builder.env_runtime_endpoint = Some(env_endpoint(&url)?);
        }
        if let Some(url) = agent_runtime_url {
            builder.env_agent_runtime_endpoint = Some(env_endpoint(&url)?);
        }
        Ok(builder)
    }

    /// Validate settings and construct the shared transport without network I/O.
    pub fn build(self) -> Result<BedrockProvider, BedrockConfigError> {
        let region = self.region;
        if let Some(region) = &region {
            validate_region(region)?;
        }
        let credential = self
            .credential
            .ok_or(BedrockConfigError::MissingCredential)?;
        if region.is_none() && credential.requires_signing_region() {
            return Err(BedrockConfigError::MissingRegion);
        }
        let (endpoint, replay, explicit_custom) = match self.custom_endpoint {
            Some(endpoint) => {
                let replay = self
                    .custom_replay
                    .ok_or(BedrockConfigError::CustomEndpointRequiresReplayDomain)?;
                if replay.audience().is_official() || self.official_replay_scope.is_some() {
                    return Err(BedrockConfigError::ReplayAudienceMismatch);
                }
                (endpoint, replay, true)
            }
            None => {
                if let Some((endpoint, is_official_aws)) = self.env_runtime_endpoint {
                    if is_official_aws {
                        if self.custom_replay.is_some() {
                            return Err(BedrockConfigError::ReplayAudienceMismatch);
                        }
                        let region = region.as_deref().ok_or(BedrockConfigError::MissingRegion)?;
                        let scope = match self.official_replay_scope {
                            Some(scope) => scope,
                            None => instance_replay_scope()?,
                        };
                        let replay = ReplayDomain::official(ReplayDomainId::new(format!(
                            "amazon-bedrock-{region}"
                        ))?)
                        .with_caller_scope(scope);
                        (endpoint, replay, false)
                    } else {
                        let replay = match self.custom_replay {
                            Some(replay) => {
                                if replay.audience().is_official()
                                    || self.official_replay_scope.is_some()
                                {
                                    return Err(BedrockConfigError::ReplayAudienceMismatch);
                                }
                                replay
                            }
                            None => {
                                if self.official_replay_scope.is_some() {
                                    return Err(BedrockConfigError::ReplayAudienceMismatch);
                                }
                                ReplayDomain::custom(ReplayDomainId::new(
                                    "amazon-bedrock-env-endpoint",
                                )?)
                                .with_caller_scope(instance_replay_scope()?)
                            }
                        };
                        (endpoint, replay, false)
                    }
                } else {
                    if self.custom_replay.is_some() {
                        return Err(BedrockConfigError::ReplayAudienceMismatch);
                    }
                    let region = region.as_deref().ok_or(BedrockConfigError::MissingRegion)?;
                    let scope = match self.official_replay_scope {
                        Some(scope) => scope,
                        None => instance_replay_scope()?,
                    };
                    let replay = ReplayDomain::official(ReplayDomainId::new(format!(
                        "amazon-bedrock-{region}"
                    ))?)
                    .with_caller_scope(scope);
                    (official_endpoint(region)?, replay, false)
                }
            }
        };
        if credential.is_unauthenticated() && is_aws_bedrock_endpoint(&endpoint) {
            return Err(BedrockConfigError::OfficialEndpointRequiresAuthentication);
        }
        let sigv4 = credential.requires_signing_region();
        let env_rerank_endpoint = if explicit_custom {
            None
        } else {
            self.env_agent_runtime_endpoint
        };
        let allow_rerank = if let Some((rerank_endpoint, is_official_aws)) = &env_rerank_endpoint {
            if *is_official_aws || is_aws_bedrock_endpoint(rerank_endpoint) {
                sigv4
            } else {
                true
            }
        } else if replay.audience().is_official() {
            sigv4
        } else if is_aws_bedrock_endpoint(&endpoint) {
            sigv4 && is_aws_rerank_endpoint(&endpoint)
        } else {
            true
        };
        let auth = credential.into_auth(region.clone())?;
        let retry_classifier = Arc::new(BedrockRetryClassifier);
        let build_transport = |endpoint| {
            ProviderTransport::builder(endpoint)
                .with_auth(auth.clone())
                .with_retry_classifier(retry_classifier.clone())
                .with_http_transport_settings(self.settings.clone())
                .build()
        };
        let transport = build_transport(endpoint)?;
        let rerank_transport = if !allow_rerank {
            None
        } else if let Some((rerank_endpoint, _)) = env_rerank_endpoint {
            Some(build_transport(rerank_endpoint)?)
        } else if replay.audience().is_official() {
            let region = region.as_deref().ok_or(BedrockConfigError::MissingRegion)?;
            Some(build_transport(official_rerank_endpoint(region)?)?)
        } else {
            Some(transport.clone())
        };
        let profile = BedrockProfile::new(replay, rerank_transport.is_some())?;
        Ok(BedrockProvider(Arc::new(Runtime {
            transport,
            rerank_transport,
            rerank_call_timeout: self.settings.call_timeout(),
            region,
            profile,
            instance: ProviderInstanceId::new(),
        })))
    }
}

fn instance_replay_scope() -> Result<ReplayDomainId, InvalidId> {
    static NEXT_INSTANCE: AtomicU64 = AtomicU64::new(0);
    let instance = NEXT_INSTANCE.fetch_add(1, Ordering::Relaxed);
    // The sequence distinguishes live instances. OS-seeded randomness also
    // distinguishes instances when serialized history survives a restart.
    let seed = RandomState::new();
    let high = seed.hash_one((instance, 0_u8));
    let low = seed.hash_one((instance, 1_u8));
    ReplayDomainId::new(format!("instance-{high:016x}{low:016x}-{instance:x}"))
}

/// Sanitized Bedrock configuration failure.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum BedrockConfigError {
    #[error("an AWS region is required")]
    MissingRegion,
    #[error("the AWS region must be a bounded lowercase region identifier, such as us-east-1")]
    InvalidRegion,
    #[error("an explicit Bedrock credential is required")]
    MissingCredential,
    #[error(
        "AWS SigV4 environment credentials require both AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY"
    )]
    PartialEnvironmentCredential,
    #[error("{0} must contain valid Unicode")]
    InvalidEnvironmentVariable(&'static str),
    #[error("an official Bedrock endpoint requires authentication")]
    OfficialEndpointRequiresAuthentication,
    #[error("a custom Bedrock endpoint requires an explicit replay domain")]
    CustomEndpointRequiresReplayDomain,
    #[error("the Bedrock replay domain does not match the selected endpoint configuration")]
    ReplayAudienceMismatch,
    #[error("invalid Bedrock credential: {0}")]
    Credential(#[from] BedrockCredentialError),
    #[error("invalid Bedrock endpoint: {0}")]
    Endpoint(#[from] EndpointError),
    #[error("invalid Bedrock transport configuration: {0}")]
    Transport(#[from] TransportConfigError),
    #[error("invalid Bedrock profile identifier")]
    Identifier(#[from] InvalidId),
    #[error("invalid Bedrock support profile: {0}")]
    Profile(#[from] ProfileError),
    #[error("invalid Bedrock model advisory: {0}")]
    Catalog(#[from] siumai_core::CatalogError),
    #[error("invalid Bedrock support verification date")]
    InvalidVerificationDate,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn environment_prefers_bearer_and_falls_back_to_default_region() {
        let provider = BedrockProviderBuilder::read_environment(|name| match name {
            "AWS_REGION" => Ok(None),
            "AWS_DEFAULT_REGION" => Ok(Some("cn-north-1".to_owned())),
            "AWS_BEARER_TOKEN_BEDROCK" => Ok(Some("fixture-bearer".to_owned())),
            "AWS_ENDPOINT_URL_BEDROCK_RUNTIME"
            | "AWS_ENDPOINT_URL_BEDROCK_AGENT_RUNTIME"
            | "AWS_ENDPOINT_URL" => Ok(None),
            _ => panic!("unexpected environment read: {name}"),
        })
        .unwrap()
        .build()
        .unwrap();
        assert_eq!(
            provider.endpoint().audience().host(),
            "bedrock-runtime.cn-north-1.amazonaws.com.cn"
        );
    }

    #[test]
    fn environment_supports_service_and_generic_endpoint_url_fallbacks() {
        let provider = BedrockProviderBuilder::read_environment(|name| {
            Ok(match name {
                "AWS_REGION" => Some("us-east-1"),
                "AWS_ACCESS_KEY_ID" => Some("FIXTUREKEY"),
                "AWS_SECRET_ACCESS_KEY" => Some("fixture-secret"),
                "AWS_ENDPOINT_URL_BEDROCK_RUNTIME" => {
                    Some("https://bedrock-runtime-fips.us-east-1.amazonaws.com")
                }
                "AWS_ENDPOINT_URL_BEDROCK_AGENT_RUNTIME" => {
                    Some("https://bedrock-agent-runtime-fips.us-east-1.amazonaws.com")
                }
                "AWS_ENDPOINT_URL" => Some("https://fallback.example.com"),
                _ => None,
            }
            .map(str::to_owned))
        })
        .unwrap()
        .build()
        .unwrap();
        assert_eq!(
            provider.endpoint().audience().host(),
            "bedrock-runtime-fips.us-east-1.amazonaws.com"
        );
        assert_eq!(
            provider
                .0
                .rerank_transport
                .as_ref()
                .unwrap()
                .endpoint()
                .audience()
                .host(),
            "bedrock-agent-runtime-fips.us-east-1.amazonaws.com"
        );

        let fallback = BedrockProviderBuilder::read_environment(|name| {
            Ok(match name {
                "AWS_REGION" => Some("us-east-1"),
                "AWS_BEARER_TOKEN_BEDROCK" => Some("fixture-bearer"),
                "AWS_ENDPOINT_URL" => Some("https://bedrock-gateway.example.com"),
                _ => None,
            }
            .map(str::to_owned))
        })
        .unwrap()
        .build()
        .unwrap();
        assert_eq!(
            fallback.endpoint().audience().host(),
            "bedrock-gateway.example.com"
        );
    }

    #[test]
    fn environment_validates_partial_credentials_and_empty_bearer_falls_back() {
        for (access, secret, session) in [
            (Some("id"), None, None),
            (None, Some("secret"), None),
            (None, None, Some("token")),
        ] {
            let result = BedrockProviderBuilder::read_environment(|name| {
                Ok(match name {
                    "AWS_REGION" => Some("us-east-1"),
                    "AWS_BEARER_TOKEN_BEDROCK" => Some(""),
                    "AWS_ACCESS_KEY_ID" => access,
                    "AWS_SECRET_ACCESS_KEY" => secret,
                    "AWS_SESSION_TOKEN" => session,
                    _ => None,
                }
                .map(str::to_owned))
            });
            assert!(matches!(
                result,
                Err(BedrockConfigError::PartialEnvironmentCredential)
            ));
        }
        BedrockProviderBuilder::read_environment(|name| {
            Ok(match name {
                "AWS_REGION" => Some("us-gov-west-1"),
                "AWS_BEARER_TOKEN_BEDROCK" => Some(""),
                "AWS_ACCESS_KEY_ID" => Some("FIXTUREKEY"),
                "AWS_SECRET_ACCESS_KEY" => Some("fixture-secret"),
                "AWS_SESSION_TOKEN" => Some("fixture-token"),
                _ => None,
            }
            .map(str::to_owned))
        })
        .unwrap()
        .build()
        .unwrap();
    }

    #[test]
    fn environment_treats_empty_session_token_as_absent() {
        BedrockProviderBuilder::read_environment(|name| {
            Ok(match name {
                "AWS_REGION" => Some("us-east-1"),
                "AWS_ACCESS_KEY_ID" => Some("FIXTUREKEY"),
                "AWS_SECRET_ACCESS_KEY" => Some("fixture-secret"),
                "AWS_SESSION_TOKEN" => Some(""),
                _ => None,
            }
            .map(str::to_owned))
        })
        .unwrap()
        .build()
        .unwrap();
    }
}
