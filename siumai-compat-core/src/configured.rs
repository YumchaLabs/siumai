//! Configured provider construction and model registration.

use std::sync::Arc;

use siumai_core::{LanguageModel, ModelId, ModelLookupError, ProviderRegistration, ProviderScope};
#[cfg(any(feature = "openai-compatible", feature = "anthropic-compatible"))]
use siumai_transport::experimental::provider_author::{
    ProviderTransportSource, ProviderTransportSourceError,
};
#[cfg(any(feature = "openai-compatible", feature = "anthropic-compatible"))]
use siumai_transport::{
    AuthApplier, EndpointConfig, ProviderHttpTransportSettings, ProviderTransport,
};

#[cfg(any(feature = "openai-compatible", feature = "anthropic-compatible"))]
pub(crate) enum TransportSource<C> {
    Credential(C),
    Applied(Arc<dyn AuthApplier>),
    Prebuilt(ProviderTransport),
}

#[cfg(any(feature = "openai-compatible", feature = "anthropic-compatible"))]
impl<C> TransportSource<C> {
    pub(crate) fn default_settings(&self) -> Option<ProviderHttpTransportSettings> {
        (!matches!(self, Self::Prebuilt(_))).then(ProviderHttpTransportSettings::default)
    }

    pub(crate) fn resolve<E>(
        self,
        endpoint: &EndpointConfig,
        settings: Option<ProviderHttpTransportSettings>,
        missing_settings: E,
        credential_auth: impl FnOnce(C) -> Result<Arc<dyn AuthApplier>, E>,
        transport_error: impl FnOnce(ProviderTransportSourceError) -> E,
    ) -> Result<ProviderTransport, E> {
        let configured = |auth: Arc<dyn AuthApplier>| {
            ProviderTransportSource::configured(
                ProviderTransport::builder(endpoint.clone()).with_auth(auth),
            )
        };
        let source = match self {
            Self::Credential(credential) => {
                let auth = credential_auth(credential)?;
                configured(auth).with_http_transport_settings(settings.ok_or(missing_settings)?)
            }
            Self::Applied(auth) => {
                configured(auth).with_http_transport_settings(settings.ok_or(missing_settings)?)
            }
            Self::Prebuilt(transport) => {
                let source = ProviderTransportSource::prebuilt(transport);
                match settings {
                    Some(settings) => source.with_http_transport_settings(settings),
                    None => source,
                }
            }
        };
        source.resolve(endpoint).map_err(transport_error)
    }
}

pub fn language_registration<M: LanguageModel + 'static>(
    scope: Arc<ProviderScope>,
    factory: impl Fn(ModelId) -> Result<M, ModelLookupError> + Send + Sync + 'static,
) -> ProviderRegistration {
    ProviderRegistration::from_language(
        scope,
        Arc::new(move |model| Ok(Arc::new(factory(model)?) as Arc<dyn LanguageModel>)),
    )
}
