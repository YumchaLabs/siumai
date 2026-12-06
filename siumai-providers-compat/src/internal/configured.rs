use std::sync::Arc;

use siumai_core::{LanguageModel, ModelId, ModelLookupError, ProviderRegistration, ProviderScope};
use siumai_transport::experimental::provider_author::{
    ProviderTransportSource, ProviderTransportSourceError,
};
use siumai_transport::{
    AuthApplier, EndpointConfig, ProviderHttpTransportSettings, ProviderTransport,
};

pub(crate) enum TransportSource<C> {
    Credential(C),
    Applied(Arc<dyn AuthApplier>),
    Prebuilt(ProviderTransport),
}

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

pub(crate) fn language_registration<M: LanguageModel + 'static>(
    scope: Arc<ProviderScope>,
    factory: impl Fn(ModelId) -> Result<M, ModelLookupError> + Send + Sync + 'static,
) -> ProviderRegistration {
    ProviderRegistration::from_language(
        scope,
        Arc::new(move |model| Ok(Arc::new(factory(model)?) as Arc<dyn LanguageModel>)),
    )
}

#[cfg(any(feature = "alibaba", feature = "deepseek", feature = "minimax"))]
pub(crate) struct SharedTransports<'a> {
    auth: Arc<dyn AuthApplier>,
    settings: &'a ProviderHttpTransportSettings,
    transports: Vec<ProviderTransport>,
}

#[cfg(any(feature = "alibaba", feature = "deepseek", feature = "minimax"))]
impl<'a> SharedTransports<'a> {
    pub(crate) fn new(
        auth: Arc<dyn AuthApplier>,
        settings: &'a ProviderHttpTransportSettings,
    ) -> Self {
        Self {
            auth,
            settings,
            transports: Vec::new(),
        }
    }

    #[cfg(all(test, feature = "alibaba"))]
    pub(crate) fn len(&self) -> usize {
        self.transports.len()
    }

    pub(crate) fn get_or_build(
        &mut self,
        endpoint: EndpointConfig,
    ) -> Result<ProviderTransport, siumai_transport::TransportConfigError> {
        if let Some(transport) = self.transports.iter().find(|transport| {
            transport.endpoint().expose_base_url() == endpoint.expose_base_url()
                && transport.endpoint().policy() == endpoint.policy()
        }) {
            return Ok(transport.clone());
        }
        let transport = ProviderTransport::builder(endpoint)
            .with_auth(self.auth.clone())
            .with_http_transport_settings(self.settings.clone())
            .build()?;
        self.transports.push(transport.clone());
        Ok(transport)
    }
}
