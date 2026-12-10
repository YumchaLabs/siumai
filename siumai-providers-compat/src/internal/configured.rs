use std::sync::Arc;

use siumai_transport::{
    AuthApplier, EndpointConfig, ProviderHttpTransportSettings, ProviderTransport,
};

pub(crate) struct SharedTransports<'a> {
    auth: Arc<dyn AuthApplier>,
    settings: &'a ProviderHttpTransportSettings,
    transports: Vec<ProviderTransport>,
}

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
