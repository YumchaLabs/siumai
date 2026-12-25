use http::Method;
use http::header::{ACCEPT, HeaderValue};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use siumai_core::{
    CallOptions, Error, ErrorContext, ErrorKind, Model, ModelDescriptor, ModelOperation,
    ResponseMetadata,
};
use siumai_transport::{
    ProviderTransport, ReplaySafety, RequestBody, RequestBuildError, RequestHeaders, RequestPlan,
};

use crate::http::{response_error, response_request_id};

use super::endpoint::model_target;

#[derive(Clone)]
pub(super) struct PredictModel {
    transport: ProviderTransport,
    descriptor: ModelDescriptor,
}

impl PredictModel {
    pub(super) fn new(transport: ProviderTransport, descriptor: ModelDescriptor) -> Self {
        Self {
            transport,
            descriptor,
        }
    }

    pub(super) fn transport(&self) -> &ProviderTransport {
        &self.transport
    }

    pub(super) async fn predict<P: DeserializeOwned>(
        &self,
        request: &(impl Serialize + Sync),
        options: CallOptions,
    ) -> Result<(Vec<P>, ResponseMetadata), Error> {
        let provider_options = options.provider_options_for(self).map_err(|source| {
            Error::invalid_input("invalid provider options for Vertex predict").with_source(source)
        })?;
        if provider_options.typed().len() != 0 || provider_options.raw_override().is_some() {
            return Err(Error::unsupported(
                "Vertex predict accepts portable request settings",
            ));
        }
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
            .map_err(request_build_error)?;
        let target = model_target(self.model_id(), "predict").map_err(request_build_error)?;
        let plan = RequestPlan::new(Method::POST, target)
            .with_headers(headers)
            .with_body(RequestBody::json(request).map_err(request_build_error)?)
            // A submitted prediction may have completed even if no response arrived.
            .with_replay_safety(ReplaySafety::Never)
            .map_err(request_build_error)?;
        let response = self.transport.execute(plan, options).await?;
        if !response.status().is_success() {
            return Err(response_error(
                response,
                "Vertex AI rejected the predict request",
            ));
        }
        let (_, headers, body) = response.into_parts();
        let response: PredictResponse<P> = serde_json::from_slice(&body).map_err(|source| {
            Error::protocol_violation("Vertex AI returned a malformed predict response")
                .with_source(source)
        })?;
        Ok((
            response.predictions,
            ResponseMetadata {
                request_id: response_request_id(&headers),
                model: Some(self.model_id().clone()),
                ..ResponseMetadata::default()
            },
        ))
    }

    pub(super) fn contextualize(&self, operation: ModelOperation, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: Some(operation),
            provider: Some(self.provider_id().clone()),
            route: None,
            model: Some(self.model_id().clone()),
        })
    }
}

impl Model for PredictModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[derive(Serialize)]
pub(super) struct PredictRequest<I, P> {
    pub(super) instances: I,
    pub(super) parameters: P,
}

#[derive(Deserialize)]
struct PredictResponse<P> {
    predictions: Vec<P>,
}

fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Vertex predict request violates the transport contract",
    )
    .with_source(source)
}
