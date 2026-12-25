use async_trait::async_trait;
use siumai_core::{
    CallOptions, Error, LanguageModel, LanguageRequest, LanguageResponse, LanguageStream, Model,
    ModelDescriptor, ModelOperation, Warning,
};
use siumai_transport::{ProviderTransport, ReplaySafety, RequestPlan};

use crate::{BedrockModelFamily, endpoint::is_managed_prompt, http, options::typed_options};

mod media;
mod reasoning;
mod request;
mod response;
mod schema;
mod stream;
mod tool_result;

pub use tool_result::BedrockToolResultContent;

const EVENTSTREAM: &str = "application/vnd.amazon.eventstream";

/// A native Bedrock Converse model. The handle shares its provider's transport.
#[derive(Clone, Debug)]
pub struct BedrockLanguageModel {
    descriptor: ModelDescriptor,
    transport: ProviderTransport,
    family: Option<BedrockModelFamily>,
}

impl BedrockLanguageModel {
    pub(crate) fn new(
        transport: ProviderTransport,
        descriptor: ModelDescriptor,
        family: Option<BedrockModelFamily>,
    ) -> Self {
        Self {
            descriptor,
            transport,
            family,
        }
    }

    /// Return the explicit foundation model family hint configured on this handle, if any.
    pub const fn model_family(&self) -> Option<BedrockModelFamily> {
        self.family
    }

    fn plan(
        &self,
        request: LanguageRequest,
        options: &CallOptions,
        streaming: bool,
    ) -> Result<(RequestPlan, Vec<Warning>), Error> {
        let options_value = typed_options(options, self)?;
        let (body, warnings) = request::encode(
            &self.descriptor,
            self.family,
            request,
            options_value,
            options.tools_disabled(),
            streaming,
            self.transport.limits().max_request_bytes,
        )?;
        let (action, accept) = if streaming {
            ("converse-stream", EVENTSTREAM)
        } else {
            ("converse", "application/json")
        };
        Ok((
            http::plan(self, action, accept, &body, ReplaySafety::Never)?,
            warnings,
        ))
    }
}

impl Model for BedrockLanguageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for BedrockLanguageModel {
    fn supports_tool_suppression(&self) -> bool {
        !is_managed_prompt(self.descriptor.model().as_str())
    }

    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        let result = async {
            let options = options.resolve_deadline().map_err(Error::from)?;
            let (plan, warnings) = self.plan(request, &options, false)?;
            let response = self.transport.execute(plan, options).await?;
            let (status, headers, body) = response.into_parts();
            if !status.is_success() {
                return Err(http::response_error(status, &headers, &body));
            }
            response::decode(&self.descriptor, http::request_id(&headers), &body)
                .map(|response| response.with_warnings(warnings))
        }
        .await;
        result.map_err(|error| http::with_context(error, self, ModelOperation::Generate))
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let result = async {
            let options = options.resolve_deadline().map_err(Error::from)?;
            let (plan, warnings) = self.plan(request, &options, true)?;
            let cancellation = options.cancellation().clone();
            let response = self.transport.execute_stream(plan, options).await?;
            let (status, headers, body) = response.into_parts();
            if !status.is_success() {
                // Bedrock sends the exception name in the HTTP head. Dropping
                // the body retains the distinction between setup and stream failure.
                return Err(http::response_error(status, &headers, &[]));
            }
            if !headers
                .expose()
                .get("content-type")
                .and_then(|value| value.to_str().ok())
                .is_some_and(|mime| {
                    mime.split(';')
                        .next()
                        .is_some_and(|mime| mime.trim().eq_ignore_ascii_case(EVENTSTREAM))
                })
            {
                return Err(Error::protocol_violation(
                    "Bedrock ConverseStream returned an unexpected content type",
                ));
            }
            Ok(stream::establish(
                self.clone(),
                cancellation,
                http::request_id(&headers),
                body,
                warnings,
            ))
        }
        .await;
        result.map_err(|error| http::with_context(error, self, ModelOperation::Stream))
    }
}
