use std::sync::Arc;

#[cfg(any(feature = "azure-openai", feature = "mistral"))]
use http::{
    Method,
    header::{ACCEPT, HeaderValue},
};
#[cfg(any(feature = "azure-openai", feature = "mistral"))]
use siumai_core::TranscriptionRequest;
use siumai_core::{
    ApiModeId, CallOptions, Error, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation,
    ProtocolId, ProviderOptionSelection, ProviderScope,
};
use siumai_transport::RequestTarget;
#[cfg(any(feature = "azure-openai", feature = "mistral"))]
use siumai_transport::{
    MultipartPart, RequestBody, RequestHeaders, RequestPlan, TransportResponse,
};
use siumai_transport::{ProviderTransport, ReplaySafety, RequestBuildError, ResponseHeaders};

use crate::OpenAiCompatibleProvider;
use crate::extension::v2::{
    DirectDecoder, DirectResponse, ExecutionContext, PreparedCall, PreparedJsonBody, execute_direct,
};
use siumai_compat_core::http::model_error_context;
#[cfg(any(feature = "azure-openai", feature = "mistral"))]
use siumai_compat_core::http::openai;

const INVALID_REQUEST: &str = "preset model request violates the transport contract";
const REJECTED_REQUEST: &str = "provider rejected the preset model request";

pub(super) fn family_scope(base: &ProviderScope, protocol: &str, mode: &str) -> Arc<ProviderScope> {
    Arc::new(
        base.clone()
            .with_protocol(ProtocolId::new(protocol).expect("static preset protocol ID"))
            .with_api_mode(ApiModeId::new(mode).expect("static preset API mode ID")),
    )
}

#[derive(Clone, Debug)]
pub(super) struct NativeModel {
    pub(super) transport: ProviderTransport,
    descriptor: ModelDescriptor,
}

impl NativeModel {
    pub(super) fn new(
        provider: &OpenAiCompatibleProvider,
        scope: &Arc<ProviderScope>,
        model: ModelId,
        family: ModelFamily,
    ) -> Self {
        Self {
            transport: provider.transport().clone(),
            descriptor: ModelDescriptor::from_scope(
                scope.clone(),
                model,
                family,
                provider.instance_id().clone(),
            ),
        }
    }

    pub(super) fn provider_options<'a>(
        &self,
        call: &'a CallOptions,
    ) -> Result<ProviderOptionSelection<'a>, Error> {
        let options = call.provider_options_for(self).map_err(|source| {
            Error::invalid_input("preset model options do not match the selected model")
                .with_source(source)
        })?;
        if options.raw_override().is_some() {
            return Err(Error::unsupported(
                "this preset model requires typed provider options",
            ));
        }
        Ok(options)
    }

    #[cfg(any(feature = "mistral", feature = "perplexity"))]
    pub(super) fn typed_options<T>(&self, call: &CallOptions) -> Result<T, Error>
    where
        T: serde::de::DeserializeOwned + siumai_core::TypedProviderOptions,
    {
        let selection = self.provider_options(call)?;
        super::chat::decode_options(
            selection
                .typed()
                .flat_map(|options| {
                    options
                        .value()
                        .iter()
                        .map(|(key, value)| (key.clone(), value.clone()))
                })
                .collect(),
        )
    }

    #[cfg(feature = "azure-openai")]
    pub(super) fn require_no_options(&self, call: &CallOptions) -> Result<(), Error> {
        if self.provider_options(call)?.typed().len() != 0 {
            return Err(Error::unsupported(
                "this Azure OpenAI model does not accept provider options",
            ));
        }
        Ok(())
    }

    pub(super) async fn post_json<T, D>(
        &self,
        target: &'static str,
        operation: ModelOperation,
        body: PreparedJsonBody,
        call: CallOptions,
        decoder: D,
    ) -> Result<T, Error>
    where
        T: Send + 'static,
        D: for<'a> FnOnce(DirectResponse<'a>) -> Result<T, Error> + Send + 'static,
    {
        let target = RequestTarget::new(target).map_err(request_error)?;
        let prepared = PreparedCall::new(
            target,
            body,
            ReplaySafety::Never,
            DecodeJsonResponse(decoder),
            ExecutionContext::new(
                model_error_context(operation, &self.descriptor),
                INVALID_REQUEST,
                REJECTED_REQUEST,
                "provider returned an invalid preset model stream",
            ),
        );
        execute_direct(&self.transport, prepared, call).await
    }

    #[cfg(any(feature = "azure-openai", feature = "mistral"))]
    pub(super) async fn post(
        &self,
        target: &'static str,
        accept: &'static str,
        body: RequestBody,
        call: CallOptions,
    ) -> Result<TransportResponse, Error> {
        let target = RequestTarget::new(target).map_err(request_error)?;
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static(accept))
            .map_err(request_error)?;
        let plan = RequestPlan::new(Method::POST, target)
            .with_headers(headers)
            .with_body(body);
        let response = self.transport.execute(plan, call).await?;
        if response.status().is_success() {
            return Ok(response);
        }
        Err(openai::response_error(response, REJECTED_REQUEST))
    }
}

impl Model for NativeModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

struct DecodeJsonResponse<F>(F);

impl<T, F> DirectDecoder for DecodeJsonResponse<F>
where
    T: Send + 'static,
    F: for<'a> FnOnce(DirectResponse<'a>) -> Result<T, Error> + Send + 'static,
{
    type Output = T;

    fn decode(self, response: DirectResponse<'_>) -> Result<T, Error> {
        (self.0)(response)
    }
}

pub(super) fn request_error(source: RequestBuildError) -> Error {
    Error::invalid_input(INVALID_REQUEST).with_source(source)
}

pub(super) fn response_request_id(headers: &ResponseHeaders) -> Option<String> {
    headers.diagnostics().request_id().map(str::to_owned)
}

#[cfg(any(feature = "azure-openai", feature = "mistral"))]
pub(super) fn mime_essence(media_type: &str) -> &str {
    media_type
        .split_once(';')
        .map_or(media_type, |(essence, _)| essence)
        .trim()
}

#[cfg(any(feature = "azure-openai", feature = "mistral"))]
pub(super) fn audio_file(request: &TranscriptionRequest) -> Result<MultipartPart, Error> {
    let media_type = request.media_type().trim();
    let filename = match mime_essence(media_type).to_ascii_lowercase().as_str() {
        "audio/wav" | "audio/wave" | "audio/x-wav" | "audio/vnd.wave" => "audio.wav",
        "audio/mpeg" | "audio/mp3" => "audio.mp3",
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" => "audio.m4a",
        "video/mp4" => "audio.mp4",
        "audio/ogg" | "application/ogg" => "audio.ogg",
        "audio/flac" | "audio/x-flac" => "audio.flac",
        "audio/webm" | "video/webm" => "audio.webm",
        "audio/aac" => "audio.aac",
        "audio/opus" => "audio.opus",
        _ => "audio",
    };
    let content_type = HeaderValue::from_str(media_type).map_err(|source| {
        Error::invalid_input("audio file media type is invalid").with_source(source)
    })?;
    MultipartPart::file("file", filename, content_type, request.audio().clone())
        .map_err(request_error)
}
