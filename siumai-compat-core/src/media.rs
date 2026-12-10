//! Common request and response handling for provider-native media and file resources.

use http::header::{ACCEPT, HeaderValue};
use http::{Method, StatusCode};
use serde::Serialize;
use siumai_core::{
    CallOptions, Error, ErrorKind, ModelDescriptor, ModelOperation, PublicDiagnosticText,
    SensitiveResponse, TranscriptionRequest,
};
use siumai_transport::{
    MultipartBody, MultipartPart, ProviderTransport, ReplaySafety, RequestBody, RequestBuildError,
    RequestHeaders, RequestPlan, RequestTarget, ResponseHeaders, TransportResponse,
};

use crate::http::{
    diagnostic_header, model_error_context, raw_response_headers, status_diagnostics,
};

// Keep runtime state out of the public Debug output for native model handles.
#[doc(hidden)]
#[macro_export]
macro_rules! impl_model_descriptor {
    ($model:ident) => {
        impl siumai_core::Model for $model {
            fn descriptor(&self) -> &siumai_core::ModelDescriptor {
                &self.descriptor
            }
        }

        impl std::fmt::Debug for $model {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter
                    .debug_struct(stringify!($model))
                    .field("descriptor", &self.descriptor)
                    .finish()
            }
        }
    };
}

#[doc(hidden)]
pub use crate::impl_model_descriptor;

pub struct MediaRuntime {
    pub scope: std::sync::Arc<siumai_core::ProviderScope>,
    pub instance_id: siumai_core::ProviderInstanceId,
    pub transport: ProviderTransport,
}

impl MediaRuntime {
    pub fn descriptor(
        &self,
        model: siumai_core::ModelId,
        family: siumai_core::ModelFamily,
    ) -> ModelDescriptor {
        ModelDescriptor::from_scope(self.scope.clone(), model, family, self.instance_id.clone())
    }
}

pub fn accept_headers(media_type: &'static str) -> Result<RequestHeaders, RequestBuildError> {
    RequestHeaders::new().try_insert(ACCEPT, HeaderValue::from_static(media_type))
}

pub fn post_json(
    target: &str,
    headers: RequestHeaders,
    body: &impl Serialize,
    replay: ReplaySafety,
) -> Result<RequestPlan, RequestBuildError> {
    RequestPlan::new(Method::POST, RequestTarget::new(target)?)
        .with_headers(headers)
        .with_body(RequestBody::json(body)?)
        .with_replay_safety(replay)
}

pub fn post_multipart(
    target: &str,
    headers: RequestHeaders,
    parts: Vec<MultipartPart>,
) -> Result<RequestPlan, RequestBuildError> {
    RequestPlan::new(Method::POST, RequestTarget::new(target)?)
        .with_headers(headers)
        .with_body(RequestBody::multipart(MultipartBody::new(parts)))
        .with_replay_safety(ReplaySafety::Never)
}

pub async fn execute(
    transport: &ProviderTransport,
    plan: RequestPlan,
    call: CallOptions,
    rejected: impl FnOnce(TransportResponse) -> Error,
) -> Result<TransportResponse, Error> {
    let response = transport.execute(plan, call).await?;
    if response.status().is_success() {
        Ok(response)
    } else {
        Err(rejected(response))
    }
}

pub fn contextualize(error: Error, operation: ModelOperation, model: &ModelDescriptor) -> Error {
    error.with_context(model_error_context(operation, model))
}

pub fn capture_response(headers: &ResponseHeaders, body: &[u8]) -> SensitiveResponse {
    SensitiveResponse::new(raw_response_headers(headers), body.to_vec())
}

fn diagnostic_request_id(headers: &ResponseHeaders) -> Option<PublicDiagnosticText> {
    diagnostic_header(headers, "x-request-id").or_else(|| diagnostic_header(headers, "request-id"))
}

pub fn response_request_id(headers: &ResponseHeaders) -> Option<String> {
    diagnostic_request_id(headers).map(|value| value.as_str().to_owned())
}

pub fn response_media_type(headers: &ResponseHeaders) -> Option<&str> {
    headers
        .get(&http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

pub fn buffered_speech_response(
    response: TransportResponse,
    model: &siumai_core::ModelId,
    fallback_media_type: &str,
    sample_rate_hz: Option<u32>,
    request_id: fn(&ResponseHeaders) -> Option<String>,
    mut provider: std::collections::BTreeMap<String, serde_json::Value>,
) -> Result<siumai_core::SpeechResponse, Error> {
    use siumai_core::{ResponseMetadata, SpeechResponse, Usage};

    provider.insert("transport_attempts".to_string(), response.attempts().into());
    let (status, headers, audio) = response.into_parts();
    debug_assert!(status.is_success());
    let response = SpeechResponse {
        media_type: response_media_type(&headers)
            .unwrap_or(fallback_media_type)
            .to_owned(),
        audio,
        duration_seconds: None,
        sample_rate_hz,
        metadata: ResponseMetadata {
            response_id: None,
            request_id: request_id(&headers),
            model: Some(model.clone()),
        },
        usage: Usage::default(),
        warnings: Vec::new(),
        provider,
    };
    response.validate()?;
    Ok(response)
}

pub fn transcription_limits(transport: &ProviderTransport) -> siumai_core::TranscriptionLimits {
    siumai_core::TranscriptionLimits {
        max_audio_bytes: Some(transport.limits().max_request_bytes),
        max_duration_seconds: None,
    }
}

pub fn status_error_kind(status: StatusCode) -> ErrorKind {
    match status {
        StatusCode::UNAUTHORIZED => ErrorKind::Authentication,
        StatusCode::FORBIDDEN => ErrorKind::Authorization,
        StatusCode::TOO_MANY_REQUESTS => ErrorKind::RateLimited,
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => ErrorKind::InvalidInput,
        _ => ErrorKind::Provider,
    }
}

pub fn extended_status_error_kind(status: StatusCode) -> ErrorKind {
    match status {
        StatusCode::PAYMENT_REQUIRED => ErrorKind::QuotaExceeded,
        StatusCode::REQUEST_TIMEOUT | StatusCode::GATEWAY_TIMEOUT => ErrorKind::Timeout,
        _ => status_error_kind(status),
    }
}

pub fn status_response_error(
    response: TransportResponse,
    message: &'static str,
    classify: fn(StatusCode) -> ErrorKind,
) -> Error {
    let (status, headers, body) = response.into_parts();
    let mut diagnostics = status_diagnostics(status, &headers);
    if let Some(request_id) = diagnostic_request_id(&headers) {
        diagnostics = diagnostics.with_request_id(request_id);
    }
    Error::new(classify(status), message)
        .with_diagnostics(diagnostics)
        .with_sensitive_response(capture_response(&headers, &body))
}

pub fn multipart_content_type(
    media_type: &str,
    message: &'static str,
) -> Result<HeaderValue, Error> {
    HeaderValue::from_str(media_type)
        .map_err(|source| Error::new(ErrorKind::InvalidInput, message).with_source(source))
}

pub fn multipart_text(
    name: &str,
    value: &str,
    message: &'static str,
) -> Result<MultipartPart, Error> {
    MultipartPart::field(name, value.as_bytes().to_vec())
        .map_err(|source| Error::new(ErrorKind::InvalidInput, message).with_source(source))
}

pub fn audio_file_part(
    request: &TranscriptionRequest,
    content_type_message: &'static str,
    part_message: &'static str,
) -> Result<MultipartPart, Error> {
    let media_type = request.media_type();
    let content_type = multipart_content_type(media_type, content_type_message)?;
    let essence = media_type.split(';').next().unwrap_or_default().trim();
    let file_name = match essence.to_ascii_lowercase().as_str() {
        "audio/mpeg" | "audio/mp3" => "audio.mp3",
        "audio/mp4" | "audio/x-m4a" => "audio.m4a",
        "audio/ogg" => "audio.ogg",
        "audio/flac" => "audio.flac",
        "audio/webm" => "audio.webm",
        "audio/wav" | "audio/wave" | "audio/x-wav" => "audio.wav",
        _ => "audio.bin",
    };
    MultipartPart::file("file", file_name, content_type, request.audio().clone())
        .map_err(|source| Error::new(ErrorKind::InvalidInput, part_message).with_source(source))
}

#[cfg(test)]
mod tests {
    use siumai_transport::EndpointConfig;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    #[tokio::test]
    async fn audio_multipart_extension_uses_mime_essence_and_preserves_content_type() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/audio"))
            .respond_with(ResponseTemplate::new(200))
            .expect(3)
            .mount(&server)
            .await;
        let transport =
            ProviderTransport::builder(EndpointConfig::local_explicit(server.uri()).unwrap())
                .build()
                .unwrap();
        let cases = [
            ("audio/WebM;codecs=opus", "audio.webm"),
            ("audio/wav", "audio.wav"),
            ("audio/future;version=1", "audio.bin"),
        ];
        for (media_type, _) in cases {
            let request = TranscriptionRequest::new("fixture-audio", media_type).unwrap();
            let part =
                audio_file_part(&request, "invalid content type", "invalid audio part").unwrap();
            let plan = RequestPlan::new(Method::POST, RequestTarget::new("audio").unwrap())
                .with_body(RequestBody::multipart(MultipartBody::new(vec![part])));
            let response = transport
                .execute(plan, CallOptions::default())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }
        server.verify().await;
        let requests = server.received_requests().await.unwrap();
        for (request, (media_type, filename)) in requests.iter().zip(cases) {
            let body = std::str::from_utf8(&request.body).unwrap();
            assert!(body.contains(&format!("filename=\"{filename}\"\r\n")));
            assert!(body.contains(&format!("Content-Type: {media_type}\r\n")));
        }
    }
}
