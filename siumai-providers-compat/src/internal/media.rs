//! Common request and response handling for provider-native media and file resources.

#[cfg(any(feature = "volcengine", feature = "xai"))]
use base64::Engine as _;
#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "xai",
))]
use http::Method;
#[cfg(any(
    feature = "alibaba",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "xai",
))]
use http::StatusCode;
use http::header::{ACCEPT, HeaderValue};
#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "xai",
))]
use serde::Serialize;
#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
use siumai_core::ErrorKind;
#[cfg(any(feature = "groq", feature = "xai"))]
use siumai_core::TranscriptionRequest;
use siumai_core::{CallOptions, Error};
#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "volcengine",
    feature = "xai",
))]
use siumai_core::{ErrorContext, ModelDescriptor, ModelOperation};
#[cfg(any(
    feature = "groq",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
use siumai_core::{PublicDiagnosticText, ResponseDiagnostics, SensitiveResponse};
#[cfg(any(feature = "moonshotai", feature = "volcengine"))]
use siumai_protocol_openai::openai_error::{classify_http_error, decode_error_metadata};
#[cfg(any(
    feature = "cohere",
    feature = "elevenlabs",
    feature = "groq",
    feature = "xai",
))]
use siumai_transport::MultipartBody;
#[cfg(any(
    feature = "cohere",
    feature = "elevenlabs",
    feature = "groq",
    feature = "moonshotai",
    feature = "xai",
))]
use siumai_transport::MultipartPart;
#[cfg(any(
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
use siumai_transport::ResponseHeaders;
use siumai_transport::{
    ProviderTransport, RequestBuildError, RequestHeaders, RequestPlan, TransportResponse,
};
#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "xai",
))]
use siumai_transport::{ReplaySafety, RequestBody, RequestTarget};

#[cfg(any(
    feature = "groq",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
use super::http::{diagnostic_header, raw_response_headers};

// Keep runtime state out of the public Debug output for native model handles.
#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai",
))]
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

#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) use impl_model_descriptor;

#[cfg(any(feature = "deepgram", feature = "groq", feature = "xai"))]
pub(crate) struct MediaRuntime {
    pub(crate) scope: std::sync::Arc<siumai_core::ProviderScope>,
    pub(crate) instance_id: siumai_core::ProviderInstanceId,
    pub(crate) transport: ProviderTransport,
}

#[cfg(any(feature = "deepgram", feature = "groq", feature = "xai"))]
impl MediaRuntime {
    pub(crate) fn descriptor(
        &self,
        model: siumai_core::ModelId,
        family: siumai_core::ModelFamily,
    ) -> ModelDescriptor {
        ModelDescriptor::from_scope(self.scope.clone(), model, family, self.instance_id.clone())
    }
}

pub(crate) fn accept_headers(
    media_type: &'static str,
) -> Result<RequestHeaders, RequestBuildError> {
    RequestHeaders::new().try_insert(ACCEPT, HeaderValue::from_static(media_type))
}

#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "xai",
))]
pub(crate) fn post_json(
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

#[cfg(any(
    feature = "cohere",
    feature = "elevenlabs",
    feature = "groq",
    feature = "xai",
))]
pub(crate) fn post_multipart(
    target: &str,
    headers: RequestHeaders,
    parts: Vec<MultipartPart>,
) -> Result<RequestPlan, RequestBuildError> {
    RequestPlan::new(Method::POST, RequestTarget::new(target)?)
        .with_headers(headers)
        .with_body(RequestBody::multipart(MultipartBody::new(parts)))
        .with_replay_safety(ReplaySafety::Never)
}

pub(crate) async fn execute(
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

#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) fn contextualize(
    error: Error,
    operation: ModelOperation,
    model: &ModelDescriptor,
) -> Error {
    error.with_context(ErrorContext {
        operation: Some(operation),
        provider: Some(model.provider().clone()),
        route: None,
        model: Some(model.model().clone()),
    })
}

#[cfg(any(
    feature = "groq",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
pub(crate) fn capture_response(headers: &ResponseHeaders, body: &[u8]) -> SensitiveResponse {
    SensitiveResponse::new(raw_response_headers(headers), body.to_vec())
}

#[cfg(any(
    feature = "groq",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
fn diagnostic_request_id(headers: &ResponseHeaders) -> Option<PublicDiagnosticText> {
    diagnostic_header(headers, "x-request-id").or_else(|| diagnostic_header(headers, "request-id"))
}

#[cfg(any(feature = "groq", feature = "xai"))]
pub(crate) fn response_request_id(headers: &ResponseHeaders) -> Option<String> {
    diagnostic_request_id(headers).map(|value| value.as_str().to_owned())
}

#[cfg(any(
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "xai",
))]
pub(crate) fn response_media_type(headers: &ResponseHeaders) -> Option<&str> {
    headers
        .get(&http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

#[cfg(any(
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "xai"
))]
pub(crate) fn buffered_speech_response(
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

#[cfg(any(
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "xai"
))]
pub(crate) fn transcription_limits(
    transport: &ProviderTransport,
) -> siumai_core::TranscriptionLimits {
    siumai_core::TranscriptionLimits {
        max_audio_bytes: Some(transport.limits().max_request_bytes),
        max_duration_seconds: None,
    }
}

#[cfg(any(
    feature = "alibaba",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "xai",
))]
pub(crate) fn status_error_kind(status: StatusCode) -> ErrorKind {
    match status {
        StatusCode::UNAUTHORIZED => ErrorKind::Authentication,
        StatusCode::FORBIDDEN => ErrorKind::Authorization,
        StatusCode::TOO_MANY_REQUESTS => ErrorKind::RateLimited,
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => ErrorKind::InvalidInput,
        _ => ErrorKind::Provider,
    }
}

#[cfg(any(feature = "deepgram", feature = "groq", feature = "xai"))]
pub(crate) fn extended_status_error_kind(status: StatusCode) -> ErrorKind {
    match status {
        StatusCode::PAYMENT_REQUIRED => ErrorKind::QuotaExceeded,
        StatusCode::REQUEST_TIMEOUT | StatusCode::GATEWAY_TIMEOUT => ErrorKind::Timeout,
        _ => status_error_kind(status),
    }
}

#[cfg(any(feature = "groq", feature = "xai"))]
pub(crate) fn status_response_error(
    response: TransportResponse,
    message: &'static str,
    classify: fn(StatusCode) -> ErrorKind,
) -> Error {
    let (status, headers, body) = response.into_parts();
    let mut diagnostics = ResponseDiagnostics::default().with_status(status.as_u16());
    if let Some(request_id) = diagnostic_request_id(&headers) {
        diagnostics = diagnostics.with_request_id(request_id);
    }
    Error::new(classify(status), message)
        .with_diagnostics(diagnostics)
        .with_sensitive_response(capture_response(&headers, &body))
}

#[cfg(any(feature = "moonshotai", feature = "volcengine"))]
pub(crate) fn openai_resource_error(response: TransportResponse, message: &'static str) -> Error {
    let (status, headers, body) = response.into_parts();
    let status = status.as_u16();
    let metadata = decode_error_metadata(&body);
    let kind = classify_http_error(
        status,
        metadata.as_ref().and_then(|value| value.code()),
        metadata.as_ref().and_then(|value| value.error_type()),
    );
    let sensitive = capture_response(&headers, &body);
    let mut diagnostics = ResponseDiagnostics::default()
        .with_status(status)
        .with_body_truncated(sensitive.was_truncated());
    if let Some(metadata) = metadata {
        let public = |value: &str| PublicDiagnosticText::new(value).ok();
        if let Some(code) = metadata.code().and_then(public) {
            diagnostics = diagnostics.with_provider_code(code);
        }
        if let Some(error_type) = metadata.error_type().and_then(public) {
            diagnostics = diagnostics.with_provider_type(error_type);
        }
        if let Some(param) = metadata.param().and_then(public) {
            diagnostics = diagnostics.with_provider_param(param);
        }
    }
    if let Some(request_id) = diagnostic_request_id(&headers) {
        diagnostics = diagnostics.with_request_id(request_id);
    }
    if let Some(retry_after) = super::http::retry_delay(&headers) {
        diagnostics = diagnostics.with_retry_after(retry_after);
    }
    Error::new(kind, message)
        .with_diagnostics(diagnostics)
        .with_sensitive_response(sensitive)
}

#[cfg(any(
    feature = "cohere",
    feature = "elevenlabs",
    feature = "groq",
    feature = "moonshotai",
    feature = "xai",
))]
pub(crate) fn multipart_content_type(
    media_type: &str,
    message: &'static str,
) -> Result<HeaderValue, Error> {
    HeaderValue::from_str(media_type)
        .map_err(|source| Error::new(ErrorKind::InvalidInput, message).with_source(source))
}

#[cfg(any(
    feature = "cohere",
    feature = "elevenlabs",
    feature = "groq",
    feature = "moonshotai",
    feature = "xai",
))]
pub(crate) fn multipart_text(
    name: &str,
    value: &str,
    message: &'static str,
) -> Result<MultipartPart, Error> {
    MultipartPart::field(name, value.as_bytes().to_vec())
        .map_err(|source| Error::new(ErrorKind::InvalidInput, message).with_source(source))
}

#[cfg(any(feature = "groq", feature = "xai"))]
pub(crate) fn audio_file_part(
    request: &TranscriptionRequest,
    content_type_message: &'static str,
    part_message: &'static str,
) -> Result<MultipartPart, Error> {
    let media_type = request.media_type();
    let content_type = multipart_content_type(media_type, content_type_message)?;
    let file_name = match media_type.to_ascii_lowercase().as_str() {
        "audio/mpeg" | "audio/mp3" => "audio.mp3",
        "audio/mp4" | "audio/x-m4a" => "audio.m4a",
        "audio/ogg" => "audio.ogg",
        "audio/flac" => "audio.flac",
        "audio/webm" => "audio.webm",
        _ => "audio.wav",
    };
    MultipartPart::file("file", file_name, content_type, request.audio().clone())
        .map_err(|source| Error::new(ErrorKind::InvalidInput, part_message).with_source(source))
}

#[cfg(any(feature = "volcengine", feature = "xai"))]
pub(crate) fn decode_base64(value: &str, message: &'static str) -> Result<bytes::Bytes, Error> {
    base64::engine::general_purpose::STANDARD
        .decode(value)
        .map(bytes::Bytes::from)
        .map_err(|source| Error::new(ErrorKind::Protocol, message).with_source(source))
}

#[cfg(any(
    feature = "groq",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
fn is_bounded_text(value: &str, maximum: usize) -> bool {
    !value.trim().is_empty() && value.len() <= maximum && !value.chars().any(char::is_control)
}

#[cfg(any(feature = "groq", feature = "xai"))]
pub(crate) fn validate_text(
    value: &str,
    maximum: usize,
    message: &'static str,
) -> Result<(), Error> {
    if !is_bounded_text(value, maximum) {
        return Err(Error::new(ErrorKind::InvalidInput, message));
    }
    Ok(())
}

#[cfg(any(feature = "groq", feature = "volcengine", feature = "xai"))]
pub(crate) fn is_https_without_credentials(url: &url::Url) -> bool {
    url.scheme() == "https"
        && url.host_str().is_some()
        && url.username().is_empty()
        && url.password().is_none()
}

#[cfg(any(feature = "moonshotai", feature = "volcengine"))]
pub(crate) fn is_trimmed_text(value: &str, maximum: usize) -> bool {
    value == value.trim() && is_bounded_text(value, maximum)
}

#[cfg(any(feature = "moonshotai", feature = "volcengine"))]
pub(crate) fn validate_resource_id(
    value: &str,
    maximum: usize,
    message: &'static str,
) -> Result<(), Error> {
    if !is_trimmed_text(value, maximum) || value.contains('/') {
        return Err(Error::new(ErrorKind::InvalidInput, message));
    }
    Ok(())
}

#[cfg(feature = "xai")]
pub(crate) fn validate_ascii_id(
    value: &str,
    maximum: usize,
    message: &'static str,
) -> Result<(), Error> {
    if value.is_empty()
        || value.len() > maximum
        || value
            .chars()
            .any(|character| !character.is_ascii_alphanumeric() && !matches!(character, '-' | '_'))
    {
        return Err(Error::new(ErrorKind::InvalidInput, message));
    }
    Ok(())
}
