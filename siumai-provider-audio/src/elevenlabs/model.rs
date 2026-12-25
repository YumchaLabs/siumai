use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use http::StatusCode;
use serde_json::{Map, Value};
use siumai_core::{
    CallOptions, Error, ErrorKind, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation,
    ProviderOptionError, PublicDiagnosticText, SpeechLimits, SpeechModel, SpeechRequest,
    SpeechResponse,
};
use siumai_transport::{
    ReplaySafety, RequestBuildError, RequestPlan, ResponseHeaders, TransportResponse,
};

use siumai_compat_core::http::{sensitive_response, status_diagnostics};
use siumai_compat_core::media::{
    accept_headers, buffered_speech_response, contextualize, execute, post_json,
};

use super::models;
use super::options::ElevenLabsSpeechOptions;
use super::provider::{ProviderRuntime, normalized_voice_id};

use super::{REQUEST_ID_HEADERS, SENSITIVE_BODY_LIMIT, native_status_error_kind};
const DEFAULT_OUTPUT_FORMAT: &str = "mp3_44100_128";

/// Lightweight ElevenLabs speech model sharing one configured provider runtime.
///
/// Known Scribe models are rejected before sending a speech synthesis request.
#[derive(Clone)]
pub struct ElevenLabsSpeechModel {
    runtime: Arc<ProviderRuntime>,
    descriptor: ModelDescriptor,
}

impl ElevenLabsSpeechModel {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.scope.clone(),
            model,
            ModelFamily::Speech,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }

    fn plan(
        &self,
        request: &SpeechRequest,
        options: &ElevenLabsSpeechOptions,
    ) -> Result<PreparedSpeechRequest, Error> {
        if request.instructions().is_some() {
            return Err(Error::unsupported(
                "ElevenLabs speech synthesis does not support free-form instructions",
            ));
        }
        let model = self.model_id().as_str();
        if models::is_transcription(model) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "ElevenLabs Scribe models are not callable through the text-to-speech adapter",
            ));
        }
        if matches!(model, models::MUSIC_V2_5 | models::ELEVEN_TEXT_TO_SOUND_V3) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "ElevenLabs music and sound-effects models are not callable through the text-to-speech adapter",
            ));
        }
        let voice = request.voice().unwrap_or(&self.runtime.default_voice);
        let voice = normalized_voice_id(voice).ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidInput,
                "ElevenLabs voice ID contains invalid path characters",
            )
        })?;
        let output_format = normalize_output_format(request.format())?;

        let mut body = options.body_fields().map_err(request_serialization_error)?;
        body.insert(
            "text".to_string(),
            Value::String(request.text().to_string()),
        );
        body.insert("model_id".to_string(), Value::String(model.to_string()));
        if let Some(language) = request.language() {
            body.insert(
                "language_code".to_string(),
                Value::String(language.to_string()),
            );
        }

        let mut voice_settings = match options.voice_settings() {
            Some(settings) => serde_json::to_value(settings)
                .map_err(request_serialization_error)?
                .as_object()
                .cloned()
                .unwrap_or_default(),
            None => Map::new(),
        };
        if let Some(speed) = request.speed() {
            if model == models::ELEVEN_V4 {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "Eleven v4 does not support speaking speed",
                ));
            }
            voice_settings.insert("speed".to_string(), Value::from(speed));
        }
        if !voice_settings.is_empty() {
            body.insert("voice_settings".to_string(), Value::Object(voice_settings));
        }

        let mut target = format!("v1/text-to-speech/{voice}?output_format={output_format}");
        if let Some(enable_logging) = options.enable_logging() {
            target.push_str("&enable_logging=");
            target.push_str(if enable_logging { "true" } else { "false" });
        }
        let headers = accept_headers("audio/*").map_err(request_build_error)?;
        let plan = post_json(&target, headers, &Value::Object(body), ReplaySafety::Never)
            .map_err(request_build_error)?;

        Ok(PreparedSpeechRequest {
            plan,
            voice,
            output_format,
        })
    }
}

siumai_compat_core::media::impl_model_descriptor!(ElevenLabsSpeechModel);

#[async_trait]
impl SpeechModel for ElevenLabsSpeechModel {
    fn limits(&self) -> SpeechLimits {
        self.runtime.speech_limits(self.model_id())
    }

    async fn synthesize(
        &self,
        request: SpeechRequest,
        options: CallOptions,
    ) -> Result<SpeechResponse, Error> {
        let options = options.resolve_deadline().map_err(Error::from)?;
        let with_context =
            |error| contextualize(error, ModelOperation::SynthesizeSpeech, &self.descriptor);
        self.limits().validate(&request).map_err(with_context)?;
        let provider_options = self
            .runtime
            .merge_options(self, &options)
            .map_err(option_error)
            .map_err(with_context)?;
        let prepared = self
            .plan(&request, &provider_options)
            .map_err(with_context)?;
        let response = execute(
            &self.runtime.transport,
            prepared.plan,
            options,
            response_error,
        )
        .await
        .map_err(with_context)?;

        let mut provider = BTreeMap::new();
        provider.insert(
            "output_format".to_string(),
            Value::String(prepared.output_format.clone()),
        );
        provider.insert("voice_id".to_string(), Value::String(prepared.voice));
        buffered_speech_response(
            response,
            self.model_id(),
            inferred_media_type(&prepared.output_format),
            sample_rate(&prepared.output_format),
            response_request_id,
            provider,
        )
        .map_err(with_context)
    }
}

struct PreparedSpeechRequest {
    plan: RequestPlan,
    voice: String,
    output_format: String,
}

pub(super) fn normalize_output_format(format: Option<&str>) -> Result<String, Error> {
    let format = format.unwrap_or(DEFAULT_OUTPUT_FORMAT).trim();
    let mapped = match format {
        "mp3" | "mp3_128" => DEFAULT_OUTPUT_FORMAT,
        "mp3_32" => "mp3_44100_32",
        "mp3_64" => "mp3_44100_64",
        "mp3_96" => "mp3_44100_96",
        "mp3_192" => "mp3_44100_192",
        "pcm" => "pcm_44100",
        "ulaw" => "ulaw_8000",
        other => other,
    };
    if mapped.is_empty()
        || mapped.len() > 64
        || !mapped
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "ElevenLabs output format is invalid",
        ));
    }
    Ok(mapped.to_string())
}

pub(super) fn inferred_media_type(output_format: &str) -> &'static str {
    match output_format.split('_').next() {
        Some("mp3") => "audio/mpeg",
        Some("wav") => "audio/wav",
        Some("opus") => "audio/ogg",
        Some("ulaw" | "alaw") => "audio/basic",
        Some("pcm") => "audio/pcm",
        _ => "application/octet-stream",
    }
}

pub(super) fn sample_rate(output_format: &str) -> Option<u32> {
    output_format
        .split('_')
        .nth(1)
        .and_then(|value| value.parse().ok())
}

pub(super) fn option_error(source: ProviderOptionError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "provider options are invalid for ElevenLabs speech synthesis",
    )
    .with_source(source)
}

pub(super) fn request_serialization_error(source: serde_json::Error) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "ElevenLabs speech request could not be encoded",
    )
    .with_source(source)
}

pub(super) fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "ElevenLabs speech request violates the transport contract",
    )
    .with_source(source)
}

pub(super) fn response_error(response: TransportResponse) -> Error {
    let (status, headers, body) = response.into_parts();
    let provider_code = provider_error_code(&body);
    let kind = match (status, provider_code.as_deref()) {
        (_, Some("quota_exceeded")) | (StatusCode::PAYMENT_REQUIRED, _) => ErrorKind::QuotaExceeded,
        (_, Some("too_many_concurrent_requests")) | (StatusCode::TOO_MANY_REQUESTS, _) => {
            ErrorKind::RateLimited
        }
        _ => native_status_error_kind(status),
    };
    let request_id = response_request_id(&headers);
    let mut diagnostics =
        status_diagnostics(status, &headers).with_body_truncated(body.len() > SENSITIVE_BODY_LIMIT);
    if let Some(code) = provider_code.and_then(|code| PublicDiagnosticText::new(code).ok()) {
        diagnostics = diagnostics.with_provider_code(code);
    }
    if let Some(request_id) =
        request_id.and_then(|request_id| PublicDiagnosticText::new(request_id).ok())
    {
        diagnostics = diagnostics.with_request_id(request_id);
    }
    Error::new(kind, "ElevenLabs rejected the speech synthesis request")
        .with_diagnostics(diagnostics)
        .with_sensitive_response(sensitive_response(&headers, &body, SENSITIVE_BODY_LIMIT))
}

fn provider_error_code(body: &[u8]) -> Option<String> {
    let value = serde_json::from_slice::<Value>(body).ok()?;
    value
        .pointer("/detail/status")
        .or_else(|| value.get("status"))
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty() && value.len() <= 256)
        .map(str::to_owned)
}

pub(super) fn response_request_id(headers: &ResponseHeaders) -> Option<String> {
    REQUEST_ID_HEADERS
        .into_iter()
        .find_map(|name| headers.expose().get(name))
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty() && value.len() <= 1024)
        .map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use siumai_core::{Cancellation, ErrorDetail, ResourceKind, UsageValue};
    use wiremock::matchers::{body_json, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use crate::elevenlabs::configured::{
        ElevenLabsCredential, ElevenLabsProfile, ElevenLabsProvider, ElevenLabsSpeechOptions,
        ElevenLabsVoiceSettings, models,
    };

    fn provider(server: &MockServer) -> ElevenLabsProvider {
        ElevenLabsProvider::builder(
            ElevenLabsProfile::local_explicit(server.uri()).unwrap(),
            ElevenLabsCredential::api_key("test-key"),
        )
        .build()
        .unwrap()
    }

    #[tokio::test]
    async fn synthesis_uses_one_native_post_and_returns_owned_audio() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/text-to-speech/voice_1"))
            .and(query_param("output_format", "mp3_44100_128"))
            .and(query_param("enable_logging", "false"))
            .and(header("xi-api-key", "test-key"))
            .and(body_json(serde_json::json!({
                "text": "hello world",
                "model_id": models::ELEVEN_MULTILINGUAL_V2,
                "language_code": "en",
                "seed": 7,
                "voice_settings": {
                    "stability": 0.4,
                    "speed": 1.0
                }
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "audio/mpeg")
                    .insert_header("request-id", "req-123")
                    .set_body_bytes(vec![1_u8, 2, 3, 4]),
            )
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider(&server);
        let model = provider.speech(models::ELEVEN_MULTILINGUAL_V2).unwrap();
        let request = SpeechRequest::new("hello world")
            .unwrap()
            .with_voice("voice_1")
            .unwrap()
            .with_format("mp3")
            .unwrap()
            .with_language("en")
            .unwrap()
            .with_speed(1.0)
            .unwrap();
        let provider_options = ElevenLabsSpeechOptions::new()
            .with_seed(7)
            .with_logging(false)
            .with_voice_settings(ElevenLabsVoiceSettings::new().with_stability(0.4));
        let call = CallOptions::default()
            .with_provider_options_for(&model, &provider_options)
            .unwrap();
        let response = model.synthesize(request, call).await.unwrap();

        assert_eq!(response.media_type, "audio/mpeg");
        assert_eq!(response.sample_rate_hz, Some(44_100));
        assert_eq!(response.metadata.request_id.as_deref(), Some("req-123"));
        assert_eq!(response.usage.audio_output_tokens, UsageValue::Unknown);
        assert!(response.warnings.is_empty());
        let audio = response.audio;
        let audio = tokio::spawn(async move { audio.to_vec() }).await.unwrap();
        assert_eq!(audio, vec![1, 2, 3, 4]);
    }

    #[tokio::test]
    async fn intrinsic_and_provider_limits_fail_before_the_wire() {
        assert!(SpeechRequest::new("  ").is_err());

        let server = MockServer::start().await;
        let provider = ElevenLabsProvider::builder(
            ElevenLabsProfile::local_explicit(server.uri()).unwrap(),
            ElevenLabsCredential::api_key("test-key"),
        )
        .with_speech_limits(SpeechLimits {
            max_text_bytes: None,
            max_text_chars: Some(4),
        })
        .build()
        .unwrap();
        let model = provider.speech(models::DEFAULT).unwrap();
        let error = model
            .synthesize(SpeechRequest::new("hello").unwrap(), CallOptions::default())
            .await
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::LimitExceeded);
        assert_eq!(
            error.detail(),
            Some(&ErrorDetail::LimitExceeded {
                resource: ResourceKind::SpeechTextCharacters,
                actual: 5,
                maximum: 4,
            })
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 0);
    }

    #[tokio::test]
    async fn cancellation_and_deadline_reach_transport_controls() {
        let model = ElevenLabsProvider::builder(
            ElevenLabsProfile::local_explicit("http://127.0.0.1:9").unwrap(),
            ElevenLabsCredential::api_key("test-key"),
        )
        .build()
        .unwrap()
        .speech(models::DEFAULT)
        .unwrap();
        let request = SpeechRequest::new("hello").unwrap();
        let cancellation = Cancellation::new();
        cancellation.cancel();

        let error = model
            .synthesize(
                request.clone(),
                CallOptions::default().with_cancellation(cancellation),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);

        let error = model
            .synthesize(
                request,
                CallOptions::default().with_deadline(Instant::now() - Duration::from_millis(1)),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Timeout);
    }

    #[tokio::test]
    async fn provider_errors_are_typed_and_raw_body_is_explicitly_sensitive() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path(format!(
                "/v1/text-to-speech/{}",
                models::DEFAULT_VOICE
            )))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("request-id", "req-rate-limited")
                    .insert_header("retry-after", "Wed, 21 Oct 2015 07:28:00 GMT")
                    .set_body_json(serde_json::json!({
                        "detail": {
                            "status": "too_many_concurrent_requests",
                            "message": "sensitive provider message"
                        }
                    })),
            )
            .expect(1)
            .mount(&server)
            .await;

        let model = provider(&server).speech(models::DEFAULT).unwrap();
        let error = model
            .synthesize(
                SpeechRequest::new("hello").unwrap(),
                CallOptions::default().without_retry(),
            )
            .await
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::RateLimited);
        let diagnostics = error.diagnostics().unwrap();
        assert_eq!(diagnostics.status(), Some(429));
        assert_eq!(
            diagnostics.provider_code(),
            Some("too_many_concurrent_requests")
        );
        assert_eq!(diagnostics.request_id(), Some("req-rate-limited"));
        assert_eq!(diagnostics.retry_after(), Some(std::time::Duration::ZERO));
        let (_, body) = error.sensitive_response().unwrap().expose();
        assert!(String::from_utf8_lossy(body).contains("sensitive provider message"));
        assert!(!format!("{error:?}").contains("sensitive provider message"));
    }

    #[tokio::test]
    async fn empty_success_audio_is_a_protocol_violation() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "audio/mpeg")
                    .set_body_bytes(Vec::<u8>::new()),
            )
            .expect(1)
            .mount(&server)
            .await;

        let error = provider(&server)
            .speech(models::DEFAULT)
            .unwrap()
            .synthesize(SpeechRequest::new("hello").unwrap(), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
    }

    #[tokio::test]
    async fn tts_adapter_rejects_known_non_tts_models_before_transport() {
        let server = MockServer::start().await;
        let provider = provider(&server);
        let request = SpeechRequest::new("hello").unwrap();
        for model_id in [
            models::MUSIC_V2_5,
            models::ELEVEN_TEXT_TO_SOUND_V3,
            models::SCRIBE_V2,
            models::SCRIBE_V3_LIVE,
        ] {
            let error = provider
                .speech(model_id)
                .unwrap()
                .synthesize(request.clone(), CallOptions::default())
                .await
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Unsupported, "{model_id}");
        }
        assert!(server.received_requests().await.unwrap().is_empty());

        let future = provider.speech("scribe_future_fixture").unwrap();
        assert!(
            future
                .plan(&request, &ElevenLabsSpeechOptions::new())
                .is_ok()
        );

        let instructions_err = provider
            .speech(models::DEFAULT)
            .unwrap()
            .synthesize(
                SpeechRequest::new("hello")
                    .unwrap()
                    .with_instructions("whisper")
                    .unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(instructions_err.kind(), ErrorKind::Unsupported);
    }
}
