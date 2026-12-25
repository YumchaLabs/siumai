//! Portable buffered text-to-speech over Deepgram Aura.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;
use siumai_core::{
    CallOptions, Error, ErrorKind, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation,
    PublicDiagnosticText, SpeechLimits, SpeechModel, SpeechRequest, SpeechResponse,
};
use siumai_transport::{
    ReplaySafety, RequestBuildError, RequestPlan, ResponseHeaders, TransportResponse,
};

use siumai_compat_core::http::{first_header_text, sensitive_response, status_diagnostics};
use siumai_compat_core::media::{
    MediaRuntime, accept_headers, buffered_speech_response, contextualize, execute, post_json,
    status_error_kind,
};

use super::models;
use super::options::DeepgramSpeechOptions;
use super::provider::merge_options;

const SPEAK_TARGET: &str = "v1/speak";
const MAX_TEXT_CHARACTERS: usize = 2_000;
const SENSITIVE_BODY_LIMIT: usize = 64 * 1024;

/// Lightweight buffered speech model over the Deepgram Aura API.
///
/// A request voice overrides the handle's model ID. The selected ID cannot be
/// a Deepgram transcription or Flux model because this adapter uses `/v1/speak`.
#[derive(Clone)]
pub struct DeepgramSpeechModel {
    pub(crate) runtime: Arc<MediaRuntime>,
    descriptor: ModelDescriptor,
}

impl DeepgramSpeechModel {
    pub(crate) fn new(runtime: Arc<MediaRuntime>, model: ModelId) -> Self {
        let descriptor = runtime.descriptor(model, ModelFamily::Speech);
        Self {
            runtime,
            descriptor,
        }
    }

    fn plan(
        &self,
        request: &SpeechRequest,
        options: DeepgramSpeechOptions,
    ) -> Result<PreparedSpeechRequest, Error> {
        if request.instructions().is_some() {
            return Err(Error::unsupported(
                "Deepgram Aura speech synthesis does not support free-form instructions",
            ));
        }
        if request.language().is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Deepgram Aura model IDs select the language; request language is not portable",
            ));
        }
        let model = request.voice().unwrap_or(self.model_id().as_str());
        if model.trim().is_empty() || model.len() > 128 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Deepgram speech voice/model identifier is invalid",
            ));
        }
        if models::is_flux(model) || models::is_prerecorded_transcription(model) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Deepgram transcription and Flux models are not callable through the Aura /v1/speak adapter",
            ));
        }
        let format = request.format().unwrap_or("mp3");
        let output = OutputFormat::parse(format)?;
        let mut query = url::form_urlencoded::Serializer::new(String::new());
        query.append_pair("model", model);
        query.append_pair("encoding", output.encoding);
        if let Some(container) = output.container {
            query.append_pair("container", container);
        }
        if let Some(sample_rate) = output.sample_rate.filter(|_| output.encoding != "opus") {
            query.append_pair("sample_rate", &sample_rate.to_string());
        }
        if let Some(bit_rate) = options.bit_rate {
            let accepted = match output.encoding {
                "mp3" => matches!(bit_rate, 32_000 | 48_000),
                "opus" => (4_000..=650_000).contains(&bit_rate),
                "aac" => (4_000..=192_000).contains(&bit_rate),
                _ => false,
            };
            if !accepted {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "Deepgram Aura bitrate is invalid for the selected encoding",
                ));
            }
            query.append_pair("bit_rate", &bit_rate.to_string());
        }
        if let Some(mip_opt_out) = options.mip_opt_out {
            query.append_pair("mip_opt_out", if mip_opt_out { "true" } else { "false" });
        }
        if let Some(speed) = request.speed() {
            if !(0.7..=1.5).contains(&speed) {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "Deepgram Aura speech speed must be between 0.7 and 1.5",
                ));
            }
            query.append_pair("speed", &speed.to_string());
        }
        let target = format!("{SPEAK_TARGET}?{}", query.finish());
        let headers = accept_headers("audio/*").map_err(request_build_error)?;
        let body = serde_json::json!({ "text": request.text() });
        let plan =
            post_json(&target, headers, &body, ReplaySafety::Never).map_err(request_build_error)?;
        Ok(PreparedSpeechRequest {
            plan,
            media_type: output.media_type,
            sample_rate_hz: output.sample_rate,
            model: model.to_string(),
            format: format.to_string(),
        })
    }
}

siumai_compat_core::media::impl_model_descriptor!(DeepgramSpeechModel);

#[async_trait]
impl SpeechModel for DeepgramSpeechModel {
    fn limits(&self) -> SpeechLimits {
        SpeechLimits {
            max_text_bytes: None,
            max_text_chars: Some(MAX_TEXT_CHARACTERS),
        }
    }

    async fn synthesize(
        &self,
        request: SpeechRequest,
        call: CallOptions,
    ) -> Result<SpeechResponse, Error> {
        let call = call.resolve_deadline().map_err(Error::from)?;
        let with_context =
            |error| contextualize(error, ModelOperation::SynthesizeSpeech, &self.descriptor);
        self.limits().validate(&request).map_err(with_context)?;
        let options = call
            .provider_options_for(self)
            .and_then(|selection| merge_options(serde_json::Map::new(), &selection, "Aura speech"))
            .map_err(|source| {
                with_context(
                    Error::new(ErrorKind::InvalidInput, "invalid Deepgram speech options")
                        .with_source(source),
                )
            })?;
        let prepared = self.plan(&request, options).map_err(with_context)?;
        let response = execute(&self.runtime.transport, prepared.plan, call, response_error)
            .await
            .map_err(with_context)?;
        let mut provider = BTreeMap::new();
        provider.insert("model".to_string(), Value::String(prepared.model));
        provider.insert("format".to_string(), Value::String(prepared.format));
        if let Some(characters) = response_header_u64(response.headers(), "dg-char-count") {
            provider.insert("input_characters".to_string(), Value::from(characters));
        }
        buffered_speech_response(
            response,
            self.model_id(),
            prepared.media_type,
            prepared.sample_rate_hz,
            response_request_id,
            provider,
        )
        .map_err(with_context)
    }
}

struct PreparedSpeechRequest {
    plan: RequestPlan,
    media_type: &'static str,
    sample_rate_hz: Option<u32>,
    model: String,
    format: String,
}

#[derive(Clone, Copy)]
struct OutputFormat {
    encoding: &'static str,
    container: Option<&'static str>,
    sample_rate: Option<u32>,
    media_type: &'static str,
}

impl OutputFormat {
    fn parse(value: &str) -> Result<Self, Error> {
        let normalized = value.trim().to_ascii_lowercase();
        let output = match normalized.as_str() {
            "mp3" => Self {
                encoding: "mp3",
                container: None,
                sample_rate: None,
                media_type: "audio/mpeg",
            },
            "wav" | "linear16" => Self {
                encoding: "linear16",
                container: Some("wav"),
                sample_rate: Some(24_000),
                media_type: "audio/wav",
            },
            "pcm" => Self {
                encoding: "linear16",
                container: Some("none"),
                sample_rate: Some(24_000),
                media_type: "audio/L16",
            },
            "mulaw" | "mu-law" => Self {
                encoding: "mulaw",
                container: Some("wav"),
                sample_rate: Some(8_000),
                media_type: "audio/basic",
            },
            "alaw" | "a-law" => Self {
                encoding: "alaw",
                container: Some("wav"),
                sample_rate: Some(8_000),
                media_type: "audio/basic",
            },
            "opus" | "ogg" => Self {
                encoding: "opus",
                container: Some("ogg"),
                sample_rate: Some(48_000),
                media_type: "audio/ogg",
            },
            "flac" => Self {
                encoding: "flac",
                container: None,
                sample_rate: None,
                media_type: "audio/flac",
            },
            "aac" => Self {
                encoding: "aac",
                container: None,
                sample_rate: None,
                media_type: "audio/aac",
            },
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "Deepgram speech format is not supported by the portable adapter",
                ));
            }
        };
        Ok(output)
    }
}

fn response_request_id(headers: &ResponseHeaders) -> Option<String> {
    first_header_text(headers, &["dg-request-id", "x-dg-request-id"]).map(str::to_owned)
}

fn response_header_u64(headers: &ResponseHeaders, name: &'static str) -> Option<u64> {
    headers
        .get(&http::header::HeaderName::from_static(name))
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse().ok())
}

fn response_error(response: TransportResponse) -> Error {
    let (status, headers, body) = response.into_parts();
    let mut diagnostics = status_diagnostics(status, &headers);
    if let Some(request_id) =
        response_request_id(&headers).and_then(|value| PublicDiagnosticText::new(value).ok())
    {
        diagnostics = diagnostics.with_request_id(request_id);
    }
    Error::new(status_error_kind(status), "Deepgram speech request failed")
        .with_diagnostics(diagnostics)
        .with_sensitive_response(sensitive_response(&headers, &body, SENSITIVE_BODY_LIMIT))
}

fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Deepgram speech request violates the transport contract",
    )
    .with_source(source)
}

#[cfg(test)]
mod tests {
    use crate::request_target;
    use siumai_core::{SpeechRequest, UsageValue};
    use siumai_transport::EndpointConfig;
    use wiremock::matchers::{body_json, header, method};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::deepgram::{DeepgramCredential, DeepgramProvider};

    #[tokio::test]
    async fn synthesizes_buffered_aura_audio_with_unknown_usage() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1/speak?model=aura-2-thalia-en&encoding=mp3&bit_rate=48000&mip_opt_out=true&speed=1.2"))
            .and(header("accept", "audio/*"))
            .and(body_json(serde_json::json!({ "text": "hello" })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "audio/mpeg")
                    .insert_header("dg-request-id", "request-1")
                    .insert_header("dg-char-count", "5")
                    .set_body_bytes([b'I', b'D', b'3', 4]),
            )
            .expect(1)
            .mount(&server)
            .await;
        let provider = DeepgramProvider::builder(DeepgramCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit(server.uri()).unwrap())
            .build()
            .unwrap();
        let model = provider.default_speech_model().unwrap();
        let options = DeepgramSpeechOptions::new()
            .with_bit_rate(48_000)
            .with_mip_opt_out(true);
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let response = model
            .synthesize(
                SpeechRequest::new("hello")
                    .unwrap()
                    .with_speed(1.2)
                    .unwrap(),
                call,
            )
            .await
            .unwrap();

        server.verify().await;
        assert_eq!(response.media_type, "audio/mpeg");
        assert_eq!(response.audio.as_ref(), [b'I', b'D', b'3', 4]);
        assert_eq!(response.metadata.request_id.as_deref(), Some("request-1"));
        assert_eq!(
            response.provider.get("input_characters"),
            Some(&Value::from(5_u64))
        );
        assert_eq!(response.usage.input_tokens, UsageValue::Unknown);
        assert_eq!(response.usage.output_tokens, UsageValue::Unknown);
    }

    #[test]
    fn speech_debug_does_not_expose_transport_or_credentials() {
        let provider = DeepgramProvider::builder(DeepgramCredential::api_key("secret-key"))
            .build()
            .unwrap();
        let debug = format!("{:?}", provider.default_speech_model().unwrap());
        assert!(!debug.contains("secret-key"));
    }

    #[tokio::test]
    async fn aura_adapter_rejects_wrong_endpoint_models_and_voice_overrides_before_transport() {
        let server = wiremock::MockServer::start().await;
        let provider = DeepgramProvider::builder(DeepgramCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit(server.uri()).unwrap())
            .build()
            .unwrap();
        let aura = provider.default_speech_model().unwrap();
        let request = SpeechRequest::new("hello").unwrap();

        for model_id in [
            models::realtime::FLUX_GENERAL_EN,
            "flux-fixture-voice",
            models::transcription::NOVA_3,
            "base-general",
        ] {
            let error = provider
                .speech(model_id)
                .unwrap()
                .synthesize(request.clone(), CallOptions::default())
                .await
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Unsupported, "{model_id}");

            let error = aura
                .synthesize(
                    request.clone().with_voice(model_id).unwrap(),
                    CallOptions::default(),
                )
                .await
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Unsupported, "{model_id}");
        }
        assert!(server.received_requests().await.unwrap().is_empty());

        let future = provider.speech("future-voice").unwrap();
        assert!(future.plan(&request, DeepgramSpeechOptions::new()).is_ok());
        assert!(
            aura.plan(
                &request.with_voice("aura-2-fixture-voice").unwrap(),
                DeepgramSpeechOptions::new(),
            )
            .is_ok()
        );

        let instructions_err = aura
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
