use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use http::Method;
use http::header::{ACCEPT, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use siumai_core::{
    CallOptions, Error, ErrorContext, ErrorKind, Model, ModelDescriptor, ModelFamily, ModelId,
    ModelOperation, ProviderOptionError, ProviderOptionSelection, ProviderOptions, SpeechLimits,
    SpeechModel, SpeechRequest, SpeechResponse, TypedProviderOptions,
};
use siumai_protocol_gemini::interactions::{
    InteractionSpeechConfig, InteractionSpeechFormat, V1BETA_SPEECH_TARGET, decode_speech_response,
    encode_speech_request, encode_speech_turn_request,
};
use siumai_transport::{
    ReplaySafety, RequestBody, RequestBuildError, RequestHeaders, RequestPlan, RequestTarget,
};

use crate::http::{response_error, response_request_id};
use crate::provider::ProviderRuntime;

/// Deprecated Gemini Flash TTS preview. Earliest shutdown is 2026-12-18.
pub const GEMINI_3_1_FLASH_TTS_PREVIEW: &str = "gemini-3.1-flash-tts-preview";
/// Deprecated Gemini 2.5 Flash TTS preview. Earliest shutdown is 2026-12-18.
pub const GEMINI_2_5_FLASH_PREVIEW_TTS: &str = "gemini-2.5-flash-preview-tts";
/// Deprecated Gemini 2.5 Pro TTS preview. Earliest shutdown is 2026-12-18.
pub const GEMINI_2_5_PRO_PREVIEW_TTS: &str = "gemini-2.5-pro-preview-tts";
/// Current flagship Gemini Interactions speech model.
pub const GEMINI_3_8_FLASH_TTS: &str = "gemini-3.8-flash-tts";
/// Current Gemini Interactions speech model for higher-throughput use.
pub const GEMINI_3_8_FLASH_LITE_TTS: &str = "gemini-3.8-flash-lite-tts";
/// Provider API mode used by the current Interactions TTS slice.
pub const GEMINI_SPEECH_API_MODE_ID: &str = "interactions-speech";

/// Provider-owned defaults for Gemini's current single-speaker Interactions TTS slice.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GeminiSpeechOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
}

impl fmt::Debug for GeminiSpeechOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiSpeechOptions")
            .field("voice_configured", &self.voice.is_some())
            .finish()
    }
}

impl GeminiSpeechOptions {
    pub const fn new() -> Self {
        Self { voice: None }
    }

    pub fn with_voice(mut self, voice: impl Into<String>) -> Result<Self, Error> {
        let voice = voice.into();
        validate_voice(&voice)?;
        self.voice = Some(voice);
        Ok(self)
    }
}

impl TypedProviderOptions for GeminiSpeechOptions {
    const NAMESPACE: &'static str = "google";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Speech;
    const API_MODE: Option<&'static str> = Some(GEMINI_SPEECH_API_MODE_ID);
}

/// A sustained delivery instruction for one Gemini 3.8 TTS turn.
#[derive(Clone, PartialEq, Eq, Serialize)]
pub struct GeminiSpeechStyle {
    style: String,
}

impl GeminiSpeechStyle {
    pub fn new(style: impl Into<String>) -> Result<Self, ProviderOptionError> {
        let value = Self {
            style: style.into(),
        };
        value.validate()?;
        Ok(value)
    }
}

impl fmt::Debug for GeminiSpeechStyle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiSpeechStyle")
            .finish_non_exhaustive()
    }
}

impl TypedProviderOptions for GeminiSpeechStyle {
    const NAMESPACE: &'static str = "google";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Speech;
    const API_MODE: Option<&'static str> = Some(GEMINI_SPEECH_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self.style.trim().is_empty() || self.style.len() > 4096 || self.style.contains('\0') {
            return Err(ProviderOptionError::Rejected {
                path: "style".into(),
                reason: "expected a nonempty speech style of at most 4096 bytes".into(),
            });
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpeechCallOptions {
    voice: Option<String>,
    style: Option<String>,
}

/// Portable buffered speech adapter over Gemini's current Interactions TTS API.
#[derive(Clone)]
pub struct GeminiSpeechModel {
    runtime: Arc<ProviderRuntime>,
    descriptor: ModelDescriptor,
}

impl GeminiSpeechModel {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.speech_scope.clone(),
            model,
            ModelFamily::Speech,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }

    fn options(&self, call: &CallOptions) -> Result<SpeechCallOptions, Error> {
        let selection = call.provider_options_for(self).map_err(option_error)?;
        merge_options(&self.runtime.speech_defaults, &selection).map_err(option_error)
    }

    fn plan(
        &self,
        request: &SpeechRequest,
        options: &SpeechCallOptions,
    ) -> Result<(RequestPlan, Option<InteractionSpeechFormat>), Error> {
        if request.speed().is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Gemini Interactions TTS does not expose a numeric speech-speed control",
            ));
        }
        if request.language().is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Gemini Interactions TTS detects language from the input and has no portable language override",
            ));
        }
        let voice = request
            .voice()
            .or(options.voice.as_deref())
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "Gemini Interactions TTS requires an explicit voice",
                )
            })?;
        let mut config = InteractionSpeechConfig::new(voice)?;
        let style = match (request.instructions(), options.style.as_deref()) {
            (Some(instructions), Some(style)) if instructions != style => {
                return Err(Error::invalid_input(
                    "Gemini speech instructions conflict with typed GeminiSpeechStyle",
                ));
            }
            (Some(instructions), _) => Some(instructions),
            (None, Some(style)) => Some(style),
            (None, None) => None,
        };
        if let Some(style) = style {
            config = config.with_style(style)?;
        }
        let (body, format) = match self.model_id().as_str() {
            GEMINI_3_8_FLASH_TTS | GEMINI_3_8_FLASH_LITE_TTS => {
                let format = match request.format().map(str::to_ascii_lowercase).as_deref() {
                    None => None,
                    Some("wav" | "audio/wav") => Some(InteractionSpeechFormat::Wav),
                    Some("pcm" | "audio/pcm" | "audio/l16") => Some(InteractionSpeechFormat::Pcm),
                    _ => {
                        return Err(Error::unsupported(
                            "Gemini 3.8 TTS supports WAV and PCM in buffered SpeechModel",
                        ));
                    }
                };
                (
                    encode_speech_turn_request(self.model_id(), request.text(), &config, format)?,
                    format,
                )
            }
            _ => {
                if request.format().is_some() {
                    return Err(Error::unsupported(
                        "this Gemini TTS contract only accepts its default audio output",
                    ));
                }
                (
                    encode_speech_request(self.model_id(), request.text(), &config)?,
                    None,
                )
            }
        };
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
            .map_err(request_build_error)?;
        let plan = RequestPlan::new(
            Method::POST,
            RequestTarget::new(V1BETA_SPEECH_TARGET).map_err(request_build_error)?,
        )
        .with_headers(headers)
        .with_body(RequestBody::json(&body).map_err(request_build_error)?)
        .with_replay_safety(ReplaySafety::Never)
        .map_err(request_build_error)?;
        Ok((plan, format))
    }

    fn contextualize(&self, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: Some(ModelOperation::SynthesizeSpeech),
            provider: Some(self.provider_id().clone()),
            route: None,
            model: Some(self.model_id().clone()),
        })
    }
}

impl fmt::Debug for GeminiSpeechModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiSpeechModel")
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl Model for GeminiSpeechModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl SpeechModel for GeminiSpeechModel {
    fn limits(&self) -> SpeechLimits {
        SpeechLimits::default()
    }

    async fn synthesize(
        &self,
        request: SpeechRequest,
        options: CallOptions,
    ) -> Result<SpeechResponse, Error> {
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(error))?;
        let provider_options = self.options(&options)?;
        let (plan, format) = self
            .plan(&request, &provider_options)
            .map_err(|error| self.contextualize(error))?;
        let response = self
            .runtime
            .transport
            .execute(plan, options)
            .await
            .map_err(|error| self.contextualize(error))?;
        if !response.status().is_success() {
            return Err(self.contextualize(response_error(
                response,
                "Gemini rejected the Interactions speech request",
            )));
        }
        let (_, headers, body) = response.into_parts();
        let mut response = decode_speech_response(&body, self.descriptor.scope(), self.model_id())
            .map_err(|error| self.contextualize(error))?;
        if let Some(format) = format {
            let expected = match format {
                InteractionSpeechFormat::Wav => "audio/wav",
                InteractionSpeechFormat::Pcm => "audio/pcm",
                _ => {
                    return Err(
                        self.contextualize(Error::unsupported("unknown Gemini speech format"))
                    );
                }
            };
            let actual = response
                .media_type
                .split(';')
                .next()
                .unwrap_or_default()
                .trim();
            if !actual.eq_ignore_ascii_case(expected) {
                return Err(self.contextualize(Error::protocol_violation(
                    "Gemini returned a different audio format than requested",
                )));
            }
        }
        response.metadata.request_id = response_request_id(&headers);
        Ok(response)
    }
}

fn merge_options(
    defaults: &GeminiSpeechOptions,
    selection: &ProviderOptionSelection<'_>,
) -> Result<SpeechCallOptions, ProviderOptionError> {
    let mut merged = serde_json::to_value(defaults)
        .map_err(|error| ProviderOptionError::Serialization(error.to_string()))?
        .as_object()
        .cloned()
        .unwrap_or_else(Map::new);
    for options in selection.typed() {
        decode_options(options)?;
        merged.extend(options.value().clone());
    }
    if selection.raw_override().is_some() {
        return Err(ProviderOptionError::Rejected {
            path: "$".to_string(),
            reason: "Gemini Interactions speech only accepts typed provider options".to_string(),
        });
    }
    decode_options_value(merged)
}

fn decode_options(options: &ProviderOptions) -> Result<SpeechCallOptions, ProviderOptionError> {
    decode_options_value(options.value().clone())
}

fn decode_options_value(
    options: Map<String, Value>,
) -> Result<SpeechCallOptions, ProviderOptionError> {
    let output =
        serde_json::from_value::<SpeechCallOptions>(Value::Object(options)).map_err(|_| {
            ProviderOptionError::Rejected {
                path: "google".into(),
                reason: "options do not match the Gemini Interactions speech schema".into(),
            }
        })?;
    if let Some(voice) = &output.voice {
        validate_voice(voice).map_err(|error| ProviderOptionError::Rejected {
            path: "voice".to_string(),
            reason: error.to_string(),
        })?;
    }
    Ok(output)
}

fn validate_voice(voice: &str) -> Result<(), Error> {
    if voice.trim().is_empty()
        || voice.len() > 256
        || voice.chars().any(|character| character.is_control())
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Gemini speech voice is invalid",
        ));
    }
    Ok(())
}

fn option_error(source: ProviderOptionError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "provider options are invalid for Gemini Interactions speech",
    )
    .with_source(source)
}

fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Gemini speech request violates the transport contract",
    )
    .with_source(source)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request_target;
    use serde_json::json;
    use siumai_core::{ReplayDomain, ReplayDomainId};
    use siumai_transport::EndpointConfig;
    use wiremock::matchers::{body_json, header, method};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn options_require_a_bounded_voice() {
        assert!(GeminiSpeechOptions::new().with_voice("Kore").is_ok());
        assert!(GeminiSpeechOptions::new().with_voice("\n").is_err());
    }

    #[test]
    fn speech_options_debug_redacts_the_voice() {
        let options = GeminiSpeechOptions::new()
            .with_voice("voicekey_secret_marker")
            .unwrap();
        let debug = format!("{options:?}");
        assert!(debug.contains("voice_configured: true"));
        assert!(!debug.contains("voicekey_secret_marker"));
    }

    #[tokio::test]
    async fn current_speech_uses_turn_metadata_and_preserves_default_wav() {
        use crate::{GeminiCredential, GeminiProvider};
        use base64::Engine as _;

        let server = MockServer::start().await;
        let wav = b"RIFF\x26\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\xc0\x5d\0\0\x80\xbb\0\0\x02\0\x10\0data\x02\0\0\0\0\0";
        let wav_response = json!({"id":"fixture-tts", "status":"completed", "steps":[
            {"type":"model_output", "content":[{"type":"audio", "mime_type":"audio/wav",
                "data":base64::engine::general_purpose::STANDARD.encode(wav)}]}
        ]})
        .to_string();
        Mock::given(method("POST"))
            .and(request_target("/v1beta/interactions"))
            .and(header("x-goog-api-key", "fixture"))
            .and(body_json(json!({
                "model": GEMINI_3_8_FLASH_TTS,
                "store": false,
                "input": [{"type":"user_input", "content":[{
                    "type":"text", "text":"Hello", "annotations":[
                        {"type":"speech_metadata", "style":"Cheerful fixture"}
                    ]
                }]}],
                "response_format": {"type":"audio"},
                "generation_config":{"speech_config":[{"voice":"Kore"}]}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(wav_response.clone()))
            .expect(1)
            .mount(&server)
            .await;
        let provider = GeminiProvider::builder(GeminiCredential::api_key("fixture"))
            .with_endpoint(EndpointConfig::local_explicit(server.uri()).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("tts-fixture").unwrap(),
            ))
            .with_speech_defaults(GeminiSpeechOptions::new().with_voice("Kore").unwrap())
            .build()
            .unwrap();
        let model = provider.speech(GEMINI_3_8_FLASH_TTS).unwrap();
        let style = GeminiSpeechStyle::new("Cheerful fixture").unwrap();
        assert!(!format!("{style:?}").contains("Cheerful"));
        let options = CallOptions::default()
            .with_provider_options_for(&model, &style)
            .unwrap();
        let request = SpeechRequest::new("Hello").unwrap();
        let response = model.synthesize(request.clone(), options).await.unwrap();
        assert_eq!(response.media_type, "audio/wav");
        assert_eq!(response.audio.as_ref(), wav);
        assert_eq!(response.sample_rate_hz, Some(24_000));
        server.verify().await;

        let request = request.with_format("pcm").unwrap();
        let lite = provider.speech(GEMINI_3_8_FLASH_LITE_TTS).unwrap();
        let options = lite.options(&CallOptions::default()).unwrap();
        let (plan, _) = lite.plan(&request, &options).unwrap();
        let RequestBody::Bytes { data, .. } = plan.body() else {
            panic!("expected JSON body")
        };
        let wire: Value = serde_json::from_slice(data).unwrap();
        assert_eq!(
            wire["response_format"],
            json!({"type":"audio", "mime_type":"audio/l16"})
        );
        assert_eq!(wire["store"], false);
        let mismatch = Mock::given(method("POST"))
            .and(request_target("/v1beta/interactions"))
            .and(body_json(&wire))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(wav_response))
            .expect(1)
            .mount_as_scoped(&server)
            .await;
        assert_eq!(
            lite.synthesize(request.clone(), CallOptions::default())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::ProtocolViolation
        );
        drop(mismatch);

        Mock::given(method("POST"))
            .and(request_target("/v1beta/interactions"))
            .and(body_json(wire))
            .respond_with(
                ResponseTemplate::new(200).set_body_bytes(
                    json!({"status":"completed", "steps":[{"type":"model_output", "content":[
                        {"type":"audio", "mime_type":"Audio/L16; rate=24000", "data":"AAECAw=="}
                    ]}]})
                    .to_string(),
                ),
            )
            .expect(1)
            .mount(&server)
            .await;
        let response = lite
            .synthesize(request.clone(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.media_type, "audio/pcm");
        assert_eq!(response.audio.as_ref(), &[0, 1, 2, 3]);
        server.verify().await;
        let preview = provider.speech(GEMINI_3_1_FLASH_TTS_PREVIEW).unwrap();
        assert_eq!(
            preview.plan(&request, &options).unwrap_err().kind(),
            ErrorKind::Unsupported
        );

        // Portable SpeechRequest::instructions maps to Interactions speech style.
        let instructed = SpeechRequest::new("Speak gently")
            .unwrap()
            .with_voice("Kore")
            .unwrap()
            .with_instructions("Warm and calm")
            .unwrap();
        let (plan, _) = lite
            .plan(
                &instructed,
                &SpeechCallOptions {
                    voice: None,
                    style: None,
                },
            )
            .unwrap();
        let RequestBody::Bytes { data, .. } = plan.body() else {
            panic!("expected JSON body")
        };
        let wire: Value = serde_json::from_slice(data).unwrap();
        assert_eq!(
            wire["input"][0]["content"][0]["annotations"][0],
            json!({"type": "speech_metadata", "style": "Warm and calm"})
        );
        // Conflicting instructions and GeminiSpeechStyle must fail locally.
        assert_eq!(
            lite.plan(
                &instructed,
                &SpeechCallOptions {
                    voice: None,
                    style: Some("Energetic".to_string()),
                },
            )
            .unwrap_err()
            .kind(),
            ErrorKind::InvalidInput
        );
    }
}
