//! Portable xAI image, speech, and final transcription adapters.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use siumai_core::{
    CallOptions, Error, ErrorKind, ImageArtifact, ImageLimits, ImageModel, ImageRequest,
    ImageResponse, MediaData, Model, ModelDescriptor, ModelFamily, ModelId, ModelLookupError,
    ModelOperation, ResponseMetadata, SpeechLimits, SpeechModel, SpeechRequest, SpeechResponse,
    TranscriptSegment, TranscriptionLimits, TranscriptionModel, TranscriptionRequest,
    TranscriptionResponse, Usage,
};
use siumai_transport::{
    ReplaySafety, RequestBuildError, RequestHeaders, RequestPlan, TransportResponse,
};

use super::models;
use crate::internal::media::{decode_base64, validate_text};
use siumai_compat_core::http::decode_json;
use siumai_compat_core::media::{
    MediaRuntime, accept_headers, audio_file_part, buffered_speech_response, contextualize,
    execute, extended_status_error_kind, multipart_text, post_json, post_multipart,
    response_request_id, status_response_error,
};

pub const IMAGE_PROTOCOL_ID: &str = "xai-images";
pub const IMAGE_API_MODE_ID: &str = "image-generations";
pub const IMAGE_SOURCE: &str =
    "https://docs.grok.com/developers/model-capabilities/images/generation";
pub const SPEECH_PROTOCOL_ID: &str = "xai-tts";
pub const SPEECH_API_MODE_ID: &str = "tts";
pub const SPEECH_SOURCE: &str =
    "https://docs.grok.com/developers/model-capabilities/audio/text-to-speech";
pub const TRANSCRIPTION_PROTOCOL_ID: &str = "xai-stt";
pub const TRANSCRIPTION_API_MODE_ID: &str = "stt";
pub const TRANSCRIPTION_SOURCE: &str =
    "https://docs.grok.com/developers/model-capabilities/audio/speech-to-text";
pub const MEDIA_VERIFIED_ON: &str = "2026-12-07";

const IMAGE_TARGET: &str = "images/generations";
const SPEECH_TARGET: &str = "tts";
const TRANSCRIPTION_TARGET: &str = "stt";
const MAX_IMAGES_PER_CALL: u32 = 10;
const MAX_SPEECH_TEXT_CHARACTERS: usize = 15_000;
const MIN_SPEECH_SPEED: f32 = 0.7;
const MAX_SPEECH_SPEED: f32 = 1.5;
const REQUEST_ERROR: &str = "xAI media request violates the transport contract";

/// Lightweight text-to-image model over xAI Images.
#[derive(Clone)]
pub struct XaiImageModel {
    pub(crate) runtime: Arc<MediaRuntime>,
    descriptor: ModelDescriptor,
}

impl XaiImageModel {
    pub(crate) fn new(runtime: Arc<MediaRuntime>, model: ModelId) -> Self {
        let descriptor = runtime.descriptor(model, ModelFamily::Image);
        Self {
            runtime,
            descriptor,
        }
    }

    fn plan(&self, request: &ImageRequest) -> Result<RequestPlan, Error> {
        if request.size().is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "xAI Images exposes aspect ratio rather than exact portable dimensions",
            ));
        }
        if request.format().is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "xAI Images does not expose portable output-format selection",
            ));
        }
        if request.seed().is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "xAI Images does not support seed",
            ));
        }
        let mut body = serde_json::Map::from_iter([
            (
                "model".to_string(),
                Value::String(self.model_id().as_str().to_string()),
            ),
            (
                "prompt".to_string(),
                Value::String(request.prompt().to_string()),
            ),
            ("n".to_string(), Value::from(request.count())),
            (
                "response_format".to_string(),
                Value::String("url".to_string()),
            ),
        ]);
        if let Some(aspect_ratio) = request.aspect_ratio() {
            validate_text(aspect_ratio, 32, "xAI image aspect ratio is invalid")?;
            body.insert(
                "aspect_ratio".to_string(),
                Value::String(aspect_ratio.to_string()),
            );
        }
        post_json(
            IMAGE_TARGET,
            RequestHeaders::new(),
            &Value::Object(body),
            ReplaySafety::Never,
        )
        .map_err(request_build_error)
    }
}

siumai_compat_core::media::impl_model_descriptor!(XaiImageModel);

#[async_trait]
impl ImageModel for XaiImageModel {
    fn limits(&self) -> ImageLimits {
        ImageLimits {
            max_outputs_per_call: Some(MAX_IMAGES_PER_CALL),
        }
    }

    async fn generate_image(
        &self,
        request: ImageRequest,
        call: CallOptions,
    ) -> Result<ImageResponse, Error> {
        let call = call.resolve_deadline().map_err(Error::from)?;
        let context = |error| contextualize(error, ModelOperation::GenerateImage, &self.descriptor);
        self.limits().validate(&request).map_err(context)?;
        let plan = self.plan(&request).map_err(context)?;
        let response = execute(&self.runtime.transport, plan, call, |response| {
            status_response_error(
                response,
                "xAI image request failed",
                extended_status_error_kind,
            )
        })
        .await
        .map_err(context)?;
        let decoded =
            decode_image_response(self.model_id(), response, request.count()).map_err(context)?;
        decoded.validate(&request).map_err(context)?;
        Ok(decoded)
    }
}

/// Lightweight buffered speech model over xAI TTS.
#[derive(Clone)]
pub struct XaiSpeechModel {
    pub(crate) runtime: Arc<MediaRuntime>,
    descriptor: ModelDescriptor,
}

impl XaiSpeechModel {
    pub(crate) fn new(
        runtime: Arc<MediaRuntime>,
        model: ModelId,
    ) -> Result<Self, ModelLookupError> {
        let descriptor = runtime.descriptor(model, ModelFamily::Speech);
        require_fixed_handle(
            &descriptor,
            models::speech::TTS,
            ModelOperation::SynthesizeSpeech,
        )?;
        Ok(Self {
            runtime,
            descriptor,
        })
    }

    fn plan(&self, request: &SpeechRequest) -> Result<(RequestPlan, SpeechFormat), Error> {
        if request.instructions().is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "xAI TTS does not support portable speech synthesis instructions",
            ));
        }
        let format = SpeechFormat::parse(request.format())?;
        let voice = request.voice().unwrap_or("eve");
        validate_text(voice, 128, "xAI speech voice is invalid")?;
        let language = request.language().unwrap_or("auto");
        validate_text(language, 64, "xAI speech language is invalid")?;
        let mut body = serde_json::Map::from_iter([
            (
                "text".to_string(),
                Value::String(request.text().to_string()),
            ),
            ("voice_id".to_string(), Value::String(voice.to_string())),
            ("language".to_string(), Value::String(language.to_string())),
            (
                "output_format".to_string(),
                serde_json::json!({"codec": format.codec()}),
            ),
        ]);
        if let Some(speed) = request.speed() {
            if !(MIN_SPEECH_SPEED..=MAX_SPEECH_SPEED).contains(&speed) {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "xAI speech speed must be between 0.7 and 1.5",
                ));
            }
            body.insert("speed".to_string(), Value::from(speed));
        }
        let headers = accept_headers("audio/*").map_err(request_build_error)?;
        let plan = post_json(
            SPEECH_TARGET,
            headers,
            &Value::Object(body),
            ReplaySafety::Never,
        )
        .map_err(request_build_error)?;
        Ok((plan, format))
    }
}

siumai_compat_core::media::impl_model_descriptor!(XaiSpeechModel);

#[async_trait]
impl SpeechModel for XaiSpeechModel {
    fn limits(&self) -> SpeechLimits {
        SpeechLimits {
            max_text_bytes: None,
            max_text_chars: Some(MAX_SPEECH_TEXT_CHARACTERS),
        }
    }

    async fn synthesize(
        &self,
        request: SpeechRequest,
        call: CallOptions,
    ) -> Result<SpeechResponse, Error> {
        let call = call.resolve_deadline().map_err(Error::from)?;
        let context =
            |error| contextualize(error, ModelOperation::SynthesizeSpeech, &self.descriptor);
        self.limits().validate(&request).map_err(context)?;
        let voice = request.voice().unwrap_or("eve").to_string();
        let (plan, format) = self.plan(&request).map_err(context)?;
        let response = execute(&self.runtime.transport, plan, call, |response| {
            status_response_error(
                response,
                "xAI speech request failed",
                extended_status_error_kind,
            )
        })
        .await
        .map_err(context)?;
        let mut provider = BTreeMap::new();
        provider.insert("voice".to_string(), Value::String(voice));
        provider.insert(
            "codec".to_string(),
            Value::String(format.codec().to_string()),
        );
        buffered_speech_response(
            response,
            self.model_id(),
            format.media_type(),
            None,
            response_request_id,
            provider,
        )
        .map_err(context)
    }
}

/// Lightweight final-result transcription model over xAI STT.
#[derive(Clone)]
pub struct XaiTranscriptionModel {
    pub(crate) runtime: Arc<MediaRuntime>,
    descriptor: ModelDescriptor,
}

impl XaiTranscriptionModel {
    pub(crate) fn new(runtime: Arc<MediaRuntime>, model: ModelId) -> Self {
        let descriptor = runtime.descriptor(model, ModelFamily::Transcription);
        Self {
            runtime,
            descriptor,
        }
    }

    fn plan(&self, request: &TranscriptionRequest) -> Result<RequestPlan, Error> {
        if request.prompt().is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "xAI STT does not expose portable transcription prompts",
            ));
        }
        let mut parts = Vec::new();
        if self.model_id().as_str() != models::transcription::STT {
            parts.push(multipart_text(
                "model",
                self.model_id().as_str(),
                REQUEST_ERROR,
            )?);
        }
        if let Some(language) = request.language() {
            validate_text(language, 64, "xAI transcription language is invalid")?;
            parts.push(multipart_text("language", language, REQUEST_ERROR)?);
        }
        parts.push(audio_file_part(
            request,
            "xAI transcription media type is not a valid multipart content type",
            REQUEST_ERROR,
        )?);
        let headers = accept_headers("application/json").map_err(request_build_error)?;
        post_multipart(TRANSCRIPTION_TARGET, headers, parts).map_err(request_build_error)
    }
}

siumai_compat_core::media::impl_model_descriptor!(XaiTranscriptionModel);

#[async_trait]
impl TranscriptionModel for XaiTranscriptionModel {
    fn limits(&self) -> TranscriptionLimits {
        siumai_compat_core::media::transcription_limits(&self.runtime.transport)
    }

    async fn transcribe(
        &self,
        request: TranscriptionRequest,
        call: CallOptions,
    ) -> Result<TranscriptionResponse, Error> {
        let call = call.resolve_deadline().map_err(Error::from)?;
        let context = |error| contextualize(error, ModelOperation::Transcribe, &self.descriptor);
        self.limits().validate(&request).map_err(context)?;
        let plan = self.plan(&request).map_err(context)?;
        let response = execute(&self.runtime.transport, plan, call, |response| {
            status_response_error(
                response,
                "xAI transcription request failed",
                extended_status_error_kind,
            )
        })
        .await
        .map_err(context)?;
        decode_transcription_response(self.model_id(), response).map_err(context)
    }
}

fn require_fixed_handle(
    descriptor: &ModelDescriptor,
    expected: &'static str,
    operation: ModelOperation,
) -> Result<(), ModelLookupError> {
    if descriptor.model().as_str() != expected {
        return Err(ModelLookupError::Construction {
            source: contextualize(
                Error::new(
                    ErrorKind::Unsupported,
                    "xAI's model-less media endpoint requires its canonical Siumai handle",
                ),
                operation,
                descriptor,
            ),
        });
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct ImageResponseWire {
    data: Vec<ImageItemWire>,
    #[serde(default)]
    usage: Option<ImageUsageWire>,
}

#[derive(Debug, Deserialize)]
struct ImageItemWire {
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    b64_json: Option<String>,
    #[serde(default)]
    revised_prompt: Option<String>,
    #[serde(default)]
    mime_type: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ImageUsageWire {
    #[serde(default)]
    cost_in_usd_ticks: Option<u64>,
}

fn decode_image_response(
    model: &ModelId,
    response: TransportResponse,
    expected: u32,
) -> Result<ImageResponse, Error> {
    let attempts = response.attempts();
    let (_, headers, body) = response.into_parts();
    let wire: ImageResponseWire = decode_json(&body, "xAI returned malformed image JSON")?;
    let images = wire
        .data
        .into_iter()
        .map(|item| {
            let media_type = item
                .mime_type
                .filter(|value| !value.trim().is_empty())
                .ok_or_else(|| {
                    Error::protocol_violation("xAI image response omitted the MIME type")
                })?;
            let data = match (item.url, item.b64_json) {
                (Some(url), _) if !url.trim().is_empty() => MediaData::Url(url),
                (_, Some(encoded)) => MediaData::Bytes(decode_base64(
                    &encoded,
                    "xAI image response contains invalid base64",
                )?),
                _ => {
                    return Err(Error::protocol_violation(
                        "xAI image response omitted both URL and base64 data",
                    ));
                }
            };
            Ok(ImageArtifact {
                media_type,
                data,
                revised_prompt: item.revised_prompt,
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    if images.len() != usize::try_from(expected).unwrap_or(usize::MAX) {
        return Err(Error::protocol_violation(
            "xAI image response count does not match the request",
        ));
    }
    let mut provider = BTreeMap::new();
    provider.insert("transport_attempts".to_string(), Value::from(attempts));
    if let Some(cost) = wire.usage.and_then(|usage| usage.cost_in_usd_ticks) {
        provider.insert("cost_in_usd_ticks".to_string(), Value::from(cost));
    }
    Ok(ImageResponse {
        images,
        metadata: ResponseMetadata {
            response_id: None,
            request_id: response_request_id(&headers),
            model: Some(model.clone()),
        },
        usage: Usage::default(),
        warnings: Vec::new(),
        provider,
    })
}

#[derive(Debug, Deserialize)]
struct TranscriptionResponseWire {
    text: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    duration: Option<f64>,
    #[serde(default)]
    words: Vec<TranscriptionWordWire>,
}

#[derive(Debug, Deserialize)]
struct TranscriptionWordWire {
    text: String,
    start: f64,
    end: f64,
}

fn decode_transcription_response(
    model: &ModelId,
    response: TransportResponse,
) -> Result<TranscriptionResponse, Error> {
    let attempts = response.attempts();
    let (_, headers, body) = response.into_parts();
    let wire: TranscriptionResponseWire =
        decode_json(&body, "xAI returned malformed transcription JSON")?;
    let segments = wire
        .words
        .into_iter()
        .map(|word| TranscriptSegment {
            start_seconds: word.start,
            end_seconds: word.end,
            text: word.text,
            confidence: None,
        })
        .collect();
    let mut provider = BTreeMap::new();
    provider.insert("transport_attempts".to_string(), Value::from(attempts));
    let response = TranscriptionResponse {
        text: wire.text,
        language: wire.language,
        confidence: None,
        duration_seconds: wire.duration,
        segments,
        metadata: ResponseMetadata {
            response_id: None,
            request_id: response_request_id(&headers),
            model: Some(model.clone()),
        },
        usage: Usage::default(),
        warnings: Vec::new(),
        provider,
    };
    response.validate()?;
    Ok(response)
}

#[derive(Clone, Copy)]
enum SpeechFormat {
    Mp3,
    Wav,
    Pcm,
    Mulaw,
    Alaw,
}

impl SpeechFormat {
    fn parse(value: Option<&str>) -> Result<Self, Error> {
        match value.map(str::to_ascii_lowercase).as_deref() {
            None | Some("mp3") | Some("audio/mpeg") => Ok(Self::Mp3),
            Some("wav") | Some("audio/wav") => Ok(Self::Wav),
            Some("pcm") | Some("audio/pcm") => Ok(Self::Pcm),
            Some("mulaw") | Some("mu-law") => Ok(Self::Mulaw),
            Some("alaw") | Some("a-law") => Ok(Self::Alaw),
            _ => Err(Error::new(
                ErrorKind::Unsupported,
                "xAI speech supports mp3, wav, pcm, mulaw, or alaw output",
            )),
        }
    }

    fn codec(self) -> &'static str {
        match self {
            Self::Mp3 => "mp3",
            Self::Wav => "wav",
            Self::Pcm => "pcm",
            Self::Mulaw => "mulaw",
            Self::Alaw => "alaw",
        }
    }

    fn media_type(self) -> &'static str {
        match self {
            Self::Mp3 => "audio/mpeg",
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/L16",
            Self::Mulaw | Self::Alaw => "audio/basic",
        }
    }
}

fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(ErrorKind::InvalidInput, REQUEST_ERROR).with_source(source)
}

#[cfg(test)]
mod tests {
    use regex::Regex;
    use siumai_core::{TranscriptionModelProvider, UsageValue};
    use siumai_transport::EndpointConfig;
    use wiremock::matchers::{body_json, method, path};
    use wiremock::{Mock, MockServer, Request, ResponseTemplate};

    use super::*;
    use crate::xai::{XaiCredential, XaiProvider};

    fn provider(server: &MockServer) -> XaiProvider {
        XaiProvider::builder(XaiCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap())
            .with_replay_domain(siumai_core::ReplayDomain::custom(
                siumai_core::ReplayDomainId::new("test-xai-media").unwrap(),
            ))
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn portable_image_speech_and_transcription_use_native_endpoints() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/images/generations"))
            .and(|request: &Request| request.url.query().is_none())
            .and(body_json(serde_json::json!({
                "model": models::image::GROK_IMAGINE_IMAGE_2_0,
                "prompt": "a rust crab",
                "n": 1,
                "response_format": "url"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "data":[{
                        "url":"https://cdn.example.com/image.png",
                        "mime_type":"image/png",
                        "revised_prompt":"a polished rust crab"
                    }],
                    "usage":{"cost_in_usd_ticks":12}
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/tts"))
            .and(|request: &Request| request.url.query().is_none())
            .and(body_json(serde_json::json!({
                "text":"hello",
                "voice_id":"eve",
                "language":"auto",
                "output_format":{"codec":"mp3"}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_raw(*b"ID3", "audio/mpeg"))
            .expect(1)
            .mount(&server)
            .await;
        let multipart = Regex::new(r#"name="language"[\s\S]*english[\s\S]*name="file""#).unwrap();
        Mock::given(method("POST"))
            .and(path("/v1/stt"))
            .and(|request: &Request| request.url.query().is_none())
            .and(move |request: &Request| {
                multipart.is_match(&String::from_utf8_lossy(&request.body))
            })
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "text":"hello",
                    "language":"english",
                    "duration":0.5,
                    "words":[{"text":"hello","start":0.0,"end":0.5}]
            })))
            .expect(1)
            .mount(&server)
            .await;
        let provider = provider(&server);

        let image_response = provider
            .image(models::image::GROK_IMAGINE_IMAGE_2_0)
            .unwrap()
            .generate_image(
                ImageRequest::new("a rust crab").unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap();
        let speech_response = provider
            .speech()
            .synthesize(SpeechRequest::new("hello").unwrap(), CallOptions::default())
            .await
            .unwrap();
        let transcription_response = provider
            .transcription()
            .transcribe(
                TranscriptionRequest::new(bytes::Bytes::from_static(b"RIFF"), "audio/wav")
                    .unwrap()
                    .with_language("english")
                    .unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap();

        server.verify().await;
        assert!(matches!(image_response.images[0].data, MediaData::Url(_)));
        assert_eq!(speech_response.audio.as_ref(), b"ID3");
        assert_eq!(transcription_response.segments.len(), 1);
        assert_eq!(image_response.usage.input_tokens, UsageValue::Unknown);
        assert_eq!(speech_response.usage.input_tokens, UsageValue::Unknown);
        assert_eq!(
            transcription_response.usage.input_tokens,
            UsageValue::Unknown
        );

        let speech = provider.speech();
        assert!(
            speech
                .plan(
                    &SpeechRequest::new("hello")
                        .unwrap()
                        .with_speed(1.6)
                        .unwrap()
                )
                .is_err()
        );
        assert!(
            speech
                .limits()
                .validate(&SpeechRequest::new("x".repeat(15_001)).unwrap())
                .is_err()
        );
    }

    #[tokio::test]
    async fn explicit_transcription_models_precede_the_audio_file() {
        let server = MockServer::start().await;
        let provider = provider(&server);
        for model in [
            models::transcription::GROK_VOICE_TRANSCRIBE_2_0,
            "future-stt",
        ] {
            let multipart = Regex::new(&format!(
                r#"name="model"[\s\S]*\r\n\r\n{model}\r\n[\s\S]*name="language"[\s\S]*name="file"[\s\S]*\r\n\r\nRIFF\r\n--[^\r\n]+--\r\n$"#
            ))
            .unwrap();
            Mock::given(method("POST"))
                .and(path("/v1/stt"))
                .and(|request: &Request| request.url.query().is_none())
                .and(move |request: &Request| {
                    multipart.is_match(&String::from_utf8_lossy(&request.body))
                })
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_raw(r#"{"text":"hello"}"#, "application/json"),
                )
                .expect(1)
                .mount(&server)
                .await;
            let model = ModelId::new(model).unwrap();
            let response = provider
                .transcription_model(model.clone())
                .unwrap()
                .transcribe(
                    TranscriptionRequest::new(bytes::Bytes::from_static(b"RIFF"), "audio/wav")
                        .unwrap()
                        .with_language("english")
                        .unwrap(),
                    CallOptions::default(),
                )
                .await
                .unwrap();
            assert_eq!(response.metadata.model.as_ref(), Some(&model));
            server.verify().await;
        }
    }
}
