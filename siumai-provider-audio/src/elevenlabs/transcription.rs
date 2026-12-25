//! Portable final-result transcription over ElevenLabs Speech-to-Text.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{
    CallOptions, Error, ErrorKind, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation,
    ProviderOptionError, PublicDiagnosticText, ResponseMetadata, TranscriptSegment,
    TranscriptionLimits, TranscriptionModel, TranscriptionRequest, TranscriptionResponse,
    TypedProviderOptions, Usage,
};
use siumai_transport::{
    MultipartPart, RequestBuildError, RequestPlan, ResponseHeaders, TransportResponse,
};

use siumai_compat_core::http::{
    decode_json, first_header_text, sensitive_response, status_diagnostics,
};
use siumai_compat_core::media::{
    accept_headers, contextualize, execute, multipart_content_type, multipart_text, post_multipart,
};

use super::models;
use super::profile::TRANSCRIPTION_API_MODE_ID;
use super::provider::TranscriptionRuntime;
use super::{REQUEST_ID_HEADERS, SENSITIVE_BODY_LIMIT, native_status_error_kind};

const TARGET: &str = "v1/speech-to-text";
const REQUEST_BUILD_ERROR: &str =
    "ElevenLabs transcription request violates the transport contract";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ElevenLabsTimestampGranularity {
    None,
    Word,
    Character,
}

impl ElevenLabsTimestampGranularity {
    fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Word => "word",
            Self::Character => "character",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ElevenLabsTranscriptionFileFormat {
    PcmS16le16,
    Other,
}

impl ElevenLabsTranscriptionFileFormat {
    fn as_str(self) -> &'static str {
        match self {
            Self::PcmS16le16 => "pcm_s16le_16",
            Self::Other => "other",
        }
    }
}

/// How Scribe v3 writes spoken numbers in the transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ElevenLabsNumbersFormat {
    Digits,
    Words,
}

impl ElevenLabsNumbersFormat {
    fn as_str(self) -> &'static str {
        match self {
            Self::Digits => "digits",
            Self::Words => "words",
        }
    }
}

/// Typed ElevenLabs options for final-result/batch transcription.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ElevenLabsTranscriptionOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    tag_audio_events: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_speakers: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    timestamps_granularity: Option<ElevenLabsTimestampGranularity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    diarize: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    file_format: Option<ElevenLabsTranscriptionFileFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    numbers_format: Option<ElevenLabsNumbersFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    secondary_language_codes: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    no_verbatim: Option<bool>,
}

impl ElevenLabsTranscriptionOptions {
    pub const fn new() -> Self {
        Self {
            tag_audio_events: None,
            num_speakers: None,
            timestamps_granularity: None,
            diarize: None,
            file_format: None,
            numbers_format: None,
            secondary_language_codes: None,
            no_verbatim: None,
        }
    }

    pub const fn with_tag_audio_events(mut self, value: bool) -> Self {
        self.tag_audio_events = Some(value);
        self
    }

    pub const fn with_num_speakers(mut self, value: u8) -> Self {
        self.num_speakers = Some(value);
        self
    }

    pub const fn with_timestamps_granularity(
        mut self,
        value: ElevenLabsTimestampGranularity,
    ) -> Self {
        self.timestamps_granularity = Some(value);
        self
    }

    pub const fn with_diarize(mut self, value: bool) -> Self {
        self.diarize = Some(value);
        self
    }

    pub const fn with_file_format(mut self, value: ElevenLabsTranscriptionFileFormat) -> Self {
        self.file_format = Some(value);
        self
    }

    pub const fn with_numbers_format(mut self, value: ElevenLabsNumbersFormat) -> Self {
        self.numbers_format = Some(value);
        self
    }

    /// Set the expected secondary ISO 639-1 or ISO 639-3 languages for Scribe v3.
    pub fn with_secondary_language_codes(
        mut self,
        codes: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.secondary_language_codes = Some(codes.into_iter().map(Into::into).collect());
        self
    }

    /// Omit filler words, false starts, and non-speech sounds with Scribe v2 or v3.
    pub const fn with_no_verbatim(mut self, enabled: bool) -> Self {
        self.no_verbatim = Some(enabled);
        self
    }

    pub(crate) fn merge_from(&mut self, other: Self) {
        self.tag_audio_events = other.tag_audio_events.or(self.tag_audio_events);
        self.num_speakers = other.num_speakers.or(self.num_speakers);
        self.timestamps_granularity = other.timestamps_granularity.or(self.timestamps_granularity);
        self.diarize = other.diarize.or(self.diarize);
        self.file_format = other.file_format.or(self.file_format);
        self.numbers_format = other.numbers_format.or(self.numbers_format);
        self.secondary_language_codes = other
            .secondary_language_codes
            .or(self.secondary_language_codes.take());
        self.no_verbatim = other.no_verbatim.or(self.no_verbatim);
    }
}

impl TypedProviderOptions for ElevenLabsTranscriptionOptions {
    const NAMESPACE: &'static str = "elevenlabs";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Transcription;
    const API_MODE: Option<&'static str> = Some(TRANSCRIPTION_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self
            .num_speakers
            .is_some_and(|value| !(1..=32).contains(&value))
        {
            return Err(ProviderOptionError::Rejected {
                path: "num_speakers".to_string(),
                reason: "must be between 1 and 32".to_string(),
            });
        }
        if self.secondary_language_codes.as_ref().is_some_and(|codes| {
            codes.iter().any(|code| {
                !matches!(code.len(), 2 | 3) || !code.bytes().all(|byte| byte.is_ascii_alphabetic())
            })
        }) {
            return Err(ProviderOptionError::Rejected {
                path: "secondary_language_codes".to_string(),
                reason: "must contain ISO 639-1 or ISO 639-3 language codes".to_string(),
            });
        }
        Ok(())
    }
}

/// Lightweight final-result transcription model sharing one provider runtime.
///
/// Known realtime and non-transcription models are rejected before submission.
/// The elevenlabs metadata namespace preserves the optional transcription ID,
/// [character cost](https://elevenlabs.io/docs/api-reference/introduction) and
/// [word log probabilities](https://elevenlabs.io/docs/api-reference/speech-to-text/convert)
/// (2026-12-24). Character cost is independent of token usage.
/// When ElevenLabs returns a word logprob, `type` or `speaker_id`, `TranscriptionResponse::provider`
/// contains a `words` array in provider order, including entries without timestamps
/// (such as some audio events). Each entry contains `text`, `start`, `end`, `type`,
/// and `speaker_id`, with missing optional values represented as JSON null.
/// A word also includes its logprob when present.
/// Portable segments still contain only entries with both timestamps.
#[derive(Clone)]
pub struct ElevenLabsTranscriptionModel {
    pub(crate) runtime: Arc<TranscriptionRuntime>,
    descriptor: ModelDescriptor,
}

impl ElevenLabsTranscriptionModel {
    pub(crate) fn new(runtime: Arc<TranscriptionRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.scope.clone(),
            model,
            ModelFamily::Transcription,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }

    fn plan(
        &self,
        request: &TranscriptionRequest,
        options: &ElevenLabsTranscriptionOptions,
    ) -> Result<RequestPlan, Error> {
        let model = self.model_id().as_str();
        if models::is_realtime_transcription(model) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "ElevenLabs realtime transcription is not callable through the final-result adapter",
            ));
        }
        if models::is_non_transcription(model) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "ElevenLabs non-transcription models are not callable through the final-result adapter",
            ));
        }
        let secondary_languages = options
            .secondary_language_codes
            .as_deref()
            .unwrap_or_default();
        if matches!(
            model,
            models::SCRIBE_V1 | models::SCRIBE_V2 | models::SCRIBE_V2_MEDICAL
        ) && (options.numbers_format.is_some() || !secondary_languages.is_empty())
        {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "ElevenLabs number formatting and secondary languages require Scribe v3 on current batch models",
            ));
        }
        if model == models::SCRIBE_V1 && options.no_verbatim.is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Scribe v1 does not support no_verbatim",
            ));
        }
        if request.prompt().is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "ElevenLabs final-result transcription does not support prompt guidance",
            ));
        }
        let content_type = multipart_content_type(
            request.media_type(),
            "ElevenLabs transcription media type cannot be encoded",
        )?;
        let mut parts = vec![
            MultipartPart::file(
                "file",
                audio_file_name(request.media_type())?,
                content_type,
                request.audio().clone(),
            )
            .map_err(request_build_error)?,
            multipart_text("model_id", model, REQUEST_BUILD_ERROR)?,
        ];
        if let Some(language) = request.language() {
            parts.push(multipart_text(
                "language_code",
                language,
                REQUEST_BUILD_ERROR,
            )?);
        }
        for (name, value) in [
            (
                "tag_audio_events",
                options.tag_audio_events.map(|value| value.to_string()),
            ),
            (
                "num_speakers",
                options.num_speakers.map(|value| value.to_string()),
            ),
            (
                "timestamps_granularity",
                options
                    .timestamps_granularity
                    .map(|value| value.as_str().to_string()),
            ),
            ("diarize", options.diarize.map(|value| value.to_string())),
            (
                "file_format",
                options.file_format.map(|value| value.as_str().to_string()),
            ),
            (
                "numbers_format",
                options
                    .numbers_format
                    .map(|value| value.as_str().to_string()),
            ),
            (
                "no_verbatim",
                options.no_verbatim.map(|value| value.to_string()),
            ),
        ] {
            if let Some(value) = value {
                parts.push(
                    MultipartPart::field(name, value.into_bytes()).map_err(request_build_error)?,
                );
            }
        }
        for code in secondary_languages {
            parts.push(multipart_text(
                "secondary_language_codes",
                code,
                REQUEST_BUILD_ERROR,
            )?);
        }
        let headers = accept_headers("application/json").map_err(request_build_error)?;
        post_multipart(TARGET, headers, parts).map_err(request_build_error)
    }
}

siumai_compat_core::media::impl_model_descriptor!(ElevenLabsTranscriptionModel);

#[async_trait]
impl TranscriptionModel for ElevenLabsTranscriptionModel {
    fn limits(&self) -> TranscriptionLimits {
        siumai_compat_core::media::transcription_limits(&self.runtime.transport)
    }

    async fn transcribe(
        &self,
        request: TranscriptionRequest,
        call: CallOptions,
    ) -> Result<TranscriptionResponse, Error> {
        let call = call.resolve_deadline().map_err(Error::from)?;
        let with_context =
            |error| contextualize(error, ModelOperation::Transcribe, &self.descriptor);
        self.limits().validate(&request).map_err(with_context)?;
        let options = self
            .runtime
            .merge_options(self, &call)
            .map_err(option_error)
            .map_err(with_context)?;
        let plan = self.plan(&request, &options).map_err(with_context)?;
        let response = execute(&self.runtime.transport, plan, call, response_error)
            .await
            .map_err(with_context)?;
        decode_response(self.model_id(), response).map_err(with_context)
    }
}

#[derive(Deserialize)]
struct TranscriptionWire {
    text: String,
    #[serde(default)]
    language_code: Option<String>,
    #[serde(default)]
    language_probability: Option<f64>,
    #[serde(default)]
    words: Vec<WordWire>,
    transcription_id: Option<String>,
}

#[derive(Deserialize)]
struct WordWire {
    text: String,
    #[serde(default)]
    start: Option<f64>,
    #[serde(default)]
    end: Option<f64>,
    #[serde(default, rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    speaker_id: Option<String>,
    logprob: Option<f64>,
}

fn decode_response(
    model: &ModelId,
    response: TransportResponse,
) -> Result<TranscriptionResponse, Error> {
    let attempts = response.attempts();
    let (_, headers, body) = response.into_parts();
    let wire: TranscriptionWire =
        decode_json(&body, "ElevenLabs returned malformed transcription JSON")?;
    let mut duration = None;
    let segments = wire
        .words
        .iter()
        .filter_map(|word| {
            let (Some(start), Some(end)) = (word.start, word.end) else {
                return None;
            };
            duration = Some(duration.map_or(end, |current: f64| current.max(end)));
            Some(TranscriptSegment {
                start_seconds: start,
                end_seconds: end,
                text: word.text.clone(),
                confidence: None,
            })
        })
        .collect();
    let request_id = response_request_id(&headers);
    let mut provider = BTreeMap::new();
    provider.insert("transport_attempts".to_string(), Value::from(attempts));
    provider.insert("word_count".to_string(), Value::from(wire.words.len()));
    let mut native = serde_json::Map::new();
    if let Some(id) = wire.transcription_id {
        native.insert("transcription_id".into(), Value::String(id));
    }
    if let Some(cost) = first_header_text(&headers, &["character-cost"]).and_then(character_cost) {
        native.insert("character_cost".into(), cost);
    }
    if wire
        .words
        .iter()
        .any(|word| word.kind.is_some() || word.speaker_id.is_some() || word.logprob.is_some())
    {
        let words = wire
            .words
            .iter()
            .map(|word| {
                let mut item = serde_json::json!({
                    "text": word.text,
                    "start": word.start,
                    "end": word.end,
                    "type": word.kind,
                    "speaker_id": word.speaker_id,
                });
                if let Some(logprob) = word.logprob {
                    item["logprob"] = Value::from(logprob);
                }
                item
            })
            .collect();
        let words = Value::Array(words);
        native.insert("words".into(), words.clone());
        provider.insert("words".to_string(), words);
    }
    if !native.is_empty() {
        provider.insert("elevenlabs".into(), Value::Object(native));
    }
    if let Some(probability) = wire.language_probability {
        provider.insert("language_probability".to_string(), Value::from(probability));
    }
    let response = TranscriptionResponse {
        text: wire.text,
        language: wire.language_code,
        // ElevenLabs reports the probability of the detected language, not the
        // confidence of the transcription itself.
        confidence: None,
        duration_seconds: duration,
        segments,
        metadata: ResponseMetadata {
            response_id: None,
            request_id,
            model: Some(model.clone()),
        },
        usage: Usage::default(),
        warnings: Vec::new(),
        provider,
    };
    response.validate()?;
    Ok(response)
}

fn audio_file_name(media_type: &str) -> Result<&'static str, Error> {
    let file_name = match media_type.split(';').next().map(str::trim) {
        Some("audio/mpeg" | "audio/mp3") => "audio.mp3",
        Some("audio/wav" | "audio/x-wav") => "audio.wav",
        Some("audio/flac") => "audio.flac",
        Some("audio/ogg") => "audio.ogg",
        Some("audio/mp4" | "video/mp4") => "audio.mp4",
        Some("audio/webm" | "video/webm") => "audio.webm",
        Some("audio/pcm" | "audio/L16") => "audio.pcm",
        _ => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "ElevenLabs transcription media type is not supported by the portable adapter",
            ));
        }
    };
    Ok(file_name)
}

fn character_cost(raw: &str) -> Option<Value> {
    let raw = raw.trim();
    if raw.starts_with('-') {
        return None;
    }
    let unsigned = raw.strip_prefix('+').unwrap_or(raw);
    if unsigned.bytes().all(|b| b.is_ascii_digit()) {
        return unsigned.parse::<u64>().ok().map(Value::from);
    }
    let cost = raw.parse::<f64>().ok()?;
    let mantissa = unsigned.split(['e', 'E']).next()?;
    if !cost.is_finite() || (cost == 0.0 && mantissa.bytes().any(|b| matches!(b, b'1'..=b'9'))) {
        return None;
    }
    Some(Value::from(cost))
}

fn response_request_id(headers: &ResponseHeaders) -> Option<String> {
    first_header_text(headers, &REQUEST_ID_HEADERS).map(str::to_owned)
}

fn response_error(response: TransportResponse) -> Error {
    let (status, headers, body) = response.into_parts();
    let mut diagnostics = status_diagnostics(status, &headers);
    if let Some(request_id) =
        response_request_id(&headers).and_then(|value| PublicDiagnosticText::new(value).ok())
    {
        diagnostics = diagnostics.with_request_id(request_id);
    }
    Error::new(
        native_status_error_kind(status),
        "ElevenLabs transcription request failed",
    )
    .with_diagnostics(diagnostics)
    .with_sensitive_response(sensitive_response(&headers, &body, SENSITIVE_BODY_LIMIT))
}

fn option_error(source: ProviderOptionError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "ElevenLabs transcription options are invalid",
    )
    .with_source(source)
}

fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(ErrorKind::InvalidInput, REQUEST_BUILD_ERROR).with_source(source)
}

#[cfg(test)]
mod tests {
    use siumai_core::UsageValue;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::elevenlabs::configured::{
        ElevenLabsCredential, ElevenLabsProfile, ElevenLabsProvider, ElevenLabsTimestampGranularity,
    };

    fn provider(server: &MockServer) -> ElevenLabsProvider {
        ElevenLabsProvider::builder(
            ElevenLabsProfile::local_explicit(server.uri()).unwrap(),
            ElevenLabsCredential::api_key("test-key"),
        )
        .build()
        .unwrap()
    }

    #[test]
    fn cost_accepts_only_finite_nonnegative_numbers() {
        assert_eq!(character_cost("0"), Some(Value::from(0)));
        assert_eq!(character_cost("42"), Some(Value::from(42)));
        assert_eq!(character_cost("0.0"), Some(Value::from(0.0)));
        assert_eq!(character_cost("12.5"), Some(Value::from(12.5)));
        assert_eq!(character_cost(" +42 "), Some(Value::from(42)));
        for invalid in [
            "",
            "garbage",
            "-1",
            "NaN",
            "inf",
            "1e999",
            "18446744073709551617",
            "+18446744073709551617",
            "-1e-999",
            "1e-999",
            "-0",
        ] {
            assert!(character_cost(invalid).is_none());
        }
    }

    #[tokio::test]
    async fn batch_metadata_preserves_word_logprobs_without_confidence_or_tokens() {
        let server = MockServer::start().await;
        Mock::given(method("POST")).and(path("/v1/speech-to-text"))
            .respond_with(ResponseTemplate::new(200).insert_header("character-cost", "2.5")
            .set_body_json(serde_json::json!({"text":"hello", "transcription_id":"tr_1",
                "words":[{"text":"hello","start":0.0,"end":0.5,"logprob":-1.25},{"text":" ","logprob":null}]})))
            .mount(&server).await;
        let response = provider(&server)
            .transcription(models::SCRIBE_V3)
            .unwrap()
            .transcribe(
                TranscriptionRequest::new(vec![1_u8], "audio/mpeg").unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap();
        let native = &response.provider["elevenlabs"];
        assert_eq!(native["character_cost"], 2.5);
        assert_eq!(native["transcription_id"], "tr_1");
        assert_eq!(native["words"][0]["logprob"], -1.25);
        assert!(native["words"][1].get("logprob").is_none());
        assert!(response.confidence.is_none() && response.segments[0].confidence.is_none());
        assert_eq!(response.usage, Usage::default());
    }

    #[tokio::test]
    async fn final_transcription_preserves_segments_and_unknown_usage() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/speech-to-text"))
            .and(header("xi-api-key", "test-key"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .insert_header("request-id", "request-1")
                    .set_body_json(serde_json::json!({
                        "language_code": "en",
                        "language_probability": 0.98,
                        "text": "hello world",
                        "words": [
                            { "text": "hello", "start": 0.0, "end": 0.4, "type": "word", "speaker_id": "speaker_0" },
                            { "text": "(laughs)", "start": null, "type": "audio_event" },
                            { "text": "world", "start": 0.5, "end": 1.0, "type": "word", "speaker_id": "speaker_1" }
                        ]
                    })),
            )
            .expect(1)
            .mount(&server)
            .await;

        let options = ElevenLabsTranscriptionOptions::new()
            .with_diarize(true)
            .with_tag_audio_events(true)
            .with_timestamps_granularity(ElevenLabsTimestampGranularity::Word)
            .with_numbers_format(ElevenLabsNumbersFormat::Digits)
            .with_no_verbatim(true)
            .with_secondary_language_codes(["es", "fra"]);
        let model = provider(&server)
            .transcription_model(ModelId::new(models::SCRIBE_V3).unwrap())
            .unwrap();
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let response = model
            .transcribe(
                TranscriptionRequest::new(vec![1_u8, 2, 3], "audio/mpeg")
                    .unwrap()
                    .with_language("en")
                    .unwrap(),
                call,
            )
            .await
            .unwrap();

        assert!(
            response.provider["elevenlabs"]
                .get("character_cost")
                .is_none()
        );
        assert!(
            response.provider["elevenlabs"]
                .get("transcription_id")
                .is_none()
        );
        assert_eq!(response.text, "hello world");
        assert_eq!(response.language.as_deref(), Some("en"));
        assert!(response.confidence.is_none());
        assert_eq!(response.provider["language_probability"], 0.98);
        assert_eq!(response.provider["word_count"], 3);
        assert_eq!(
            response.provider["words"],
            serde_json::json!([
                { "text": "hello", "start": 0.0, "end": 0.4, "type": "word", "speaker_id": "speaker_0" },
                { "text": "(laughs)", "start": null, "end": null, "type": "audio_event", "speaker_id": null },
                { "text": "world", "start": 0.5, "end": 1.0, "type": "word", "speaker_id": "speaker_1" }
            ])
        );
        assert_eq!(response.duration_seconds, Some(1.0));
        assert_eq!(response.segments.len(), 2);
        assert_eq!(response.segments[1].text, "world");
        assert_eq!(response.metadata.request_id.as_deref(), Some("request-1"));
        assert_eq!(response.usage.input_tokens, UsageValue::Unknown);
        assert_eq!(response.usage.output_tokens, UsageValue::Unknown);

        let requests = server.received_requests().await.unwrap();
        let body = String::from_utf8_lossy(&requests[0].body);
        for expected in [
            "name=\"file\"",
            "name=\"model_id\"",
            models::SCRIBE_V3,
            "name=\"language_code\"",
            "name=\"diarize\"\r\n\r\ntrue\r\n",
            "name=\"tag_audio_events\"\r\n\r\ntrue\r\n",
            "name=\"timestamps_granularity\"",
            "name=\"numbers_format\"\r\n\r\ndigits\r\n",
            "name=\"no_verbatim\"\r\n\r\ntrue\r\n",
            "name=\"secondary_language_codes\"\r\n\r\nes\r\n",
            "name=\"secondary_language_codes\"\r\n\r\nfra\r\n",
        ] {
            assert!(
                body.contains(expected),
                "missing multipart field {expected}"
            );
        }
    }

    #[tokio::test]
    async fn provider_error_body_is_bounded_and_redacted() {
        let server = MockServer::start().await;
        let secret = "provider-secret";
        let body = format!("{secret}{}", "x".repeat(70 * 1024));
        Mock::given(method("POST"))
            .and(path("/v1/speech-to-text"))
            .respond_with(ResponseTemplate::new(429).set_body_string(body))
            .expect(1)
            .mount(&server)
            .await;

        let error = provider(&server)
            .default_transcription_model()
            .unwrap()
            .transcribe(
                TranscriptionRequest::new(vec![1_u8, 2, 3], "audio/mpeg").unwrap(),
                CallOptions::default().without_retry(),
            )
            .await
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::RateLimited);
        let sensitive = error.sensitive_response().unwrap();
        assert!(sensitive.was_truncated());
        assert!(!format!("{error:?}").contains(secret));
    }

    #[tokio::test]
    async fn batch_adapter_rejects_known_wrong_endpoint_models_before_transport() {
        let server = MockServer::start().await;
        let provider = provider(&server);
        let request = TranscriptionRequest::new(vec![1_u8, 2, 3], "audio/mpeg").unwrap();
        for model_id in [
            models::ELEVEN_MULTILINGUAL_V2,
            models::ELEVEN_V3_CONVERSATIONAL,
            models::ELEVEN_TEXT_TO_SOUND_V3,
            models::MUSIC_V2_5,
            models::SCRIBE_V2_REALTIME,
            models::SCRIBE_V3_LIVE,
        ] {
            let error = provider
                .transcription(model_id)
                .unwrap()
                .transcribe(request.clone(), CallOptions::default())
                .await
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Unsupported, "{model_id}");
        }
        assert!(server.received_requests().await.unwrap().is_empty());

        let future = provider.transcription("eleven_future_fixture").unwrap();
        assert!(
            future
                .plan(&request, &ElevenLabsTranscriptionOptions::new())
                .is_ok()
        );
    }
}
