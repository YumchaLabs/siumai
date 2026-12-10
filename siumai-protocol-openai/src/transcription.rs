//! OpenAI final-result audio transcription codecs.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{
    Error, ModelId, ResponseMetadata, TranscriptSegment, TranscriptionRequest,
    TranscriptionResponse, Usage,
};

use crate::openai_error::SanitizedJsonError;

/// OpenAI Transcriptions API mode identifier.
pub const API_MODE_ID: &str = "audio-transcriptions";
/// OpenAI Audio protocol identifier used by final-result transcription.
pub const PROTOCOL_ID: &str = "openai.audio";
/// Relative OpenAI transcription endpoint.
pub const TARGET: &str = "audio/transcriptions";

/// JSON response representations supported by the final-result endpoint.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TranscriptionResponseFormat {
    #[default]
    Json,
    VerboseJson,
    DiarizedJson,
}

impl TranscriptionResponseFormat {
    const fn as_wire(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::VerboseJson => "verbose_json",
            Self::DiarizedJson => "diarized_json",
        }
    }
}

/// Timestamp units requested from a verbose transcription response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptionTimestampGranularity {
    Segment,
    Word,
}

impl TranscriptionTimestampGranularity {
    const fn as_wire(self) -> &'static str {
        match self {
            Self::Segment => "segment",
            Self::Word => "word",
        }
    }
}

/// Checked provider-owned fields for one final-result transcription.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptionConfig {
    pub response_format: TranscriptionResponseFormat,
    pub temperature: Option<f32>,
    pub timestamp_granularities: Vec<TranscriptionTimestampGranularity>,
}

impl Default for TranscriptionConfig {
    fn default() -> Self {
        Self {
            response_format: TranscriptionResponseFormat::Json,
            temperature: None,
            timestamp_granularities: Vec::new(),
        }
    }
}

/// Additional data to include with a JSON transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TranscriptionInclude {
    Logprobs,
}

/// Controls how the Transcriptions API chunks audio.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum TranscriptionChunkingStrategy {
    Auto,
    ServerVad {
        #[serde(skip_serializing_if = "Option::is_none")]
        prefix_padding_ms: Option<u32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        silence_duration_ms: Option<u32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        threshold: Option<f64>,
    },
}

/// Pair a speaker label with its audio data URL.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranscriptionSpeakerReference {
    pub name: String,
    pub audio_data_url: String,
}

impl std::fmt::Debug for TranscriptionSpeakerReference {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TranscriptionSpeakerReference")
            .finish_non_exhaustive()
    }
}

/// Additional native fields for the final-result transcription endpoint.
#[derive(Clone, Copy, Default)]
pub struct TranscriptionExtras<'a> {
    pub include: &'a [TranscriptionInclude],
    pub chunking_strategy: Option<TranscriptionChunkingStrategy>,
    pub known_speakers: &'a [TranscriptionSpeakerReference],
    pub keywords: &'a [String],
    pub languages: &'a [String],
}

/// One textual multipart field produced by the protocol codec.
#[derive(Clone, PartialEq, Eq)]
pub struct TranscriptionFormField {
    name: &'static str,
    value: String,
}

impl std::fmt::Debug for TranscriptionFormField {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TranscriptionFormField")
            .field("name", &self.name)
            .field("value_bytes", &self.value.len())
            .finish()
    }
}

impl TranscriptionFormField {
    pub const fn name(&self) -> &'static str {
        self.name
    }

    pub fn value(&self) -> &str {
        &self.value
    }

    /// Consume the field for multipart assembly without copying its value.
    pub fn into_parts(self) -> (&'static str, String) {
        (self.name, self.value)
    }
}

/// Encode all non-file multipart fields for one transcription request.
pub fn encode_transcription_fields(
    request: &TranscriptionRequest,
    model: &ModelId,
    config: &TranscriptionConfig,
) -> Vec<TranscriptionFormField> {
    let mut fields = vec![
        field("model", model.as_str()),
        field("response_format", config.response_format.as_wire()),
    ];
    if let Some(language) = request.language() {
        let name = if model.as_str() == "gpt-transcribe" {
            "languages[]"
        } else {
            "language"
        };
        fields.push(field(name, language));
    }
    if let Some(prompt) = request.prompt() {
        fields.push(field("prompt", prompt));
    }
    if let Some(temperature) = config.temperature {
        fields.push(field("temperature", temperature.to_string()));
    }
    fields.extend(config.timestamp_granularities.iter().map(|granularity| {
        field(
            "timestamp_granularities[]",
            granularity.as_wire().to_string(),
        )
    }));
    fields
}

/// Encode multipart fields for a final-result transcription with native options.
pub fn encode_transcription_fields_with_extras(
    request: &TranscriptionRequest,
    model: &ModelId,
    config: &TranscriptionConfig,
    extras: TranscriptionExtras<'_>,
) -> Result<Vec<TranscriptionFormField>, Error> {
    if model.as_str() == "gpt-transcribe"
        && request.language().is_some()
        && !extras.languages.is_empty()
    {
        return Err(Error::invalid_input(
            "portable language conflicts with OpenAI languages",
        ));
    }
    let mut fields = encode_transcription_fields(request, model, config);
    for include in extras.include {
        match include {
            TranscriptionInclude::Logprobs => fields.push(field("include[]", "logprobs")),
        }
    }
    if let Some(strategy) = extras.chunking_strategy {
        match strategy {
            TranscriptionChunkingStrategy::Auto => fields.push(field("chunking_strategy", "auto")),
            TranscriptionChunkingStrategy::ServerVad {
                prefix_padding_ms,
                silence_duration_ms,
                threshold,
            } => {
                if threshold.is_some_and(|value| !(0.0..=1.0).contains(&value)) {
                    return Err(Error::invalid_input(
                        "OpenAI transcription VAD threshold must be between 0 and 1",
                    ));
                }
                fields.push(field("chunking_strategy[type]", "server_vad"));
                for (name, value) in [
                    (
                        "chunking_strategy[prefix_padding_ms]",
                        prefix_padding_ms.map(|value| value.to_string()),
                    ),
                    (
                        "chunking_strategy[silence_duration_ms]",
                        silence_duration_ms.map(|value| value.to_string()),
                    ),
                    (
                        "chunking_strategy[threshold]",
                        threshold.map(|value| value.to_string()),
                    ),
                ] {
                    if let Some(value) = value {
                        fields.push(field(name, value));
                    }
                }
            }
        }
    }
    fields.extend(encode_known_speaker_fields(extras.known_speakers));
    for keyword in extras.keywords {
        fields.push(field("keywords[]", keyword.as_str()));
    }
    for language in extras.languages {
        fields.push(field("languages[]", language.as_str()));
    }
    Ok(fields)
}

/// Encode paired names and audio data URLs for validated known speakers.
pub fn encode_known_speaker_fields(
    speakers: &[TranscriptionSpeakerReference],
) -> impl Iterator<Item = TranscriptionFormField> + '_ {
    speakers.iter().flat_map(|speaker| {
        [
            field("known_speaker_names[]", speaker.name.as_str()),
            field(
                "known_speaker_references[]",
                speaker.audio_data_url.as_str(),
            ),
        ]
    })
}

/// Decode JSON, verbose JSON, or diarized JSON into the portable contract.
pub fn decode_transcription_response(
    body: &[u8],
    requested_model: &ModelId,
) -> Result<TranscriptionResponse, Error> {
    let response = serde_json::from_slice::<TranscriptionResponseWire>(body).map_err(|source| {
        Error::protocol_violation("OpenAI transcription response is not valid JSON")
            .with_source(SanitizedJsonError::from(source))
    })?;
    let segments = if !response.segments.is_empty() {
        response
            .segments
            .iter()
            .map(|segment| TranscriptSegment {
                start_seconds: segment.start,
                end_seconds: segment.end,
                text: segment.text.clone(),
                confidence: None,
            })
            .collect()
    } else {
        response
            .words
            .iter()
            .map(|word| TranscriptSegment {
                start_seconds: word.start,
                end_seconds: word.end,
                text: word.word.clone(),
                confidence: None,
            })
            .collect()
    };
    let mut provider = BTreeMap::new();
    let speakers = response
        .segments
        .iter()
        .enumerate()
        .filter_map(|(index, segment)| segment.speaker.as_ref().map(|speaker| (index, speaker)))
        .map(|(index, speaker)| {
            if speaker.len() > 256 || speaker.chars().any(char::is_control) {
                return Err(Error::protocol_violation(
                    "OpenAI transcription response contains an invalid speaker label",
                ));
            }
            Ok(serde_json::json!({
                "segment_index": index,
                "speaker": speaker,
            }))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    if !speakers.is_empty() {
        provider.insert("speakers".to_string(), Value::Array(speakers));
    }
    if let Some(logprobs) = response.logprobs {
        provider.insert("logprobs".to_string(), Value::Array(logprobs));
    }
    let mut language = response.language;
    if let Some(languages) = response.languages {
        for detected in &languages {
            if detected.code.trim().is_empty()
                || detected.code.len() > 128
                || detected.code.chars().any(char::is_control)
            {
                return Err(Error::protocol_violation(
                    "OpenAI transcription response contains an invalid language code",
                ));
            }
        }
        if languages.len() == 1 && language.is_none() {
            language = languages.first().map(|detected| detected.code.clone());
        }
        provider.insert(
            "languages".to_string(),
            Value::Array(
                languages
                    .into_iter()
                    .map(|detected| serde_json::json!({"code": detected.code}))
                    .collect(),
            ),
        );
    }
    let usage = response.usage.unwrap_or_default();
    if let Some(seconds) = usage.seconds {
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(Error::protocol_violation(
                "OpenAI transcription response contains invalid usage duration",
            ));
        }
        provider.insert("usage_seconds".to_string(), Value::from(seconds));
    }
    let decoded = TranscriptionResponse {
        text: response.text,
        language,
        confidence: None,
        duration_seconds: response.duration,
        segments,
        metadata: ResponseMetadata {
            response_id: None,
            request_id: None,
            model: Some(requested_model.clone()),
        },
        usage: Usage::default()
            .with_input_tokens(usage.input_tokens)
            .with_output_tokens(usage.output_tokens)
            .with_total_tokens(usage.total_tokens)
            .with_audio_input_tokens(
                usage
                    .input_token_details
                    .and_then(|details| details.audio_tokens),
            ),
        warnings: Vec::new(),
        provider,
    };
    decoded.validate()?;
    Ok(decoded)
}

fn field(name: &'static str, value: impl Into<String>) -> TranscriptionFormField {
    TranscriptionFormField {
        name,
        value: value.into(),
    }
}

#[derive(Deserialize)]
struct TranscriptionResponseWire {
    text: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    languages: Option<Vec<TranscriptionLanguageWire>>,
    #[serde(default)]
    logprobs: Option<Vec<Value>>,
    #[serde(default)]
    duration: Option<f64>,
    #[serde(default)]
    segments: Vec<TranscriptionSegmentWire>,
    #[serde(default)]
    words: Vec<TranscriptionWordWire>,
    #[serde(default)]
    usage: Option<TranscriptionUsageWire>,
}

#[derive(Deserialize)]
struct TranscriptionLanguageWire {
    code: String,
}

#[derive(Debug, Deserialize)]
struct TranscriptionSegmentWire {
    start: f64,
    end: f64,
    text: String,
    #[serde(default)]
    speaker: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TranscriptionWordWire {
    word: String,
    start: f64,
    end: f64,
}

#[derive(Debug, Default, Deserialize)]
struct TranscriptionUsageWire {
    #[serde(default)]
    input_tokens: Option<u64>,
    #[serde(default)]
    input_token_details: Option<TranscriptionInputTokenDetailsWire>,
    #[serde(default)]
    output_tokens: Option<u64>,
    #[serde(default)]
    total_tokens: Option<u64>,
    #[serde(default)]
    seconds: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct TranscriptionInputTokenDetailsWire {
    audio_tokens: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;

    #[test]
    fn form_fields_keep_portable_language_and_prompt() {
        let request = TranscriptionRequest::new(Bytes::from_static(b"audio"), "audio/wav")
            .unwrap()
            .with_language("en")
            .unwrap()
            .with_prompt("Siumai")
            .unwrap();
        let fields = encode_transcription_fields(
            &request,
            &ModelId::new("gpt-4o-mini-transcribe").unwrap(),
            &TranscriptionConfig {
                response_format: TranscriptionResponseFormat::VerboseJson,
                temperature: Some(0.2),
                timestamp_granularities: vec![TranscriptionTimestampGranularity::Segment],
            },
        );
        assert!(
            fields
                .iter()
                .any(|field| { field.name() == "language" && field.value() == "en" })
        );
        assert!(
            fields
                .iter()
                .any(|field| { field.name() == "prompt" && field.value() == "Siumai" })
        );
    }

    #[test]
    fn transcription_extras_encode_nested_and_array_multipart_fields() {
        let request = TranscriptionRequest::new(vec![1_u8], "audio/wav").unwrap();
        let model = ModelId::new("fixture-transcribe").unwrap();
        let speaker = TranscriptionSpeakerReference {
            name: "fixture-speaker".into(),
            audio_data_url: "data:audio/wav;base64,QUJDRA==".into(),
        };
        let extras = TranscriptionExtras {
            include: &[TranscriptionInclude::Logprobs],
            chunking_strategy: Some(TranscriptionChunkingStrategy::ServerVad {
                prefix_padding_ms: Some(300),
                silence_duration_ms: Some(200),
                threshold: Some(0.5),
            }),
            known_speakers: std::slice::from_ref(&speaker),
            keywords: &["Siumai".into(), "Rust".into()],
            languages: &["en".into(), "ja".into()],
        };
        let config = TranscriptionConfig::default();
        let fields =
            encode_transcription_fields_with_extras(&request, &model, &config, extras).unwrap();
        let values: Vec<_> = fields
            .iter()
            .map(|field| (field.name(), field.value()))
            .collect();
        assert_eq!(
            values,
            [
                ("model", "fixture-transcribe"),
                ("response_format", "json"),
                ("include[]", "logprobs"),
                ("chunking_strategy[type]", "server_vad"),
                ("chunking_strategy[prefix_padding_ms]", "300"),
                ("chunking_strategy[silence_duration_ms]", "200"),
                ("chunking_strategy[threshold]", "0.5"),
                ("known_speaker_names[]", "fixture-speaker"),
                (
                    "known_speaker_references[]",
                    "data:audio/wav;base64,QUJDRA=="
                ),
                ("keywords[]", "Siumai"),
                ("keywords[]", "Rust"),
                ("languages[]", "en"),
                ("languages[]", "ja"),
            ]
        );
        let diagnostic = format!("{fields:?} {speaker:?}");
        assert!(!diagnostic.contains("QUJDRA=="));
        assert!(!diagnostic.contains("fixture-speaker"));
        let auto = encode_transcription_fields_with_extras(
            &request,
            &model,
            &config,
            TranscriptionExtras {
                chunking_strategy: Some(TranscriptionChunkingStrategy::Auto),
                ..TranscriptionExtras::default()
            },
        )
        .unwrap();
        assert_eq!(auto.last().unwrap().name(), "chunking_strategy");
        assert_eq!(auto.last().unwrap().value(), "auto");
    }

    #[test]
    fn transcription_decodes_native_language_and_logprob_metadata() {
        let response = decode_transcription_response(
            br#"{"text":"hello","languages":[{"code":"en"}],"logprobs":[{"token":"hello","bytes":[104,101,108,108,111],"logprob":-0.25}]}"#,
            &ModelId::new("fixture-transcribe").unwrap(),
        ).unwrap();
        assert_eq!(response.language.as_deref(), Some("en"));
        assert_eq!(
            response.provider["languages"],
            serde_json::json!([{"code": "en"}])
        );
        assert_eq!(
            response.provider["logprobs"],
            serde_json::json!([
                {"token": "hello", "bytes": [104,101,108,108,111], "logprob": -0.25}
            ])
        );
        let multilingual = decode_transcription_response(
            br#"{"text":"hello","languages":[{"code":"en"},{"code":"ja"}]}"#,
            &ModelId::new("gpt-transcribe").unwrap(),
        )
        .unwrap();
        assert!(multilingual.language.is_none());
        assert_eq!(multilingual.provider["languages"][1]["code"], "ja");
    }

    #[test]
    fn decoder_prefers_segments_and_preserves_usage() {
        let decoded = decode_transcription_response(
            br#"{"text":"hello","language":"en","duration":1.2,"segments":[{"start":0.0,"end":1.2,"text":"hello","speaker":"A"}],"usage":{"input_tokens":4,"output_tokens":2,"total_tokens":6}}"#,
            &ModelId::new("gpt-4o-transcribe-diarize").unwrap(),
        )
        .unwrap();
        assert_eq!(decoded.text, "hello");
        assert_eq!(decoded.segments.len(), 1);
        assert_eq!(decoded.provider["speakers"][0]["speaker"], "A");
    }

    #[test]
    fn transcription_maps_audio_input_tokens_without_inventing_usage() {
        for (details, expected) in [
            (
                serde_json::json!({"audio_tokens": 3, "text_tokens": 1}),
                Some(3),
            ),
            (serde_json::json!({"audio_tokens": 0}), Some(0)),
            (serde_json::json!({"text_tokens": 4}), None),
        ] {
            let response = serde_json::json!({
                "text": "hello",
                "usage": {
                    "type": "tokens",
                    "input_tokens": 4,
                    "output_tokens": 2,
                    "total_tokens": 6,
                    "input_token_details": details,
                }
            });
            let decoded = decode_transcription_response(
                &serde_json::to_vec(&response).unwrap(),
                &ModelId::new("gpt-transcribe").unwrap(),
            )
            .unwrap();
            assert_eq!(decoded.usage.audio_input_tokens.value(), expected);
            assert_eq!(decoded.usage.input_tokens_opt(), Some(4));
        }
    }

    #[test]
    fn transcription_type_errors_do_not_retain_raw_values() {
        let error = decode_transcription_response(
            br#"{"text":"hello","usage":{"input_token_details":{"audio_tokens":"PRIVATE_TRANSCRIPT"}}}"#,
            &ModelId::new("gpt-transcribe").unwrap(),
        )
        .unwrap_err();
        let cause = error.sensitive_source().unwrap().expose();
        assert!(!format!("{error:?} {error} {cause:?} {cause}").contains("PRIVATE_TRANSCRIPT"));
        assert!(cause.to_string().contains("JSON Data error at line"));
    }
}
