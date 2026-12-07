use std::collections::BTreeMap;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::json;
use siumai_core::{
    CallOptions, Error, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation,
    ResponseMetadata, TranscriptSegment, TranscriptionLimits, TranscriptionModel,
    TranscriptionRequest, TranscriptionResponse, TypedProviderOptions, Usage,
};
use siumai_transport::{MultipartBody, MultipartPart, RequestBody};

use crate::internal::http::language::model_error_context;

use super::super::native::{NativeModel, audio_file, request_error, response_request_id};
use super::MistralProvider;

pub(super) const API_MODE_ID: &str = "audio-transcriptions";
const TARGET: &str = "audio/transcriptions";

/// Per-call options for Mistral's final-result transcription endpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MistralTranscriptionOptions {
    /// Request timing for transcript segments. Omit the explicit language when enabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segment_timestamps: Option<bool>,
}

impl TypedProviderOptions for MistralTranscriptionOptions {
    const NAMESPACE: &'static str = "mistral";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Transcription;
    const API_MODE: Option<&'static str> = Some(API_MODE_ID);
}

/// Final-result transcription of a caller-supplied audio file.
#[derive(Clone, Debug)]
pub struct MistralTranscriptionModel(NativeModel);

impl MistralTranscriptionModel {
    pub(super) fn new(provider: &MistralProvider, model: ModelId) -> Self {
        Self(NativeModel::new(
            &provider.inner,
            &provider.transcription_scope,
            model,
            ModelFamily::Transcription,
        ))
    }
}

impl Model for MistralTranscriptionModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.0.descriptor()
    }
}

#[async_trait]
impl TranscriptionModel for MistralTranscriptionModel {
    fn limits(&self) -> TranscriptionLimits {
        TranscriptionLimits {
            max_audio_bytes: Some(self.0.transport.limits().max_request_bytes),
            max_duration_seconds: None,
        }
    }

    async fn transcribe(
        &self,
        request: TranscriptionRequest,
        call: CallOptions,
    ) -> Result<TranscriptionResponse, Error> {
        let context = model_error_context(ModelOperation::Transcribe, self.descriptor());
        async {
            let call = call.resolve_deadline().map_err(Error::from)?;
            let options: MistralTranscriptionOptions = self.0.typed_options(&call)?;
            self.limits().validate(&request)?;
            if request.language().is_some() && options.segment_timestamps == Some(true) {
                return Err(Error::invalid_input(
                    "Mistral transcription cannot combine an explicit language with segment timestamps",
                ));
            }
            let mut parts = vec![audio_file(&request)?];
            let fields = [
                ("model", Some(self.model_id().as_str())),
                ("language", request.language()),
                ("context_bias", request.prompt()),
                (
                    "timestamp_granularities",
                    (options.segment_timestamps == Some(true)).then_some("segment"),
                ),
            ];
            for (name, value) in fields {
                if let Some(value) = value {
                    parts.push(
                        MultipartPart::field(name, value.as_bytes().to_vec())
                            .map_err(request_error)?,
                    );
                }
            }
            let response = self
                .0
                .post(
                    TARGET,
                    "application/json",
                    RequestBody::multipart(MultipartBody::new(parts)),
                    call,
                )
                .await?;
            decode_transcription(
                response.body(),
                self.model_id(),
                response_request_id(response.headers()),
            )
        }
        .await
        .map_err(|error| error.with_context(context))
    }
}

#[derive(Deserialize)]
struct TranscriptionWire {
    text: String,
    language: Option<String>,
    model: Option<String>,
    segments: Option<Vec<SegmentWire>>,
    usage: Option<TranscriptionUsage>,
}

#[derive(Deserialize, Serialize)]
struct SegmentWire {
    text: String,
    start: Option<f64>,
    end: Option<f64>,
    score: Option<f64>,
    speaker_id: Option<String>,
}

#[derive(Default, Deserialize)]
struct TranscriptionUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    total_tokens: Option<u64>,
    prompt_audio_seconds: Option<f64>,
}

fn decode_transcription(
    body: &[u8],
    model: &ModelId,
    request_id: Option<String>,
) -> Result<TranscriptionResponse, Error> {
    let response: TranscriptionWire = serde_json::from_slice(body).map_err(|source| {
        Error::protocol_violation("Mistral returned invalid transcription JSON").with_source(source)
    })?;
    let mut segments = Vec::new();
    let mut provider = BTreeMap::new();
    if let Some(wire) = response.segments {
        for segment in &wire {
            if let (Some(start), Some(end)) = (segment.start, segment.end) {
                segments.push(TranscriptSegment {
                    start_seconds: start,
                    end_seconds: end,
                    text: segment.text.clone(),
                    confidence: None,
                });
            }
        }
        if wire.iter().any(|segment| {
            segment.start.is_none()
                || segment.end.is_none()
                || segment.speaker_id.is_some()
                || segment.score.is_some()
        }) {
            provider.insert("segments".to_owned(), json!(wire));
        }
    }
    let usage = response.usage.unwrap_or_default();
    if let Some(seconds) = usage.prompt_audio_seconds {
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(Error::protocol_violation(
                "Mistral returned invalid transcription usage duration",
            ));
        }
        provider.insert("prompt_audio_seconds".to_owned(), json!(seconds));
    }
    let decoded = TranscriptionResponse {
        text: response.text,
        language: response.language,
        confidence: None,
        duration_seconds: None,
        segments,
        metadata: ResponseMetadata {
            response_id: None,
            request_id,
            model: Some(super::response_model_id(response.model, model)?),
        },
        usage: Usage::default()
            .with_input_tokens(usage.prompt_tokens)
            .with_output_tokens(usage.completion_tokens)
            .with_total_tokens(usage.total_tokens),
        warnings: Vec::new(),
        provider,
    };
    decoded.validate()?;
    Ok(decoded)
}
