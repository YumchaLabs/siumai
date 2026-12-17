use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use http::header::HeaderValue;
use http::{Method, StatusCode};
use serde::Deserialize;
use serde_json::{Map, Value};
use siumai_core::{
    CallOptions, Error, ErrorKind, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation,
    ProviderOptionError, PublicDiagnosticText, ResponseMetadata, TranscriptSegment,
    TranscriptionLimits, TranscriptionModel, TranscriptionRequest, TranscriptionResponse, Usage,
};
use siumai_transport::{
    ReplaySafety, RequestBody, RequestBuildError, RequestPlan, RequestTarget, ResponseHeaders,
    TransportResponse,
};

use crate::deepgram::options::{
    DeepgramDiarizeModel, DeepgramRedaction, DeepgramSummarizeOption, DeepgramTranscriptionOptions,
};
use crate::deepgram::profile::PROVIDER_ID;
use crate::deepgram::provider::ProviderRuntime;
use crate::deepgram::transcription_metadata;
use siumai_compat_core::http::{
    ErrorCodeAndType, checked_request_id, decode_json, diagnostic_value, first_header_text,
    sensitive_response,
};
use siumai_compat_core::media::{
    accept_headers, contextualize, execute, extended_status_error_kind,
};

const LISTEN_TARGET: &str = "v1/listen";
const SENSITIVE_BODY_LIMIT: usize = 64 * 1024;

/// Prerecorded transcription result with a `Debug` view that reports only the segment count.
#[derive(Clone, PartialEq)]
pub struct DeepgramTranscriptionResponse(TranscriptionResponse);

impl DeepgramTranscriptionResponse {
    /// Borrow the portable response, which contains private transcript data.
    pub fn portable(&self) -> &TranscriptionResponse {
        &self.0
    }

    /// Take ownership of the portable response, which contains private transcript data.
    pub fn into_portable(self) -> TranscriptionResponse {
        self.0
    }

    /// Borrow the available Deepgram-specific results from `provider["deepgram"]`.
    ///
    /// This object can contain private transcript data. See [`DeepgramTranscriptionModel`]
    /// for its keys and how to match speaker labels to portable segments.
    pub fn provider_metadata(&self) -> Option<&Map<String, Value>> {
        self.0.provider.get(PROVIDER_ID)?.as_object()
    }
}

impl fmt::Debug for DeepgramTranscriptionResponse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeepgramTranscriptionResponse")
            .field("segment_count", &self.0.segments.len())
            .finish_non_exhaustive()
    }
}

/// Lightweight final-result transcription handle over a shared Deepgram runtime.
///
/// Aura speech and Flux models are rejected before sending a prerecorded request.
///
/// The portable [`TranscriptionResponse`] exposes available Deepgram results in
/// `provider["deepgram"]`. The object can contain `summary`, `topics`, `intents`, `sentiments`,
/// `entities`, `paragraphs`, `speaker_labels`, and per-feature `usage`. Entities and paragraphs
/// come from the first channel's first alternative. A speaker label contains a zero-based
/// `segment_index` into the portable word segments, a `speaker` ID, and `speaker_confidence`
/// when reported.
/// `usage` reports available token counts and model UUIDs for `summary`, `topics`, `intents`,
/// and `sentiment`.
///
/// Use [`Self::transcribe_prerecorded`] for a result with redacted `Debug` output.
#[derive(Clone)]
pub struct DeepgramTranscriptionModel {
    pub(crate) runtime: Arc<ProviderRuntime>,
    descriptor: ModelDescriptor,
}

impl DeepgramTranscriptionModel {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>, model: ModelId) -> Self {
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
        options: &DeepgramTranscriptionOptions,
    ) -> Result<RequestPlan, Error> {
        let model = self.model_id().as_str();
        if model == "aura" || model.starts_with("aura-") || super::models::is_flux(model) {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Deepgram Aura and Flux models are not callable through the prerecorded /v1/listen adapter",
            ));
        }
        if request.prompt().is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Deepgram prerecorded transcription does not support prompt guidance",
            ));
        }
        if request.language().is_some() && options.detect_language() == Some(true) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Deepgram language and automatic language detection are mutually exclusive",
            ));
        }

        if request.language() != Some("multi")
            && options
                .language_hints
                .as_ref()
                .is_some_and(|hints| !hints.is_empty())
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Deepgram language hints require language=multi",
            ));
        }

        let target = RequestTarget::new(build_target(self.model_id(), request, options))
            .map_err(request_build_error)?;
        let content_type = HeaderValue::from_str(request.media_type()).map_err(|source| {
            Error::new(
                ErrorKind::InvalidInput,
                "transcription media type cannot be encoded as an HTTP header",
            )
            .with_source(source)
        })?;
        let headers = accept_headers("application/json").map_err(request_build_error)?;
        RequestPlan::new(Method::POST, target)
            .with_headers(headers)
            .with_body(RequestBody::bytes_with_content_type(
                request.audio().clone(),
                content_type,
            ))
            .with_replay_safety(ReplaySafety::Never)
            .map_err(request_build_error)
    }

    /// Transcribe prerecorded audio and return the Deepgram result with redacted `Debug` output.
    pub async fn transcribe_prerecorded(
        &self,
        request: TranscriptionRequest,
        call: CallOptions,
    ) -> Result<DeepgramTranscriptionResponse, Error> {
        let call = call.resolve_deadline().map_err(Error::from)?;
        let with_context =
            |error| contextualize(error, ModelOperation::Transcribe, &self.descriptor);
        self.limits().validate(&request).map_err(with_context)?;
        let options = self
            .runtime
            .options(self, &call)
            .map_err(option_error)
            .map_err(with_context)?;
        let plan = self.plan(&request, &options).map_err(with_context)?;
        let response = execute(&self.runtime.transport, plan, call, provider_response_error)
            .await
            .map_err(with_context)?;
        decode_response(self.model_id(), response)
            .map(DeepgramTranscriptionResponse)
            .map_err(with_context)
    }
}

siumai_compat_core::media::impl_model_descriptor!(DeepgramTranscriptionModel);

#[async_trait]
impl TranscriptionModel for DeepgramTranscriptionModel {
    fn limits(&self) -> TranscriptionLimits {
        siumai_compat_core::media::transcription_limits(&self.runtime.transport)
    }

    async fn transcribe(
        &self,
        request: TranscriptionRequest,
        call: CallOptions,
    ) -> Result<TranscriptionResponse, Error> {
        self.transcribe_prerecorded(request, call)
            .await
            .map(DeepgramTranscriptionResponse::into_portable)
    }
}

fn build_target(
    model: &ModelId,
    request: &TranscriptionRequest,
    options: &DeepgramTranscriptionOptions,
) -> String {
    let mut query = url::form_urlencoded::Serializer::new(String::new());
    query.append_pair("model", model.as_str());
    if let Some(language) = request.language() {
        query.append_pair("language", language);
    }
    append_bool(&mut query, "detect_language", options.detect_language);
    append_bool(&mut query, "smart_format", options.smart_format);
    append_bool(&mut query, "punctuate", options.punctuate);
    append_bool(&mut query, "paragraphs", options.paragraphs);
    if let Some(summarize) = options.summarize {
        query.append_pair(
            "summarize",
            match summarize {
                DeepgramSummarizeOption::Disabled => "false",
                DeepgramSummarizeOption::Version2 => "v2",
            },
        );
    }
    append_bool(&mut query, "topics", options.topics);
    append_bool(&mut query, "intents", options.intents);
    append_bool(&mut query, "sentiment", options.sentiment);
    append_bool(&mut query, "detect_entities", options.detect_entities);
    if let Some(redaction) = &options.redact {
        match redaction {
            DeepgramRedaction::Single(value) => {
                query.append_pair("redact", value);
            }
            DeepgramRedaction::Multiple(values) => {
                for value in values {
                    query.append_pair("redact", value);
                }
            }
        }
    }
    append_text(&mut query, "replace", options.replace.as_deref());
    append_text(&mut query, "search", options.search.as_deref());
    if let Some(keyterms) = &options.keyterm {
        query.extend_pairs(keyterms.as_slice().iter().map(|term| ("keyterm", term)));
    }
    if let Some(codes) = &options.language_hints {
        query.extend_pairs(codes.iter().map(|code| ("language_hint", code)));
    }
    append_bool(&mut query, "redact_usage", options.redact_usage);
    append_bool(&mut query, "mip_opt_out", options.mip_opt_out);
    if let Some(model) = options.diarize_model {
        query.append_pair(
            "diarize_model",
            match model {
                DeepgramDiarizeModel::Latest => "latest",
                DeepgramDiarizeModel::V1 => "v1",
                DeepgramDiarizeModel::V2 => "v2",
            },
        );
    }
    append_bool(&mut query, "utterances", options.utterances);
    if let Some(value) = options.utt_split {
        query.append_pair("utt_split", &value.to_string());
    }
    append_bool(&mut query, "filler_words", options.filler_words);
    format!("{LISTEN_TARGET}?{}", query.finish())
}

fn append_bool<T>(
    query: &mut url::form_urlencoded::Serializer<'_, T>,
    name: &str,
    value: Option<bool>,
) where
    T: url::form_urlencoded::Target,
{
    if let Some(value) = value {
        query.append_pair(name, if value { "true" } else { "false" });
    }
}

fn append_text<T>(
    query: &mut url::form_urlencoded::Serializer<'_, T>,
    name: &str,
    value: Option<&str>,
) where
    T: url::form_urlencoded::Target,
{
    if let Some(value) = value {
        query.append_pair(name, value);
    }
}

fn decode_response(
    requested_model: &ModelId,
    response: TransportResponse,
) -> Result<TranscriptionResponse, Error> {
    let (_, headers, body) = response.into_parts();
    let raw: Value = decode_json(&body, "Deepgram returned malformed transcription JSON")?;
    let wire = DeepgramResponse::deserialize(&raw).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "Deepgram transcription response does not match the wire contract",
        )
        .with_source(source)
    })?;
    let channel = wire.results.channels.into_iter().next().ok_or_else(|| {
        Error::protocol_violation("Deepgram transcription response has no audio channel")
    })?;
    let alternative = channel.alternatives.into_iter().next().ok_or_else(|| {
        Error::protocol_violation("Deepgram transcription response has no alternative")
    })?;
    let segments = alternative
        .words
        .into_iter()
        .map(|word| TranscriptSegment {
            start_seconds: word.start,
            end_seconds: word.end,
            text: word.punctuated_word.unwrap_or(word.word),
            confidence: word.confidence,
        })
        .collect();
    let duration_seconds = wire
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.duration);
    let body_request_id = wire
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.request_id.clone());
    let request_id = checked_request_id(
        body_request_id.or_else(|| response_request_id(&headers)),
        "Deepgram response contains an invalid request identifier",
    )?;
    let mut usage = Usage::default();
    if let Some(duration) = duration_seconds {
        usage
            .provider
            .insert("audio_duration_seconds".to_string(), Value::from(duration));
    }
    let mut result = TranscriptionResponse {
        text: alternative.transcript,
        language: channel.detected_language,
        confidence: alternative.confidence,
        duration_seconds,
        segments,
        metadata: ResponseMetadata {
            response_id: None,
            request_id,
            model: Some(requested_model.clone()),
        },
        usage,
        warnings: Vec::new(),
        provider: Default::default(),
    };
    result.validate()?;
    if let Some(metadata) = transcription_metadata::decode(&raw) {
        result.provider.insert(PROVIDER_ID.to_string(), metadata);
    }
    result.provider.insert("raw_response".to_string(), raw);
    Ok(result)
}

#[derive(Deserialize)]
struct DeepgramResponse {
    #[serde(default)]
    metadata: Option<DeepgramMetadata>,
    results: DeepgramResults,
}

#[derive(Deserialize)]
struct DeepgramMetadata {
    #[serde(default)]
    request_id: Option<String>,
    #[serde(default)]
    duration: Option<f64>,
}

#[derive(Deserialize)]
struct DeepgramResults {
    channels: Vec<DeepgramChannel>,
}

#[derive(Deserialize)]
struct DeepgramChannel {
    #[serde(default)]
    detected_language: Option<String>,
    alternatives: Vec<DeepgramAlternative>,
}

#[derive(Deserialize)]
struct DeepgramAlternative {
    transcript: String,
    #[serde(default)]
    confidence: Option<f64>,
    #[serde(default)]
    words: Vec<DeepgramWord>,
}

#[derive(Deserialize)]
struct DeepgramWord {
    word: String,
    #[serde(default)]
    punctuated_word: Option<String>,
    start: f64,
    end: f64,
    #[serde(default)]
    confidence: Option<f64>,
}

fn option_error(source: ProviderOptionError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Deepgram transcription options are invalid",
    )
    .with_source(source)
}

fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Deepgram transcription request violates the transport contract",
    )
    .with_source(source)
}

fn provider_response_error(response: TransportResponse) -> Error {
    let (status, headers, body) = response.into_parts();
    let parsed = serde_json::from_slice::<DeepgramErrorResponse>(&body).ok();
    let request_id = parsed
        .as_ref()
        .and_then(DeepgramErrorResponse::request_id)
        .map(str::to_owned)
        .or_else(|| response_request_id(&headers));
    let provider_code = parsed
        .as_ref()
        .and_then(DeepgramErrorResponse::provider_code);
    let provider_type = parsed
        .as_ref()
        .and_then(DeepgramErrorResponse::provider_type);
    let mut diagnostics = headers
        .diagnostics()
        .with_status(status.as_u16())
        .with_body_truncated(body.len() > SENSITIVE_BODY_LIMIT);
    if let Some(value) = request_id.and_then(public_text) {
        diagnostics = diagnostics.with_request_id(value);
    }
    if let Some(value) = provider_code.and_then(public_text) {
        diagnostics = diagnostics.with_provider_code(value);
    }
    if let Some(value) = provider_type.and_then(public_text) {
        diagnostics = diagnostics.with_provider_type(value);
    }
    Error::new(
        transcription_error_kind(status),
        "Deepgram rejected transcription",
    )
    .with_diagnostics(diagnostics)
    .with_sensitive_response(sensitive_response(&headers, &body, SENSITIVE_BODY_LIMIT))
}

#[derive(Deserialize)]
struct DeepgramErrorResponse {
    #[serde(default)]
    error: Option<ErrorCodeAndType>,
    #[serde(default)]
    err_code: Option<Value>,
    #[serde(default)]
    request_id: Option<String>,
}

impl DeepgramErrorResponse {
    fn request_id(&self) -> Option<&str> {
        self.request_id.as_deref()
    }

    fn provider_code(&self) -> Option<String> {
        self.err_code
            .as_ref()
            .and_then(diagnostic_value)
            .or_else(|| {
                self.error
                    .as_ref()
                    .and_then(|error| error.code.as_ref())
                    .and_then(diagnostic_value)
            })
    }

    fn provider_type(&self) -> Option<String> {
        self.error.as_ref().and_then(|error| error.kind.clone())
    }
}

fn public_text(value: String) -> Option<PublicDiagnosticText> {
    PublicDiagnosticText::new(value).ok()
}

fn transcription_error_kind(status: StatusCode) -> ErrorKind {
    match status {
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => ErrorKind::Provider,
        _ => extended_status_error_kind(status),
    }
}

fn response_request_id(headers: &ResponseHeaders) -> Option<String> {
    first_header_text(headers, &["x-request-id", "dg-request-id", "request-id"]).map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use crate::request_target;
    use std::time::Instant;
    use wiremock::matchers::{body_string, header, method};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use bytes::Bytes;
    use serde_json::json;
    use siumai_core::{Cancellation, ErrorDetail, ResourceKind, UsageValue};
    use siumai_transport::{EndpointConfig, TransportLimits};

    use crate::deepgram::{DeepgramCredential, DeepgramProvider};

    use super::*;

    fn provider_at(base_url: &str) -> DeepgramProvider {
        DeepgramProvider::builder(DeepgramCredential::api_key("test-key"))
            .with_endpoint(EndpointConfig::local_explicit(base_url).unwrap())
            .build()
            .unwrap()
    }

    fn response_fixture(duration: Option<f64>) -> String {
        let metadata = duration.map_or_else(
            || serde_json::json!({"request_id": "request-1"}),
            |duration| serde_json::json!({"request_id": "request-1", "duration": duration}),
        );
        serde_json::json!({
            "metadata": metadata,
            "results": {
                "channels": [{
                    "detected_language": "en",
                    "alternatives": [{
                        "transcript": "hello world",
                        "confidence": 0.98,
                        "words": [
                            {"word": "hello", "punctuated_word": "Hello", "start": 0.0, "end": 0.4, "confidence": 0.97},
                            {"word": "world", "punctuated_word": "world.", "start": 0.4, "end": 0.8, "confidence": 0.99}
                        ]
                    }]
                }]
            }
        })
        .to_string()
    }

    #[tokio::test]
    async fn direct_and_registered_models_share_the_authenticated_wire_contract() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target(
                "/v1/listen?model=nova-3&language=en&smart_format=true&diarize_model=latest",
            ))
            .and(header("authorization", "Token test-key"))
            .and(header("content-type", "audio/wav"))
            .and(header("accept", "application/json"))
            .and(body_string("owned-audio"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(response_fixture(Some(0.8))),
            )
            .expect(2)
            .mount(&server)
            .await;
        let provider = provider_at(&server.uri());
        let provider_options = DeepgramTranscriptionOptions::new()
            .with_smart_format(true)
            .with_diarize_model(DeepgramDiarizeModel::Latest);
        let request = TranscriptionRequest::new(Bytes::from_static(b"owned-audio"), "audio/wav")
            .unwrap()
            .with_language("en")
            .unwrap();
        let direct = provider.transcription("nova-3").unwrap();
        let call = CallOptions::default()
            .with_provider_options_for(&direct, &provider_options)
            .unwrap();
        let direct_response = direct
            .transcribe(request.clone(), call.clone())
            .await
            .unwrap();
        let erased = provider
            .registration()
            .transcription_model(ModelId::new("nova-3").unwrap())
            .unwrap();
        let erased_response = erased.transcribe(request, call).await.unwrap();

        assert_eq!(direct_response, erased_response);
        assert_eq!(direct_response.text, "hello world");
        assert_eq!(direct_response.segments[0].text, "Hello");
        assert_eq!(
            direct_response.metadata.request_id.as_deref(),
            Some("request-1")
        );
        assert_eq!(direct_response.duration_seconds, Some(0.8));
        assert_eq!(
            direct_response.usage.provider["audio_duration_seconds"],
            serde_json::json!(0.8)
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn prerecorded_audio_intelligence_is_available_on_native_and_portable_results() {
        let wire = json!({
            "metadata": {
                "request_id": "request-intelligence",
                "duration": 1.1,
                "summary_info": {"model_uuid": "summary-model", "input_tokens": 42, "output_tokens": 8},
                "topics_info": {"model_uuid": "topics-model", "input_tokens": 3, "output_tokens": 1},
                "intents_info": {"model_uuid": "intents-model", "input_tokens": 3, "output_tokens": 0},
                "sentiment_info": {"model_uuid": "sentiment-model", "input_tokens": 3}
            },
            "results": {
                "summary": {"short": "private-summary", "result": "success"},
                "topics": {"segments": [{
                    "text": "private-topic-text", "start_word": 0, "end_word": 2,
                    "topics": [{"topic": "Orders", "confidence_score": 0.95}]
                }]},
                "intents": {"segments": [{
                    "text": "private-intent-text", "start_word": 0, "end_word": 2,
                    "intents": [{"intent": "Order items", "confidence_score": 0.92}]
                }]},
                "sentiments": {
                    "segments": [{"text": "private-sentiment-text", "start_word": 0, "end_word": 2,
                                  "sentiment": "positive", "sentiment_score": 0.6}],
                    "average": {"sentiment": "positive", "sentiment_score": 0.6}
                },
                "channels": [{"detected_language": "en", "alternatives": [{
                    "transcript": "private-transcript",
                    "confidence": 0.98,
                    "words": [
                        {"word": "buy", "punctuated_word": "Buy", "start": 0.0, "end": 0.3,
                         "speaker": 0, "speaker_confidence": 0.96},
                        {"word": "twenty", "start": 0.3, "end": 0.8},
                        {"word": "three", "punctuated_word": "three.", "start": 0.8, "end": 1.1, "speaker": 1}
                    ],
                    "entities": [{
                        "label": "CARDINAL", "value": "23", "raw_value": "twenty three",
                        "confidence": 0.98, "start_word": 1, "end_word": 2
                    }],
                    "paragraphs": {
                        "transcript": "private-paragraph-transcript",
                        "paragraphs": [{"speaker": 0, "num_words": 3, "start": 0.0, "end": 1.1,
                                        "sentences": [{"text": "private-sentence", "start": 0.0, "end": 1.1}]}]
                    }
                }]}]
            }
        });
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target(concat!(
                "/v1/listen?model=nova-3&smart_format=true&paragraphs=true&summarize=v2",
                "&topics=true&intents=true&sentiment=true&detect_entities=true&redact_usage=true&diarize_model=v2"
            )))
            .respond_with(ResponseTemplate::new(200).set_body_json(&wire))
            .expect(2)
            .mount(&server)
            .await;
        let model = provider_at(&server.uri()).transcription("nova-3").unwrap();
        let options = DeepgramTranscriptionOptions::new()
            .with_smart_format(true)
            .with_paragraphs(true)
            .with_summarize(DeepgramSummarizeOption::Version2)
            .with_topics(true)
            .with_intents(true)
            .with_sentiment(true)
            .with_detect_entities(true)
            .with_redact_usage(true)
            .with_diarize_model(DeepgramDiarizeModel::V2);
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let audio = TranscriptionRequest::new(Bytes::from_static(b"audio"), "audio/wav").unwrap();
        let result = model
            .transcribe_prerecorded(audio.clone(), call.clone())
            .await
            .unwrap();

        let metadata = result.provider_metadata().unwrap();
        for key in ["summary", "topics", "intents", "sentiments"] {
            assert_eq!(metadata[key], wire["results"][key]);
        }
        let alternative = &wire["results"]["channels"][0]["alternatives"][0];
        assert_eq!(metadata["entities"], alternative["entities"]);
        assert_eq!(metadata["paragraphs"], alternative["paragraphs"]);
        assert_eq!(
            metadata["speaker_labels"],
            json!([
                {"segment_index": 0, "speaker": 0, "speaker_confidence": 0.96},
                {"segment_index": 2, "speaker": 1}
            ])
        );
        let wire_metadata = &wire["metadata"];
        assert_eq!(
            metadata["usage"],
            json!({
                "summary": wire_metadata["summary_info"],
                "topics": wire_metadata["topics_info"],
                "intents": wire_metadata["intents_info"],
                "sentiment": wire_metadata["sentiment_info"]
            })
        );
        let portable = result.portable();
        assert_eq!(portable.segments[0].text, "Buy");
        assert_eq!(portable.segments[2].text, "three.");
        assert_eq!(portable.usage.input_tokens, UsageValue::Unknown);
        assert_eq!(
            portable.usage.provider["audio_duration_seconds"],
            json!(1.1)
        );
        assert_eq!(portable.provider["raw_response"], wire);
        let debug = format!("{result:?}");
        assert!(debug.contains("segment_count: 3"));
        assert!(!debug.contains("private-"));
        assert!(!debug.contains("twenty three"));
        assert_eq!(
            model.transcribe(audio, call).await.unwrap(),
            result.into_portable()
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn nova_3_sends_repeated_keyterms_and_language_hints() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target(concat!("/v1/listen?model=nova-3&language=multi&keyterm=coffee+shop&keyterm=tea+house",
                "&language_hint=en&language_hint=es&redact_usage=true&mip_opt_out=true&diarize_model=v2")))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(response_fixture(None)),
            )
            .expect(1)
            .mount(&server)
            .await;
        let model = provider_at(&server.uri())
            .default_transcription_model()
            .unwrap();
        let options = DeepgramTranscriptionOptions::new()
            .with_keyterms(["coffee shop", "tea house"])
            .with_language_hints(["en", "es"])
            .with_redact_usage(true)
            .with_mip_opt_out(true)
            .with_diarize_model(DeepgramDiarizeModel::V2);
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let audio = TranscriptionRequest::new(Bytes::from_static(b"audio"), "audio/wav")
            .unwrap()
            .with_language("multi")
            .unwrap();
        let response = model.transcribe(audio, call).await.unwrap();
        assert_eq!(response.text, "hello world");
        server.verify().await;
    }

    #[tokio::test]
    async fn language_hints_reject_fixed_or_unspecified_language_before_transport() {
        let server = wiremock::MockServer::start().await;
        let model = provider_at(&server.uri())
            .default_transcription_model()
            .unwrap();
        let options = DeepgramTranscriptionOptions::new().with_language_hints(["en", "es"]);
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let audio = TranscriptionRequest::new(Bytes::from_static(b"audio"), "audio/wav").unwrap();
        for request in [audio.clone().with_language("en").unwrap(), audio] {
            let error = model.transcribe(request, call.clone()).await.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
            assert!(error.to_string().contains("require language=multi"));
        }
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[test]
    fn empty_audio_is_rejected_before_a_model_call() {
        let error = TranscriptionRequest::new(Bytes::new(), "audio/wav").unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    #[tokio::test]
    async fn model_limit_and_unsupported_prompt_are_typed() {
        let limits = TransportLimits {
            max_request_bytes: 4,
            ..TransportLimits::default()
        };
        let provider = DeepgramProvider::builder(DeepgramCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit("http://127.0.0.1:9").unwrap())
            .with_http_transport_settings(
                siumai_transport::ProviderHttpTransportSettings::default()
                    .with_limits(limits)
                    .unwrap(),
            )
            .build()
            .unwrap();
        let model = provider.transcription("nova-3").unwrap();
        let error = model
            .transcribe(
                TranscriptionRequest::new(Bytes::from_static(b"12345"), "audio/wav").unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::LimitExceeded);
        assert!(matches!(
            error.detail(),
            Some(ErrorDetail::LimitExceeded {
                resource: ResourceKind::TranscriptionAudioBytes,
                actual: 5,
                maximum: 4
            })
        ));

        let error = model
            .transcribe(
                TranscriptionRequest::new(Bytes::from_static(b"1234"), "audio/wav")
                    .unwrap()
                    .with_prompt("names: Ada")
                    .unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert_eq!(error.context().operation, Some(ModelOperation::Transcribe));
    }

    #[tokio::test]
    async fn absent_duration_preserves_unknown_usage() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1/listen?model=nova-3"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(response_fixture(None)),
            )
            .expect(1)
            .mount(&server)
            .await;
        let response = provider_at(&server.uri())
            .transcription("nova-3")
            .unwrap()
            .transcribe(
                TranscriptionRequest::new(Bytes::from_static(b"audio"), "audio/wav").unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap();

        assert_eq!(response.duration_seconds, None);
        assert_eq!(response.usage.audio_input_tokens, UsageValue::Unknown);
        assert!(!response.provider.contains_key("deepgram"));
        assert!(
            !response
                .usage
                .provider
                .contains_key("audio_duration_seconds")
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn cancellation_and_deadline_reach_the_shared_transport() {
        let provider = provider_at("http://127.0.0.1:9");
        let model = provider.transcription("nova-3").unwrap();
        let request = TranscriptionRequest::new(Bytes::from_static(b"audio"), "audio/wav").unwrap();
        let cancellation = Cancellation::new();
        cancellation.cancel();
        let error = model
            .transcribe(
                request.clone(),
                CallOptions::default().with_cancellation(cancellation),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        assert_eq!(
            error.context().provider.as_ref().map(|id| id.as_str()),
            Some("deepgram")
        );

        let error = model
            .transcribe(
                request,
                CallOptions::default().with_deadline(Instant::now()),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Timeout);
    }

    #[tokio::test]
    async fn provider_errors_are_typed_bounded_and_redacted_by_default() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1/listen?model=nova-3"))
            .respond_with(
                ResponseTemplate::new(400)
                    .insert_header("content-type", "application/json")
                    .insert_header("x-request-id", "request-400")
                    .insert_header("retry-after", "7")
                    .insert_header("x-secret", "canary-header-secret")
                    .set_body_bytes(r#"{"err_code":"INVALID_AUDIO","err_msg":"canary-body-secret","request_id":"request-400"}"#),
            )
            .expect(1)
            .mount(&server)
            .await;
        let error = provider_at(&server.uri())
            .transcription("nova-3")
            .unwrap()
            .transcribe(
                TranscriptionRequest::new(Bytes::from_static(b"audio"), "audio/wav").unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Provider);
        let diagnostics = error.diagnostics().unwrap();
        assert_eq!(diagnostics.status(), Some(400));
        assert_eq!(diagnostics.provider_code(), Some("INVALID_AUDIO"));
        assert_eq!(diagnostics.request_id(), Some("request-400"));
        assert_eq!(
            diagnostics.retry_after(),
            Some(std::time::Duration::from_secs(7))
        );
        let debug = format!("{error:?}");
        assert!(!debug.contains("canary-header-secret"));
        assert!(!debug.contains("canary-body-secret"));
        assert!(
            std::str::from_utf8(error.sensitive_response().unwrap().expose().1)
                .unwrap()
                .contains("canary-body-secret")
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn non_idempotent_audio_post_is_never_replayed() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1/listen?model=nova-3"))
            .respond_with(
                ResponseTemplate::new(500)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(r#"{"err_code":"UNAVAILABLE"}"#),
            )
            .expect(1)
            .mount(&server)
            .await;
        let error = provider_at(&server.uri())
            .transcription("nova-3")
            .unwrap()
            .transcribe(
                TranscriptionRequest::new(Bytes::from_static(b"audio"), "audio/wav").unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Unavailable);
        assert!(error.is_retryable());
        server.verify().await;
    }

    #[tokio::test]
    async fn request_bytes_outlive_the_source_buffer_and_cross_a_task_boundary() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1/listen?model=future-model"))
            .and(body_string("owned-copy"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(response_fixture(Some(0.8))),
            )
            .expect(1)
            .mount(&server)
            .await;
        let source = b"owned-copy".to_vec();
        let audio = Bytes::copy_from_slice(&source);
        drop(source);
        let model = provider_at(&server.uri())
            .transcription("future-model")
            .unwrap();
        let response = tokio::spawn(async move {
            model
                .transcribe(
                    TranscriptionRequest::new(audio, "audio/wav").unwrap(),
                    CallOptions::default(),
                )
                .await
        })
        .await
        .unwrap()
        .unwrap();

        assert!(response.warnings.is_empty());
        server.verify().await;
    }

    #[tokio::test]
    async fn malformed_success_is_a_protocol_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1/listen?model=nova-3"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(r#"{"results":{"channels":[]}}"#),
            )
            .expect(1)
            .mount(&server)
            .await;
        let error = provider_at(&server.uri())
            .transcription("nova-3")
            .unwrap()
            .transcribe(
                TranscriptionRequest::new(Bytes::from_static(b"audio"), "audio/wav").unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
        server.verify().await;
    }

    #[tokio::test]
    async fn malformed_transcription_errors_hide_private_wire_values() {
        let server = MockServer::start().await;
        let mut wire: Value = serde_json::from_str(&response_fixture(None)).unwrap();
        wire["results"]["channels"][0]["alternatives"][0]["words"][0]["start"] =
            json!("private-start-time");
        Mock::given(method("POST"))
            .and(request_target("/v1/listen?model=nova-3"))
            .respond_with(ResponseTemplate::new(200).set_body_json(wire))
            .mount(&server)
            .await;
        let model = provider_at(&server.uri()).transcription("nova-3").unwrap();
        let audio = TranscriptionRequest::new(Bytes::from_static(b"audio"), "audio/wav").unwrap();
        let error = model
            .transcribe(audio, CallOptions::default())
            .await
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Protocol);
        let source = std::error::Error::source(&error).unwrap();
        for diagnostic in [format!("{error:?}"), error.to_string(), source.to_string()] {
            assert!(!diagnostic.contains("private-start-time"));
        }
    }

    #[tokio::test]
    async fn intelligence_payload_respects_the_transport_response_limit() {
        let server = MockServer::start().await;
        let mut wire: Value = serde_json::from_str(&response_fixture(None)).unwrap();
        wire["results"]["summary"] = json!({"short": "a".repeat(1024)});
        Mock::given(method("POST"))
            .and(request_target("/v1/listen?model=nova-3"))
            .respond_with(ResponseTemplate::new(200).set_body_json(wire))
            .mount(&server)
            .await;
        let limits = TransportLimits {
            max_response_bytes: 768,
            ..TransportLimits::default()
        };
        let provider = DeepgramProvider::builder(DeepgramCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit(server.uri()).unwrap())
            .with_http_transport_settings(
                siumai_transport::ProviderHttpTransportSettings::default()
                    .with_limits(limits)
                    .unwrap(),
            )
            .build()
            .unwrap();
        let model = provider.transcription("nova-3").unwrap();
        let audio = TranscriptionRequest::new(Bytes::from_static(b"audio"), "audio/wav").unwrap();
        let error = model
            .transcribe(audio, CallOptions::default())
            .await
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::ResponseLimit);
        assert!(error.diagnostics().unwrap().body_truncated());
    }

    #[test]
    fn native_query_encoding_preserves_repeated_redaction_values() {
        let request = TranscriptionRequest::new(Bytes::from_static(b"audio"), "audio/wav").unwrap();
        let options = DeepgramTranscriptionOptions::new()
            .with_redactions(["pci", "numbers"])
            .with_diarize_model(DeepgramDiarizeModel::V1);

        assert_eq!(
            build_target(&ModelId::new("nova-3").unwrap(), &request, &options),
            "v1/listen?model=nova-3&redact=pci&redact=numbers&diarize_model=v1"
        );
    }

    #[tokio::test]
    async fn prerecorded_adapter_rejects_aura_and_flux_models_before_transport() {
        let server = wiremock::MockServer::start().await;
        let provider = provider_at(&server.uri());
        for model_id in [
            super::super::models::realtime::FLUX,
            super::super::models::realtime::FLUX_GENERAL_EN,
            super::super::models::realtime::FLUX_GENERAL_MULTI,
            "flux-fixture-voice",
            super::super::models::speech::AURA_2_APOLLO_EN,
            "aura-2-fixture-voice",
        ] {
            let error = provider
                .transcription(model_id)
                .unwrap()
                .transcribe(
                    TranscriptionRequest::new(Bytes::from_static(b"audio"), "audio/wav").unwrap(),
                    CallOptions::default(),
                )
                .await
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Unsupported);
        }
        assert!(server.received_requests().await.unwrap().is_empty());
    }
}
