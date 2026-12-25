//! Streaming speech synthesis (WebSocket `stream-input` & HTTP `/stream`) and Scribe Realtime
//! WebSocket transcription for ElevenLabs.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use base64::{Engine, engine::general_purpose::STANDARD};
use bytes::Bytes;
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use siumai_core::{
    AudioChunkStream, CallOptions, Error, ErrorContext, ErrorKind, Model, ModelDescriptor,
    ModelFamily, ModelId, ModelOperation, PublicDiagnosticText, ResponseDiagnostics,
    ResponseMetadata, SpeechLimits, SpeechRequest, SpeechStream, SpeechStreamCompletion,
    SpeechStreamEvent, SpeechStreamTerminal, StreamingSpeechModel, StreamingTranscriptionModel,
    StreamingTranscriptionRequest, TranscriptSegment, TranscriptionStream,
    TranscriptionStreamCompletion, TranscriptionStreamEvent, TranscriptionStreamTerminal, Usage,
    Warning, established_speech_stream, established_transcription_stream,
};
use siumai_transport::framing::WebSocketFrame;
use siumai_transport::{ReplaySafety, RequestHeaders};

use siumai_compat_core::http::{CapturedResponse, status_diagnostics};
use siumai_compat_core::media::{accept_headers, post_json};

use crate::build_websocket_transport;

use super::model::{
    inferred_media_type, normalize_output_format, option_error, request_build_error,
    request_serialization_error, response_request_id, sample_rate,
};
use super::options::ElevenLabsSpeechOptions;
use super::provider::{ProviderRuntime, TranscriptionRuntime, normalized_voice_id};
use super::{models, native_status_error_kind};

const MAX_OUTBOUND_AUDIO_CHUNK_BYTES: usize = 1024 * 1024;
const MAX_ACCUMULATED_TRANSCRIPT_BYTES: usize = 8 * 1024 * 1024;
const MAX_ACCUMULATED_SEGMENTS: usize = 100_000;

struct AbortOnDrop(Option<tokio::task::JoinHandle<()>>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

/// Lightweight streaming speech handle over ElevenLabs WebSocket `stream-input`
/// (`/v1/text-to-speech/{voice_id}/stream-input`) and HTTP chunked streaming
/// (`/v1/text-to-speech/{voice_id}/stream`).
#[derive(Clone)]
pub struct ElevenLabsStreamingSpeechModel {
    runtime: Arc<ProviderRuntime>,
    descriptor: ModelDescriptor,
}

impl ElevenLabsStreamingSpeechModel {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.streaming_speech_scope.clone(),
            model,
            ModelFamily::Speech,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }

    fn validate_common(&self, request: &SpeechRequest) -> Result<(String, String), Error> {
        if request.instructions().is_some() {
            return Err(Error::unsupported(
                "ElevenLabs streaming speech synthesis does not support free-form instructions",
            ));
        }
        let model = self.model_id().as_str();
        if models::is_transcription(model) {
            return Err(Error::unsupported(
                "ElevenLabs Scribe models are not callable through streaming text-to-speech",
            ));
        }
        if matches!(model, models::MUSIC_V2_5 | models::ELEVEN_TEXT_TO_SOUND_V3) {
            return Err(Error::unsupported(
                "ElevenLabs music and sound-effects models are not callable through streaming text-to-speech",
            ));
        }
        if request.speed().is_some() && model == models::ELEVEN_V4 {
            return Err(Error::unsupported(
                "Eleven v4 does not support speaking speed",
            ));
        }
        let voice = request.voice().unwrap_or(&self.runtime.default_voice);
        let voice = normalized_voice_id(voice).ok_or_else(|| {
            Error::invalid_input("ElevenLabs voice ID contains invalid path characters")
        })?;
        let output_format = normalize_output_format(request.format())?;
        Ok((voice, output_format))
    }

    /// Stream synthesized speech over ElevenLabs's HTTP chunked streaming endpoint
    /// (`POST /v1/text-to-speech/{voice_id}/stream`).
    pub async fn stream_speech_http(
        &self,
        request: SpeechRequest,
        options: CallOptions,
    ) -> Result<SpeechStream, Error> {
        let descriptor = self.descriptor.clone();
        let with_context = move |error: Error| {
            with_model_context(error, &descriptor, ModelOperation::SynthesizeSpeech)
        };
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(&with_context)?;
        self.limits().validate(&request).map_err(&with_context)?;
        let provider_options = self
            .runtime
            .merge_options(self, &options)
            .map_err(option_error)
            .map_err(&with_context)?;
        let (voice, output_format) = self.validate_common(&request).map_err(&with_context)?;

        let mut body = provider_options
            .body_fields()
            .map_err(request_serialization_error)
            .map_err(&with_context)?;
        body.insert("text".to_owned(), Value::String(request.text().to_owned()));
        body.insert(
            "model_id".to_owned(),
            Value::String(self.model_id().as_str().to_owned()),
        );
        if let Some(language) = request.language() {
            body.insert(
                "language_code".to_owned(),
                Value::String(language.to_owned()),
            );
        }
        let voice_settings =
            build_voice_settings(&provider_options, request.speed()).map_err(&with_context)?;
        if !voice_settings.is_empty() {
            body.insert("voice_settings".to_owned(), Value::Object(voice_settings));
        }

        let mut target = format!("v1/text-to-speech/{voice}/stream?output_format={output_format}");
        if let Some(enable_logging) = provider_options.enable_logging() {
            target.push_str("&enable_logging=");
            target.push_str(if enable_logging { "true" } else { "false" });
        }
        let headers = accept_headers("audio/*")
            .map_err(request_build_error)
            .map_err(&with_context)?;
        let plan = post_json(&target, headers, &Value::Object(body), ReplaySafety::Never)
            .map_err(request_build_error)
            .map_err(&with_context)?;

        let cancellation = options.cancellation().clone();
        let response = self
            .runtime
            .transport
            .execute_stream(plan, options)
            .await
            .map_err(&with_context)?;
        if !response.status().is_success() {
            let error = match CapturedResponse::from_stream(response).await {
                Ok(captured) => captured_speech_error(captured),
                Err(error) => error,
            };
            return Err(with_context(error));
        }
        let (_, response_headers, mut body_stream) = response.into_parts();
        let request_id = response_request_id(&response_headers);
        let media_type = response_headers
            .expose()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.split(';').next())
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| inferred_media_type(&output_format).to_owned());
        let rate = sample_rate(&output_format);
        let model_id = self.model_id().clone();
        let char_count = request.text().chars().count() as u64;
        let descriptor = self.descriptor.clone();

        Ok(established_speech_stream(cancellation, move |_| {
            async_stream::try_stream! {
                let with_context = |error: Error| {
                    with_model_context(error, &descriptor, ModelOperation::SynthesizeSpeech)
                };
                yield SpeechStreamEvent::Started {
                    media_type,
                    sample_rate_hz: rate,
                    metadata: ResponseMetadata {
                        response_id: None,
                        request_id: request_id.clone(),
                        model: Some(model_id.clone()),
                    },
                };
                let mut total_bytes = 0usize;
                while let Some(chunk) = body_stream.next().await {
                    let chunk = chunk.map_err(&with_context)?;
                    if !chunk.is_empty() {
                        total_bytes = total_bytes.saturating_add(chunk.len());
                        yield SpeechStreamEvent::AudioDelta { chunk };
                    }
                }
                if total_bytes == 0 {
                    Err(with_context(Error::protocol_violation(
                        "ElevenLabs HTTP speech stream returned empty audio",
                    )))?;
                }
                let mut provider = BTreeMap::new();
                provider.insert("output_format".to_owned(), Value::String(output_format));
                provider.insert("voice_id".to_owned(), Value::String(voice));
                provider.insert("input_characters".to_owned(), Value::from(char_count));
                let mut completion = SpeechStreamCompletion::new(Usage::default());
                completion.metadata = ResponseMetadata {
                    response_id: None,
                    request_id,
                    model: Some(model_id),
                };
                completion.provider = provider;
                yield SpeechStreamEvent::Terminal(SpeechStreamTerminal::Completed(Box::new(
                    completion,
                )));
            }
        }))
    }
}

impl fmt::Debug for ElevenLabsStreamingSpeechModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ElevenLabsStreamingSpeechModel")
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl Model for ElevenLabsStreamingSpeechModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl StreamingSpeechModel for ElevenLabsStreamingSpeechModel {
    fn limits(&self) -> SpeechLimits {
        self.runtime.speech_limits(self.model_id())
    }

    async fn stream_speech(
        &self,
        request: SpeechRequest,
        options: CallOptions,
    ) -> Result<SpeechStream, Error> {
        let descriptor = self.descriptor.clone();
        let with_context = move |error: Error| {
            with_model_context(error, &descriptor, ModelOperation::SynthesizeSpeech)
        };
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(&with_context)?;
        self.limits().validate(&request).map_err(&with_context)?;
        let provider_options = self
            .runtime
            .merge_options(self, &options)
            .map_err(option_error)
            .map_err(&with_context)?;
        let (voice, output_format) = self.validate_common(&request).map_err(&with_context)?;
        let voice_settings =
            build_voice_settings(&provider_options, request.speed()).map_err(&with_context)?;
        let extra_fields = provider_options
            .body_fields()
            .map_err(request_serialization_error)
            .map_err(&with_context)?;

        let target = {
            let mut query = url::form_urlencoded::Serializer::new(String::new());
            query.append_pair("model_id", self.model_id().as_str());
            query.append_pair("output_format", &output_format);
            query.append_pair("sync_alignment", "true");
            if let Some(language) = request.language() {
                query.append_pair("language_code", language);
            }
            if let Some(enable_logging) = provider_options.enable_logging() {
                query.append_pair(
                    "enable_logging",
                    if enable_logging { "true" } else { "false" },
                );
            }
            if let Some(seed) = extra_fields.get("seed").and_then(Value::as_u64) {
                query.append_pair("seed", &seed.to_string());
            }
            if let Some(norm) = extra_fields
                .get("apply_text_normalization")
                .and_then(Value::as_str)
            {
                query.append_pair("apply_text_normalization", norm);
            }
            format!("v1/text-to-speech/{voice}/stream-input?{}", query.finish())
        };
        let transport = build_websocket_transport(
            self.runtime.transport.endpoint(),
            self.runtime.auth.clone(),
            self.runtime.transport.limits().clone(),
            &target,
        )
        .map_err(&with_context)?;
        let cancellation = options.cancellation().clone();
        let connection = transport
            .connect(RequestHeaders::new(), options)
            .await
            .map_err(&with_context)?;

        let (mut sender, mut receiver) = connection.split();
        let media_type = inferred_media_type(&output_format).to_owned();
        let rate = sample_rate(&output_format);
        let model_id = self.model_id().clone();
        let text = request.text().to_owned();
        let char_count = text.chars().count() as u64;
        let descriptor = self.descriptor.clone();

        let mut init_message = Map::new();
        init_message.insert("text".to_owned(), Value::String(" ".to_owned()));
        if !voice_settings.is_empty() {
            init_message.insert("voice_settings".to_owned(), Value::Object(voice_settings));
        }
        if let Some(locators) = extra_fields.get("pronunciation_dictionary_locators") {
            init_message.insert(
                "pronunciation_dictionary_locators".to_owned(),
                locators.clone(),
            );
        }

        Ok(established_speech_stream(cancellation, move |_| {
            async_stream::try_stream! {
                let with_context = |error: Error| {
                    with_model_context(error, &descriptor, ModelOperation::SynthesizeSpeech)
                };
                yield SpeechStreamEvent::Started {
                    media_type,
                    sample_rate_hz: rate,
                    metadata: ResponseMetadata {
                        response_id: None,
                        request_id: None,
                        model: Some(model_id.clone()),
                    },
                };

                sender
                    .send(WebSocketFrame::Text(Value::Object(init_message).to_string()))
                    .await
                    .map_err(&with_context)?;
                sender
                    .send(WebSocketFrame::Text(
                        json!({"text": text, "try_trigger_generation": true, "flush": true})
                            .to_string(),
                    ))
                    .await
                    .map_err(&with_context)?;
                sender
                    .send(WebSocketFrame::Text(r#"{"text":""}"#.to_owned()))
                    .await
                    .map_err(&with_context)?;

                let mut max_end_seconds: Option<f64> = None;
                let mut total_audio_bytes: usize = 0;

                while let Some(frame) = receiver.next().await.map_err(&with_context)? {
                    match frame {
                        WebSocketFrame::Text(payload) => {
                            let raw: Value = serde_json::from_str(&payload).map_err(|source| {
                                with_context(
                                    Error::protocol_violation(
                                        "ElevenLabs streaming speech returned invalid JSON",
                                    )
                                    .with_source(source),
                                )
                            })?;
                            let is_final = raw
                                .get("isFinal")
                                .or_else(|| raw.get("is_final"))
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            let has_audio = raw
                                .get("audio")
                                .and_then(Value::as_str)
                                .is_some_and(|audio| !audio.is_empty());
                            let has_explicit_error =
                                raw.get("error").is_some_and(|value| !value.is_null());
                            if has_explicit_error
                                || (!has_audio
                                    && !is_final
                                    && raw.get("message").and_then(Value::as_str).is_some())
                            {
                                Err(with_context(elevenlabs_ws_error(
                                    &raw,
                                    "ElevenLabs streaming speech failed",
                                )))?;
                            }

                            if let Some(audio_b64) = raw.get("audio").and_then(Value::as_str)
                                && !audio_b64.is_empty()
                            {
                                let bytes = STANDARD.decode(audio_b64).map_err(|source| {
                                    with_context(
                                        Error::protocol_violation(
                                            "ElevenLabs streaming speech returned invalid base64 audio",
                                        )
                                        .with_source(source),
                                    )
                                })?;
                                if !bytes.is_empty() {
                                    total_audio_bytes = total_audio_bytes.saturating_add(bytes.len());
                                    yield SpeechStreamEvent::AudioDelta {
                                        chunk: Bytes::from(bytes),
                                    };
                                }
                            }

                            let alignment_value = raw
                                .get("alignment")
                                .or_else(|| raw.get("normalizedAlignment"));
                            if let Some(alignment) = alignment_value.and_then(parse_alignment) {
                                max_end_seconds = Some(max_end_seconds.map_or(
                                    alignment.end_seconds,
                                    |current| current.max(alignment.end_seconds),
                                ));
                                yield SpeechStreamEvent::Alignment {
                                    text: alignment.text,
                                    start_seconds: alignment.start_seconds,
                                    end_seconds: alignment.end_seconds,
                                };
                            }

                            if is_final {
                                let _ = sender.close().await;
                                if total_audio_bytes == 0 {
                                    Err(with_context(Error::protocol_violation(
                                        "ElevenLabs streaming speech returned empty audio",
                                    )))?;
                                }
                                let mut provider = BTreeMap::new();
                                provider.insert(
                                    "output_format".to_owned(),
                                    Value::String(output_format),
                                );
                                provider.insert("voice_id".to_owned(), Value::String(voice));
                                provider.insert(
                                    "input_characters".to_owned(),
                                    Value::from(char_count),
                                );
                                let mut completion = SpeechStreamCompletion::new(Usage::default());
                                completion.duration_seconds = max_end_seconds;
                                completion.metadata = ResponseMetadata {
                                    response_id: None,
                                    request_id: None,
                                    model: Some(model_id),
                                };
                                completion.provider = provider;
                                yield SpeechStreamEvent::Terminal(
                                    SpeechStreamTerminal::Completed(Box::new(completion)),
                                );
                                return;
                            }
                        }
                        WebSocketFrame::Close { .. } => {
                            Err(with_context(Error::unexpected_eof()))?;
                        }
                        _ => {}
                    }
                }
                Err(with_context(Error::unexpected_eof()))?;
            }
        }))
    }
}

struct ParsedAlignment {
    text: String,
    start_seconds: f64,
    end_seconds: f64,
}

fn parse_alignment(value: &Value) -> Option<ParsedAlignment> {
    let chars = value.get("chars")?.as_array()?;
    let starts = value
        .get("charStartTimesMs")
        .or_else(|| value.get("char_start_times_ms"))?
        .as_array()?;
    let durations = value
        .get("charDurationsMs")
        .or_else(|| value.get("char_durations_ms"))?
        .as_array()?;
    if chars.is_empty() || chars.len() != starts.len() || chars.len() != durations.len() {
        return None;
    }
    let mut text = String::new();
    for ch in chars {
        text.push_str(ch.as_str()?);
    }
    let first_start = starts.first()?.as_f64()?;
    let last_start = starts.last()?.as_f64()?;
    let last_duration = durations.last()?.as_f64()?;
    if !first_start.is_finite()
        || !last_start.is_finite()
        || !last_duration.is_finite()
        || first_start < 0.0
        || last_duration < 0.0
    {
        return None;
    }
    let start_seconds = first_start / 1000.0;
    let end_seconds = (last_start + last_duration) / 1000.0;
    if end_seconds < start_seconds {
        return None;
    }
    Some(ParsedAlignment {
        text,
        start_seconds,
        end_seconds,
    })
}

fn build_voice_settings(
    options: &ElevenLabsSpeechOptions,
    speed: Option<f32>,
) -> Result<Map<String, Value>, Error> {
    let mut voice_settings = match options.voice_settings() {
        Some(settings) => serde_json::to_value(settings)
            .map_err(request_serialization_error)?
            .as_object()
            .cloned()
            .unwrap_or_default(),
        None => Map::new(),
    };
    if let Some(speed) = speed {
        voice_settings.insert("speed".to_owned(), Value::from(speed));
    }
    Ok(voice_settings)
}

fn captured_speech_error(captured: CapturedResponse) -> Error {
    let status = captured.status();
    let provider_code = serde_json::from_slice::<Value>(captured.body())
        .ok()
        .and_then(|value| {
            value
                .pointer("/detail/status")
                .or_else(|| value.get("status"))
                .and_then(Value::as_str)
                .filter(|code| !code.is_empty() && code.len() <= 256)
                .map(str::to_owned)
        });
    let kind = match (status, provider_code.as_deref()) {
        (_, Some("quota_exceeded")) | (http::StatusCode::PAYMENT_REQUIRED, _) => {
            ErrorKind::QuotaExceeded
        }
        (_, Some("too_many_concurrent_requests")) | (http::StatusCode::TOO_MANY_REQUESTS, _) => {
            ErrorKind::RateLimited
        }
        _ => native_status_error_kind(status),
    };
    let mut diagnostics = status_diagnostics(status, captured.headers());
    if let Some(code) = provider_code.and_then(|code| PublicDiagnosticText::new(code).ok()) {
        diagnostics = diagnostics.with_provider_code(code);
    }
    if let Some(request_id) = response_request_id(captured.headers())
        .and_then(|request_id| PublicDiagnosticText::new(request_id).ok())
    {
        diagnostics = diagnostics.with_request_id(request_id);
    }
    captured.into_error(
        kind,
        "ElevenLabs rejected the streaming speech request",
        diagnostics,
    )
}

/// Lightweight streaming transcription handle over ElevenLabs Scribe Realtime WebSockets
/// (`/v1/speech-to-text/realtime`).
#[derive(Clone)]
pub struct ElevenLabsStreamingTranscriptionModel {
    runtime: Arc<TranscriptionRuntime>,
    descriptor: ModelDescriptor,
}

impl ElevenLabsStreamingTranscriptionModel {
    pub(crate) fn new(runtime: Arc<TranscriptionRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.streaming_transcription_scope.clone(),
            model,
            ModelFamily::Transcription,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }

    fn plan(&self, request: &StreamingTranscriptionRequest) -> Result<(String, u32), Error> {
        let model = self.model_id().as_str();
        if models::is_non_transcription(model) {
            return Err(Error::unsupported(
                "ElevenLabs non-transcription models are not callable through Scribe Realtime",
            ));
        }
        if models::VERIFIED_TRANSCRIPTION.contains(&model) {
            return Err(Error::unsupported(
                "ElevenLabs batch-only Scribe models are not callable through Scribe Realtime",
            ));
        }
        let essence = request
            .media_type()
            .split(';')
            .next()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let (audio_format, sample_rate) = match essence.as_str() {
            "audio/pcmu" | "audio/mulaw" | "audio/basic" => {
                if request.sample_rate_hz().is_some_and(|rate| rate != 8_000) {
                    return Err(Error::invalid_input(
                        "ElevenLabs Scribe Realtime only supports audio/pcmu at 8000 Hz",
                    ));
                }
                ("ulaw_8000".to_owned(), 8_000_u32)
            }
            "audio/pcm" | "audio/l16" | "audio/linear16" => {
                let rate = request.sample_rate_hz().unwrap_or(16_000);
                if !matches!(rate, 8_000 | 16_000 | 22_050 | 24_000 | 44_100 | 48_000) {
                    return Err(Error::invalid_input(
                        "ElevenLabs Scribe Realtime supports PCM at 8000, 16000, 22050, 24000, 44100, or 48000 Hz",
                    ));
                }
                (format!("pcm_{rate}"), rate)
            }
            _ => {
                return Err(Error::invalid_input(
                    "ElevenLabs Scribe Realtime requires audio/pcm or audio/pcmu input",
                ));
            }
        };

        let mut query = url::form_urlencoded::Serializer::new(String::new());
        query.append_pair("model_id", model);
        query.append_pair("audio_format", &audio_format);
        query.append_pair("include_timestamps", "true");
        if let Some(language) = request.language() {
            query.append_pair("language_code", language);
        }
        Ok((
            format!("v1/speech-to-text/realtime?{}", query.finish()),
            sample_rate,
        ))
    }
}

impl fmt::Debug for ElevenLabsStreamingTranscriptionModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ElevenLabsStreamingTranscriptionModel")
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl Model for ElevenLabsStreamingTranscriptionModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl StreamingTranscriptionModel for ElevenLabsStreamingTranscriptionModel {
    async fn stream_transcribe(
        &self,
        request: StreamingTranscriptionRequest,
        audio: AudioChunkStream,
        options: CallOptions,
    ) -> Result<TranscriptionStream, Error> {
        let descriptor = self.descriptor.clone();
        let with_context =
            move |error: Error| with_model_context(error, &descriptor, ModelOperation::Transcribe);
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(&with_context)?;
        let (target, sample_rate) = self.plan(&request).map_err(&with_context)?;
        let transport = build_websocket_transport(
            self.runtime.transport.endpoint(),
            self.runtime.auth.clone(),
            self.runtime.transport.limits().clone(),
            &target,
        )
        .map_err(&with_context)?;
        let cancellation = options.cancellation().clone();
        let connection = transport
            .connect(RequestHeaders::new(), options)
            .await
            .map_err(&with_context)?;

        let (mut sender, mut receiver) = connection.split();
        let model_id = self.model_id().clone();
        let initial_language = request.language().map(str::to_owned);
        let previous_text = request.prompt().map(str::to_owned);
        let emit_interim = request.interim_results();
        let descriptor = self.descriptor.clone();

        Ok(established_transcription_stream(
            cancellation,
            move |cancel| {
                async_stream::try_stream! {
                    let with_context = |error: Error| {
                        with_model_context(error, &descriptor, ModelOperation::Transcribe)
                    };
                    let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
                    let mut started_tx = Some(started_tx);
                    let input_closing = Arc::new(AtomicBool::new(false));
                    let input_closing_sender = Arc::clone(&input_closing);
                    let (sender_done_tx, mut sender_done_rx) =
                        tokio::sync::oneshot::channel::<Result<(), Error>>();
                    let sender_cancel = cancel.clone();

                    let sender_task = tokio::spawn(async move {
                        if started_rx.await.is_err() {
                            return;
                        }
                        let mut audio = audio;
                        let mut first_chunk = true;
                        while let Some(item) = audio.next().await {
                            if sender_cancel.is_cancelled() {
                                return;
                            }
                            match item {
                                Ok(chunk) => {
                                    if chunk.is_empty() {
                                        continue;
                                    }
                                    if chunk.len() > MAX_OUTBOUND_AUDIO_CHUNK_BYTES {
                                        let _ = sender_done_tx.send(Err(Error::invalid_input(
                                            "ElevenLabs Scribe Realtime audio chunk exceeds maximum size limit",
                                        )));
                                        return;
                                    }
                                    let mut payload = json!({
                                        "message_type": "input_audio_chunk",
                                        "audio_base_64": STANDARD.encode(&chunk),
                                        "commit": false,
                                        "sample_rate": sample_rate,
                                    });
                                    if first_chunk
                                        && let Some(prev) = previous_text.as_deref()
                                    {
                                        payload["previous_text"] = Value::String(prev.to_owned());
                                    }
                                    first_chunk = false;
                                    if let Err(error) =
                                        sender.send(WebSocketFrame::Text(payload.to_string())).await
                                    {
                                        let _ = sender_done_tx.send(Err(error));
                                        return;
                                    }
                                }
                                Err(error) => {
                                    let _ = sender_done_tx.send(Err(error));
                                    return;
                                }
                            }
                        }
                        if !sender_cancel.is_cancelled() {
                            input_closing_sender.store(true, Ordering::Release);
                            let commit = json!({
                                "message_type": "input_audio_chunk",
                                "audio_base_64": "",
                                "commit": true,
                                "sample_rate": sample_rate,
                            })
                            .to_string();
                            if let Err(error) = sender.send(WebSocketFrame::Text(commit)).await {
                                let _ = sender_done_tx.send(Err(error));
                                return;
                            }
                            let _ = sender_done_tx.send(Ok(()));
                        }
                        // Keep WebSocketSender alive until the receiver closes or stream cancels.
                        sender_cancel.cancelled().await;
                    });
                    let _guard = AbortOnDrop(Some(sender_task));

                    let mut session_id: Option<String> = None;
                    let mut started_emitted = false;
                    let mut final_texts: Vec<String> = Vec::new();
                    let mut accumulated_text_bytes: usize = 0;
                    let mut segments: Vec<TranscriptSegment> = Vec::new();
                    let mut language = initial_language;
                    let mut duration_seconds: Option<f64> = None;
                    let mut unpaired_commits: usize = 0;
                    let mut post_input_commit = false;
                    let mut input_ended = false;
                    let mut sender_done = false;

                    loop {
                        enum PollOutcome {
                            SenderFinished(Result<Result<(), Error>, tokio::sync::oneshot::error::RecvError>),
                            Frame(Result<Option<WebSocketFrame>, Error>),
                        }
                        let outcome = tokio::select! {
                            biased;
                            done = &mut sender_done_rx, if !sender_done => PollOutcome::SenderFinished(done),
                            next_frame = receiver.next() => PollOutcome::Frame(next_frame),
                        };
                        let frame = match outcome {
                            PollOutcome::SenderFinished(Ok(Ok(()))) => {
                                sender_done = true;
                                input_ended = true;
                                continue;
                            }
                            PollOutcome::SenderFinished(Ok(Err(error))) => {
                                Err(with_context(error))?;
                                unreachable!()
                            }
                            PollOutcome::SenderFinished(Err(_)) => {
                                sender_done = true;
                                continue;
                            }
                            PollOutcome::Frame(result) => result.map_err(&with_context)?,
                        };
                        match frame {
                            Some(WebSocketFrame::Text(text)) => {
                                let raw: Value = serde_json::from_str(&text).map_err(|source| {
                                    with_context(
                                        Error::protocol_violation(
                                            "ElevenLabs Scribe Realtime returned invalid JSON",
                                        )
                                        .with_source(source),
                                    )
                                })?;
                                let message_type = raw
                                    .get("message_type")
                                    .and_then(Value::as_str)
                                    .ok_or_else(|| {
                                        with_context(Error::protocol_violation(
                                            "ElevenLabs Scribe Realtime event omitted message_type",
                                        ))
                                    })?;

                                if is_scribe_error_type(message_type)
                                    || raw.get("error").and_then(Value::as_str).is_some()
                                {
                                    Err(with_context(scribe_ws_error(message_type)))?;
                                }

                                match message_type {
                                    "session_started" => {
                                        session_id = raw
                                            .get("session_id")
                                            .and_then(Value::as_str)
                                            .filter(|id| !id.is_empty())
                                            .map(str::to_owned);
                                        if let Some(tx) = started_tx.take() {
                                            let _ = tx.send(());
                                        }
                                        if !started_emitted {
                                            started_emitted = true;
                                            yield TranscriptionStreamEvent::Started {
                                                metadata: ResponseMetadata {
                                                    response_id: session_id.clone(),
                                                    request_id: None,
                                                    model: Some(model_id.clone()),
                                                },
                                            };
                                        }
                                    }
                                    "partial_transcript" => {
                                        if emit_interim {
                                            let delta = raw
                                                .get("text")
                                                .and_then(Value::as_str)
                                                .unwrap_or_default()
                                                .to_owned();
                                            yield TranscriptionStreamEvent::TranscriptDelta {
                                                text: delta,
                                                is_final: false,
                                                segment: None,
                                            };
                                        }
                                    }
                                    "committed_transcript" | "final_transcript" => {
                                        let committed = raw
                                            .get("text")
                                            .and_then(Value::as_str)
                                            .unwrap_or_default()
                                            .trim()
                                            .to_owned();
                                        if !committed.is_empty() {
                                            unpaired_commits = unpaired_commits.saturating_add(1);
                                            push_bounded_text(
                                                &mut final_texts,
                                                &mut accumulated_text_bytes,
                                                committed.clone(),
                                            )
                                            .map_err(&with_context)?;
                                            yield TranscriptionStreamEvent::TranscriptDelta {
                                                text: committed,
                                                is_final: true,
                                                segment: None,
                                            };
                                        }
                                        if input_ended || input_closing.load(Ordering::Acquire) {
                                            post_input_commit = true;
                                        }
                                    }
                                    "committed_transcript_with_timestamps"
                                    | "final_transcript_with_timestamps" => {
                                        let wire: ScribeTimestampedTranscript =
                                            serde_json::from_value(raw).map_err(|source| {
                                                with_context(
                                                    Error::protocol_violation(
                                                        "invalid ElevenLabs timestamped transcript event",
                                                    )
                                                    .with_source(source),
                                                )
                                            })?;
                                        if let Some(lang) =
                                            wire.language_code.filter(|lang| !lang.trim().is_empty())
                                        {
                                            language = Some(lang);
                                        }
                                        let mut first_start: Option<f64> = None;
                                        let mut last_end: Option<f64> = None;
                                        for word in wire.words {
                                            if let (Some(start), Some(end)) = (word.start, word.end)
                                                && start.is_finite()
                                                && end.is_finite()
                                                && start >= 0.0
                                                && end >= start
                                            {
                                                first_start = Some(
                                                    first_start.map_or(start, |cur| cur.min(start)),
                                                );
                                                last_end =
                                                    Some(last_end.map_or(end, |cur| cur.max(end)));
                                                duration_seconds = Some(
                                                    duration_seconds.map_or(end, |cur| cur.max(end)),
                                                );
                                                push_bounded_segment(
                                                    &mut segments,
                                                    TranscriptSegment {
                                                        start_seconds: start,
                                                        end_seconds: end,
                                                        text: word.text,
                                                        confidence: None,
                                                    },
                                                )
                                                .map_err(&with_context)?;
                                            }
                                        }
                                        let committed = wire.text.trim().to_owned();
                                        let paired = !committed.is_empty() && unpaired_commits > 0;
                                        if paired {
                                            unpaired_commits -= 1;
                                        } else if !committed.is_empty() {
                                            let segment =
                                                first_start.zip(last_end).map(|(start, end)| {
                                                    TranscriptSegment {
                                                        start_seconds: start,
                                                        end_seconds: end,
                                                        text: committed.clone(),
                                                        confidence: None,
                                                    }
                                                });
                                            push_bounded_text(
                                                &mut final_texts,
                                                &mut accumulated_text_bytes,
                                                committed.clone(),
                                            )
                                            .map_err(&with_context)?;
                                            yield TranscriptionStreamEvent::TranscriptDelta {
                                                text: committed,
                                                is_final: true,
                                                segment,
                                            };
                                        }
                                        if input_ended || input_closing.load(Ordering::Acquire) {
                                            post_input_commit = true;
                                        }
                                    }
                                    "warning" => {
                                        yield TranscriptionStreamEvent::Warning(Warning::provider(
                                            "elevenlabs_warning",
                                            "ElevenLabs Scribe Realtime reported a warning",
                                        ));
                                    }
                                    _ => {}
                                }
                            }
                            close_or_eof @ (Some(WebSocketFrame::Close { .. }) | None) => {
                                let code = match close_or_eof {
                                    Some(WebSocketFrame::Close { code, .. }) => code,
                                    _ => None,
                                };
                                if !sender_done && input_closing.load(Ordering::Acquire) {
                                    sender_done = true;
                                    match (&mut sender_done_rx).await {
                                        Ok(Ok(())) => input_ended = true,
                                        Ok(Err(error)) => {
                                            Err(with_context(error))?;
                                        }
                                        Err(_) => {}
                                    }
                                }
                                let clean_close = code == Some(1000)
                                    || (post_input_commit
                                        && matches!(code, None | Some(1000) | Some(1005)));
                                if input_ended && clean_close {
                                    let mut provider = BTreeMap::new();
                                    if let Some(id) = session_id.clone() {
                                        provider.insert("session_id".to_owned(), Value::String(id));
                                    }
                                    let mut completion = TranscriptionStreamCompletion::new(
                                        final_texts.join(" ").trim(),
                                        Usage::default(),
                                    );
                                    completion.language = language;
                                    completion.duration_seconds = duration_seconds;
                                    completion.segments = segments;
                                    completion.metadata = ResponseMetadata {
                                        response_id: session_id,
                                        request_id: None,
                                        model: Some(model_id),
                                    };
                                    completion.provider = provider;
                                    yield TranscriptionStreamEvent::Terminal(
                                        TranscriptionStreamTerminal::Completed(Box::new(completion)),
                                    );
                                    return;
                                }
                                Err(with_context(Error::unexpected_eof()))?;
                            }
                            Some(_) => {}
                        }
                    }
                }
            },
        ))
    }
}

fn push_bounded_text(
    texts: &mut Vec<String>,
    total_bytes: &mut usize,
    text: String,
) -> Result<(), Error> {
    let next_bytes = total_bytes.saturating_add(text.len());
    if next_bytes > MAX_ACCUMULATED_TRANSCRIPT_BYTES {
        return Err(Error::protocol_violation(
            "ElevenLabs Scribe Realtime exceeded maximum accumulated transcript size",
        ));
    }
    *total_bytes = next_bytes;
    texts.push(text);
    Ok(())
}

fn push_bounded_segment(
    segments: &mut Vec<TranscriptSegment>,
    segment: TranscriptSegment,
) -> Result<(), Error> {
    if segments.len() >= MAX_ACCUMULATED_SEGMENTS {
        return Err(Error::protocol_violation(
            "ElevenLabs Scribe Realtime exceeded maximum accumulated segment count",
        ));
    }
    segments.push(segment);
    Ok(())
}

#[derive(Deserialize)]
struct ScribeTimestampedTranscript {
    #[serde(default)]
    text: String,
    #[serde(default)]
    language_code: Option<String>,
    #[serde(default)]
    words: Vec<ScribeWordWire>,
}

#[derive(Deserialize)]
struct ScribeWordWire {
    #[serde(default)]
    text: String,
    #[serde(default)]
    start: Option<f64>,
    #[serde(default)]
    end: Option<f64>,
}

fn is_scribe_error_type(message_type: &str) -> bool {
    matches!(
        message_type,
        "error"
            | "auth_error"
            | "quota_exceeded"
            | "rate_limited"
            | "invalid_request"
            | "transcriber_error"
            | "input_error"
            | "commit_throttled"
            | "unaccepted_terms"
            | "queue_overflow"
            | "resource_exhausted"
            | "session_time_limit_exceeded"
            | "chunk_size_exceeded"
            | "insufficient_audio_activity"
    )
}

fn scribe_ws_error(message_type: &str) -> Error {
    let kind = match message_type {
        "auth_error" => ErrorKind::Authentication,
        "quota_exceeded" => ErrorKind::QuotaExceeded,
        "rate_limited" | "commit_throttled" | "queue_overflow" | "resource_exhausted" => {
            ErrorKind::RateLimited
        }
        "invalid_request" | "input_error" | "chunk_size_exceeded" => ErrorKind::InvalidInput,
        "session_time_limit_exceeded" => ErrorKind::Timeout,
        _ => ErrorKind::Provider,
    };
    let mut error = Error::new(kind, "ElevenLabs Scribe Realtime transcription failed");
    if let Some(code) = sanitized_code(message_type) {
        error = error.with_diagnostics(ResponseDiagnostics::default().with_provider_code(code));
    }
    error
}

fn elevenlabs_ws_error(raw: &Value, message: &'static str) -> Error {
    let raw_code = raw
        .get("code")
        .or_else(|| raw.get("error"))
        .and_then(Value::as_str);
    let mut error = Error::new(ErrorKind::Provider, message);
    if let Some(code) = raw_code.and_then(sanitized_code) {
        error = error.with_diagnostics(ResponseDiagnostics::default().with_provider_code(code));
    }
    error
}

fn sanitized_code(value: &str) -> Option<PublicDiagnosticText> {
    let trimmed = value.trim();
    if !trimmed.is_empty()
        && trimmed.len() <= 128
        && trimmed
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        PublicDiagnosticText::new(trimmed).ok()
    } else {
        None
    }
}

fn with_model_context(
    error: Error,
    descriptor: &ModelDescriptor,
    operation: ModelOperation,
) -> Error {
    error.with_context(ErrorContext {
        operation: Some(operation),
        provider: Some(descriptor.provider().clone()),
        model: Some(descriptor.model().clone()),
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use base64::{Engine, engine::general_purpose::STANDARD};
    use bytes::Bytes;
    use futures_util::{SinkExt, StreamExt};
    use serde_json::json;
    use siumai_core::{
        AudioChunkStream, CallOptions, ErrorKind, ModelId, SpeechRequest, SpeechStreamEvent,
        SpeechStreamTerminal, StreamingSpeechModel, StreamingSpeechModelProvider,
        StreamingTranscriptionModel, StreamingTranscriptionModelProvider,
        StreamingTranscriptionRequest, TranscriptionStreamEvent, TranscriptionStreamTerminal,
        UsageValue,
    };
    use tokio::net::TcpListener;
    use tokio_tungstenite::accept_hdr_async;
    use tokio_tungstenite::tungstenite::Message;
    use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
    use tokio_tungstenite::tungstenite::protocol::CloseFrame;
    use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
    use wiremock::matchers::{header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use crate::elevenlabs::configured::{
        ElevenLabsCredential, ElevenLabsProfile, ElevenLabsProvider, models,
    };

    #[tokio::test]
    #[allow(clippy::result_large_err)]
    async fn elevenlabs_websocket_streaming_speech_emits_audio_and_alignment() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut ws = accept_hdr_async(socket, |req: &Request, resp: Response| {
                assert_eq!(req.headers().get("xi-api-key").unwrap(), "el-secret");
                let uri = req.uri().to_string();
                assert!(
                    uri.starts_with("/v1/text-to-speech/voice_1/stream-input?"),
                    "{uri}"
                );
                assert!(uri.contains("model_id=eleven_flash_v2_5"), "{uri}");
                assert!(uri.contains("output_format=pcm_24000"), "{uri}");
                assert!(uri.contains("sync_alignment=true"), "{uri}");
                Ok(resp)
            })
            .await
            .unwrap();

            let bos: serde_json::Value =
                serde_json::from_str(&ws.next().await.unwrap().unwrap().into_text().unwrap())
                    .unwrap();
            assert_eq!(bos["text"], " ");
            assert_eq!(bos["voice_settings"]["stability"], 0.5);
            let body: serde_json::Value =
                serde_json::from_str(&ws.next().await.unwrap().unwrap().into_text().unwrap())
                    .unwrap();
            assert_eq!(body["text"], "Hi");
            let eos: serde_json::Value =
                serde_json::from_str(&ws.next().await.unwrap().unwrap().into_text().unwrap())
                    .unwrap();
            assert_eq!(eos["text"], "");

            ws.send(Message::text(
                json!({
                    "audio": STANDARD.encode(b"pcm-chunk-1"),
                    "alignment": {
                        "chars": ["H", "i"],
                        "charStartTimesMs": [0, 120],
                        "charDurationsMs": [120, 180]
                    },
                    "isFinal": false
                })
                .to_string(),
            ))
            .await
            .unwrap();
            ws.send(Message::text(
                json!({
                    "audio": STANDARD.encode(b"pcm-chunk-2"),
                    "isFinal": true
                })
                .to_string(),
            ))
            .await
            .unwrap();
        });

        let provider = ElevenLabsProvider::builder(
            ElevenLabsProfile::local_explicit(format!("http://{addr}")).unwrap(),
            ElevenLabsCredential::api_key("el-secret"),
        )
        .build()
        .unwrap();
        let model = provider
            .streaming_speech(models::ELEVEN_FLASH_V2_5)
            .unwrap();
        let _via_trait = StreamingSpeechModelProvider::streaming_speech_model(
            &provider,
            ModelId::new(models::ELEVEN_FLASH_V2_5).unwrap(),
        )
        .unwrap();

        // Free-form instructions must be rejected with ErrorKind::Unsupported
        let unsupported = model
            .stream_speech(
                SpeechRequest::new("Hi")
                    .unwrap()
                    .with_instructions("whisper")
                    .unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(unsupported.kind(), ErrorKind::Unsupported);

        let request = SpeechRequest::new("Hi")
            .unwrap()
            .with_voice("voice_1")
            .unwrap()
            .with_format("pcm_24000")
            .unwrap();
        let speech_opts = crate::elevenlabs::configured::ElevenLabsSpeechOptions::new()
            .with_voice_settings(
                crate::elevenlabs::configured::ElevenLabsVoiceSettings::new().with_stability(0.5),
            );
        let call = CallOptions::default()
            .with_provider_options_for(&model, &speech_opts)
            .unwrap();
        let events: Vec<_> = model
            .stream_speech(request, call)
            .await
            .unwrap()
            .collect()
            .await;
        server.await.unwrap();

        assert!(matches!(
            events.first(),
            Some(SpeechStreamEvent::Started { media_type, sample_rate_hz: Some(24_000), .. })
                if media_type == "audio/pcm"
        ));
        let audio: Vec<u8> = events
            .iter()
            .filter_map(|event| match event {
                SpeechStreamEvent::AudioDelta { chunk } => Some(chunk.as_ref()),
                _ => None,
            })
            .flatten()
            .copied()
            .collect();
        assert_eq!(audio, b"pcm-chunk-1pcm-chunk-2");
        assert!(events.iter().any(|event| matches!(
            event,
            SpeechStreamEvent::Alignment { text, start_seconds, end_seconds }
                if text == "Hi"
                    && (*start_seconds - 0.0).abs() < 1e-6
                    && (*end_seconds - 0.3).abs() < 1e-6
        )));
        let Some(SpeechStreamEvent::Terminal(SpeechStreamTerminal::Completed(done))) =
            events.last()
        else {
            panic!("expected completed speech stream: {events:?}");
        };
        assert!((done.duration_seconds.unwrap() - 0.3).abs() < 1e-6);
        assert_eq!(done.usage.input_tokens, UsageValue::Unknown);
    }

    #[tokio::test]
    async fn elevenlabs_http_streaming_speech_collects_chunks() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/text-to-speech/voice_1/stream"))
            .and(query_param("output_format", "mp3_44100_128"))
            .and(header("xi-api-key", "el-secret"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "audio/mpeg")
                    .insert_header("request-id", "el-http-stream-1")
                    .set_body_bytes(b"mp3-stream-bytes".as_slice()),
            )
            .expect(1)
            .mount(&server)
            .await;

        let provider = ElevenLabsProvider::builder(
            ElevenLabsProfile::local_explicit(server.uri()).unwrap(),
            ElevenLabsCredential::api_key("el-secret"),
        )
        .build()
        .unwrap();
        let model = provider
            .streaming_speech(models::ELEVEN_MULTILINGUAL_V2)
            .unwrap();
        let collected = model
            .stream_speech_http(
                SpeechRequest::new("hello stream")
                    .unwrap()
                    .with_voice("voice_1")
                    .unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap()
            .collect_audio()
            .await
            .unwrap();
        assert_eq!(collected.media_type.as_deref(), Some("audio/mpeg"));
        assert_eq!(collected.sample_rate_hz, Some(44_100));
        assert_eq!(collected.audio, Bytes::from_static(b"mp3-stream-bytes"));
        assert_eq!(
            collected.metadata.request_id.as_deref(),
            Some("el-http-stream-1")
        );
    }

    #[tokio::test]
    #[allow(clippy::result_large_err)]
    async fn elevenlabs_scribe_realtime_transcription_over_local_websocket() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut ws = accept_hdr_async(socket, |req: &Request, resp: Response| {
                assert_eq!(req.headers().get("xi-api-key").unwrap(), "el-secret");
                let uri = req.uri().to_string();
                assert!(uri.starts_with("/v1/speech-to-text/realtime?"), "{uri}");
                assert!(uri.contains("model_id=scribe_v2_realtime"), "{uri}");
                assert!(uri.contains("audio_format=pcm_16000"), "{uri}");
                assert!(uri.contains("language_code=en"), "{uri}");
                Ok(resp)
            })
            .await
            .unwrap();

            ws.send(Message::text(
                json!({"message_type": "session_started", "session_id": "sess-42"}).to_string(),
            ))
            .await
            .unwrap();

            let mut decoded_audio = Vec::new();
            while let Some(Ok(Message::Text(text))) = ws.next().await {
                let msg: serde_json::Value = serde_json::from_str(&text).unwrap();
                assert_eq!(msg["message_type"], "input_audio_chunk");
                assert_eq!(msg["sample_rate"], 16_000);
                let chunk = STANDARD
                    .decode(msg["audio_base_64"].as_str().unwrap())
                    .unwrap();
                decoded_audio.extend_from_slice(&chunk);
                if msg["commit"] == true {
                    ws.send(Message::text(
                        json!({"message_type": "committed_transcript", "text": "Hello Scribe."})
                            .to_string(),
                    ))
                    .await
                    .unwrap();
                    ws.send(Message::text(
                        json!({
                            "message_type": "committed_transcript_with_timestamps",
                            "text": "Hello Scribe.",
                            "language_code": "en",
                            "words": [
                                {"text": "Hello", "start": 0.0, "end": 0.4},
                                {"text": "Scribe.", "start": 0.45, "end": 1.1}
                            ]
                        })
                        .to_string(),
                    ))
                    .await
                    .unwrap();
                    ws.send(Message::Close(Some(CloseFrame {
                        code: CloseCode::Normal,
                        reason: "done".into(),
                    })))
                    .await
                    .unwrap();
                    break;
                } else {
                    ws.send(Message::text(
                        json!({"message_type": "partial_transcript", "text": "Hello Scr"})
                            .to_string(),
                    ))
                    .await
                    .unwrap();
                }
            }
            assert_eq!(decoded_audio, b"raw-pcm!");
        });

        let provider = ElevenLabsProvider::builder(
            ElevenLabsProfile::local_explicit(format!("http://{addr}")).unwrap(),
            ElevenLabsCredential::api_key("el-secret"),
        )
        .build()
        .unwrap();
        let model = provider
            .streaming_transcription(models::SCRIBE_V2_REALTIME)
            .unwrap();
        let _via_trait = StreamingTranscriptionModelProvider::streaming_transcription_model(
            &provider,
            ModelId::new(models::SCRIBE_V2_REALTIME).unwrap(),
        )
        .unwrap();

        let request = StreamingTranscriptionRequest::new("audio/pcm")
            .unwrap()
            .with_sample_rate_hz(16_000)
            .unwrap()
            .with_language("en")
            .unwrap();
        let audio = AudioChunkStream::from_bytes(b"raw-pcm!".as_slice(), 4).unwrap();
        let events: Vec<_> = model
            .stream_transcribe(request, audio, CallOptions::default())
            .await
            .unwrap()
            .collect()
            .await;
        server.await.unwrap();

        assert!(matches!(
            events.first(),
            Some(TranscriptionStreamEvent::Started { metadata })
                if metadata.response_id.as_deref() == Some("sess-42")
        ));
        assert!(events.iter().any(|event| matches!(
            event,
            TranscriptionStreamEvent::TranscriptDelta { text, is_final: false, .. }
                if text == "Hello Scr"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            TranscriptionStreamEvent::TranscriptDelta { text, is_final: true, .. }
                if text == "Hello Scribe."
        )));
        let Some(TranscriptionStreamEvent::Terminal(TranscriptionStreamTerminal::Completed(done))) =
            events.last()
        else {
            panic!("expected completed realtime transcription: {events:?}");
        };
        assert_eq!(done.text, "Hello Scribe.");
        assert_eq!(done.language.as_deref(), Some("en"));
        assert_eq!(done.duration_seconds, Some(1.1));
        assert_eq!(done.segments.len(), 2);
        assert_eq!(done.metadata.response_id.as_deref(), Some("sess-42"));
        assert_eq!(done.usage.input_tokens, UsageValue::Unknown);
    }
}
