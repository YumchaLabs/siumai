//! Streaming transcription (`/v1/listen`, Flux `/v2/listen`) and streaming Aura speech
//! (`/v1/speak`) over Deepgram WebSockets.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use siumai_core::{
    AudioChunkStream, CallOptions, Error, ErrorContext, ErrorKind, Model, ModelDescriptor,
    ModelFamily, ModelId, ModelOperation, PublicDiagnosticText, ResponseDiagnostics,
    ResponseMetadata, SpeechLimits, SpeechRequest, SpeechStream, SpeechStreamCompletion,
    SpeechStreamEvent, SpeechStreamTerminal, StreamingSpeechModel, StreamingTranscriptionModel,
    StreamingTranscriptionRequest, TranscriptSegment, TranscriptionStream,
    TranscriptionStreamCompletion, TranscriptionStreamEvent, TranscriptionStreamTerminal, Usage,
    Warning, established_speech_stream, established_transcription_stream,
};
use siumai_transport::RequestHeaders;
use siumai_transport::framing::WebSocketFrame;

use crate::build_websocket_transport;
use crate::deepgram::models;
use crate::deepgram::options::DeepgramSpeechOptions;
use crate::deepgram::provider::{ProviderRuntime, merge_options};

const LIVE_LISTEN_TARGET: &str = "v1/listen";
const FLUX_LISTEN_TARGET: &str = "v2/listen";
const SPEAK_WS_TARGET: &str = "v1/speak";
const MAX_SPEECH_TEXT_CHARACTERS: usize = 2_000;
const MAX_OUTBOUND_AUDIO_CHUNK_BYTES: usize = 1024 * 1024;
const MAX_ACCUMULATED_TRANSCRIPT_BYTES: usize = 8 * 1024 * 1024;
const MAX_ACCUMULATED_SEGMENTS: usize = 100_000;
const MAX_FLUX_TURNS: usize = 10_000;

struct AbortOnDrop(Option<tokio::task::JoinHandle<()>>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

/// Lightweight streaming transcription handle over Deepgram Live (`/v1/listen`)
/// and Flux (`/v2/listen`) WebSocket APIs.
#[derive(Clone)]
pub struct DeepgramStreamingTranscriptionModel {
    pub(crate) runtime: Arc<ProviderRuntime>,
    descriptor: ModelDescriptor,
}

impl DeepgramStreamingTranscriptionModel {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>, model: ModelId) -> Self {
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

    fn build_target(
        &self,
        request: &StreamingTranscriptionRequest,
    ) -> Result<(String, bool), Error> {
        let model = self.model_id().as_str();
        if model == "aura" || model.starts_with("aura-") {
            return Err(Error::unsupported(
                "Deepgram Aura speech models are not callable through streaming transcription",
            ));
        }
        if request.prompt().is_some() {
            return Err(Error::unsupported(
                "Deepgram streaming transcription does not support prompt guidance",
            ));
        }
        let is_flux = models::is_flux(model);
        let essence = request
            .media_type()
            .split(';')
            .next()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let (encoding, default_rate) = match essence.as_str() {
            "audio/pcm" | "audio/l16" | "audio/linear16" => (Some("linear16"), Some(16_000_u32)),
            "audio/pcmu" | "audio/mulaw" | "audio/basic" => (Some("mulaw"), Some(8_000_u32)),
            "audio/pcma" | "audio/alaw" => (Some("alaw"), Some(8_000_u32)),
            "audio/wav" | "audio/x-wav" | "audio/mpeg" | "audio/mp3" | "audio/ogg"
            | "audio/opus" | "audio/webm" | "audio/flac"
                if !is_flux =>
            {
                (None, None)
            }
            _ => {
                return Err(Error::invalid_input(
                    "Deepgram streaming transcription requires audio/pcm, audio/pcmu, or audio/pcma (or a supported container on /v1/listen)",
                ));
            }
        };

        let mut query = url::form_urlencoded::Serializer::new(String::new());
        query.append_pair("model", model);
        if let Some(encoding) = encoding {
            query.append_pair("encoding", encoding);
            let sample_rate = request.sample_rate_hz().or(default_rate);
            if let Some(rate) = sample_rate {
                query.append_pair("sample_rate", &rate.to_string());
            }
        } else if let Some(rate) = request.sample_rate_hz() {
            query.append_pair("sample_rate", &rate.to_string());
        }
        if is_flux {
            if let Some(language) = request.language() {
                if model.starts_with("flux-general-multi") {
                    query.append_pair("language_hint", language);
                } else {
                    return Err(Error::unsupported(
                        "Deepgram Flux language hints are only supported by flux-general-multi",
                    ));
                }
            }
            Ok((format!("{FLUX_LISTEN_TARGET}?{}", query.finish()), true))
        } else {
            query.append_pair(
                "interim_results",
                if request.interim_results() {
                    "true"
                } else {
                    "false"
                },
            );
            if let Some(channels) = request.channels() {
                query.append_pair("channels", &channels.to_string());
            }
            if let Some(language) = request.language() {
                query.append_pair("language", language);
            }
            Ok((format!("{LIVE_LISTEN_TARGET}?{}", query.finish()), false))
        }
    }
}

impl fmt::Debug for DeepgramStreamingTranscriptionModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeepgramStreamingTranscriptionModel")
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl Model for DeepgramStreamingTranscriptionModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl StreamingTranscriptionModel for DeepgramStreamingTranscriptionModel {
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
        let (target, is_flux) = self.build_target(&request).map_err(&with_context)?;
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
        let initial_language = request.language().map(str::to_owned).or_else(|| {
            if is_flux && model_id.as_str().starts_with("flux-general-en") {
                Some("en".to_owned())
            } else {
                None
            }
        });
        let emit_interim = request.interim_results();
        let descriptor = self.descriptor.clone();

        Ok(established_transcription_stream(
            cancellation,
            move |cancel| {
                async_stream::try_stream! {
                    let with_context = |error: Error| {
                        with_model_context(error, &descriptor, ModelOperation::Transcribe)
                    };
                    let input_closing = Arc::new(AtomicBool::new(false));
                    let input_closing_sender = Arc::clone(&input_closing);
                    let (sender_done_tx, mut sender_done_rx) =
                        tokio::sync::oneshot::channel::<Result<(), Error>>();
                    let sender_cancel = cancel.clone();

                    let sender_task = tokio::spawn(async move {
                        let mut audio = audio;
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
                                            "Deepgram streaming audio chunk exceeds maximum size limit",
                                        )));
                                        return;
                                    }
                                    if let Err(error) = sender.send(WebSocketFrame::Binary(chunk)).await {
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
                            if let Err(error) = sender
                                .send(WebSocketFrame::Text(r#"{"type":"CloseStream"}"#.to_owned()))
                                .await
                            {
                                let _ = sender_done_tx.send(Err(error));
                                return;
                            }
                            let _ = sender_done_tx.send(Ok(()));
                        }
                        // Keep WebSocketSender alive until the receiver closes or stream cancels
                        // because dropping either half terminates the shared WebSocket session.
                        sender_cancel.cancelled().await;
                    });
                    let _guard = AbortOnDrop(Some(sender_task));

                    yield TranscriptionStreamEvent::Started {
                        metadata: ResponseMetadata {
                            response_id: None,
                            request_id: None,
                            model: Some(model_id.clone()),
                        },
                    };

                    let mut final_texts: Vec<String> = Vec::new();
                    let mut accumulated_text_bytes: usize = 0;
                    let mut segments: Vec<TranscriptSegment> = Vec::new();
                    let mut language = initial_language;
                    let mut duration_seconds: Option<f64> = None;
                    let mut request_id: Option<String> = None;
                    let mut flux_turns: BTreeMap<u64, FluxTurnState> = BTreeMap::new();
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
                                            "Deepgram streaming transcription returned invalid JSON",
                                        )
                                        .with_source(source),
                                    )
                                })?;
                                let event_type = raw
                                    .get("type")
                                    .and_then(Value::as_str)
                                    .ok_or_else(|| {
                                        with_context(Error::protocol_violation(
                                            "Deepgram streaming transcription event omitted type",
                                        ))
                                    })?;

                                match event_type {
                                    "Error" => {
                                        Err(with_context(deepgram_ws_error(
                                            &raw,
                                            "Deepgram streaming transcription failed",
                                        )))?;
                                    }
                                    "SpeechStarted" => {
                                        yield TranscriptionStreamEvent::SpeechStarted;
                                    }
                                    "UtteranceEnd" => {
                                        yield TranscriptionStreamEvent::UtteranceEnd;
                                    }
                                    "Metadata" => {
                                        let wire: DeepgramStreamMetadata =
                                            serde_json::from_value(raw).map_err(|source| {
                                                with_context(
                                                    Error::protocol_violation(
                                                        "invalid Deepgram streaming Metadata event",
                                                    )
                                                    .with_source(source),
                                                )
                                            })?;
                                        if let Some(id) = wire.request_id.filter(|id| !id.is_empty()) {
                                            request_id = Some(id);
                                        }
                                        if let Some(duration) = wire.duration.filter(|d| d.is_finite() && *d >= 0.0) {
                                            duration_seconds = Some(duration);
                                        }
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
                                        if input_ended {
                                            if is_flux {
                                                let pending_deltas = drain_flux_turns(
                                                    &mut flux_turns,
                                                    &mut final_texts,
                                                    &mut accumulated_text_bytes,
                                                    &mut segments,
                                                )
                                                .map_err(&with_context)?;
                                                for delta in pending_deltas {
                                                    yield TranscriptionStreamEvent::TranscriptDelta {
                                                        text: delta,
                                                        is_final: true,
                                                        segment: None,
                                                    };
                                                }
                                            }
                                            let completion = build_transcription_completion(
                                                &model_id,
                                                request_id,
                                                final_texts,
                                                language,
                                                duration_seconds,
                                                segments,
                                            );
                                            yield TranscriptionStreamEvent::Terminal(
                                                TranscriptionStreamTerminal::Completed(Box::new(completion)),
                                            );
                                            return;
                                        }
                                    }
                                    "Results" => {
                                        let wire: DeepgramLiveResults =
                                            serde_json::from_value(raw).map_err(|source| {
                                                with_context(
                                                    Error::protocol_violation(
                                                        "invalid Deepgram streaming Results event",
                                                    )
                                                    .with_source(source),
                                                )
                                            })?;
                                        let Some(alternative) = wire
                                            .channel
                                            .and_then(|channel| channel.alternatives.into_iter().next())
                                        else {
                                            Err(with_context(Error::protocol_violation(
                                                "Deepgram Results event omitted transcript alternative",
                                            )))?;
                                            unreachable!()
                                        };
                                        if let Some(detected) = alternative
                                            .languages
                                            .as_deref()
                                            .and_then(|langs| langs.first())
                                            .filter(|lang| !lang.trim().is_empty())
                                        {
                                            language = Some(detected.clone());
                                        }
                                        let is_final = wire.is_final.unwrap_or(false);
                                        let start = wire.start.unwrap_or(0.0);
                                        let end = start + wire.duration.unwrap_or(0.0);
                                        if end.is_finite() && end >= 0.0 {
                                            duration_seconds = Some(
                                                duration_seconds.map_or(end, |current| current.max(end)),
                                            );
                                        }
                                        let segment = if start.is_finite() && end.is_finite() && end >= start {
                                            Some(TranscriptSegment {
                                                start_seconds: start,
                                                end_seconds: end,
                                                text: alternative.transcript.clone(),
                                                confidence: alternative.confidence,
                                            })
                                        } else {
                                            None
                                        };
                                        if is_final {
                                            if !alternative.transcript.is_empty() {
                                                push_bounded_text(
                                                    &mut final_texts,
                                                    &mut accumulated_text_bytes,
                                                    alternative.transcript.clone(),
                                                )
                                                .map_err(&with_context)?;
                                            }
                                            for word in alternative.words {
                                                if word.start.is_finite()
                                                    && word.end.is_finite()
                                                    && word.end >= word.start
                                                {
                                                    push_bounded_segment(
                                                        &mut segments,
                                                        TranscriptSegment {
                                                            start_seconds: word.start,
                                                            end_seconds: word.end,
                                                            text: word.punctuated_word.unwrap_or(word.word),
                                                            confidence: word.confidence,
                                                        },
                                                    )
                                                    .map_err(&with_context)?;
                                                }
                                            }
                                            yield TranscriptionStreamEvent::TranscriptDelta {
                                                text: alternative.transcript,
                                                is_final: true,
                                                segment,
                                            };
                                        } else if emit_interim {
                                            yield TranscriptionStreamEvent::TranscriptDelta {
                                                text: alternative.transcript,
                                                is_final: false,
                                                segment,
                                            };
                                        }
                                        if wire.speech_final == Some(true) {
                                            yield TranscriptionStreamEvent::SpeechEnded;
                                        }
                                    }
                                    "Connected" => {
                                        if let Some(id) = raw
                                            .get("request_id")
                                            .and_then(Value::as_str)
                                            .filter(|id| !id.is_empty())
                                        {
                                            request_id = Some(id.to_owned());
                                        }
                                    }
                                    "TurnInfo" => {
                                        let wire: DeepgramFluxTurnInfo =
                                            serde_json::from_value(raw).map_err(|source| {
                                                with_context(
                                                    Error::protocol_violation(
                                                        "invalid Deepgram Flux TurnInfo event",
                                                    )
                                                    .with_source(source),
                                                )
                                            })?;
                                        if let Some(detected) = wire
                                            .languages
                                            .as_deref()
                                            .and_then(|langs| langs.first())
                                            .filter(|lang| !lang.trim().is_empty())
                                        {
                                            language = Some(detected.clone());
                                        }
                                        if wire.audio_window_end.is_finite() && wire.audio_window_end >= 0.0 {
                                            duration_seconds = Some(
                                                duration_seconds.map_or(wire.audio_window_end, |current| {
                                                    current.max(wire.audio_window_end)
                                                }),
                                            );
                                        }
                                        let word_segments: Vec<TranscriptSegment> = wire
                                            .words
                                            .into_iter()
                                            .filter_map(|word| {
                                                let (Some(start), Some(end)) = (word.start, word.end) else {
                                                    return None;
                                                };
                                                (start.is_finite() && end.is_finite() && end >= start)
                                                    .then_some(TranscriptSegment {
                                                        start_seconds: start,
                                                        end_seconds: end,
                                                        text: word.word,
                                                        confidence: word.confidence,
                                                    })
                                            })
                                            .collect();
                                        let segment = (wire.audio_window_start.is_finite()
                                            && wire.audio_window_end.is_finite()
                                            && wire.audio_window_end >= wire.audio_window_start)
                                            .then(|| TranscriptSegment {
                                                start_seconds: wire.audio_window_start,
                                                end_seconds: wire.audio_window_end,
                                                text: wire.transcript.clone(),
                                                confidence: None,
                                            });

                                        let is_end = wire.event == "EndOfTurn";
                                        if wire.event == "StartOfTurn" {
                                            yield TranscriptionStreamEvent::SpeechStarted;
                                        }
                                        if !flux_turns.contains_key(&wire.turn_index)
                                            && flux_turns.len() >= MAX_FLUX_TURNS
                                        {
                                            Err(with_context(Error::protocol_violation(
                                                "Deepgram Flux exceeded maximum buffered turn count",
                                            )))?;
                                        }
                                        flux_turns.insert(
                                            wire.turn_index,
                                            FluxTurnState {
                                                text: wire.transcript.clone(),
                                                words: word_segments,
                                                is_final: is_end,
                                            },
                                        );
                                        if is_end {
                                            yield TranscriptionStreamEvent::TranscriptDelta {
                                                text: wire.transcript,
                                                is_final: true,
                                                segment,
                                            };
                                            yield TranscriptionStreamEvent::UtteranceEnd;
                                        } else if emit_interim && !wire.transcript.is_empty() {
                                            yield TranscriptionStreamEvent::TranscriptDelta {
                                                text: wire.transcript,
                                                is_final: false,
                                                segment,
                                            };
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            close_or_eof @ (Some(WebSocketFrame::Close { .. }) | None) => {
                                let code = match close_or_eof {
                                    Some(WebSocketFrame::Close { code, .. }) => code,
                                    _ => None,
                                };
                                let clean_code = matches!(code, None | Some(1000) | Some(1005));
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
                                if input_ended && clean_code {
                                    if is_flux {
                                        let pending_deltas = drain_flux_turns(
                                            &mut flux_turns,
                                            &mut final_texts,
                                            &mut accumulated_text_bytes,
                                            &mut segments,
                                        )
                                        .map_err(&with_context)?;
                                        for delta in pending_deltas {
                                            yield TranscriptionStreamEvent::TranscriptDelta {
                                                text: delta,
                                                is_final: true,
                                                segment: None,
                                            };
                                        }
                                    }
                                    let completion = build_transcription_completion(
                                        &model_id,
                                        request_id,
                                        final_texts,
                                        language,
                                        duration_seconds,
                                        segments,
                                    );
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

struct FluxTurnState {
    text: String,
    words: Vec<TranscriptSegment>,
    is_final: bool,
}

fn push_bounded_text(
    texts: &mut Vec<String>,
    total_bytes: &mut usize,
    text: String,
) -> Result<(), Error> {
    let next_bytes = total_bytes.saturating_add(text.len());
    if next_bytes > MAX_ACCUMULATED_TRANSCRIPT_BYTES {
        return Err(Error::protocol_violation(
            "Deepgram streaming transcription exceeded maximum accumulated transcript size",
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
            "Deepgram streaming transcription exceeded maximum accumulated segment count",
        ));
    }
    segments.push(segment);
    Ok(())
}

fn drain_flux_turns(
    flux_turns: &mut BTreeMap<u64, FluxTurnState>,
    final_texts: &mut Vec<String>,
    accumulated_text_bytes: &mut usize,
    segments: &mut Vec<TranscriptSegment>,
) -> Result<Vec<String>, Error> {
    let mut pending_deltas = Vec::new();
    for (_, turn) in std::mem::take(flux_turns) {
        if !turn.is_final && !turn.text.is_empty() {
            pending_deltas.push(turn.text.clone());
        }
        if !turn.text.is_empty() {
            push_bounded_text(final_texts, accumulated_text_bytes, turn.text)?;
        }
        for word in turn.words {
            push_bounded_segment(segments, word)?;
        }
    }
    Ok(pending_deltas)
}

fn build_transcription_completion(
    model_id: &ModelId,
    request_id: Option<String>,
    final_texts: Vec<String>,
    language: Option<String>,
    duration_seconds: Option<f64>,
    segments: Vec<TranscriptSegment>,
) -> TranscriptionStreamCompletion {
    let mut usage = Usage::default();
    if let Some(duration) = duration_seconds {
        usage
            .provider
            .insert("audio_duration_seconds".to_owned(), Value::from(duration));
    }
    let mut completion = TranscriptionStreamCompletion::new(final_texts.join(" "), usage);
    completion.language = language;
    completion.duration_seconds = duration_seconds;
    completion.segments = segments;
    completion.metadata = ResponseMetadata {
        response_id: None,
        request_id,
        model: Some(model_id.clone()),
    };
    completion
}

#[derive(Deserialize)]
struct DeepgramStreamMetadata {
    #[serde(default)]
    request_id: Option<String>,
    #[serde(default)]
    duration: Option<f64>,
}

#[derive(Deserialize)]
struct DeepgramLiveResults {
    #[serde(default)]
    is_final: Option<bool>,
    #[serde(default)]
    speech_final: Option<bool>,
    #[serde(default)]
    start: Option<f64>,
    #[serde(default)]
    duration: Option<f64>,
    #[serde(default)]
    channel: Option<DeepgramLiveChannel>,
}

#[derive(Deserialize)]
struct DeepgramLiveChannel {
    alternatives: Vec<DeepgramLiveAlternative>,
}

#[derive(Deserialize)]
struct DeepgramLiveAlternative {
    transcript: String,
    #[serde(default)]
    confidence: Option<f64>,
    #[serde(default)]
    languages: Option<Vec<String>>,
    #[serde(default)]
    words: Vec<DeepgramLiveWord>,
}

#[derive(Deserialize)]
struct DeepgramLiveWord {
    word: String,
    #[serde(default)]
    punctuated_word: Option<String>,
    start: f64,
    end: f64,
    #[serde(default)]
    confidence: Option<f64>,
}

#[derive(Deserialize)]
struct DeepgramFluxTurnInfo {
    event: String,
    turn_index: u64,
    audio_window_start: f64,
    audio_window_end: f64,
    transcript: String,
    #[serde(default)]
    words: Vec<DeepgramFluxWord>,
    #[serde(default)]
    languages: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct DeepgramFluxWord {
    word: String,
    #[serde(default)]
    start: Option<f64>,
    #[serde(default)]
    end: Option<f64>,
    #[serde(default)]
    confidence: Option<f64>,
}

/// Lightweight streaming speech handle over Deepgram Aura WebSocket TTS (`/v1/speak`).
#[derive(Clone)]
pub struct DeepgramStreamingSpeechModel {
    pub(crate) runtime: Arc<ProviderRuntime>,
    descriptor: ModelDescriptor,
}

impl DeepgramStreamingSpeechModel {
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

    fn plan(
        &self,
        request: &SpeechRequest,
        options: &DeepgramSpeechOptions,
    ) -> Result<PreparedDeepgramWsSpeech, Error> {
        if request.instructions().is_some() {
            return Err(Error::unsupported(
                "Deepgram Aura streaming speech does not support free-form instructions",
            ));
        }
        if request.language().is_some() {
            return Err(Error::unsupported(
                "Deepgram Aura model IDs select the language; request language is not portable",
            ));
        }
        let model = request.voice().unwrap_or(self.model_id().as_str());
        if model.trim().is_empty() || model.len() > 128 {
            return Err(Error::invalid_input(
                "Deepgram speech voice/model identifier is invalid",
            ));
        }
        if models::is_flux(model) || models::is_prerecorded_transcription(model) {
            return Err(Error::unsupported(
                "Deepgram transcription and Flux STT models are not callable through Aura /v1/speak",
            ));
        }
        let format = request.format().unwrap_or("pcm");
        let (encoding, sample_rate_hz, media_type) = match format
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "pcm" | "linear16" => ("linear16", 24_000_u32, "audio/pcm"),
            "mulaw" | "mu-law" | "pcmu" => ("mulaw", 8_000_u32, "audio/pcmu"),
            "alaw" | "a-law" | "pcma" => ("alaw", 8_000_u32, "audio/pcma"),
            _ => {
                return Err(Error::unsupported(
                    "Deepgram Aura WebSocket speech supports raw linear16/pcm, mulaw, or alaw audio",
                ));
            }
        };
        if options.bit_rate.is_some() {
            return Err(Error::unsupported(
                "Deepgram Aura WebSocket speech emits raw audio and does not accept bit_rate",
            ));
        }
        let mut query = url::form_urlencoded::Serializer::new(String::new());
        query.append_pair("model", model);
        query.append_pair("encoding", encoding);
        query.append_pair("sample_rate", &sample_rate_hz.to_string());
        if let Some(speed) = request.speed() {
            if !(0.7..=1.5).contains(&speed) {
                return Err(Error::invalid_input(
                    "Deepgram Aura speech speed must be between 0.7 and 1.5",
                ));
            }
            query.append_pair("speed", &speed.to_string());
        }
        if let Some(mip_opt_out) = options.mip_opt_out {
            query.append_pair("mip_opt_out", if mip_opt_out { "true" } else { "false" });
        }
        Ok(PreparedDeepgramWsSpeech {
            target: format!("{SPEAK_WS_TARGET}?{}", query.finish()),
            media_type,
            sample_rate_hz,
            model: model.to_owned(),
            format: format.to_owned(),
        })
    }
}

struct PreparedDeepgramWsSpeech {
    target: String,
    media_type: &'static str,
    sample_rate_hz: u32,
    model: String,
    format: String,
}

impl fmt::Debug for DeepgramStreamingSpeechModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeepgramStreamingSpeechModel")
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl Model for DeepgramStreamingSpeechModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl StreamingSpeechModel for DeepgramStreamingSpeechModel {
    fn limits(&self) -> SpeechLimits {
        SpeechLimits {
            max_text_bytes: None,
            max_text_chars: Some(MAX_SPEECH_TEXT_CHARACTERS),
        }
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
        let provider_options: DeepgramSpeechOptions = options
            .provider_options_for(self)
            .and_then(|selection| {
                merge_options(serde_json::Map::new(), &selection, "Aura WebSocket speech")
            })
            .map_err(|source| {
                with_context(
                    Error::invalid_input("invalid Deepgram speech options").with_source(source),
                )
            })?;
        let prepared = self
            .plan(&request, &provider_options)
            .map_err(&with_context)?;
        let transport = build_websocket_transport(
            self.runtime.transport.endpoint(),
            self.runtime.auth.clone(),
            self.runtime.transport.limits().clone(),
            &prepared.target,
        )
        .map_err(&with_context)?;
        let cancellation = options.cancellation().clone();
        let connection = transport
            .connect(RequestHeaders::new(), options)
            .await
            .map_err(&with_context)?;

        let (mut sender, mut receiver) = connection.split();
        let model_id = self.model_id().clone();
        let text = request.text().to_owned();
        let char_count = text.chars().count() as u64;
        let descriptor = self.descriptor.clone();

        Ok(established_speech_stream(cancellation, move |_| {
            async_stream::try_stream! {
                let with_context = |error: Error| {
                    with_model_context(error, &descriptor, ModelOperation::SynthesizeSpeech)
                };
                yield SpeechStreamEvent::Started {
                    media_type: prepared.media_type.to_owned(),
                    sample_rate_hz: Some(prepared.sample_rate_hz),
                    metadata: ResponseMetadata {
                        response_id: None,
                        request_id: None,
                        model: Some(model_id.clone()),
                    },
                };

                let speak = json!({"type": "Speak", "text": text}).to_string();
                sender
                    .send(WebSocketFrame::Text(speak))
                    .await
                    .map_err(&with_context)?;
                sender
                    .send(WebSocketFrame::Text(r#"{"type":"Flush"}"#.to_owned()))
                    .await
                    .map_err(&with_context)?;

                let mut flushed = false;
                let mut close_sent = false;
                let mut request_id: Option<String> = None;
                let mut model_name: Option<String> = None;

                while let Some(frame) = receiver.next().await.map_err(&with_context)? {
                    match frame {
                        WebSocketFrame::Binary(chunk) => {
                            if !chunk.is_empty() {
                                yield SpeechStreamEvent::AudioDelta { chunk };
                            }
                        }
                        WebSocketFrame::Text(payload) => {
                            let raw: Value = serde_json::from_str(&payload).map_err(|source| {
                                with_context(
                                    Error::protocol_violation(
                                        "Deepgram streaming speech returned invalid JSON",
                                    )
                                    .with_source(source),
                                )
                            })?;
                            let kind = raw
                                .get("type")
                                .and_then(Value::as_str)
                                .ok_or_else(|| {
                                    with_context(Error::protocol_violation(
                                        "Deepgram streaming speech event omitted type",
                                    ))
                                })?;
                            match kind {
                                "Metadata" => {
                                    if let Some(id) = raw
                                        .get("request_id")
                                        .and_then(Value::as_str)
                                        .filter(|id| !id.is_empty())
                                    {
                                        request_id = Some(id.to_owned());
                                    }
                                    if let Some(name) = raw
                                        .get("model_name")
                                        .and_then(Value::as_str)
                                        .filter(|name| !name.is_empty())
                                    {
                                        model_name = Some(name.to_owned());
                                    }
                                }
                                "Flushed" => {
                                    flushed = true;
                                    if !close_sent {
                                        close_sent = true;
                                        sender
                                            .send(WebSocketFrame::Text(
                                                r#"{"type":"Close"}"#.to_owned(),
                                            ))
                                            .await
                                            .map_err(&with_context)?;
                                    }
                                }
                                "Warning" => {
                                    let code = raw
                                        .get("code")
                                        .and_then(Value::as_str)
                                        .and_then(sanitized_code)
                                        .unwrap_or_else(|| {
                                            PublicDiagnosticText::from("deepgram_warning")
                                        });
                                    yield SpeechStreamEvent::Warning(Warning::provider(
                                        code,
                                        "Deepgram streaming speech reported a warning",
                                    ));
                                }
                                "Error" => {
                                    Err(with_context(deepgram_ws_error(
                                        &raw,
                                        "Deepgram streaming speech failed",
                                    )))?;
                                }
                                _ => {}
                            }
                        }
                        WebSocketFrame::Close { code, .. } => {
                            let clean_code = matches!(code, None | Some(1000) | Some(1005));
                            if flushed && clean_code {
                                let mut provider = BTreeMap::new();
                                provider.insert("model".to_owned(), Value::String(prepared.model));
                                provider.insert("format".to_owned(), Value::String(prepared.format));
                                provider.insert(
                                    "input_characters".to_owned(),
                                    Value::from(char_count),
                                );
                                if let Some(name) = model_name {
                                    provider.insert("model_name".to_owned(), Value::String(name));
                                }
                                let mut completion = SpeechStreamCompletion::new(Usage::default());
                                completion.metadata = ResponseMetadata {
                                    response_id: None,
                                    request_id,
                                    model: Some(model_id),
                                };
                                completion.provider = provider;
                                yield SpeechStreamEvent::Terminal(
                                    SpeechStreamTerminal::Completed(Box::new(completion)),
                                );
                                return;
                            }
                            Err(with_context(Error::unexpected_eof()))?;
                        }
                        _ => {}
                    }
                }
                if flushed {
                    let mut provider = BTreeMap::new();
                    provider.insert("model".to_owned(), Value::String(prepared.model));
                    provider.insert("format".to_owned(), Value::String(prepared.format));
                    provider.insert("input_characters".to_owned(), Value::from(char_count));
                    if let Some(name) = model_name {
                        provider.insert("model_name".to_owned(), Value::String(name));
                    }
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
                } else {
                    Err(with_context(Error::unexpected_eof()))?;
                }
            }
        }))
    }
}

fn deepgram_ws_error(raw: &Value, message: &'static str) -> Error {
    let raw_code = raw
        .get("err_code")
        .or_else(|| raw.get("code"))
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
    use bytes::Bytes;
    use futures_util::{SinkExt, StreamExt};
    use http::header::AUTHORIZATION;
    use siumai_core::{
        AudioChunkStream, CallOptions, ErrorKind, SpeechRequest, SpeechStreamEvent,
        SpeechStreamTerminal, StreamingSpeechModel, StreamingSpeechModelProvider,
        StreamingTranscriptionModel, StreamingTranscriptionModelProvider,
        StreamingTranscriptionRequest, TranscriptionStreamEvent, TranscriptionStreamTerminal,
        UsageValue,
    };
    use siumai_transport::EndpointConfig;
    use tokio::net::TcpListener;
    use tokio_tungstenite::accept_hdr_async;
    use tokio_tungstenite::tungstenite::Message;
    use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
    use tokio_tungstenite::tungstenite::protocol::CloseFrame;
    use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;

    use crate::deepgram::{DeepgramCredential, DeepgramProvider, models};

    #[tokio::test]
    #[allow(clippy::result_large_err)]
    async fn live_streaming_transcription_over_local_websocket() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut ws = accept_hdr_async(socket, |req: &Request, resp: Response| {
                assert_eq!(req.headers().get(AUTHORIZATION).unwrap(), "Token dg-secret");
                let uri = req.uri().to_string();
                assert!(uri.starts_with("/v1/listen?"), "{uri}");
                assert!(uri.contains("model=nova-3"), "{uri}");
                assert!(uri.contains("encoding=linear16"), "{uri}");
                assert!(uri.contains("sample_rate=16000"), "{uri}");
                assert!(uri.contains("language=en"), "{uri}");
                Ok(resp)
            })
            .await
            .unwrap();

            let mut received_audio = Vec::new();
            while let Some(Ok(msg)) = ws.next().await {
                match msg {
                    Message::Binary(chunk) => {
                        received_audio.extend_from_slice(&chunk);
                        if received_audio.len() == 4 {
                            ws.send(Message::text(r#"{"type":"SpeechStarted"}"#))
                                .await
                                .unwrap();
                            ws.send(Message::text(
                                serde_json::json!({
                                    "type": "Results",
                                    "is_final": false,
                                    "start": 0.0,
                                    "duration": 0.4,
                                    "channel": {"alternatives": [{"transcript": "hel"}]}
                                })
                                .to_string(),
                            ))
                            .await
                            .unwrap();
                        }
                    }
                    Message::Text(text) => {
                        let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
                        assert_eq!(parsed["type"], "CloseStream");
                        ws.send(Message::text(
                            serde_json::json!({
                                "type": "Results",
                                "is_final": true,
                                "speech_final": true,
                                "start": 0.0,
                                "duration": 0.9,
                                "channel": {
                                    "alternatives": [{
                                        "transcript": "hello world",
                                        "confidence": 0.99,
                                        "languages": ["en"],
                                        "words": [
                                            {"word": "hello", "punctuated_word": "Hello", "start": 0.0, "end": 0.4, "confidence": 0.98},
                                            {"word": "world", "punctuated_word": "world.", "start": 0.4, "end": 0.9, "confidence": 0.99}
                                        ]
                                    }]
                                }
                            })
                            .to_string(),
                        ))
                        .await
                        .unwrap();
                        ws.send(Message::text(r#"{"type":"UtteranceEnd"}"#))
                            .await
                            .unwrap();
                        ws.send(Message::text(
                            r#"{"type":"Metadata","request_id":"dg-live-1","duration":0.9}"#,
                        ))
                        .await
                        .unwrap();
                        break;
                    }
                    _ => {}
                }
            }
            assert_eq!(received_audio, b"pcm1pcm2");
        });

        let provider = DeepgramProvider::builder(DeepgramCredential::api_key("dg-secret"))
            .with_endpoint(EndpointConfig::local_explicit(format!("http://{addr}")).unwrap())
            .build()
            .unwrap();
        let model = provider
            .streaming_transcription(models::transcription::NOVA_3)
            .unwrap();
        let _via_trait = StreamingTranscriptionModelProvider::streaming_transcription_model(
            &provider,
            siumai_core::ModelId::new(models::transcription::NOVA_3).unwrap(),
        )
        .unwrap();

        let request = StreamingTranscriptionRequest::new("audio/pcm")
            .unwrap()
            .with_sample_rate_hz(16_000)
            .unwrap()
            .with_language("en")
            .unwrap();
        let audio = AudioChunkStream::from_bytes(b"pcm1pcm2".as_slice(), 4).unwrap();
        let events: Vec<_> = model
            .stream_transcribe(request, audio, CallOptions::default())
            .await
            .unwrap()
            .collect()
            .await;
        server.await.unwrap();

        assert!(matches!(
            events.first(),
            Some(TranscriptionStreamEvent::Started { .. })
        ));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, TranscriptionStreamEvent::SpeechStarted))
        );
        assert!(events.iter().any(|e| matches!(
            e,
            TranscriptionStreamEvent::TranscriptDelta { text, is_final: false, .. } if text == "hel"
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            TranscriptionStreamEvent::TranscriptDelta { text, is_final: true, .. } if text == "hello world"
        )));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, TranscriptionStreamEvent::SpeechEnded))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, TranscriptionStreamEvent::UtteranceEnd))
        );
        let Some(TranscriptionStreamEvent::Terminal(TranscriptionStreamTerminal::Completed(done))) =
            events.last()
        else {
            panic!("expected completed transcription stream: {events:?}");
        };
        assert_eq!(done.text, "hello world");
        assert_eq!(done.language.as_deref(), Some("en"));
        assert_eq!(done.duration_seconds, Some(0.9));
        assert_eq!(done.metadata.request_id.as_deref(), Some("dg-live-1"));
        assert_eq!(done.segments.len(), 2);
        assert_eq!(done.usage.input_tokens, UsageValue::Unknown);
    }

    #[tokio::test]
    #[allow(clippy::result_large_err)]
    async fn flux_streaming_transcription_uses_v2_listen_and_turn_info() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut ws = accept_hdr_async(socket, |req: &Request, resp: Response| {
                let uri = req.uri().to_string();
                assert!(uri.starts_with("/v2/listen?"), "{uri}");
                assert!(uri.contains("model=flux-general-en"), "{uri}");
                assert!(uri.contains("encoding=linear16"), "{uri}");
                assert!(uri.contains("sample_rate=16000"), "{uri}");
                Ok(resp)
            })
            .await
            .unwrap();

            ws.send(Message::text(
                r#"{"type":"Connected","request_id":"flux-req-1"}"#,
            ))
            .await
            .unwrap();
            while let Some(Ok(msg)) = ws.next().await {
                match msg {
                    Message::Binary(_) => {
                        ws.send(Message::text(
                            serde_json::json!({
                                "type": "TurnInfo",
                                "event": "StartOfTurn",
                                "turn_index": 0,
                                "audio_window_start": 0.0,
                                "audio_window_end": 0.5,
                                "transcript": "hi"
                            })
                            .to_string(),
                        ))
                        .await
                        .unwrap();
                    }
                    Message::Text(text) => {
                        let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
                        assert_eq!(parsed["type"], "CloseStream");
                        ws.send(Message::text(
                            serde_json::json!({
                                "type": "TurnInfo",
                                "event": "EndOfTurn",
                                "turn_index": 0,
                                "audio_window_start": 0.0,
                                "audio_window_end": 1.0,
                                "transcript": "hi there",
                                "words": [
                                    {"word": "hi", "start": 0.0, "end": 0.3},
                                    {"word": "there", "start": 0.35, "end": 0.9}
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
                    }
                    _ => {}
                }
            }
        });

        let provider = DeepgramProvider::builder(DeepgramCredential::api_key("dg-secret"))
            .with_endpoint(EndpointConfig::local_explicit(format!("http://{addr}")).unwrap())
            .build()
            .unwrap();
        let model = provider
            .streaming_transcription(models::realtime::FLUX_GENERAL_EN)
            .unwrap();
        let request = StreamingTranscriptionRequest::new("audio/pcm")
            .unwrap()
            .with_sample_rate_hz(16_000)
            .unwrap();
        let audio = AudioChunkStream::from_bytes(b"abcd".as_slice(), 4).unwrap();
        let events: Vec<_> = model
            .stream_transcribe(request, audio, CallOptions::default())
            .await
            .unwrap()
            .collect()
            .await;
        server.await.unwrap();

        let Some(TranscriptionStreamEvent::Terminal(TranscriptionStreamTerminal::Completed(done))) =
            events.last()
        else {
            panic!("expected completed flux stream: {events:?}");
        };
        assert_eq!(done.text, "hi there");
        assert_eq!(done.language.as_deref(), Some("en"));
        assert_eq!(done.metadata.request_id.as_deref(), Some("flux-req-1"));
        assert_eq!(done.segments.len(), 2);
    }

    #[tokio::test]
    #[allow(clippy::result_large_err)]
    async fn aura_streaming_speech_over_local_websocket_and_instructions_rejected() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut ws = accept_hdr_async(socket, |req: &Request, resp: Response| {
                assert_eq!(req.headers().get(AUTHORIZATION).unwrap(), "Token dg-secret");
                let uri = req.uri().to_string();
                assert!(uri.starts_with("/v1/speak?"), "{uri}");
                assert!(uri.contains("model=aura-2-thalia-en"), "{uri}");
                assert!(uri.contains("encoding=linear16"), "{uri}");
                assert!(uri.contains("sample_rate=24000"), "{uri}");
                assert!(uri.contains("mip_opt_out=true"), "{uri}");
                Ok(resp)
            })
            .await
            .unwrap();

            ws.send(Message::text(
                r#"{"type":"Metadata","request_id":"aura-ws-1","model_name":"aura-2-thalia-en"}"#,
            ))
            .await
            .unwrap();

            let msg1 = ws.next().await.unwrap().unwrap().into_text().unwrap();
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&msg1).unwrap(),
                serde_json::json!({"type": "Speak", "text": "hello aura"})
            );
            let msg2 = ws.next().await.unwrap().unwrap().into_text().unwrap();
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&msg2).unwrap(),
                serde_json::json!({"type": "Flush"})
            );

            ws.send(Message::Binary(Bytes::from_static(b"aud1")))
                .await
                .unwrap();
            ws.send(Message::Binary(Bytes::from_static(b"aud2")))
                .await
                .unwrap();
            ws.send(Message::text(r#"{"type":"Flushed"}"#))
                .await
                .unwrap();

            let msg3 = ws.next().await.unwrap().unwrap().into_text().unwrap();
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&msg3).unwrap(),
                serde_json::json!({"type": "Close"})
            );
            ws.send(Message::Close(Some(CloseFrame {
                code: CloseCode::Normal,
                reason: "done".into(),
            })))
            .await
            .unwrap();
        });

        let provider = DeepgramProvider::builder(DeepgramCredential::api_key("dg-secret"))
            .with_endpoint(EndpointConfig::local_explicit(format!("http://{addr}")).unwrap())
            .build()
            .unwrap();
        let model = provider
            .streaming_speech(models::speech::AURA_2_THALIA_EN)
            .unwrap();
        let _via_trait = StreamingSpeechModelProvider::streaming_speech_model(
            &provider,
            siumai_core::ModelId::new(models::speech::AURA_2_THALIA_EN).unwrap(),
        )
        .unwrap();

        // Free-form instructions must be explicitly rejected with ErrorKind::Unsupported
        let unsupported = model
            .stream_speech(
                SpeechRequest::new("hello")
                    .unwrap()
                    .with_instructions("speak cheerfully")
                    .unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(unsupported.kind(), ErrorKind::Unsupported);

        let call = CallOptions::default()
            .with_provider_options_for(
                &model,
                &crate::deepgram::DeepgramSpeechOptions::new().with_mip_opt_out(true),
            )
            .unwrap();
        let stream = model
            .stream_speech(SpeechRequest::new("hello aura").unwrap(), call)
            .await
            .unwrap();
        let collected = stream.collect_audio().await.unwrap();
        server.await.unwrap();

        assert_eq!(collected.media_type.as_deref(), Some("audio/pcm"));
        assert_eq!(collected.sample_rate_hz, Some(24_000));
        assert_eq!(collected.audio, Bytes::from_static(b"aud1aud2"));
        assert_eq!(collected.metadata.request_id.as_deref(), Some("aura-ws-1"));
        assert_eq!(collected.provider["input_characters"], 10);
        assert_eq!(collected.usage.input_tokens, UsageValue::Unknown);
    }

    #[tokio::test]
    async fn streaming_speech_events_report_unexpected_eof_if_closed_before_flushed() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(socket).await.unwrap();
            let _ = ws.next().await;
            let _ = ws.next().await;
            ws.send(Message::Binary(Bytes::from_static(b"partial")))
                .await
                .unwrap();
            ws.send(Message::Close(Some(CloseFrame {
                code: CloseCode::Normal,
                reason: "premature".into(),
            })))
            .await
            .unwrap();
        });

        let provider = DeepgramProvider::builder(DeepgramCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit(format!("http://{addr}")).unwrap())
            .build()
            .unwrap();
        let events: Vec<_> = provider
            .streaming_speech(models::speech::AURA_2_THALIA_EN)
            .unwrap()
            .stream_speech(SpeechRequest::new("hello").unwrap(), CallOptions::default())
            .await
            .unwrap()
            .collect()
            .await;
        server.await.unwrap();

        assert!(matches!(
            events.last(),
            Some(SpeechStreamEvent::Terminal(SpeechStreamTerminal::Failed { error }))
                if error.kind() == ErrorKind::UnexpectedEof
        ));
    }

    #[tokio::test]
    async fn flux_streaming_drains_turns_on_metadata_terminal_without_livelock() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(socket).await.unwrap();
            while let Some(Ok(msg)) = ws.next().await {
                if let Message::Text(text) = msg {
                    let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
                    if parsed["type"] == "CloseStream" {
                        // Brief pause ensures sender_task has completed and dropped/signaled before
                        // Metadata arrives (verifying the receiver loop does not livelock).
                        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                        ws.send(Message::text(
                            serde_json::json!({
                                "type": "TurnInfo",
                                "event": "EndOfTurn",
                                "turn_index": 0,
                                "audio_window_start": 0.0,
                                "audio_window_end": 0.8,
                                "transcript": "flux metadata drained",
                                "words": [{"word": "flux", "start": 0.0, "end": 0.3}]
                            })
                            .to_string(),
                        ))
                        .await
                        .unwrap();
                        ws.send(Message::text(
                            r#"{"type":"Metadata","request_id":"flux-meta-1","duration":0.8}"#,
                        ))
                        .await
                        .unwrap();
                        break;
                    }
                }
            }
        });

        let provider = DeepgramProvider::builder(DeepgramCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit(format!("http://{addr}")).unwrap())
            .build()
            .unwrap();
        let model = provider
            .streaming_transcription(models::realtime::FLUX_GENERAL_EN)
            .unwrap();
        let request = StreamingTranscriptionRequest::new("audio/pcm")
            .unwrap()
            .with_sample_rate_hz(16_000)
            .unwrap();
        let audio = AudioChunkStream::from_bytes(b"abcd".as_slice(), 4).unwrap();
        let events: Vec<_> = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            model
                .stream_transcribe(request, audio, CallOptions::default())
                .await
                .unwrap()
                .collect::<Vec<_>>(),
        )
        .await
        .expect("flux metadata stream must not livelock");
        server.await.unwrap();

        let Some(TranscriptionStreamEvent::Terminal(TranscriptionStreamTerminal::Completed(done))) =
            events.last()
        else {
            panic!("expected completed flux stream on Metadata: {events:?}");
        };
        assert_eq!(done.text, "flux metadata drained");
        assert_eq!(done.segments.len(), 1);
        assert_eq!(done.metadata.request_id.as_deref(), Some("flux-meta-1"));
    }
}
