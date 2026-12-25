//! Canonical streaming speech synthesis and streaming transcription contracts.

use std::collections::BTreeMap;
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use futures::{FutureExt, Stream, StreamExt, pin_mut, select_biased};
use serde::Serialize;
use serde_json::Value;

use crate::error::{Error, ErrorKind, PublicDiagnosticText};
use crate::language::Warning;
use crate::model::{Model, ResponseMetadata, SpeechLimits, SpeechRequest, TranscriptSegment};
use crate::options::{CallOptions, Cancellation};
use crate::usage::Usage;

/// Default maximum bytes buffered by [`SpeechStream::collect_audio`] (64 MiB).
pub const DEFAULT_MAX_COLLECTED_AUDIO_BYTES: usize = 64 * 1024 * 1024;

/// Final completion metadata for a [`SpeechStream`].
#[derive(Clone, Default, PartialEq, Serialize)]
#[non_exhaustive]
pub struct SpeechStreamCompletion {
    /// Total synthesized audio duration in seconds, if reported.
    pub duration_seconds: Option<f64>,
    /// Provider response metadata.
    #[serde(default)]
    pub metadata: ResponseMetadata,
    /// Token or character usage reported by the provider.
    pub usage: Usage,
    /// Non-fatal warnings emitted during synthesis.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Warning>,
    /// Additional provider-specific completion fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider: BTreeMap<String, Value>,
}

impl fmt::Debug for SpeechStreamCompletion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SpeechStreamCompletion")
            .field("duration_seconds", &self.duration_seconds)
            .field("metadata", &self.metadata)
            .field("usage", &self.usage)
            .field("warnings", &self.warnings.len())
            .field("provider_entries", &self.provider.len())
            .finish()
    }
}

impl SpeechStreamCompletion {
    /// Construct completion metadata carrying `usage` and default optional fields.
    pub fn new(usage: Usage) -> Self {
        Self {
            usage,
            ..Self::default()
        }
    }
}

/// Terminal outcome for an established [`SpeechStream`].
#[derive(Serialize)]
#[non_exhaustive]
pub enum SpeechStreamTerminal {
    /// Speech synthesis finished cleanly.
    Completed(Box<SpeechStreamCompletion>),
    /// Speech synthesis failed after stream establishment.
    Failed {
        /// Sanitized terminal error.
        error: Error,
    },
    /// Speech synthesis was cancelled before completion.
    Cancelled {
        /// Sanitized cancellation reason.
        reason: String,
    },
}

impl fmt::Debug for SpeechStreamTerminal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Completed(completion) => formatter
                .debug_tuple("Completed")
                .field(completion)
                .finish(),
            Self::Failed { error } => formatter
                .debug_struct("Failed")
                .field("error_kind", &error.kind())
                .finish_non_exhaustive(),
            Self::Cancelled { reason } => formatter
                .debug_struct("Cancelled")
                .field("reason_bytes", &reason.len())
                .finish_non_exhaustive(),
        }
    }
}

/// Canonical event vocabulary emitted by a [`SpeechStream`].
#[derive(Serialize)]
#[non_exhaustive]
pub enum SpeechStreamEvent {
    /// Stream format header emitted once the provider establishes audio output.
    Started {
        /// MIME media type of the streamed audio chunks (for example `"audio/mpeg"` or `"audio/pcm"`).
        media_type: String,
        /// Optional audio sample rate in Hertz.
        sample_rate_hz: Option<u32>,
        /// Provider response metadata.
        #[serde(default)]
        metadata: ResponseMetadata,
    },
    /// Incremental synthesized audio bytes.
    AudioDelta {
        /// Encoded or raw PCM audio bytes.
        chunk: Bytes,
    },
    /// Optional word or phrase timing alignment emitted alongside audio.
    Alignment {
        /// Spoken text slice.
        text: String,
        /// Start offset in seconds.
        start_seconds: f64,
        /// End offset in seconds.
        end_seconds: f64,
    },
    /// Non-fatal provider warning emitted mid-stream.
    Warning(Warning),
    /// Unique terminal event closing the speech stream.
    Terminal(SpeechStreamTerminal),
}

impl fmt::Debug for SpeechStreamEvent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Started {
                media_type,
                sample_rate_hz,
                metadata,
            } => formatter
                .debug_struct("Started")
                .field("media_type", media_type)
                .field("sample_rate_hz", sample_rate_hz)
                .field("metadata", metadata)
                .finish(),
            Self::AudioDelta { chunk } => formatter
                .debug_struct("AudioDelta")
                .field("bytes", &chunk.len())
                .finish(),
            Self::Alignment {
                text,
                start_seconds,
                end_seconds,
            } => formatter
                .debug_struct("Alignment")
                .field("text_bytes", &text.len())
                .field("start_seconds", start_seconds)
                .field("end_seconds", end_seconds)
                .finish(),
            Self::Warning(warning) => formatter.debug_tuple("Warning").field(warning).finish(),
            Self::Terminal(terminal) => formatter.debug_tuple("Terminal").field(terminal).finish(),
        }
    }
}

/// An established speech synthesis stream with canonical single-terminal lifecycle.
///
/// Dropping this stream cancels the child cancellation token owned by the stream
/// without cancelling the caller's parent token.
pub struct SpeechStream {
    inner: Pin<Box<dyn Stream<Item = SpeechStreamEvent> + Send + 'static>>,
    cancellation: Cancellation,
}

impl fmt::Debug for SpeechStream {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SpeechStream")
            .field("is_cancelled", &self.cancellation.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl Stream for SpeechStream {
    type Item = SpeechStreamEvent;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(context)
    }
}

impl Drop for SpeechStream {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

impl SpeechStream {
    /// Collect all audio chunks from the stream up to [`DEFAULT_MAX_COLLECTED_AUDIO_BYTES`],
    /// returning the concatenated audio bytes and terminal completion metadata.
    pub async fn collect_audio(self) -> Result<CollectedSpeechStream, Error> {
        self.collect_audio_with_limit(DEFAULT_MAX_COLLECTED_AUDIO_BYTES)
            .await
    }

    /// Collect all audio chunks from the stream with an explicit maximum byte ceiling.
    pub async fn collect_audio_with_limit(
        mut self,
        max_bytes: usize,
    ) -> Result<CollectedSpeechStream, Error> {
        let mut media_type = None;
        let mut sample_rate_hz = None;
        let mut audio = BytesMut::new();
        let mut warnings = Vec::new();
        while let Some(event) = self.next().await {
            match event {
                SpeechStreamEvent::Started {
                    media_type: started_media_type,
                    sample_rate_hz: started_rate,
                    ..
                } => {
                    media_type = Some(started_media_type);
                    sample_rate_hz = started_rate;
                }
                SpeechStreamEvent::AudioDelta { chunk } => {
                    let next_len = audio.len().checked_add(chunk.len());
                    if next_len.is_none_or(|len| len > max_bytes) {
                        return Err(Error::new(
                            ErrorKind::ResponseLimit,
                            "speech stream audio exceeded the configured byte limit",
                        ));
                    }
                    audio.extend_from_slice(&chunk);
                }
                SpeechStreamEvent::Alignment { .. } => {}
                SpeechStreamEvent::Warning(warning) => warnings.push(warning),
                SpeechStreamEvent::Terminal(SpeechStreamTerminal::Completed(completion)) => {
                    let SpeechStreamCompletion {
                        duration_seconds,
                        metadata,
                        usage,
                        warnings: terminal_warnings,
                        provider,
                    } = *completion;
                    warnings.extend(terminal_warnings);
                    return Ok(CollectedSpeechStream {
                        media_type,
                        sample_rate_hz,
                        audio: audio.freeze(),
                        duration_seconds,
                        metadata,
                        usage,
                        warnings,
                        provider,
                    });
                }
                SpeechStreamEvent::Terminal(SpeechStreamTerminal::Failed { error }) => {
                    return Err(error);
                }
                SpeechStreamEvent::Terminal(SpeechStreamTerminal::Cancelled { reason }) => {
                    let message = PublicDiagnosticText::new(reason).unwrap_or_else(|_| {
                        PublicDiagnosticText::from("speech stream was cancelled")
                    });
                    return Err(Error::cancelled(message));
                }
            }
        }
        Err(Error::unexpected_eof())
    }
}

/// Collected audio bytes and terminal metadata produced by [`SpeechStream::collect_audio`].
#[derive(Clone, PartialEq)]
#[non_exhaustive]
pub struct CollectedSpeechStream {
    /// MIME media type announced by [`SpeechStreamEvent::Started`], if any.
    pub media_type: Option<String>,
    /// Sample rate in Hertz announced by [`SpeechStreamEvent::Started`], if any.
    pub sample_rate_hz: Option<u32>,
    /// Concatenated audio payload bytes.
    pub audio: Bytes,
    /// Total duration in seconds reported at completion, if any.
    pub duration_seconds: Option<f64>,
    /// Provider response metadata.
    pub metadata: ResponseMetadata,
    /// Final reported usage.
    pub usage: Usage,
    /// All non-fatal warnings emitted during streaming and at completion.
    pub warnings: Vec<Warning>,
    /// Provider-specific completion metadata.
    pub provider: BTreeMap<String, Value>,
}

impl fmt::Debug for CollectedSpeechStream {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CollectedSpeechStream")
            .field("media_type", &self.media_type)
            .field("sample_rate_hz", &self.sample_rate_hz)
            .field("audio_bytes", &self.audio.len())
            .field("duration_seconds", &self.duration_seconds)
            .field("metadata", &self.metadata)
            .field("usage", &self.usage)
            .field("warnings", &self.warnings.len())
            .field("provider_entries", &self.provider.len())
            .finish()
    }
}

/// Wrap a provider event source into a canonical [`SpeechStream`].
///
/// Guarantees exactly one terminal event and cancels the child token on drop.
pub fn established_speech_stream<S, F>(cancellation: Cancellation, build: F) -> SpeechStream
where
    S: Stream<Item = Result<SpeechStreamEvent, Error>> + Send + 'static,
    F: FnOnce(Cancellation) -> S,
{
    let child = cancellation.child();
    let stream_cancel = child.clone();
    let source = build(child.clone());
    let wrapped = async_stream::stream! {
        pin_mut!(source);
        loop {
            if stream_cancel.is_cancelled() {
                yield SpeechStreamEvent::Terminal(SpeechStreamTerminal::Cancelled {
                    reason: "speech stream was cancelled".to_owned(),
                });
                return;
            }
            let next_event = {
                let cancelled = stream_cancel.cancelled().fuse();
                let item = source.next().fuse();
                pin_mut!(cancelled);
                pin_mut!(item);
                select_biased! {
                    _ = cancelled => None,
                    event = item => Some(event),
                }
            };
            let Some(event) = next_event else {
                yield SpeechStreamEvent::Terminal(SpeechStreamTerminal::Cancelled {
                    reason: "speech stream was cancelled".to_owned(),
                });
                return;
            };
            match event {
                Some(Ok(SpeechStreamEvent::Terminal(terminal))) => {
                    yield SpeechStreamEvent::Terminal(terminal);
                    return;
                }
                Some(Ok(event)) => yield event,
                Some(Err(error)) => {
                    let terminal = if error.kind() == ErrorKind::Cancelled {
                        SpeechStreamTerminal::Cancelled {
                            reason: error.message().to_owned(),
                        }
                    } else {
                        SpeechStreamTerminal::Failed { error }
                    };
                    yield SpeechStreamEvent::Terminal(terminal);
                    return;
                }
                None => {
                    yield SpeechStreamEvent::Terminal(SpeechStreamTerminal::Failed {
                        error: Error::unexpected_eof(),
                    });
                    return;
                }
            }
        }
    };
    SpeechStream {
        inner: Box::pin(wrapped),
        cancellation: child,
    }
}

/// Streaming text-to-speech synthesis contract.
#[async_trait]
pub trait StreamingSpeechModel: Model {
    /// Published input length limits for this speech model.
    fn limits(&self) -> SpeechLimits {
        SpeechLimits::default()
    }

    /// Establish a streaming speech synthesis session for `request`.
    async fn stream_speech(
        &self,
        request: SpeechRequest,
        options: CallOptions,
    ) -> Result<SpeechStream, Error>;
}

#[async_trait]
impl<T> StreamingSpeechModel for Arc<T>
where
    T: StreamingSpeechModel + ?Sized,
{
    fn limits(&self) -> SpeechLimits {
        self.as_ref().limits()
    }

    async fn stream_speech(
        &self,
        request: SpeechRequest,
        options: CallOptions,
    ) -> Result<SpeechStream, Error> {
        self.as_ref().stream_speech(request, options).await
    }
}

/// Bounded audio input stream supplied to [`StreamingTranscriptionModel`].
pub struct AudioChunkStream {
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send + 'static>>,
}

impl fmt::Debug for AudioChunkStream {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AudioChunkStream")
            .finish_non_exhaustive()
    }
}

impl AudioChunkStream {
    /// Wrap any `Send + 'static` stream of audio byte chunks.
    pub fn from_stream<S>(stream: S) -> Self
    where
        S: Stream<Item = Result<Bytes, Error>> + Send + 'static,
    {
        Self {
            inner: Box::pin(stream),
        }
    }

    /// Create an audio chunk stream from an in-memory buffer split into bounded chunks.
    pub fn from_bytes(audio: impl Into<Bytes>, chunk_size: usize) -> Result<Self, Error> {
        let audio = audio.into();
        if audio.is_empty() {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "streaming transcription audio must not be empty",
            ));
        }
        if chunk_size == 0 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "audio chunk size must be greater than zero",
            ));
        }
        let mut chunks = Vec::new();
        let mut offset = 0;
        while offset < audio.len() {
            let end = (offset + chunk_size).min(audio.len());
            chunks.push(Ok(audio.slice(offset..end)));
            offset = end;
        }
        Ok(Self::from_stream(futures::stream::iter(chunks)))
    }
}

impl Stream for AudioChunkStream {
    type Item = Result<Bytes, Error>;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(context)
    }
}

/// Configuration for a streaming transcription session.
#[derive(Clone, PartialEq, Eq, Serialize)]
pub struct StreamingTranscriptionRequest {
    media_type: String,
    sample_rate_hz: Option<u32>,
    channels: Option<u16>,
    language: Option<String>,
    prompt: Option<String>,
    interim_results: bool,
}

impl fmt::Debug for StreamingTranscriptionRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StreamingTranscriptionRequest")
            .field("media_type", &self.media_type)
            .field("sample_rate_hz", &self.sample_rate_hz)
            .field("channels", &self.channels)
            .field("language", &self.language)
            .field("prompt_present", &self.prompt.is_some())
            .field("interim_results", &self.interim_results)
            .finish()
    }
}

impl StreamingTranscriptionRequest {
    /// Create a streaming transcription request for audio with the given MIME `media_type`.
    pub fn new(media_type: impl Into<String>) -> Result<Self, Error> {
        let media_type = media_type.into();
        let trimmed = media_type.trim();
        let essence = trimmed.split(';').next().unwrap_or_default().trim();
        let valid = !trimmed.is_empty()
            && !trimmed.chars().any(char::is_control)
            && essence
                .split_once('/')
                .is_some_and(|(kind, subtype)| !kind.is_empty() && !subtype.is_empty());
        if !valid {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "streaming transcription media type must be a valid MIME type",
            ));
        }
        Ok(Self {
            media_type,
            sample_rate_hz: None,
            channels: None,
            language: None,
            prompt: None,
            interim_results: true,
        })
    }

    /// Specify the input audio sample rate in Hertz (must be greater than zero).
    pub fn with_sample_rate_hz(mut self, sample_rate_hz: u32) -> Result<Self, Error> {
        if sample_rate_hz == 0 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "sample rate must be greater than zero",
            ));
        }
        self.sample_rate_hz = Some(sample_rate_hz);
        Ok(self)
    }

    /// Specify the number of audio channels (must be greater than zero).
    pub fn with_channels(mut self, channels: u16) -> Result<Self, Error> {
        if channels == 0 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "channel count must be greater than zero",
            ));
        }
        self.channels = Some(channels);
        Ok(self)
    }

    /// Hint the expected spoken language (for example `"en"` or `"ja"`).
    pub fn with_language(mut self, language: impl Into<String>) -> Result<Self, Error> {
        let language = language.into();
        if language.trim().is_empty() {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "streaming transcription language must not be empty",
            ));
        }
        self.language = Some(language);
        Ok(self)
    }

    /// Supply an optional domain vocabulary or context prompt.
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Result<Self, Error> {
        let prompt = prompt.into();
        if prompt.trim().is_empty() {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "streaming transcription prompt must not be empty",
            ));
        }
        self.prompt = Some(prompt);
        Ok(self)
    }

    /// Control whether non-final interim transcript hypotheses should be emitted.
    pub const fn with_interim_results(mut self, enabled: bool) -> Self {
        self.interim_results = enabled;
        self
    }

    /// Return the configured input MIME media type.
    pub fn media_type(&self) -> &str {
        &self.media_type
    }

    /// Return the configured audio sample rate in Hertz, if set.
    pub const fn sample_rate_hz(&self) -> Option<u32> {
        self.sample_rate_hz
    }

    /// Return the configured audio channel count, if set.
    pub const fn channels(&self) -> Option<u16> {
        self.channels
    }

    /// Return the optional language hint.
    pub fn language(&self) -> Option<&str> {
        self.language.as_deref()
    }

    /// Return the optional context prompt.
    pub fn prompt(&self) -> Option<&str> {
        self.prompt.as_deref()
    }

    /// Return whether interim non-final transcript deltas are enabled.
    pub const fn interim_results(&self) -> bool {
        self.interim_results
    }
}

/// Final completion metadata for a [`TranscriptionStream`].
#[derive(Clone, Default, PartialEq, Serialize)]
#[non_exhaustive]
pub struct TranscriptionStreamCompletion {
    /// Complete aggregated transcript text.
    pub text: String,
    /// Detected or configured spoken language, if reported.
    pub language: Option<String>,
    /// Total transcribed audio duration in seconds, if reported.
    pub duration_seconds: Option<f64>,
    /// Final timed transcript segments, if available.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub segments: Vec<TranscriptSegment>,
    /// Provider response metadata.
    #[serde(default)]
    pub metadata: ResponseMetadata,
    /// Reported usage counts.
    pub usage: Usage,
    /// Non-fatal warnings emitted during the session.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Warning>,
    /// Additional provider-specific completion metadata.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider: BTreeMap<String, Value>,
}

impl fmt::Debug for TranscriptionStreamCompletion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TranscriptionStreamCompletion")
            .field("text_bytes", &self.text.len())
            .field("language", &self.language)
            .field("duration_seconds", &self.duration_seconds)
            .field("segments", &self.segments.len())
            .field("metadata", &self.metadata)
            .field("usage", &self.usage)
            .field("warnings", &self.warnings.len())
            .field("provider_entries", &self.provider.len())
            .finish()
    }
}

impl TranscriptionStreamCompletion {
    /// Construct completion metadata from the final transcript `text` and `usage`.
    pub fn new(text: impl Into<String>, usage: Usage) -> Self {
        Self {
            text: text.into(),
            usage,
            ..Self::default()
        }
    }
}

/// Terminal outcome for an established [`TranscriptionStream`].
#[derive(Serialize)]
#[non_exhaustive]
pub enum TranscriptionStreamTerminal {
    /// Transcription completed cleanly with final text and metadata.
    Completed(Box<TranscriptionStreamCompletion>),
    /// Transcription failed after stream establishment.
    Failed {
        /// Sanitized terminal error.
        error: Error,
    },
    /// Transcription was cancelled before completion.
    Cancelled {
        /// Sanitized cancellation reason.
        reason: String,
    },
}

impl fmt::Debug for TranscriptionStreamTerminal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Completed(completion) => formatter
                .debug_tuple("Completed")
                .field(completion)
                .finish(),
            Self::Failed { error } => formatter
                .debug_struct("Failed")
                .field("error_kind", &error.kind())
                .finish_non_exhaustive(),
            Self::Cancelled { reason } => formatter
                .debug_struct("Cancelled")
                .field("reason_bytes", &reason.len())
                .finish_non_exhaustive(),
        }
    }
}

/// Canonical event vocabulary emitted by a [`TranscriptionStream`].
#[derive(Serialize)]
#[non_exhaustive]
pub enum TranscriptionStreamEvent {
    /// Session handshake succeeded and transcription has started.
    Started {
        /// Provider response metadata.
        #[serde(default)]
        metadata: ResponseMetadata,
    },
    /// Incremental interim or finalized transcript segment.
    TranscriptDelta {
        /// Recognized transcript text.
        text: String,
        /// `true` when this text has been finalized rather than an interim hypothesis.
        is_final: bool,
        /// Optional timestamped segment detail.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        segment: Option<TranscriptSegment>,
    },
    /// Voice activity detector observed speech onset.
    SpeechStarted,
    /// Voice activity detector observed speech offset.
    SpeechEnded,
    /// Provider detected an utterance boundary.
    UtteranceEnd,
    /// Non-fatal provider warning emitted mid-stream.
    Warning(Warning),
    /// Unique terminal event closing the transcription stream.
    Terminal(TranscriptionStreamTerminal),
}

impl fmt::Debug for TranscriptionStreamEvent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Started { metadata } => formatter
                .debug_struct("Started")
                .field("metadata", metadata)
                .finish(),
            Self::TranscriptDelta {
                text,
                is_final,
                segment,
            } => formatter
                .debug_struct("TranscriptDelta")
                .field("text_bytes", &text.len())
                .field("is_final", is_final)
                .field("has_segment", &segment.is_some())
                .finish(),
            Self::SpeechStarted => formatter.write_str("SpeechStarted"),
            Self::SpeechEnded => formatter.write_str("SpeechEnded"),
            Self::UtteranceEnd => formatter.write_str("UtteranceEnd"),
            Self::Warning(warning) => formatter.debug_tuple("Warning").field(warning).finish(),
            Self::Terminal(terminal) => formatter.debug_tuple("Terminal").field(terminal).finish(),
        }
    }
}

/// An established streaming transcription session with canonical single-terminal lifecycle.
pub struct TranscriptionStream {
    inner: Pin<Box<dyn Stream<Item = TranscriptionStreamEvent> + Send + 'static>>,
    cancellation: Cancellation,
}

impl fmt::Debug for TranscriptionStream {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TranscriptionStream")
            .field("is_cancelled", &self.cancellation.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl Stream for TranscriptionStream {
    type Item = TranscriptionStreamEvent;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(context)
    }
}

impl Drop for TranscriptionStream {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

/// Wrap a provider event source into a canonical [`TranscriptionStream`].
pub fn established_transcription_stream<S, F>(
    cancellation: Cancellation,
    build: F,
) -> TranscriptionStream
where
    S: Stream<Item = Result<TranscriptionStreamEvent, Error>> + Send + 'static,
    F: FnOnce(Cancellation) -> S,
{
    let child = cancellation.child();
    let stream_cancel = child.clone();
    let source = build(child.clone());
    let wrapped = async_stream::stream! {
        pin_mut!(source);
        loop {
            if stream_cancel.is_cancelled() {
                yield TranscriptionStreamEvent::Terminal(TranscriptionStreamTerminal::Cancelled {
                    reason: "transcription stream was cancelled".to_owned(),
                });
                return;
            }
            let next_event = {
                let cancelled = stream_cancel.cancelled().fuse();
                let item = source.next().fuse();
                pin_mut!(cancelled);
                pin_mut!(item);
                select_biased! {
                    _ = cancelled => None,
                    event = item => Some(event),
                }
            };
            let Some(event) = next_event else {
                yield TranscriptionStreamEvent::Terminal(TranscriptionStreamTerminal::Cancelled {
                    reason: "transcription stream was cancelled".to_owned(),
                });
                return;
            };
            match event {
                Some(Ok(TranscriptionStreamEvent::Terminal(terminal))) => {
                    yield TranscriptionStreamEvent::Terminal(terminal);
                    return;
                }
                Some(Ok(event)) => yield event,
                Some(Err(error)) => {
                    let terminal = if error.kind() == ErrorKind::Cancelled {
                        TranscriptionStreamTerminal::Cancelled {
                            reason: error.message().to_owned(),
                        }
                    } else {
                        TranscriptionStreamTerminal::Failed { error }
                    };
                    yield TranscriptionStreamEvent::Terminal(terminal);
                    return;
                }
                None => {
                    yield TranscriptionStreamEvent::Terminal(TranscriptionStreamTerminal::Failed {
                        error: Error::unexpected_eof(),
                    });
                    return;
                }
            }
        }
    };
    TranscriptionStream {
        inner: Box::pin(wrapped),
        cancellation: child,
    }
}

/// Streaming speech-to-text transcription contract.
#[async_trait]
pub trait StreamingTranscriptionModel: Model {
    /// Establish a live transcription session consuming `audio` chunks.
    async fn stream_transcribe(
        &self,
        request: StreamingTranscriptionRequest,
        audio: AudioChunkStream,
        options: CallOptions,
    ) -> Result<TranscriptionStream, Error>;
}

#[async_trait]
impl<T> StreamingTranscriptionModel for Arc<T>
where
    T: StreamingTranscriptionModel + ?Sized,
{
    async fn stream_transcribe(
        &self,
        request: StreamingTranscriptionRequest,
        audio: AudioChunkStream,
        options: CallOptions,
    ) -> Result<TranscriptionStream, Error> {
        self.as_ref()
            .stream_transcribe(request, audio, options)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn speech_stream_collects_audio_and_enforces_unexpected_eof() {
        let stream = established_speech_stream(Cancellation::new(), |_| {
            futures::stream::iter(vec![
                Ok(SpeechStreamEvent::Started {
                    media_type: "audio/mpeg".to_owned(),
                    sample_rate_hz: Some(24_000),
                    metadata: ResponseMetadata::default(),
                }),
                Ok(SpeechStreamEvent::AudioDelta {
                    chunk: Bytes::from_static(b"abc"),
                }),
                Ok(SpeechStreamEvent::AudioDelta {
                    chunk: Bytes::from_static(b"def"),
                }),
                Ok(SpeechStreamEvent::Terminal(
                    SpeechStreamTerminal::Completed(Box::new(SpeechStreamCompletion {
                        duration_seconds: Some(1.5),
                        metadata: ResponseMetadata::default(),
                        usage: Usage::default(),
                        warnings: Vec::new(),
                        provider: BTreeMap::new(),
                    })),
                )),
            ])
        });
        let collected = stream.collect_audio().await.unwrap();
        assert_eq!(collected.media_type.as_deref(), Some("audio/mpeg"));
        assert_eq!(collected.sample_rate_hz, Some(24_000));
        assert_eq!(collected.audio, Bytes::from_static(b"abcdef"));
        assert_eq!(collected.duration_seconds, Some(1.5));

        let truncated = established_speech_stream(Cancellation::new(), |_| {
            futures::stream::iter(vec![Ok(SpeechStreamEvent::AudioDelta {
                chunk: Bytes::from_static(b"x"),
            })])
        });
        let err = truncated.collect_audio().await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
    }

    #[tokio::test]
    async fn transcription_stream_handles_cancellation_and_chunks() {
        let chunks = AudioChunkStream::from_bytes(b"hello world".as_slice(), 4).unwrap();
        let collected: Vec<Bytes> = chunks
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert_eq!(collected.len(), 3);
        assert_eq!(collected[0], Bytes::from_static(b"hell"));

        let cancel = Cancellation::new();
        cancel.cancel();
        let events: Vec<_> = established_transcription_stream(cancel, |_| {
            futures::stream::pending::<Result<TranscriptionStreamEvent, Error>>()
        })
        .collect()
        .await;
        assert!(matches!(
            events.as_slice(),
            [TranscriptionStreamEvent::Terminal(
                TranscriptionStreamTerminal::Cancelled { .. }
            )]
        ));
    }
}
