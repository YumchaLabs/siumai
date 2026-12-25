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
    pub duration_seconds: Option<f64>,
    #[serde(default)]
    pub metadata: ResponseMetadata,
    pub usage: Usage,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Warning>,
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
    Completed(Box<SpeechStreamCompletion>),
    Failed { error: Error },
    Cancelled { reason: String },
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
    Started {
        media_type: String,
        sample_rate_hz: Option<u32>,
        #[serde(default)]
        metadata: ResponseMetadata,
    },
    AudioDelta {
        chunk: Bytes,
    },
    Alignment {
        text: String,
        start_seconds: f64,
        end_seconds: f64,
    },
    Warning(Warning),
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
    pub media_type: Option<String>,
    pub sample_rate_hz: Option<u32>,
    pub audio: Bytes,
    pub duration_seconds: Option<f64>,
    pub metadata: ResponseMetadata,
    pub usage: Usage,
    pub warnings: Vec<Warning>,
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
    fn limits(&self) -> SpeechLimits {
        SpeechLimits::default()
    }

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

    pub const fn with_interim_results(mut self, enabled: bool) -> Self {
        self.interim_results = enabled;
        self
    }

    pub fn media_type(&self) -> &str {
        &self.media_type
    }

    pub const fn sample_rate_hz(&self) -> Option<u32> {
        self.sample_rate_hz
    }

    pub const fn channels(&self) -> Option<u16> {
        self.channels
    }

    pub fn language(&self) -> Option<&str> {
        self.language.as_deref()
    }

    pub fn prompt(&self) -> Option<&str> {
        self.prompt.as_deref()
    }

    pub const fn interim_results(&self) -> bool {
        self.interim_results
    }
}

/// Final completion metadata for a [`TranscriptionStream`].
#[derive(Clone, Default, PartialEq, Serialize)]
#[non_exhaustive]
pub struct TranscriptionStreamCompletion {
    pub text: String,
    pub language: Option<String>,
    pub duration_seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub segments: Vec<TranscriptSegment>,
    #[serde(default)]
    pub metadata: ResponseMetadata,
    pub usage: Usage,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Warning>,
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
    Completed(Box<TranscriptionStreamCompletion>),
    Failed { error: Error },
    Cancelled { reason: String },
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
    Started {
        #[serde(default)]
        metadata: ResponseMetadata,
    },
    TranscriptDelta {
        text: String,
        is_final: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        segment: Option<TranscriptSegment>,
    },
    SpeechStarted,
    SpeechEnded,
    UtteranceEnd,
    Warning(Warning),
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
