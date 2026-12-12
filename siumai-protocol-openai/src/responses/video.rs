use std::fmt;
use std::io::{self, Read};
use std::sync::Arc;

use base64::{
    Engine as _,
    engine::general_purpose::{STANDARD, STANDARD_NO_PAD},
    read::DecoderReader,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{Error, ErrorKind};

use super::content::{ResponsesCacheBreakpoint, valid_file_id};
use super::video_audio::{audio_clip, is_wav};
use super::wire::ItemStatus;

const MAX_IMAGE_BYTES: usize = 50 * 1024 * 1024;
const MAX_AUDIO_URL_BYTES: usize = 50 * 1024 * 1024;
const MAX_FRAMES: usize = 16_384;

/// A caller-owned video identifier: 1 to 64 UTF-8 bytes.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct ResponsesVideoId(String);

impl ResponsesVideoId {
    pub fn new(id: impl Into<String>) -> Result<Self, Error> {
        Self::try_from(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ResponsesVideoId {
    type Error = Error;

    fn try_from(id: String) -> Result<Self, Self::Error> {
        if !(1..=64).contains(&id.len()) {
            return Err(Error::invalid_input(
                "OpenAI video IDs require 1 to 64 UTF-8 bytes",
            ));
        }
        Ok(Self(id))
    }
}

impl fmt::Debug for ResponsesVideoId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResponsesVideoId")
            .field("bytes", &self.0.len())
            .finish_non_exhaustive()
    }
}

/// Where the Responses video source is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ResponsesVideoExecution {
    Server,
    Client,
}

impl ResponsesVideoExecution {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Server => "server",
            Self::Client => "client",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ResponsesVideoModality {
    Frames,
    Audio,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponsesVideoCrop {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponsesVideoFrameSize {
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponsesVideoFrameOptions {
    pub fps: f64,
    pub crop: Option<ResponsesVideoCrop>,
    pub size: Option<ResponsesVideoFrameSize>,
}

/// The metadata of the original recording, not of a sampled segment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponsesVideoMetadata {
    pub duration_seconds: f64,
    pub width: u32,
    pub height: u32,
    pub has_audio: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_fps: Option<f64>,
}

/// A timestamped frame. OpenAI may omit the URL in a returned response.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponsesVideoFrame {
    pub timestamp_seconds: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_url: Option<String>,
}

impl ResponsesVideoFrame {
    pub fn new(timestamp_seconds: f64, image_url: impl Into<String>) -> Self {
        Self {
            timestamp_seconds,
            image_url: Some(image_url.into()),
        }
    }
}

impl fmt::Debug for ResponsesVideoFrame {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResponsesVideoFrame")
            .field("has_image", &self.image_url.is_some())
            .finish_non_exhaustive()
    }
}

/// Audio with a start time relative to the original recording.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponsesVideoAudio {
    pub start_seconds: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_url: Option<String>,
}

impl ResponsesVideoAudio {
    pub fn new(start_seconds: f64, audio_url: impl Into<String>) -> Self {
        Self {
            start_seconds,
            audio_url: Some(audio_url.into()),
        }
    }
}

impl fmt::Debug for ResponsesVideoAudio {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResponsesVideoAudio")
            .field("has_audio", &self.audio_url.is_some())
            .finish_non_exhaustive()
    }
}

/// Media from one read. A cache breakpoint applies through all returned media.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResponsesVideoMedia {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frames: Option<Vec<ResponsesVideoFrame>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<ResponsesVideoAudio>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_breakpoint: Option<ResponsesCacheBreakpoint>,
}

impl fmt::Debug for ResponsesVideoMedia {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResponsesVideoMedia")
            .field("frames", &self.frames.as_ref().map(Vec::len))
            .field("has_audio", &self.audio.is_some())
            .field("prompt_cache_breakpoint", &self.prompt_cache_breakpoint)
            .finish()
    }
}

impl ResponsesVideoMedia {
    pub fn with_frames(mut self, frames: Vec<ResponsesVideoFrame>) -> Self {
        self.frames = Some(frames);
        self
    }

    pub fn with_audio(mut self, audio: ResponsesVideoAudio) -> Self {
        self.audio = Some(audio);
        self
    }

    pub const fn with_prompt_cache_breakpoint(
        mut self,
        breakpoint: ResponsesCacheBreakpoint,
    ) -> Self {
        self.prompt_cache_breakpoint = Some(breakpoint);
        self
    }
}

/// A structured video result, or a short diagnostic intended for the model.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponsesVideoResult<T> {
    Data(T),
    Diagnostic(String),
}

impl<T: fmt::Debug> fmt::Debug for ResponsesVideoResult<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Data(data) => formatter.debug_tuple("Data").field(data).finish(),
            Self::Diagnostic(_) => formatter.write_str("Diagnostic(<redacted>)"),
        }
    }
}

/// A complete video metadata request.
#[derive(Clone, PartialEq, Deserialize)]
#[non_exhaustive]
pub struct ResponsesVideoMetadataCall {
    pub id: String,
    pub call_id: String,
    pub execution: ResponsesVideoExecution,
    pub file_id: Option<String>,
    pub video_id: Option<ResponsesVideoId>,
}

/// A completed request for frames and/or audio over a half-open interval.
#[derive(Clone, PartialEq, Deserialize)]
#[non_exhaustive]
pub struct ResponsesVideoReadCall {
    pub id: String,
    pub call_id: String,
    pub status: ItemStatus,
    pub execution: ResponsesVideoExecution,
    pub file_id: Option<String>,
    pub video_id: Option<ResponsesVideoId>,
    pub start_seconds: f64,
    pub end_seconds: f64,
    pub modalities: Vec<ResponsesVideoModality>,
    pub frames: Option<ResponsesVideoFrameOptions>,
    pub compression: Option<f64>,
}

/// A returned video metadata result.
#[derive(Clone, PartialEq, Deserialize)]
#[non_exhaustive]
pub struct ResponsesVideoMetadataCallOutput {
    pub id: String,
    pub call_id: String,
    pub execution: ResponsesVideoExecution,
    pub output: ResponsesVideoResult<ResponsesVideoMetadata>,
}

/// A returned video read result. Use native input to replay the original item unchanged.
#[derive(Clone, PartialEq, Deserialize)]
#[non_exhaustive]
pub struct ResponsesVideoReadCallOutput {
    pub id: String,
    pub call_id: String,
    pub execution: ResponsesVideoExecution,
    pub status: ItemStatus,
    pub output: ResponsesVideoResult<ResponsesVideoMedia>,
}

macro_rules! redacted_video_debug {
    ($($name:ident),+ $(,)?) => {$(
        impl fmt::Debug for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.debug_struct(stringify!($name)).field("execution", &self.execution).finish_non_exhaustive()
            }
        }
    )+};
}

redacted_video_debug!(
    ResponsesVideoMetadataCall,
    ResponsesVideoReadCall,
    ResponsesVideoMetadataCallOutput,
    ResponsesVideoReadCallOutput
);

/// Typed view of a complete Responses video item.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "type")]
#[non_exhaustive]
pub enum ResponsesVideoItem {
    #[serde(rename = "video_metadata_call")]
    MetadataCall(ResponsesVideoMetadataCall),
    #[serde(rename = "video_metadata_call_output")]
    MetadataOutput(ResponsesVideoMetadataCallOutput),
    #[serde(rename = "video_read_call")]
    ReadCall(ResponsesVideoReadCall),
    #[serde(rename = "video_read_call_output")]
    ReadOutput(ResponsesVideoReadCallOutput),
}

impl ResponsesVideoItem {
    fn validate_complete(&self) -> Result<(), Error> {
        match self {
            Self::MetadataCall(call) => validate_source(
                call.execution,
                call.file_id.as_deref(),
                call.video_id.as_ref(),
            ),
            Self::ReadCall(call) => {
                validate_source(
                    call.execution,
                    call.file_id.as_deref(),
                    call.video_id.as_ref(),
                )?;
                validate_read_call(call)
            }
            Self::MetadataOutput(result) => validate_metadata(&result.output, result.execution),
            Self::ReadOutput(result) if result.status == ItemStatus::Completed => {
                match &result.output {
                    ResponsesVideoResult::Diagnostic(text) => validate_diagnostic(text),
                    ResponsesVideoResult::Data(media) => validate_media_shape(media, false),
                }
            }
            Self::ReadOutput(_) => Err(Error::invalid_input(
                "OpenAI video read output is incomplete",
            )),
        }
    }

    pub(super) fn validate_replay(&self) -> Result<(), Error> {
        if let Self::ReadOutput(result) = self
            && let ResponsesVideoResult::Data(media) = &result.output
        {
            validate_replay_media(media, result.execution)?;
        }
        Ok(())
    }

    pub(super) fn replay_audio_bytes(&self) -> Result<usize, Error> {
        let Self::ReadOutput(output) = self else {
            return Ok(0);
        };
        let ResponsesVideoResult::Data(media) = &output.output else {
            return Ok(0);
        };
        let Some(audio) = &media.audio else {
            return Ok(0);
        };
        match output.execution {
            ResponsesVideoExecution::Server => {
                let (_, payload) = audio_data(audio, SERVER_AUDIO_TYPES)?;
                Ok(decoded_size(payload))
            }
            ResponsesVideoExecution::Client => {
                let (mime, payload) = audio_data(audio, CLIENT_AUDIO_TYPES)?;
                if is_wav(mime) {
                    Ok(audio_clip(mime, &decode_data(payload)?)
                        .map_or(0, |clip| clip.known_decoded_bytes))
                } else {
                    Ok(0)
                }
            }
        }
    }

    pub fn execution(&self) -> ResponsesVideoExecution {
        match self {
            Self::MetadataCall(call) => call.execution,
            Self::MetadataOutput(output) => output.execution,
            Self::ReadCall(call) => call.execution,
            Self::ReadOutput(output) => output.execution,
        }
    }
}

/// Lossless video output envelope. Sparse SSE placeholders retain identity without a typed result.
#[derive(Clone, PartialEq)]
pub struct VideoItemWire {
    raw: Value,
    complete: Option<ResponsesVideoItem>,
}

impl VideoItemWire {
    pub(super) fn decode(raw: Value) -> Self {
        let valid_identity = raw
            .get("id")
            .and_then(Value::as_str)
            .is_some_and(super::replay::valid_id)
            && raw
                .get("call_id")
                .and_then(Value::as_str)
                .is_some_and(valid_call_id);
        let complete = valid_identity
            .then(|| ResponsesVideoItem::deserialize(&raw).ok())
            .flatten()
            .filter(|item| item.validate_complete().is_ok());
        Self { raw, complete }
    }

    pub fn complete(&self) -> Option<&ResponsesVideoItem> {
        self.complete.as_ref()
    }

    pub(super) fn wire(&self) -> &Value {
        &self.raw
    }

    pub(super) fn field(&self, name: &str) -> Option<&str> {
        self.raw.get(name).and_then(Value::as_str)
    }
}

impl fmt::Debug for VideoItemWire {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VideoItemWire")
            .field("complete", &self.complete.is_some())
            .finish_non_exhaustive()
    }
}

pub(super) fn is_video_kind(kind: &str) -> bool {
    matches!(
        kind,
        "video_metadata_call"
            | "video_metadata_call_output"
            | "video_read_call"
            | "video_read_call_output"
    )
}

/// A validated client result, carrying the original call identity and a completed wire status.
#[derive(Clone)]
pub struct ResponsesClientVideoOutput {
    result: Arc<ClientResult>,
    decoded_audio_bytes: usize,
}

enum ClientResult {
    Metadata(
        ResponsesVideoMetadataCall,
        ResponsesVideoResult<ResponsesVideoMetadata>,
    ),
    Read(
        ResponsesVideoReadCall,
        ResponsesVideoResult<ResponsesVideoMedia>,
    ),
}

impl fmt::Debug for ResponsesClientVideoOutput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResponsesClientVideoOutput")
            .field("call_kind", &self.call_kind())
            .finish_non_exhaustive()
    }
}

impl ResponsesClientVideoOutput {
    pub fn metadata(
        call: &ResponsesVideoMetadataCall,
        output: ResponsesVideoResult<ResponsesVideoMetadata>,
    ) -> Result<Self, Error> {
        validate_client_call(call.execution, &call.call_id)?;
        validate_metadata(&output, call.execution)?;
        Ok(Self {
            result: Arc::new(ClientResult::Metadata(call.clone(), output)),
            decoded_audio_bytes: 0,
        })
    }

    pub fn read(
        call: &ResponsesVideoReadCall,
        output: ResponsesVideoResult<ResponsesVideoMedia>,
    ) -> Result<Self, Error> {
        validate_client_call(call.execution, &call.call_id)?;
        validate_read_call(call)?;
        let decoded_audio_bytes = match &output {
            ResponsesVideoResult::Diagnostic(text) => {
                validate_diagnostic(text)?;
                0
            }
            ResponsesVideoResult::Data(media) => validate_client_media(call, media)?,
        };
        Ok(Self {
            result: Arc::new(ClientResult::Read(call.clone(), output)),
            decoded_audio_bytes,
        })
    }

    pub(super) fn decoded_audio_bytes(&self) -> usize {
        self.decoded_audio_bytes
    }

    pub fn call_id(&self) -> &str {
        match self.result.as_ref() {
            ClientResult::Metadata(call, _) => &call.call_id,
            ClientResult::Read(call, _) => &call.call_id,
        }
    }

    pub fn call_item_id(&self) -> &str {
        match self.result.as_ref() {
            ClientResult::Metadata(call, _) => &call.id,
            ClientResult::Read(call, _) => &call.id,
        }
    }

    pub fn call_kind(&self) -> &'static str {
        match self.result.as_ref() {
            ClientResult::Metadata(..) => "video_metadata_call",
            ClientResult::Read(..) => "video_read_call",
        }
    }

    #[doc(hidden)]
    pub fn matches_call(&self, item: &ResponsesVideoItem) -> bool {
        match (self.result.as_ref(), item) {
            (ClientResult::Metadata(expected, _), ResponsesVideoItem::MetadataCall(actual)) => {
                expected == actual
            }
            (ClientResult::Read(expected, _), ResponsesVideoItem::ReadCall(actual)) => {
                expected == actual
            }
            _ => false,
        }
    }

    pub(super) fn encode(&self, maximum: usize) -> Result<(Value, usize), Error> {
        match self.result.as_ref() {
            ClientResult::Metadata(_, output) => {
                self.encode_result("video_metadata_call_output", None, output, maximum)
            }
            ClientResult::Read(_, output) => {
                self.encode_result("video_read_call_output", Some("completed"), output, maximum)
            }
        }
    }

    fn encode_result<T: Serialize>(
        &self,
        kind: &str,
        status: Option<&str>,
        output: &T,
        maximum: usize,
    ) -> Result<(Value, usize), Error> {
        #[derive(Serialize)]
        struct Wire<'a, T> {
            #[serde(rename = "type")]
            kind: &'a str,
            call_id: &'a str,
            execution: ResponsesVideoExecution,
            #[serde(skip_serializing_if = "Option::is_none")]
            status: Option<&'a str>,
            output: &'a T,
        }
        let wire = Wire {
            kind,
            call_id: self.call_id(),
            execution: ResponsesVideoExecution::Client,
            status,
            output,
        };
        let size = super::replay::measure_input_item(&wire, maximum)?;
        let item = serde_json::to_value(wire).map_err(|source| {
            Error::invalid_input("could not encode an OpenAI client video result")
                .with_source(source)
        })?;
        Ok((item, size))
    }
}

fn validate_source(
    execution: ResponsesVideoExecution,
    file_id: Option<&str>,
    video_id: Option<&ResponsesVideoId>,
) -> Result<(), Error> {
    match (execution, file_id, video_id) {
        (ResponsesVideoExecution::Server, Some(file_id), None) if valid_file_id(file_id) => Ok(()),
        (ResponsesVideoExecution::Client, None, Some(_)) => Ok(()),
        _ => Err(Error::invalid_input(
            "OpenAI video call source does not match its execution mode",
        )),
    }
}

fn validate_client_call(execution: ResponsesVideoExecution, call_id: &str) -> Result<(), Error> {
    if execution != ResponsesVideoExecution::Client || !valid_call_id(call_id) {
        return Err(Error::invalid_input(
            "OpenAI client video results require a client call and its original call ID",
        ));
    }
    Ok(())
}

fn validate_read_call(call: &ResponsesVideoReadCall) -> Result<(), Error> {
    if call.status != ItemStatus::Completed
        || !nonnegative(call.start_seconds)
        || !call.end_seconds.is_finite()
        || call.end_seconds <= call.start_seconds
        || call.modalities.is_empty()
        || call.modalities.len() > 2
        || (call.modalities.len() == 2 && call.modalities[0] == call.modalities[1])
        || call.frames.as_ref().is_some_and(|frames| {
            !positive(frames.fps)
                || frames
                    .crop
                    .is_some_and(|crop| crop.width == 0 || crop.height == 0)
                || frames
                    .size
                    .is_some_and(|size| size.width == 0 || size.height == 0)
        })
        || call
            .compression
            .is_some_and(|factor| !(0.0..=1.0).contains(&factor))
    {
        return Err(Error::invalid_input(
            "OpenAI video read call is incomplete or invalid",
        ));
    }
    Ok(())
}

fn valid_call_id(id: &str) -> bool {
    (1..=64).contains(&id.len()) && !id.chars().any(char::is_control)
}

fn nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn validate_diagnostic(text: &str) -> Result<(), Error> {
    if text.is_empty() || text.chars().take(2001).count() > 2000 {
        return Err(Error::invalid_input(
            "OpenAI video diagnostics require 1 to 2000 characters",
        ));
    }
    Ok(())
}

fn validate_metadata(
    result: &ResponsesVideoResult<ResponsesVideoMetadata>,
    execution: ResponsesVideoExecution,
) -> Result<(), Error> {
    match result {
        ResponsesVideoResult::Diagnostic(text) => validate_diagnostic(text),
        ResponsesVideoResult::Data(data) => {
            if !positive(data.duration_seconds)
                || data.width == 0
                || data.height == 0
                || !data
                    .source_fps
                    .map_or(execution == ResponsesVideoExecution::Server, positive)
            {
                return Err(Error::invalid_input(
                    "OpenAI video metadata requires positive dimensions and duration, and source_fps for client reads",
                ));
            }
            Ok(())
        }
    }
}

fn validate_media_shape(media: &ResponsesVideoMedia, require_urls: bool) -> Result<(), Error> {
    let frames = media.frames.as_deref().unwrap_or_default();
    if (frames.is_empty() && media.audio.is_none()) || frames.len() > MAX_FRAMES {
        return Err(Error::invalid_input(
            "OpenAI video read media requires audio and/or at most 16384 frames",
        ));
    }
    if frames.iter().any(|frame| {
        !nonnegative(frame.timestamp_seconds)
            || (require_urls && frame.image_url.as_deref().is_none_or(str::is_empty))
    }) || frames
        .windows(2)
        .any(|pair| pair[0].timestamp_seconds >= pair[1].timestamp_seconds)
        || media.audio.as_ref().is_some_and(|audio| {
            !nonnegative(audio.start_seconds)
                || (require_urls && audio.audio_url.as_deref().is_none_or(str::is_empty))
        })
    {
        return Err(Error::invalid_input(
            "OpenAI video read media requires URLs and valid, strictly increasing frame timestamps",
        ));
    }
    Ok(())
}

const IMAGE_TYPES: &[&str] = &["image/jpeg", "image/png"];
const CLIENT_AUDIO_TYPES: &[&str] = &[
    "audio/wav",
    "audio/wave",
    "audio/x-wav",
    "audio/mp4",
    "audio/m4a",
    "audio/x-m4a",
];
const SERVER_AUDIO_TYPES: &[&str] = &["audio/pcm"];

fn validate_replay_media(
    media: &ResponsesVideoMedia,
    execution: ResponsesVideoExecution,
) -> Result<(), Error> {
    if media
        .frames
        .iter()
        .flatten()
        .any(|frame| frame.image_url.as_deref().is_none_or(str::is_empty))
        || media
            .audio
            .as_ref()
            .is_some_and(|audio| audio.audio_url.as_deref().is_none_or(str::is_empty))
    {
        return Err(Error::invalid_input(
            "OpenAI inline video history requires the media URLs from the original read result",
        ));
    }
    for frame in media.frames.iter().flatten() {
        frame_data(frame)?;
    }
    if let Some(audio) = &media.audio {
        let media_types = match execution {
            ResponsesVideoExecution::Server => SERVER_AUDIO_TYPES,
            ResponsesVideoExecution::Client => CLIENT_AUDIO_TYPES,
        };
        audio_data(audio, media_types)?;
    }
    Ok(())
}

fn frame_data(frame: &ResponsesVideoFrame) -> Result<(&str, &str), Error> {
    let data = inline_data(frame.image_url.as_deref().unwrap_or_default(), IMAGE_TYPES)?;
    if decoded_size(data.1) > MAX_IMAGE_BYTES {
        return Err(media_limit());
    }
    Ok(data)
}

fn audio_data<'a>(
    audio: &'a ResponsesVideoAudio,
    media_types: &[&str],
) -> Result<(&'a str, &'a str), Error> {
    let url = audio.audio_url.as_deref().unwrap_or_default();
    if url.len() > MAX_AUDIO_URL_BYTES {
        return Err(media_limit());
    }
    inline_data(url, media_types)
}

fn validate_client_media(
    call: &ResponsesVideoReadCall,
    media: &ResponsesVideoMedia,
) -> Result<usize, Error> {
    validate_media_shape(media, true)?;
    let frames = media.frames.as_deref().unwrap_or_default();
    let wants_frames = call.modalities.contains(&ResponsesVideoModality::Frames);
    let wants_audio = call.modalities.contains(&ResponsesVideoModality::Audio);
    if wants_frames == frames.is_empty() || (media.audio.is_some() && !wants_audio) {
        return Err(Error::invalid_input(
            "OpenAI video read media must match the requested modalities",
        ));
    }
    let mut total = 0usize;
    for frame in frames {
        if !(call.start_seconds..call.end_seconds).contains(&frame.timestamp_seconds) {
            return Err(Error::invalid_input(
                "OpenAI video frame timestamp was outside the requested interval",
            ));
        }
        frame_data(frame)?;
        total = total.saturating_add(frame.image_url.as_deref().unwrap_or_default().len());
    }
    let audio = media
        .audio
        .as_ref()
        .map(|audio| {
            if audio.start_seconds != call.start_seconds {
                return Err(Error::invalid_input(
                    "OpenAI video audio must start at the requested timestamp",
                ));
            }
            let data = audio_data(audio, CLIENT_AUDIO_TYPES)?;
            total = total.saturating_add(audio.audio_url.as_deref().unwrap_or_default().len());
            Ok(data)
        })
        .transpose()?;
    if total > super::replay::MAX_NATIVE_RESPONSES_ITEM_BYTES {
        return Err(media_limit());
    }
    for frame in frames {
        let (mime, payload) = frame_data(frame)?;
        let signature: &[u8] = if mime == "image/png" {
            b"\x89PNG\r\n\x1a\n"
        } else {
            b"\xff\xd8\xff"
        };
        let mut reader = DecoderReader::new(payload.as_bytes(), data_engine(payload));
        let mut prefix = [0; 8];
        let prefix = &mut prefix[..signature.len()];
        reader.read_exact(prefix).map_err(|_| invalid_base64())?;
        if prefix != signature {
            return Err(Error::invalid_input(
                "OpenAI video frame data must match its JPEG or PNG media type",
            ));
        }
        io::copy(&mut reader, &mut io::sink()).map_err(|_| invalid_base64())?;
    }
    if let Some((mime, payload)) = audio {
        let bytes = decode_data(payload)?;
        let clip = audio_clip(mime, &bytes)
            .filter(|clip| u128::from(clip.duration) * 80 >= u128::from(clip.timescale))
            .ok_or_else(|| {
                Error::invalid_input(
                    "OpenAI client video audio requires a WAV or M4A clip of at least 12.5 ms",
                )
            })?;
        let interval_ticks = (call.end_seconds - call.start_seconds) * f64::from(clip.timescale);
        if clip.duration as f64 > interval_ticks.ceil() {
            return Err(Error::invalid_input(
                "OpenAI client video audio extends beyond the requested interval",
            ));
        }
        return Ok(clip.known_decoded_bytes);
    }
    Ok(0)
}

fn inline_data<'a>(url: &'a str, media_types: &[&str]) -> Result<(&'a str, &'a str), Error> {
    let invalid = || {
        Error::invalid_input(
            "OpenAI client video media requires an inline base64 JPEG, PNG, WAV, or M4A data URL",
        )
    };
    let (header, payload) = url
        .trim_start()
        .strip_prefix("data:")
        .and_then(|url| url.split_once(','))
        .ok_or_else(invalid)?;
    let mut fields = header.split(';');
    let mime = fields
        .next()
        .filter(|mime| media_types.contains(mime))
        .ok_or_else(invalid)?;
    if !fields.any(|field| field.eq_ignore_ascii_case("base64")) || payload.trim_start().is_empty()
    {
        return Err(invalid());
    }
    Ok((mime, payload.trim_start()))
}

fn decoded_size(payload: &str) -> usize {
    let symbols = payload.len()
        - payload
            .as_bytes()
            .iter()
            .rev()
            .take(2)
            .take_while(|byte| **byte == b'=')
            .count();
    symbols.saturating_mul(3) / 4
}

fn decode_data(payload: &str) -> Result<Vec<u8>, Error> {
    data_engine(payload)
        .decode(payload)
        .map_err(|_| invalid_base64())
}

fn data_engine(payload: &str) -> &'static base64::engine::GeneralPurpose {
    if payload.ends_with('=') {
        &STANDARD
    } else {
        &STANDARD_NO_PAD
    }
}

fn invalid_base64() -> Error {
    Error::invalid_input("OpenAI video media contains invalid or truncated base64")
}

fn media_limit() -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "OpenAI client video media exceeds its native byte limit",
    )
}
