use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use http::Method;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_compat_core::media::contextualize;
use siumai_core::{
    CallOptions, Error, ErrorKind, MediaData, Model, ModelDescriptor, ModelFamily, ModelId,
    ModelOperation, ProviderScope, VideoJobId, VideoJobState, VideoJobStatus, VideoModel,
    VideoRequest,
};
use siumai_transport::{ReplaySafety, RequestBody};

use crate::internal::video as portable;

use super::common::{
    BaseResponse, NativeResponseEnvelope, NativeRuntime, json_body, native_responses, target,
};
use super::files::MinimaxFileId;
use super::validation::{invalid_input, is_bounded_trimmed, protocol_error, protocol_violation};

const GENERATION_TARGET: &str = "v2/video_generation";
const QUERY_TARGET: &str = "v2/query/video_generation";
const MAX_MODEL_BYTES: usize = 256;
const MAX_PROMPT_CHARACTERS: usize = 7_000;
const MAX_TASK_ID_BYTES: usize = 256;
const MAX_MEDIA_REFERENCE_BYTES: usize = 64 * 1024 * 1024;
const MAX_CALLBACK_BYTES: usize = 8 * 1024;
const MAX_REFERENCE_IMAGES: usize = 9;
const MAX_REFERENCE_VIDEOS: usize = 3;
const MAX_REFERENCE_AUDIO: usize = 3;
const MAX_LIST_TASK_IDS: usize = 100;

/// Valid output resolution for MiniMax H3 video generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MinimaxVideoResolution {
    P768,
    K2,
}

impl MinimaxVideoResolution {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::P768 => "768P",
            Self::K2 => "2K",
        }
    }
}

/// Aspect ratio accepted by the MiniMax H3 V2 API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MinimaxVideoRatio {
    Adaptive,
    Wide21By9,
    Landscape16By9,
    Landscape4By3,
    Square,
    Portrait3By4,
    Portrait9By16,
}

impl MinimaxVideoRatio {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Adaptive => "adaptive",
            Self::Wide21By9 => "21:9",
            Self::Landscape16By9 => "16:9",
            Self::Landscape4By3 => "4:3",
            Self::Square => "1:1",
            Self::Portrait3By4 => "3:4",
            Self::Portrait9By16 => "9:16",
        }
    }

    fn parse(value: &str) -> Result<Self, Error> {
        [
            Self::Adaptive,
            Self::Wide21By9,
            Self::Landscape16By9,
            Self::Landscape4By3,
            Self::Square,
            Self::Portrait3By4,
            Self::Portrait9By16,
        ]
        .into_iter()
        .find(|ratio| ratio.as_str() == value)
        .ok_or_else(|| invalid_input("MiniMax video aspect ratio is unsupported"))
    }
}

/// Provider media reference used by H3 V2 multimodal inputs.
///
/// The value may be an HTTP(S) URL, a base64 data URI, or an `mm_file://`
/// reference. Its contents are intentionally omitted from `Debug`.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct MinimaxVideoMediaSource(String);

impl MinimaxVideoMediaSource {
    pub fn new(value: impl Into<String>) -> Result<Self, Error> {
        let value = value.into();
        validate_bounded_text(&value, MAX_MEDIA_REFERENCE_BYTES)?;
        if !is_video_input_source(&value) {
            return Err(invalid_input(
                "MiniMax video media source is invalid or unsupported",
            ));
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    fn wire(&self) -> MediaUrl<'_> {
        MediaUrl { url: self.as_str() }
    }
}

impl fmt::Debug for MinimaxVideoMediaSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxVideoMediaSource")
            .field("bytes", &self.0.len())
            .finish()
    }
}

/// One non-text H3 V2 input.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MinimaxVideoInput {
    FirstFrame(MinimaxVideoMediaSource),
    LastFrame(MinimaxVideoMediaSource),
    ReferenceImage(MinimaxVideoMediaSource),
    ReferenceVideo(MinimaxVideoMediaSource),
    ReferenceAudio(MinimaxVideoMediaSource),
}

impl fmt::Debug for MinimaxVideoInput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::FirstFrame(_) => "MinimaxVideoInput::FirstFrame([REDACTED])",
            Self::LastFrame(_) => "MinimaxVideoInput::LastFrame([REDACTED])",
            Self::ReferenceImage(_) => "MinimaxVideoInput::ReferenceImage([REDACTED])",
            Self::ReferenceVideo(_) => "MinimaxVideoInput::ReferenceVideo([REDACTED])",
            Self::ReferenceAudio(_) => "MinimaxVideoInput::ReferenceAudio([REDACTED])",
        })
    }
}

/// One H3 V2 video-generation request.
#[derive(Clone, PartialEq, Eq)]
pub struct MinimaxVideoRequest {
    model: String,
    prompt: String,
    resolution: MinimaxVideoResolution,
    duration_seconds: u8,
    ratio: Option<MinimaxVideoRatio>,
    inputs: Vec<MinimaxVideoInput>,
    callback_url: Option<String>,
}

impl MinimaxVideoRequest {
    pub fn new(
        model: impl Into<String>,
        prompt: impl Into<String>,
        resolution: MinimaxVideoResolution,
        duration_seconds: u8,
    ) -> Result<Self, Error> {
        let request = Self {
            model: model.into(),
            prompt: prompt.into(),
            resolution,
            duration_seconds,
            ratio: None,
            inputs: Vec::new(),
            callback_url: None,
        };
        request.validate_basic()?;
        Ok(request)
    }

    pub fn with_ratio(mut self, ratio: MinimaxVideoRatio) -> Self {
        self.ratio = Some(ratio);
        self
    }

    pub fn with_input(mut self, input: MinimaxVideoInput) -> Self {
        self.inputs.push(input);
        self
    }

    pub fn with_callback_url(mut self, callback_url: impl Into<String>) -> Result<Self, Error> {
        let callback_url = callback_url.into();
        validate_bounded_text(&callback_url, MAX_CALLBACK_BYTES)?;
        let parsed = url::Url::parse(&callback_url).map_err(|source| {
            invalid_input("MiniMax video callback URL is invalid").with_source(source)
        })?;
        if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
            return Err(invalid_input(
                "MiniMax video callback URL must be an absolute HTTP or HTTPS URL",
            ));
        }
        self.callback_url = Some(callback_url);
        Ok(self)
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn prompt(&self) -> &str {
        &self.prompt
    }

    pub const fn resolution(&self) -> MinimaxVideoResolution {
        self.resolution
    }

    pub const fn duration_seconds(&self) -> u8 {
        self.duration_seconds
    }

    pub const fn ratio(&self) -> Option<MinimaxVideoRatio> {
        self.ratio
    }

    pub fn inputs(&self) -> &[MinimaxVideoInput] {
        &self.inputs
    }

    pub fn callback_url(&self) -> Option<&str> {
        self.callback_url.as_deref()
    }

    fn validate_basic(&self) -> Result<(), Error> {
        validate_bounded_text(&self.model, MAX_MODEL_BYTES)?;
        if self.prompt.trim().is_empty()
            || self.prompt.chars().count() > MAX_PROMPT_CHARACTERS
            || self.prompt.chars().any(char::is_control)
        {
            return Err(invalid_input(
                "MiniMax video prompt must be non-empty, printable, and at most 7000 characters",
            ));
        }
        if !(4..=15).contains(&self.duration_seconds) {
            return Err(invalid_input(
                "MiniMax H3 video duration must be between 4 and 15 seconds",
            ));
        }
        Ok(())
    }

    fn validate(&self) -> Result<(), Error> {
        self.validate_basic()?;
        let mut first_frames = 0;
        let mut last_frames = 0;
        let mut reference_images = 0;
        let mut reference_videos = 0;
        let mut reference_audio = 0;
        for input in &self.inputs {
            match input {
                MinimaxVideoInput::FirstFrame(_) => first_frames += 1,
                MinimaxVideoInput::LastFrame(_) => last_frames += 1,
                MinimaxVideoInput::ReferenceImage(_) => reference_images += 1,
                MinimaxVideoInput::ReferenceVideo(_) => reference_videos += 1,
                MinimaxVideoInput::ReferenceAudio(_) => reference_audio += 1,
            }
        }

        if first_frames > 1 || last_frames > 1 {
            return Err(invalid_input(
                "MiniMax H3 accepts at most one first frame and one last frame",
            ));
        }
        if last_frames > 0 && first_frames == 0 {
            return Err(invalid_input(
                "MiniMax H3 requires a first frame when a last frame is supplied",
            ));
        }
        if reference_images > MAX_REFERENCE_IMAGES
            || reference_videos > MAX_REFERENCE_VIDEOS
            || reference_audio > MAX_REFERENCE_AUDIO
        {
            return Err(invalid_input(
                "MiniMax H3 reference input count exceeds the provider limit",
            ));
        }

        let uses_frames = first_frames + last_frames > 0;
        let uses_references = reference_images + reference_videos + reference_audio > 0;
        if uses_frames && uses_references {
            return Err(invalid_input(
                "MiniMax H3 frame inputs and reference inputs are mutually exclusive",
            ));
        }
        if uses_frames
            && self
                .ratio
                .is_some_and(|ratio| ratio != MinimaxVideoRatio::Adaptive)
        {
            return Err(invalid_input(
                "MiniMax H3 frame-based generation requires the adaptive ratio",
            ));
        }
        if !uses_frames
            && !uses_references
            && matches!(self.ratio, None | Some(MinimaxVideoRatio::Adaptive))
        {
            return Err(invalid_input(
                "MiniMax H3 text-to-video requires a concrete aspect ratio",
            ));
        }
        Ok(())
    }

    fn wire(&self) -> Result<CreateVideoRequest<'_>, Error> {
        self.validate()?;
        let mut content = Vec::with_capacity(self.inputs.len() + 1);
        content.push(VideoContent::Text { text: &self.prompt });
        for input in &self.inputs {
            content.push(match input {
                MinimaxVideoInput::FirstFrame(source) => VideoContent::ImageUrl {
                    image_url: source.wire(),
                    role: "first_frame",
                },
                MinimaxVideoInput::LastFrame(source) => VideoContent::ImageUrl {
                    image_url: source.wire(),
                    role: "last_frame",
                },
                MinimaxVideoInput::ReferenceImage(source) => VideoContent::ImageUrl {
                    image_url: source.wire(),
                    role: "reference_image",
                },
                MinimaxVideoInput::ReferenceVideo(source) => VideoContent::VideoUrl {
                    video_url: source.wire(),
                    role: "reference_video",
                },
                MinimaxVideoInput::ReferenceAudio(source) => VideoContent::AudioUrl {
                    audio_url: source.wire(),
                    role: "reference_audio",
                },
            });
        }
        Ok(CreateVideoRequest {
            model: &self.model,
            content,
            resolution: self.resolution.as_str(),
            duration: self.duration_seconds,
            ratio: self.ratio.map(MinimaxVideoRatio::as_str),
            callback_url: self.callback_url.as_deref(),
        })
    }
}

impl fmt::Debug for MinimaxVideoRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxVideoRequest")
            .field("model", &self.model)
            .field("prompt_characters", &self.prompt.chars().count())
            .field("resolution", &self.resolution)
            .field("duration_seconds", &self.duration_seconds)
            .field("ratio", &self.ratio)
            .field("input_count", &self.inputs.len())
            .field("callback_url_present", &self.callback_url.is_some())
            .finish()
    }
}

#[derive(Serialize)]
struct CreateVideoRequest<'a> {
    model: &'a str,
    content: Vec<VideoContent<'a>>,
    resolution: &'static str,
    duration: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    ratio: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    callback_url: Option<&'a str>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum VideoContent<'a> {
    Text {
        text: &'a str,
    },
    ImageUrl {
        image_url: MediaUrl<'a>,
        role: &'static str,
    },
    VideoUrl {
        video_url: MediaUrl<'a>,
        role: &'static str,
    },
    AudioUrl {
        audio_url: MediaUrl<'a>,
        role: &'static str,
    },
}

#[derive(Serialize)]
struct MediaUrl<'a> {
    url: &'a str,
}

/// Validated MiniMax H3 task identifier.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MinimaxVideoTaskId(String);

impl MinimaxVideoTaskId {
    pub fn new(value: impl Into<String>) -> Result<Self, Error> {
        let value = value.into();
        if value.is_empty()
            || value.len() > MAX_TASK_ID_BYTES
            || !value
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
        {
            return Err(invalid_input("MiniMax video task identifier is invalid"));
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for MinimaxVideoTaskId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("MinimaxVideoTaskId")
            .field(&self.0)
            .finish()
    }
}

impl fmt::Display for MinimaxVideoTaskId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Open task status returned by MiniMax H3 V2.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MinimaxVideoTaskStatus {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
    Other(String),
}

impl MinimaxVideoTaskStatus {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Other(value) => value,
        }
    }

    fn from_wire(value: String) -> Self {
        match value.as_str() {
            "queued" => Self::Queued,
            "running" => Self::Running,
            "succeeded" => Self::Succeeded,
            "failed" => Self::Failed,
            "cancelled" => Self::Cancelled,
            _ => Self::Other(value),
        }
    }
}

/// Open H3 V2 task type.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MinimaxVideoTaskType {
    Generation,
    ContextIr,
    Regeneration,
    Other(String),
}

impl MinimaxVideoTaskType {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Generation => "generation",
            Self::ContextIr => "h3_context_ir",
            Self::Regeneration => "regeneration",
            Self::Other(value) => value,
        }
    }

    fn from_wire(value: String) -> Self {
        match value.as_str() {
            "generation" => Self::Generation,
            "h3_context_ir" => Self::ContextIr,
            "regeneration" => Self::Regeneration,
            _ => Self::Other(value),
        }
    }
}

/// H3 task output. URLs and generated prompts are omitted from `Debug`.
#[derive(Clone, PartialEq)]
pub struct MinimaxVideoTaskContent {
    url: Option<String>,
    prompt: Option<String>,
    extra: BTreeMap<String, Value>,
}

impl MinimaxVideoTaskContent {
    pub fn url(&self) -> Option<&str> {
        self.url.as_deref()
    }

    pub fn prompt(&self) -> Option<&str> {
        self.prompt.as_deref()
    }

    pub fn extra(&self) -> &BTreeMap<String, Value> {
        &self.extra
    }
}

impl fmt::Debug for MinimaxVideoTaskContent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxVideoTaskContent")
            .field("url_present", &self.url.is_some())
            .field("prompt_present", &self.prompt.is_some())
            .field("extra_field_count", &self.extra.len())
            .finish()
    }
}

/// Provider-reported task failure. The message is available explicitly but is
/// omitted from `Debug` because it may contain submitted content.
#[derive(Clone, PartialEq, Eq)]
pub struct MinimaxVideoTaskFailure {
    code: Option<String>,
    message: Option<String>,
}

impl MinimaxVideoTaskFailure {
    pub fn code(&self) -> Option<&str> {
        self.code.as_deref()
    }

    pub fn message(&self) -> Option<&str> {
        self.message.as_deref()
    }
}

impl fmt::Debug for MinimaxVideoTaskFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxVideoTaskFailure")
            .field("code", &self.code)
            .field("message_present", &self.message.is_some())
            .finish()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub struct MinimaxVideoUsage {
    #[serde(default)]
    total_seconds: Option<u64>,
    #[serde(default)]
    input_seconds: Option<u64>,
    #[serde(default)]
    output_seconds: Option<u64>,
    #[serde(default)]
    input_image_count: Option<u64>,
    #[serde(default)]
    total_tokens: Option<u64>,
    #[serde(default)]
    prompt_tokens: Option<u64>,
    #[serde(default)]
    completion_tokens: Option<u64>,
}

impl MinimaxVideoUsage {
    pub const fn total_seconds(&self) -> Option<u64> {
        self.total_seconds
    }

    pub const fn input_seconds(&self) -> Option<u64> {
        self.input_seconds
    }

    pub const fn output_seconds(&self) -> Option<u64> {
        self.output_seconds
    }

    pub const fn input_image_count(&self) -> Option<u64> {
        self.input_image_count
    }

    pub const fn total_tokens(&self) -> Option<u64> {
        self.total_tokens
    }

    pub const fn prompt_tokens(&self) -> Option<u64> {
        self.prompt_tokens
    }

    pub const fn completion_tokens(&self) -> Option<u64> {
        self.completion_tokens
    }
}

/// One H3 V2 task returned by query or list.
#[derive(Clone, PartialEq)]
pub struct MinimaxVideoTask {
    id: MinimaxVideoTaskId,
    model: Option<String>,
    status: MinimaxVideoTaskStatus,
    failure: Option<MinimaxVideoTaskFailure>,
    created_at: Option<i64>,
    updated_at: Option<i64>,
    content: Option<MinimaxVideoTaskContent>,
    resolution: Option<String>,
    duration_seconds: Option<u8>,
    usage: Option<MinimaxVideoUsage>,
    ratio: Option<String>,
    task_type: Option<MinimaxVideoTaskType>,
    modality: Option<String>,
    extra: BTreeMap<String, Value>,
}

impl MinimaxVideoTask {
    pub fn id(&self) -> &MinimaxVideoTaskId {
        &self.id
    }

    pub fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    pub fn status(&self) -> &MinimaxVideoTaskStatus {
        &self.status
    }

    pub fn failure(&self) -> Option<&MinimaxVideoTaskFailure> {
        self.failure.as_ref()
    }

    pub const fn created_at_unix_seconds(&self) -> Option<i64> {
        self.created_at
    }

    pub const fn updated_at_unix_seconds(&self) -> Option<i64> {
        self.updated_at
    }

    pub fn content(&self) -> Option<&MinimaxVideoTaskContent> {
        self.content.as_ref()
    }

    pub fn output_url(&self) -> Option<&str> {
        self.content.as_ref().and_then(MinimaxVideoTaskContent::url)
    }

    pub fn resolution(&self) -> Option<&str> {
        self.resolution.as_deref()
    }

    pub const fn duration_seconds(&self) -> Option<u8> {
        self.duration_seconds
    }

    pub const fn usage(&self) -> Option<&MinimaxVideoUsage> {
        self.usage.as_ref()
    }

    pub fn ratio(&self) -> Option<&str> {
        self.ratio.as_deref()
    }

    pub fn task_type(&self) -> Option<&MinimaxVideoTaskType> {
        self.task_type.as_ref()
    }

    pub fn modality(&self) -> Option<&str> {
        self.modality.as_deref()
    }

    pub fn extra(&self) -> &BTreeMap<String, Value> {
        &self.extra
    }
}

impl fmt::Debug for MinimaxVideoTask {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxVideoTask")
            .field("id", &self.id)
            .field("model", &self.model)
            .field("status", &self.status)
            .field("failure", &self.failure)
            .field("created_at", &self.created_at)
            .field("updated_at", &self.updated_at)
            .field("content", &self.content)
            .field("resolution", &self.resolution)
            .field("duration_seconds", &self.duration_seconds)
            .field("usage", &self.usage)
            .field("ratio", &self.ratio)
            .field("task_type", &self.task_type)
            .field("modality", &self.modality)
            .field("extra_field_count", &self.extra.len())
            .finish()
    }
}

/// Result of creating one H3 V2 task.
#[derive(Clone, PartialEq)]
pub struct MinimaxVideoCreateResult {
    task_id: MinimaxVideoTaskId,
    extra: BTreeMap<String, Value>,
}

impl MinimaxVideoCreateResult {
    pub fn task_id(&self) -> &MinimaxVideoTaskId {
        &self.task_id
    }

    pub fn extra(&self) -> &BTreeMap<String, Value> {
        &self.extra
    }
}

impl fmt::Debug for MinimaxVideoCreateResult {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxVideoCreateResult")
            .field("task_id", &self.task_id)
            .field("extra_field_count", &self.extra.len())
            .finish()
    }
}

/// Bounded query for the H3 V2 task list.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MinimaxVideoListQuery {
    page: Option<u32>,
    page_size: Option<u32>,
    status: Option<MinimaxVideoTaskStatus>,
    task_ids: Vec<MinimaxVideoTaskId>,
    model: Option<String>,
    task_type: Option<MinimaxVideoTaskType>,
}

impl MinimaxVideoListQuery {
    pub const fn new() -> Self {
        Self {
            page: None,
            page_size: None,
            status: None,
            task_ids: Vec::new(),
            model: None,
            task_type: None,
        }
    }

    pub fn with_page(mut self, page: u32, page_size: u32) -> Result<Self, Error> {
        if page == 0 || page_size == 0 {
            return Err(invalid_input(
                "MiniMax video list page and page size must be positive",
            ));
        }
        self.page = Some(page);
        self.page_size = Some(page_size);
        Ok(self)
    }

    pub fn with_status(mut self, status: MinimaxVideoTaskStatus) -> Self {
        self.status = Some(status);
        self
    }

    pub fn with_task_id(mut self, task_id: MinimaxVideoTaskId) -> Result<Self, Error> {
        if self.task_ids.len() >= MAX_LIST_TASK_IDS {
            return Err(Error::new(
                ErrorKind::LimitExceeded,
                "MiniMax video task filter exceeds the local item limit",
            ));
        }
        self.task_ids.push(task_id);
        Ok(self)
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Result<Self, Error> {
        let model = model.into();
        validate_bounded_text(&model, MAX_MODEL_BYTES)?;
        self.model = Some(model);
        Ok(self)
    }

    pub fn with_task_type(mut self, task_type: MinimaxVideoTaskType) -> Self {
        self.task_type = Some(task_type);
        self
    }

    fn target(&self) -> Result<siumai_transport::RequestTarget, Error> {
        let mut query = url::form_urlencoded::Serializer::new(String::new());
        if let Some(page) = self.page {
            query.append_pair("page_num", &page.to_string());
        }
        if let Some(page_size) = self.page_size {
            query.append_pair("page_size", &page_size.to_string());
        }
        if let Some(status) = &self.status {
            query.append_pair("filter.status", status.as_str());
        }
        for task_id in &self.task_ids {
            query.append_pair("filter.task_ids", task_id.as_str());
        }
        if let Some(model) = &self.model {
            query.append_pair("filter.model", model);
        }
        if let Some(task_type) = &self.task_type {
            query.append_pair("filter.task_type", task_type.as_str());
        }
        let query = query.finish();
        if query.is_empty() {
            target(QUERY_TARGET)
        } else {
            target(format!("{QUERY_TARGET}?{query}"))
        }
    }
}

/// One page of H3 V2 tasks.
#[derive(Clone, PartialEq)]
pub struct MinimaxVideoTaskList {
    items: Vec<MinimaxVideoTask>,
    total: Option<u64>,
    extra: BTreeMap<String, Value>,
}

impl MinimaxVideoTaskList {
    pub fn items(&self) -> &[MinimaxVideoTask] {
        &self.items
    }

    pub fn into_items(self) -> Vec<MinimaxVideoTask> {
        self.items
    }

    pub const fn total(&self) -> Option<u64> {
        self.total
    }

    pub fn extra(&self) -> &BTreeMap<String, Value> {
        &self.extra
    }
}

impl fmt::Debug for MinimaxVideoTaskList {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxVideoTaskList")
            .field("item_count", &self.items.len())
            .field("total", &self.total)
            .field("extra_field_count", &self.extra.len())
            .finish()
    }
}

/// Server-selected cancel or delete action.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MinimaxVideoDeleteAction {
    Cancelled,
    Deleted,
    Other(String),
}

impl MinimaxVideoDeleteAction {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Cancelled => "cancelled",
            Self::Deleted => "deleted",
            Self::Other(value) => value,
        }
    }

    fn from_wire(value: String) -> Self {
        match value.as_str() {
            "cancelled" => Self::Cancelled,
            "deleted" => Self::Deleted,
            _ => Self::Other(value),
        }
    }
}

#[derive(Clone, PartialEq)]
pub struct MinimaxVideoDeleteResult {
    task_id: MinimaxVideoTaskId,
    action: MinimaxVideoDeleteAction,
    status: Option<String>,
    extra: BTreeMap<String, Value>,
}

impl fmt::Debug for MinimaxVideoDeleteResult {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxVideoDeleteResult")
            .field("task_id", &self.task_id)
            .field("action", &self.action)
            .field("status", &self.status)
            .field("extra_fields", &self.extra.len())
            .finish()
    }
}

impl MinimaxVideoDeleteResult {
    pub fn task_id(&self) -> &MinimaxVideoTaskId {
        &self.task_id
    }

    pub fn action(&self) -> &MinimaxVideoDeleteAction {
        &self.action
    }

    pub fn status(&self) -> Option<&str> {
        self.status.as_deref()
    }

    pub fn extra(&self) -> &BTreeMap<String, Value> {
        &self.extra
    }
}

/// Shared, lightweight handle for MiniMax H3 V2 task operations.
#[derive(Clone)]
pub struct MinimaxVideo {
    runtime: Arc<NativeRuntime>,
}

/// A portable MiniMax video model backed by the H3 V2 API.
///
/// The required native settings default to 768P and five seconds. Text-only requests
/// default to 16:9. A reference image conditions generation and accepts a URL or bytes.
#[derive(Debug, Clone)]
pub struct MinimaxVideoModel {
    video: MinimaxVideo,
    descriptor: ModelDescriptor,
}

impl MinimaxVideoModel {
    pub(crate) fn new(
        runtime: Arc<NativeRuntime>,
        scope: Arc<ProviderScope>,
        model: ModelId,
    ) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            scope,
            model,
            ModelFamily::Video,
            runtime.instance_id.clone(),
        );
        Self {
            video: MinimaxVideo::new(runtime),
            descriptor,
        }
    }
}

impl Model for MinimaxVideoModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl VideoModel for MinimaxVideoModel {
    async fn submit_video(
        &self,
        request: VideoRequest,
        options: CallOptions,
    ) -> Result<VideoJobStatus, Error> {
        async {
            portable::validate_call(&options)?;
            if request.seed().is_some() {
                return Err(Error::unsupported(
                    "MiniMax H3 video generation does not support portable seed",
                ));
            }
            if request.fps().is_some() {
                return Err(Error::unsupported(
                    "MiniMax H3 video generation does not support portable fps",
                ));
            }
            let resolution = match request.resolution() {
                None => MinimaxVideoResolution::P768,
                Some(value) if value.eq_ignore_ascii_case("768p") => MinimaxVideoResolution::P768,
                Some(value) if value.eq_ignore_ascii_case("2k") => MinimaxVideoResolution::K2,
                Some(_) => {
                    return Err(Error::unsupported(
                        "MiniMax H3 video resolution must be 768P or 2K",
                    ));
                }
            };
            let seconds = u8::try_from(request.duration_seconds().unwrap_or(5)).map_err(|_| {
                invalid_input("MiniMax H3 video duration must be between 4 and 15 seconds")
            })?;
            let mut native = MinimaxVideoRequest::new(
                self.model_id().as_str(),
                request.prompt(),
                resolution,
                seconds,
            )?;
            if let Some(image) = request.reference_image() {
                let source = if matches!(image.data, MediaData::Bytes(_)) {
                    MinimaxVideoMediaSource::new(portable::image_data_uri(
                        image,
                        MAX_MEDIA_REFERENCE_BYTES,
                    )?)?
                } else {
                    MinimaxVideoMediaSource::new(portable::reference_url(
                        image,
                        MAX_MEDIA_REFERENCE_BYTES,
                    )?)?
                };
                native = native.with_input(MinimaxVideoInput::ReferenceImage(source));
            }
            if let Some(ratio) = request.aspect_ratio() {
                native = native.with_ratio(MinimaxVideoRatio::parse(ratio)?);
            } else if request.reference_image().is_none() {
                native = native.with_ratio(MinimaxVideoRatio::Landscape16By9);
            }
            let job = self.video.create_with_options(native, options).await?;
            portable::status(self, job.task_id().as_str(), VideoJobState::Queued)
        }
        .await
        .map_err(|error| contextualize(error, ModelOperation::SubmitVideo, self.descriptor()))
    }

    async fn video_status(
        &self,
        id: &VideoJobId,
        options: CallOptions,
    ) -> Result<VideoJobStatus, Error> {
        async {
            portable::validate_call(&options)?;
            let task_id = MinimaxVideoTaskId::new(id.as_str())?;
            let task = self.video.query_with_options(&task_id, options).await?;
            let state = match task.status() {
                MinimaxVideoTaskStatus::Queued => VideoJobState::Queued,
                MinimaxVideoTaskStatus::Running => VideoJobState::Running,
                MinimaxVideoTaskStatus::Succeeded => VideoJobState::Succeeded,
                MinimaxVideoTaskStatus::Failed => VideoJobState::Failed,
                MinimaxVideoTaskStatus::Cancelled => VideoJobState::Cancelled,
                MinimaxVideoTaskStatus::Other(_) => {
                    return Err(protocol_violation(
                        "MiniMax video response has an unknown task status",
                    ));
                }
            };
            let mut status = portable::status(self, id.as_str(), state)?;
            if let Some(usage) = task.usage() {
                status.usage = status
                    .usage
                    .with_input_tokens(usage.prompt_tokens())
                    .with_output_tokens(usage.completion_tokens())
                    .with_total_tokens(usage.total_tokens());
                if let Some(seconds) = usage.output_seconds() {
                    status.usage = status.usage.with_provider_value("output_seconds", seconds);
                }
            }
            match state {
                VideoJobState::Succeeded => status.videos.push(portable::artifact(
                    task.output_url(),
                    task.duration_seconds().map(u32::from),
                )?),
                VideoJobState::Failed => {
                    status.failure_message = Some("MiniMax video generation failed".to_owned())
                }
                _ => {}
            }
            Ok(status)
        }
        .await
        .map_err(|error| contextualize(error, ModelOperation::GetVideoStatus, self.descriptor()))
    }
}

impl MinimaxVideo {
    pub(crate) fn new(runtime: Arc<NativeRuntime>) -> Self {
        Self { runtime }
    }

    pub async fn create(
        &self,
        request: MinimaxVideoRequest,
    ) -> Result<MinimaxVideoCreateResult, Error> {
        self.create_with_options(request, CallOptions::default())
            .await
    }

    pub async fn create_with_options(
        &self,
        request: MinimaxVideoRequest,
        options: CallOptions,
    ) -> Result<MinimaxVideoCreateResult, Error> {
        let body = json_body(
            &request.wire()?,
            "MiniMax video request could not be encoded",
        )?;
        let response: CreateEnvelope = self
            .runtime
            .post_json(target(GENERATION_TARGET)?, body, options)
            .await?;
        response.into_result()
    }

    pub async fn query(&self, task_id: &MinimaxVideoTaskId) -> Result<MinimaxVideoTask, Error> {
        self.query_with_options(task_id, CallOptions::default())
            .await
    }

    pub async fn query_with_options(
        &self,
        task_id: &MinimaxVideoTaskId,
        options: CallOptions,
    ) -> Result<MinimaxVideoTask, Error> {
        let response: QueryEnvelope = self
            .runtime
            .get_json(task_target(QUERY_TARGET, task_id)?, options)
            .await?;
        let task = response
            .task
            .ok_or_else(|| protocol_error("MiniMax video query response omitted task"))?;
        let task = task.into_task()?;
        if task.id() != task_id {
            return Err(protocol_violation(
                "MiniMax video query returned a different task identifier",
            ));
        }
        Ok(task)
    }

    pub async fn list(&self, query: &MinimaxVideoListQuery) -> Result<MinimaxVideoTaskList, Error> {
        self.list_with_options(query, CallOptions::default()).await
    }

    pub async fn list_with_options(
        &self,
        query: &MinimaxVideoListQuery,
        options: CallOptions,
    ) -> Result<MinimaxVideoTaskList, Error> {
        let response: ListEnvelope = self.runtime.get_json(query.target()?, options).await?;
        let items = response
            .items
            .into_iter()
            .map(WireTask::into_task)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(MinimaxVideoTaskList {
            items,
            total: response.total,
            extra: response.extra,
        })
    }

    /// Cancel a queued task or delete a completed/failed task record.
    ///
    /// The server chooses the action from the current task state. The request
    /// is treated as non-replayable and no hidden query is performed first.
    pub async fn cancel_or_delete(
        &self,
        task_id: &MinimaxVideoTaskId,
    ) -> Result<MinimaxVideoDeleteResult, Error> {
        self.cancel_or_delete_with_options(task_id, CallOptions::default())
            .await
    }

    pub async fn cancel_or_delete_with_options(
        &self,
        task_id: &MinimaxVideoTaskId,
        options: CallOptions,
    ) -> Result<MinimaxVideoDeleteResult, Error> {
        let response: DeleteEnvelope = self
            .runtime
            .execute_json(
                Method::DELETE,
                task_target(GENERATION_TARGET, task_id)?,
                RequestBody::Empty,
                ReplaySafety::Never,
                options,
            )
            .await?;
        response.into_result(task_id)
    }
}

impl fmt::Debug for MinimaxVideo {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxVideo")
            .field("runtime", &"shared")
            .finish()
    }
}

#[derive(Deserialize)]
struct CreateEnvelope {
    #[serde(default)]
    task_id: Option<String>,
    #[serde(default)]
    base_resp: Option<BaseResponse>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

impl CreateEnvelope {
    fn into_result(mut self) -> Result<MinimaxVideoCreateResult, Error> {
        self.extra.remove("base_resp");
        Ok(MinimaxVideoCreateResult {
            task_id: decode_task_id(
                self.task_id,
                "MiniMax video create response omitted task_id",
                "MiniMax video create response contained an invalid task_id",
            )?,
            extra: self.extra,
        })
    }
}

#[derive(Deserialize)]
struct QueryEnvelope {
    #[serde(default)]
    task: Option<WireTask>,
    #[serde(default)]
    base_resp: Option<BaseResponse>,
    #[serde(flatten)]
    _extra: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct ListEnvelope {
    #[serde(default)]
    items: Vec<WireTask>,
    #[serde(default)]
    total: Option<u64>,
    #[serde(default)]
    base_resp: Option<BaseResponse>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct DeleteEnvelope {
    #[serde(default)]
    task_id: Option<String>,
    #[serde(default)]
    action: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    base_resp: Option<BaseResponse>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

impl DeleteEnvelope {
    fn into_result(
        mut self,
        expected: &MinimaxVideoTaskId,
    ) -> Result<MinimaxVideoDeleteResult, Error> {
        self.extra.remove("base_resp");
        let task_id = decode_task_id(
            self.task_id,
            "MiniMax video delete response omitted task_id",
            "MiniMax video delete response contained an invalid task_id",
        )?;
        if &task_id != expected {
            return Err(protocol_violation(
                "MiniMax video delete response returned a different task identifier",
            ));
        }
        let action = self
            .action
            .ok_or_else(|| protocol_error("MiniMax video delete response omitted action"))?;
        Ok(MinimaxVideoDeleteResult {
            task_id,
            action: MinimaxVideoDeleteAction::from_wire(action),
            status: self.status,
            extra: self.extra,
        })
    }
}

native_responses!(false; CreateEnvelope, QueryEnvelope, ListEnvelope, DeleteEnvelope);

#[derive(Deserialize)]
struct WireTask {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    error: Option<WireTaskFailure>,
    #[serde(default)]
    created_at: Option<i64>,
    #[serde(default)]
    updated_at: Option<i64>,
    #[serde(default)]
    content: Option<WireTaskContent>,
    #[serde(default)]
    resolution: Option<String>,
    #[serde(default)]
    duration: Option<u8>,
    #[serde(default)]
    usage: Option<MinimaxVideoUsage>,
    #[serde(default)]
    ratio: Option<String>,
    #[serde(default)]
    task_type: Option<String>,
    #[serde(default)]
    modality: Option<String>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

impl WireTask {
    fn into_task(self) -> Result<MinimaxVideoTask, Error> {
        let id = decode_task_id(
            self.id,
            "MiniMax video task omitted its identifier",
            "MiniMax video task contained an invalid identifier",
        )?;
        let status = self
            .status
            .ok_or_else(|| protocol_error("MiniMax video task omitted its status"))?;
        Ok(MinimaxVideoTask {
            id,
            model: self.model,
            status: MinimaxVideoTaskStatus::from_wire(status),
            failure: self.error.map(Into::into),
            created_at: self.created_at,
            updated_at: self.updated_at,
            content: self.content.map(Into::into),
            resolution: self.resolution,
            duration_seconds: self.duration,
            usage: self.usage,
            ratio: self.ratio,
            task_type: self.task_type.map(MinimaxVideoTaskType::from_wire),
            modality: self.modality,
            extra: self.extra,
        })
    }
}

#[derive(Deserialize)]
struct WireTaskFailure {
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    message: Option<String>,
}

impl From<WireTaskFailure> for MinimaxVideoTaskFailure {
    fn from(value: WireTaskFailure) -> Self {
        Self {
            code: value.code,
            message: value.message,
        }
    }
}

#[derive(Deserialize)]
struct WireTaskContent {
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

impl From<WireTaskContent> for MinimaxVideoTaskContent {
    fn from(value: WireTaskContent) -> Self {
        Self {
            url: value.url,
            prompt: value.prompt,
            extra: value.extra,
        }
    }
}

fn task_target(
    base: &str,
    task_id: &MinimaxVideoTaskId,
) -> Result<siumai_transport::RequestTarget, Error> {
    target(format!("{base}/{}", task_id.as_str()))
}

fn decode_task_id(
    value: Option<String>,
    missing: &'static str,
    invalid: &'static str,
) -> Result<MinimaxVideoTaskId, Error> {
    let value = value.ok_or_else(|| protocol_error(missing))?;
    MinimaxVideoTaskId::new(value).map_err(|source| protocol_error(invalid).with_source(source))
}

fn validate_bounded_text(value: &str, maximum: usize) -> Result<(), Error> {
    if !is_bounded_trimmed(value, maximum) {
        return Err(invalid_input(
            "MiniMax video text field is empty, malformed, or too large",
        ));
    }
    Ok(())
}

fn is_video_input_source(value: &str) -> bool {
    if let Some(id) = value.strip_prefix("mm_file://") {
        return id.parse::<MinimaxFileId>().is_ok();
    }
    portable::is_base64_data_uri(value) || portable::is_request_http_url(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(value: &str) -> MinimaxVideoMediaSource {
        MinimaxVideoMediaSource::new(value).expect("media source")
    }

    #[test]
    fn media_source_validates_http_data_and_uploaded_file_references() {
        for valid in [
            "http://example.com/video.mp4",
            "https://example.com/video.mp4?signature=example",
            "data:image/png;base64,YQ==",
            "mm_file://123",
        ] {
            assert_eq!(source(valid).as_str(), valid);
        }
        for invalid in [
            "relative/path",
            "https:/example.com/video.mp4",
            "https://user:pass@example.com/video.mp4",
            "data:image/png;base64,",
            "data:image/png;base64,abc!",
            "data:image/png;base64,Y===",
            "data:;base64,YQ==",
            "mm_file://",
            "mm_file://0",
            "mm_file://not-a-file-id",
            "mm_file://123/path",
            "mm_file://123?query=example",
            "mm_file://123#fragment",
        ] {
            assert_eq!(
                MinimaxVideoMediaSource::new(invalid).unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
    }

    #[test]
    fn request_enforces_current_h3_modes_and_duration() {
        assert!(
            MinimaxVideoRequest::new("MiniMax-H3", "prompt", MinimaxVideoResolution::K2, 3)
                .is_err()
        );

        let text_only =
            MinimaxVideoRequest::new("MiniMax-H3", "prompt", MinimaxVideoResolution::P768, 4)
                .expect("request");
        assert!(text_only.wire().is_err());
        assert!(
            text_only
                .clone()
                .with_ratio(MinimaxVideoRatio::Adaptive)
                .wire()
                .is_err()
        );
        assert!(
            text_only
                .with_ratio(MinimaxVideoRatio::Landscape16By9)
                .wire()
                .is_ok()
        );
    }

    #[test]
    fn frame_and_reference_modes_are_mutually_exclusive() {
        let request =
            MinimaxVideoRequest::new("MiniMax-H3", "prompt", MinimaxVideoResolution::K2, 5)
                .expect("request")
                .with_input(MinimaxVideoInput::FirstFrame(source(
                    "https://example.com/first.png",
                )))
                .with_input(MinimaxVideoInput::ReferenceAudio(source(
                    "https://example.com/reference.mp3",
                )));
        assert!(request.wire().is_err());

        let last_only =
            MinimaxVideoRequest::new("MiniMax-H3", "prompt", MinimaxVideoResolution::K2, 5)
                .expect("request")
                .with_input(MinimaxVideoInput::LastFrame(source(
                    "https://example.com/last.png",
                )));
        assert!(last_only.wire().is_err());
    }

    #[test]
    fn request_wire_uses_v2_multimodal_content() {
        let request =
            MinimaxVideoRequest::new("MiniMax-H3", "prompt", MinimaxVideoResolution::K2, 15)
                .expect("request")
                .with_ratio(MinimaxVideoRatio::Portrait9By16)
                .with_input(MinimaxVideoInput::ReferenceVideo(source("mm_file://123")));
        let value = serde_json::to_value(request.wire().expect("valid request")).expect("json");
        assert_eq!(value["model"], "MiniMax-H3");
        assert_eq!(value["resolution"], "2K");
        assert_eq!(value["duration"], 15);
        assert_eq!(value["ratio"], "9:16");
        assert_eq!(value["content"][0]["type"], "text");
        assert_eq!(value["content"][1]["type"], "video_url");
        assert_eq!(value["content"][1]["role"], "reference_video");
    }

    #[test]
    fn v2_responses_do_not_require_legacy_base_response() {
        let response: CreateEnvelope = serde_json::from_value(serde_json::json!({
            "task_id": "424010985738629"
        }))
        .expect("response");
        assert_eq!(
            response.into_result().expect("result").task_id().as_str(),
            "424010985738629"
        );
    }

    #[test]
    fn task_status_is_open_and_debug_redacts_provider_content() {
        let task: WireTask = serde_json::from_value(serde_json::json!({
            "id": "424010985738629",
            "status": "future_state",
            "content": {"url": "https://signed.example/secret", "prompt": "secret prompt"},
            "error": {"code": "1026", "message": "secret provider detail"}
        }))
        .expect("task");
        let task = task.into_task().expect("task contract");
        assert!(
            matches!(task.status(), MinimaxVideoTaskStatus::Other(value) if value == "future_state")
        );
        let debug = format!("{task:?}");
        assert!(!debug.contains("signed.example"));
        assert!(!debug.contains("secret prompt"));
        assert!(!debug.contains("secret provider detail"));
    }

    #[test]
    fn delete_result_debug_redacts_extra_keys_and_values() {
        let response: DeleteEnvelope = serde_json::from_value(serde_json::json!({
            "task_id": "video-42",
            "action": "deleted",
            "status": "succeeded",
            "private-key": {"url": "https://example.com/video.mp4?token=private-token"}
        }))
        .unwrap();
        let result = response
            .into_result(&MinimaxVideoTaskId::new("video-42").unwrap())
            .unwrap();
        let debug = format!("{result:?}");
        assert!(debug.contains("extra_fields: 1"));
        assert!(!debug.contains("private-key"));
        assert!(!debug.contains("private-token"));
        assert!(result.extra().contains_key("private-key"));
    }

    #[test]
    fn list_target_encodes_filters_without_raw_interpolation() {
        let query = MinimaxVideoListQuery::new()
            .with_page(1, 20)
            .expect("page")
            .with_model("MiniMax-H3 & future")
            .expect("model")
            .with_task_type(MinimaxVideoTaskType::Generation);
        assert_eq!(
            query.target().expect("target").as_str(),
            "v2/query/video_generation?page_num=1&page_size=20&filter.model=MiniMax-H3+%26+future&filter.task_type=generation"
        );
    }
}
