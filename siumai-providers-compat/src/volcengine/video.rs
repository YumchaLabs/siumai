//! Provider-owned ARK video-generation task lifecycle.

use std::collections::BTreeMap;
use std::fmt;

use async_trait::async_trait;
use http::Method;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use siumai_compat_core::media::contextualize;
use siumai_core::{
    CallOptions, Error, ErrorKind, MediaData, Model, ModelDescriptor, ModelFamily, ModelId,
    ModelOperation, ProviderScope, VideoJobId, VideoJobState, VideoJobStatus, VideoModel,
    VideoRequest,
};
use siumai_transport::{ReplaySafety, RequestBody};
use url::form_urlencoded;

use crate::internal::media::{is_https_without_credentials, is_trimmed_text, validate_resource_id};
use crate::internal::video as portable;
use crate::volcengine::native::{SharedArkNativeRuntime, execute_json, target};

const MAX_CONTENT_PARTS: usize = 64;
const MAX_TEXT_BYTES: usize = 64 * 1024;
const MAX_MEDIA_SOURCE_BYTES: usize = 16 * 1024 * 1024;
const MAX_TASK_ID_BYTES: usize = 512;
const MAX_PAGE_SIZE: u32 = 100;

/// Bounded ARK video task identifier.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArkVideoTaskId(String);

impl ArkVideoTaskId {
    pub fn new(value: impl Into<String>) -> Result<Self, Error> {
        let value = value.into();
        validate_resource_id(
            &value,
            MAX_TASK_ID_BYTES,
            "ARK video task identifier is invalid",
        )?;
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for ArkVideoTaskId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("ArkVideoTaskId")
            .field(&self.0)
            .finish()
    }
}

impl fmt::Display for ArkVideoTaskId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Serialize for ArkVideoTaskId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for ArkVideoTaskId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

/// Media source used by ARK task requests and responses.
#[derive(Clone, PartialEq, Eq)]
pub struct ArkMediaSource(String);

impl ArkMediaSource {
    /// Use an HTTP(S) URL or an ARK `asset://` reference.
    pub fn remote(value: impl Into<String>) -> Result<Self, Error> {
        let value = value.into();
        validate_media_source(&value, true)?;
        Ok(Self(value))
    }

    pub fn data_uri(value: impl Into<String>) -> Result<Self, Error> {
        let value = value.into();
        validate_media_source(&value, false)?;
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    fn validate_request(&self, inline_prefix: Option<&str>) -> Result<(), Error> {
        let value = self.as_str();
        if value.starts_with("data:") {
            if !inline_prefix.is_some_and(|prefix| value.starts_with(prefix)) {
                return Err(invalid(
                    "ARK inline media is unsupported for this content type",
                ));
            }
            validate_media_source(value, false)
        } else {
            validate_media_source(value, true)
        }
    }
}

impl fmt::Debug for ArkMediaSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ArkMediaSource")
            .field("value", &"<redacted>")
            .field("encoded_bytes", &self.0.len())
            .finish()
    }
}

impl Serialize for ArkMediaSource {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for ArkMediaSource {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        if !is_trimmed_text(&value, MAX_MEDIA_SOURCE_BYTES) {
            return Err(serde::de::Error::custom("invalid ARK media source"));
        }
        Ok(Self(value))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ArkVideoImageRole {
    FirstFrame,
    LastFrame,
    ReferenceImage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ArkVideoVideoRole {
    ReferenceVideo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ArkVideoAudioRole {
    ReferenceAudio,
}

/// Typed content item accepted by the ARK video task endpoint.
#[derive(Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ArkVideoContent {
    Text {
        text: String,
    },
    ImageUrl {
        image_url: ArkMediaUrlWire,
        #[serde(skip_serializing_if = "Option::is_none")]
        role: Option<ArkVideoImageRole>,
    },
    VideoUrl {
        video_url: ArkMediaUrlWire,
        role: ArkVideoVideoRole,
    },
    AudioUrl {
        audio_url: ArkMediaUrlWire,
        role: ArkVideoAudioRole,
    },
}

impl fmt::Debug for ArkVideoContent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text { text } => formatter
                .debug_struct("Text")
                .field("text_bytes", &text.len())
                .finish(),
            Self::ImageUrl { image_url, role } => formatter
                .debug_struct("ImageUrl")
                .field("image_url", image_url)
                .field("role", role)
                .finish(),
            Self::VideoUrl { video_url, role } => formatter
                .debug_struct("VideoUrl")
                .field("video_url", video_url)
                .field("role", role)
                .finish(),
            Self::AudioUrl { audio_url, role } => formatter
                .debug_struct("AudioUrl")
                .field("audio_url", audio_url)
                .field("role", role)
                .finish(),
        }
    }
}

impl ArkVideoContent {
    pub fn text(value: impl Into<String>) -> Result<Self, Error> {
        let text = value.into();
        validate_text(&text)?;
        Ok(Self::Text { text })
    }

    pub fn image(source: ArkMediaSource, role: Option<ArkVideoImageRole>) -> Self {
        Self::ImageUrl {
            image_url: ArkMediaUrlWire { url: source },
            role,
        }
    }

    pub fn reference_video(source: ArkMediaSource) -> Self {
        Self::VideoUrl {
            video_url: ArkMediaUrlWire { url: source },
            role: ArkVideoVideoRole::ReferenceVideo,
        }
    }

    pub fn reference_audio(source: ArkMediaSource) -> Self {
        Self::AudioUrl {
            audio_url: ArkMediaUrlWire { url: source },
            role: ArkVideoAudioRole::ReferenceAudio,
        }
    }

    fn validate(&self) -> Result<(), Error> {
        match self {
            Self::Text { text } => validate_text(text),
            Self::ImageUrl { image_url, .. } => image_url.url.validate_request(Some("data:image/")),
            Self::VideoUrl { video_url, .. } => video_url.url.validate_request(None),
            Self::AudioUrl { audio_url, .. } => audio_url.url.validate_request(Some("data:audio/")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ArkMediaUrlWire {
    pub url: ArkMediaSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ArkVideoResolution {
    #[serde(rename = "480p")]
    P480,
    #[serde(rename = "720p")]
    P720,
    #[serde(rename = "1080p")]
    P1080,
    #[serde(rename = "4k")]
    K4,
}

/// Task intent for Seedance 2.5+ omni-reference video requests (`omni_reference_task_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ArkVideoOmniReferenceTaskType {
    Auto,
    Reference,
    Edit,
    Extend,
}

/// Output container format for Seedance 2.5+ video tasks (`output_format`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ArkVideoOutputFormat {
    Mp4,
    Mov,
}

impl ArkVideoOutputFormat {
    pub const fn media_type(self) -> &'static str {
        match self {
            Self::Mp4 => "video/mp4",
            Self::Mov => "video/quicktime",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ArkVideoServiceTier {
    Default,
    Flex,
}

/// Full provider-owned ARK video task creation request.
#[derive(Clone, Serialize)]
pub struct ArkVideoCreateRequest {
    model: ModelId,
    content: Vec<ArkVideoContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    callback_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    return_last_frame: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ratio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    duration: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resolution: Option<ArkVideoResolution>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generate_audio: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    watermark: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    camera_fixed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    service_tier: Option<ArkVideoServiceTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    draft: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    omni_reference_task_type: Option<ArkVideoOmniReferenceTaskType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_format: Option<ArkVideoOutputFormat>,
}

impl ArkVideoCreateRequest {
    pub fn new(
        model: impl Into<String>,
        content: impl IntoIterator<Item = ArkVideoContent>,
    ) -> Result<Self, Error> {
        let request = Self {
            model: ModelId::new(model.into()).map_err(|source| {
                invalid("ARK video model identifier is invalid").with_source(source)
            })?,
            content: content.into_iter().collect(),
            callback_url: None,
            return_last_frame: None,
            ratio: None,
            duration: None,
            seed: None,
            resolution: None,
            generate_audio: None,
            watermark: None,
            camera_fixed: None,
            service_tier: None,
            draft: None,
            omni_reference_task_type: None,
            output_format: None,
        };
        request.validate()?;
        Ok(request)
    }

    pub fn text(model: impl Into<String>, prompt: impl Into<String>) -> Result<Self, Error> {
        Self::new(model, [ArkVideoContent::text(prompt)?])
    }

    pub fn with_callback_url(mut self, value: impl Into<String>) -> Result<Self, Error> {
        let value = value.into();
        validate_callback_url(&value)?;
        self.callback_url = Some(value);
        Ok(self)
    }

    pub const fn with_return_last_frame(mut self, value: bool) -> Self {
        self.return_last_frame = Some(value);
        self
    }

    pub fn with_ratio(mut self, value: impl Into<String>) -> Result<Self, Error> {
        let value = value.into();
        validate_small_string(&value, "ARK video ratio is invalid")?;
        self.ratio = Some(value);
        Ok(self)
    }

    pub fn with_duration(mut self, seconds: u32) -> Result<Self, Error> {
        if !(1..=60).contains(&seconds) {
            return Err(invalid("ARK video duration is invalid"));
        }
        self.duration = Some(seconds as i32);
        Ok(self)
    }

    /// Request provider-determined duration (`duration: -1`), used by Seedance 2.5+ edit tasks.
    pub const fn with_auto_duration(mut self) -> Self {
        self.duration = Some(-1);
        self
    }

    pub const fn with_seed(mut self, seed: i64) -> Self {
        self.seed = Some(seed);
        self
    }

    pub const fn with_resolution(mut self, resolution: ArkVideoResolution) -> Self {
        self.resolution = Some(resolution);
        self
    }

    pub const fn with_generate_audio(mut self, value: bool) -> Self {
        self.generate_audio = Some(value);
        self
    }

    pub const fn with_watermark(mut self, value: bool) -> Self {
        self.watermark = Some(value);
        self
    }

    pub const fn with_camera_fixed(mut self, value: bool) -> Self {
        self.camera_fixed = Some(value);
        self
    }

    pub const fn with_service_tier(mut self, value: ArkVideoServiceTier) -> Self {
        self.service_tier = Some(value);
        self
    }

    pub const fn with_draft(mut self, value: bool) -> Self {
        self.draft = Some(value);
        self
    }

    pub const fn with_omni_reference_task_type(
        mut self,
        task_type: ArkVideoOmniReferenceTaskType,
    ) -> Self {
        self.omni_reference_task_type = Some(task_type);
        self
    }

    pub const fn with_output_format(mut self, format: ArkVideoOutputFormat) -> Self {
        self.output_format = Some(format);
        self
    }

    pub fn model(&self) -> &ModelId {
        &self.model
    }

    pub fn content(&self) -> &[ArkVideoContent] {
        &self.content
    }

    fn validate(&self) -> Result<(), Error> {
        if self.content.is_empty() || self.content.len() > MAX_CONTENT_PARTS {
            return Err(invalid("ARK video content count is invalid"));
        }
        for part in &self.content {
            part.validate()?;
        }
        if let Some(callback_url) = self.callback_url.as_deref() {
            validate_callback_url(callback_url)?;
        }
        if let Some(ratio) = self.ratio.as_deref() {
            validate_small_string(ratio, "ARK video ratio is invalid")?;
        }
        Ok(())
    }
}

impl fmt::Debug for ArkVideoCreateRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ArkVideoCreateRequest")
            .field("model", &self.model)
            .field("content", &self.content)
            .field("has_callback_url", &self.callback_url.is_some())
            .field("return_last_frame", &self.return_last_frame)
            .field("ratio", &self.ratio)
            .field("duration", &self.duration)
            .field("seed", &self.seed)
            .field("resolution", &self.resolution)
            .field("generate_audio", &self.generate_audio)
            .field("watermark", &self.watermark)
            .field("camera_fixed", &self.camera_fixed)
            .field("service_tier", &self.service_tier)
            .field("draft", &self.draft)
            .field("omni_reference_task_type", &self.omni_reference_task_type)
            .field("output_format", &self.output_format)
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ArkVideoCreateResult {
    pub id: ArkVideoTaskId,
}

/// Open status carrier that preserves future provider values.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ArkVideoTaskStatus {
    Queued,
    Running,
    Succeeded,
    Failed,
    Expired,
    Cancelled,
    Other(String),
}

impl ArkVideoTaskStatus {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Expired => "expired",
            Self::Cancelled => "cancelled",
            Self::Other(value) => value,
        }
    }

    fn from_wire(value: String) -> Result<Self, Error> {
        validate_small_string(&value, "ARK video task status is invalid")?;
        Ok(match value.as_str() {
            "queued" => Self::Queued,
            "running" => Self::Running,
            "succeeded" => Self::Succeeded,
            "failed" => Self::Failed,
            "expired" => Self::Expired,
            "cancelled" => Self::Cancelled,
            _ => Self::Other(value),
        })
    }
}

impl Serialize for ArkVideoTaskStatus {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ArkVideoTaskStatus {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::from_wire(String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

#[derive(Clone, PartialEq, Deserialize)]
pub struct ArkVideoUsage {
    #[serde(default)]
    pub completion_tokens: Option<u64>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl fmt::Debug for ArkVideoUsage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ArkVideoUsage")
            .field("completion_tokens", &self.completion_tokens)
            .field("extra_fields", &self.extra.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// Generated media URLs. URL contents are redacted from `Debug` by `ArkMediaSource`.
#[derive(Clone, PartialEq, Deserialize)]
pub struct ArkVideoTaskContent {
    #[serde(default)]
    pub video_url: Option<ArkMediaSource>,
    #[serde(default)]
    pub last_frame_url: Option<ArkMediaSource>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl fmt::Debug for ArkVideoTaskContent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ArkVideoTaskContent")
            .field("has_video_url", &self.video_url.is_some())
            .field("has_last_frame_url", &self.last_frame_url.is_some())
            .field("extra_fields", &self.extra.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// Current ARK video task representation with additive response fields retained.
#[derive(Clone, PartialEq, Deserialize)]
pub struct ArkVideoTask {
    pub id: ArkVideoTaskId,
    #[serde(default)]
    pub model: Option<ModelId>,
    pub status: ArkVideoTaskStatus,
    #[serde(default)]
    pub content: Option<ArkVideoTaskContent>,
    #[serde(default)]
    pub usage: Option<ArkVideoUsage>,
    #[serde(default)]
    pub error: Option<Value>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl ArkVideoTask {
    /// Resolution reported by Ark for this task.
    pub fn resolution(&self) -> Option<&str> {
        self.extra.get("resolution")?.as_str()
    }

    /// Aspect ratio reported by Ark for this task.
    pub fn ratio(&self) -> Option<&str> {
        self.extra.get("ratio")?.as_str()
    }

    /// Duration in whole seconds, when represented by an unsigned 32-bit integer.
    pub fn duration(&self) -> Option<u32> {
        self.extra.get("duration")?.as_u64()?.try_into().ok()
    }
}

impl fmt::Debug for ArkVideoTask {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ArkVideoTask")
            .field("id", &self.id)
            .field("model", &self.model)
            .field("status", &self.status)
            .field("content", &self.content)
            .field("usage", &self.usage)
            .field("has_error", &self.error.is_some())
            .field("extra_fields", &self.extra.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// Bounded query for the ARK video task list endpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ArkVideoTaskListQuery {
    task_ids: Vec<ArkVideoTaskId>,
    status: Option<ArkVideoTaskStatus>,
    page_num: Option<u32>,
    page_size: Option<u32>,
}

impl ArkVideoTaskListQuery {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_task_ids(
        mut self,
        task_ids: impl IntoIterator<Item = ArkVideoTaskId>,
    ) -> Result<Self, Error> {
        self.task_ids = task_ids.into_iter().collect();
        if self.task_ids.len() > MAX_PAGE_SIZE as usize {
            return Err(invalid("ARK video task filter is too large"));
        }
        Ok(self)
    }

    pub fn with_status(mut self, status: ArkVideoTaskStatus) -> Result<Self, Error> {
        if matches!(status, ArkVideoTaskStatus::Other(_)) {
            return Err(invalid("ARK video task status filter is unsupported"));
        }
        self.status = Some(status);
        Ok(self)
    }

    pub fn with_page(mut self, page_num: u32, page_size: u32) -> Result<Self, Error> {
        if page_num == 0 || page_size == 0 || page_size > MAX_PAGE_SIZE {
            return Err(invalid("ARK video task pagination is invalid"));
        }
        self.page_num = Some(page_num);
        self.page_size = Some(page_size);
        Ok(self)
    }

    fn target(&self) -> Result<siumai_transport::RequestTarget, Error> {
        let mut query = form_urlencoded::Serializer::new(String::new());
        if !self.task_ids.is_empty() {
            query.append_pair(
                "task_ids",
                &self
                    .task_ids
                    .iter()
                    .map(ArkVideoTaskId::as_str)
                    .collect::<Vec<_>>()
                    .join(","),
            );
        }
        if let Some(status) = &self.status {
            query.append_pair("status", status.as_str());
        }
        if let Some(page_num) = self.page_num {
            query.append_pair("page_num", &page_num.to_string());
        }
        if let Some(page_size) = self.page_size {
            query.append_pair("page_size", &page_size.to_string());
        }
        let query = query.finish();
        if query.is_empty() {
            target("contents/generations/tasks")
        } else {
            target(format!("contents/generations/tasks?{query}"))
        }
    }
}

#[derive(Clone, PartialEq, Deserialize)]
pub struct ArkVideoTaskList {
    #[serde(default)]
    pub items: Vec<ArkVideoTask>,
    #[serde(default)]
    pub total: Option<u64>,
    #[serde(default)]
    pub page_num: Option<u32>,
    #[serde(default)]
    pub page_size: Option<u32>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl fmt::Debug for ArkVideoTaskList {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ArkVideoTaskList")
            .field("items", &self.items)
            .field("total", &self.total)
            .field("page_num", &self.page_num)
            .field("page_size", &self.page_size)
            .field("extra_fields", &self.extra.keys().collect::<Vec<_>>())
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArkVideoDeleteResult {
    pub task_id: ArkVideoTaskId,
}

/// Shared ARK video task client.
#[derive(Clone)]
pub struct ArkVideoTasks {
    runtime: SharedArkNativeRuntime,
}

impl ArkVideoTasks {
    pub(crate) fn new(runtime: SharedArkNativeRuntime) -> Self {
        Self { runtime }
    }

    pub async fn create(
        &self,
        request: ArkVideoCreateRequest,
    ) -> Result<ArkVideoCreateResult, Error> {
        self.create_with_options(request, CallOptions::default())
            .await
    }

    pub async fn create_with_options(
        &self,
        request: ArkVideoCreateRequest,
        options: CallOptions,
    ) -> Result<ArkVideoCreateResult, Error> {
        request.validate()?;
        execute_json(
            &self.runtime,
            Method::POST,
            target("contents/generations/tasks")?,
            RequestBody::json(&request).map_err(request_error)?,
            ReplaySafety::Never,
            options,
        )
        .await
    }

    pub async fn retrieve(&self, task_id: &ArkVideoTaskId) -> Result<ArkVideoTask, Error> {
        self.retrieve_with_options(task_id, CallOptions::default())
            .await
    }

    pub async fn retrieve_with_options(
        &self,
        task_id: &ArkVideoTaskId,
        options: CallOptions,
    ) -> Result<ArkVideoTask, Error> {
        execute_json(
            &self.runtime,
            Method::GET,
            task_target(task_id)?,
            RequestBody::Empty,
            ReplaySafety::SemanticallyIdempotent,
            options,
        )
        .await
    }

    pub async fn list(&self, query: &ArkVideoTaskListQuery) -> Result<ArkVideoTaskList, Error> {
        self.list_with_options(query, CallOptions::default()).await
    }

    pub async fn list_with_options(
        &self,
        query: &ArkVideoTaskListQuery,
        options: CallOptions,
    ) -> Result<ArkVideoTaskList, Error> {
        execute_json(
            &self.runtime,
            Method::GET,
            query.target()?,
            RequestBody::Empty,
            ReplaySafety::SemanticallyIdempotent,
            options,
        )
        .await
    }

    pub async fn delete(&self, task_id: &ArkVideoTaskId) -> Result<ArkVideoDeleteResult, Error> {
        self.delete_with_options(task_id, CallOptions::default())
            .await
    }

    pub async fn delete_with_options(
        &self,
        task_id: &ArkVideoTaskId,
        options: CallOptions,
    ) -> Result<ArkVideoDeleteResult, Error> {
        let _: Value = execute_json(
            &self.runtime,
            Method::DELETE,
            task_target(task_id)?,
            RequestBody::Empty,
            ReplaySafety::SemanticallyIdempotent,
            options,
        )
        .await?;
        Ok(ArkVideoDeleteResult {
            task_id: task_id.clone(),
        })
    }
}

fn task_target(task: &ArkVideoTaskId) -> Result<siumai_transport::RequestTarget, Error> {
    target("contents/generations/tasks")?
        .with_opaque_path_segment(task.as_str())
        .map_err(|source| invalid("ARK video task identifier is invalid").with_source(source))
}

impl fmt::Debug for ArkVideoTasks {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ArkVideoTasks")
            .field("runtime", &"shared")
            .finish()
    }
}

/// A portable video model backed by ARK's video task resource.
///
/// The reference image supplies the first frame, as an HTTPS URL or inline image bytes.
#[derive(Debug, Clone)]
pub struct ArkVideoModel {
    tasks: ArkVideoTasks,
    descriptor: ModelDescriptor,
}

impl ArkVideoModel {
    pub(crate) fn new(
        runtime: SharedArkNativeRuntime,
        scope: std::sync::Arc<ProviderScope>,
        model: ModelId,
    ) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            scope,
            model,
            ModelFamily::Video,
            runtime.instance_id.clone(),
        );
        Self {
            tasks: ArkVideoTasks::new(runtime),
            descriptor,
        }
    }
}

impl Model for ArkVideoModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl VideoModel for ArkVideoModel {
    async fn submit_video(
        &self,
        request: VideoRequest,
        options: CallOptions,
    ) -> Result<VideoJobStatus, Error> {
        async {
            portable::validate_call(&options)?;
            let mut content = vec![ArkVideoContent::text(request.prompt())?];
            if let Some(image) = request.reference_image() {
                let source = if matches!(image.data, MediaData::Bytes(_)) {
                    ArkMediaSource::data_uri(portable::image_data_uri(
                        image,
                        MAX_MEDIA_SOURCE_BYTES,
                    )?)?
                } else {
                    ArkMediaSource::remote(portable::reference_url(image, MAX_MEDIA_SOURCE_BYTES)?)?
                };
                content.push(ArkVideoContent::image(
                    source,
                    Some(ArkVideoImageRole::FirstFrame),
                ));
            }
            if request.fps().is_some() {
                return Err(Error::unsupported(
                    "ARK video generation does not support portable fps",
                ));
            }
            let mut native = ArkVideoCreateRequest::new(self.model_id().as_str(), content)?;
            if let Some(ratio) = request.aspect_ratio() {
                native = native.with_ratio(ratio)?;
            }
            if let Some(resolution) = request.resolution() {
                let resolution = match resolution.to_ascii_lowercase().as_str() {
                    "480p" => ArkVideoResolution::P480,
                    "720p" => ArkVideoResolution::P720,
                    "1080p" => ArkVideoResolution::P1080,
                    "4k" => ArkVideoResolution::K4,
                    _ => {
                        return Err(Error::unsupported(
                            "ARK video resolution must be 480p, 720p, 1080p, or 4k",
                        ));
                    }
                };
                native = native.with_resolution(resolution);
            }
            if let Some(seed) = request.seed() {
                let seed = i64::try_from(seed)
                    .map_err(|_| Error::invalid_input("ARK video seed exceeds the native range"))?;
                native = native.with_seed(seed);
            }
            if let Some(seconds) = request.duration_seconds() {
                native = native.with_duration(seconds)?;
            }
            let result = self.tasks.create_with_options(native, options).await?;
            portable::status(self, result.id.as_str(), VideoJobState::Queued)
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
            let task_id = ArkVideoTaskId::new(id.as_str())?;
            let task = self.tasks.retrieve_with_options(&task_id, options).await?;
            if task.id != task_id {
                return Err(Error::protocol_violation(
                    "ARK video response changed the task identifier",
                ));
            }
            let state = match task.status {
                ArkVideoTaskStatus::Queued => VideoJobState::Queued,
                ArkVideoTaskStatus::Running => VideoJobState::Running,
                ArkVideoTaskStatus::Succeeded => VideoJobState::Succeeded,
                ArkVideoTaskStatus::Failed | ArkVideoTaskStatus::Expired => VideoJobState::Failed,
                ArkVideoTaskStatus::Cancelled => VideoJobState::Cancelled,
                ArkVideoTaskStatus::Other(_) => {
                    return Err(Error::protocol_violation(
                        "ARK video response has an unknown task status",
                    ));
                }
            };
            let mut status = portable::status(self, id.as_str(), state)?;
            if let Some(model) = task.model {
                status.metadata.model = Some(model);
            }
            if let Some(tokens) = task.usage.and_then(|usage| usage.completion_tokens) {
                status.usage = status.usage.with_output_tokens(tokens);
            }
            match task.status {
                ArkVideoTaskStatus::Succeeded => {
                    let media_type = match task.extra.get("output_format").and_then(Value::as_str) {
                        Some("mov") => ArkVideoOutputFormat::Mov.media_type(),
                        _ => ArkVideoOutputFormat::Mp4.media_type(),
                    };
                    status.videos.push(portable::artifact_with_media_type(
                        task.content
                            .as_ref()
                            .and_then(|content| content.video_url.as_ref())
                            .map(ArkMediaSource::as_str),
                        task.extra
                            .get("duration")
                            .and_then(Value::as_u64)
                            .and_then(|seconds| u32::try_from(seconds).ok()),
                        media_type,
                    )?);
                }
                ArkVideoTaskStatus::Failed => {
                    status.failure_message = Some("ARK video generation failed".to_owned())
                }
                ArkVideoTaskStatus::Expired => {
                    status.failure_message = Some("ARK video task expired".to_owned())
                }
                _ => {}
            }
            Ok(status)
        }
        .await
        .map_err(|error| contextualize(error, ModelOperation::GetVideoStatus, self.descriptor()))
    }
}

fn validate_text(value: &str) -> Result<(), Error> {
    if !is_trimmed_text(value, MAX_TEXT_BYTES) {
        return Err(invalid("ARK video text content is invalid"));
    }
    Ok(())
}

fn validate_callback_url(value: &str) -> Result<(), Error> {
    let parsed = url::Url::parse(value)
        .map_err(|source| invalid("ARK video callback URL is invalid").with_source(source))?;
    if !is_https_without_credentials(&parsed)
        || parsed.fragment().is_some()
        || value.len() > 16 * 1024
    {
        return Err(invalid("ARK video callback URL is invalid"));
    }
    Ok(())
}

fn validate_media_source(value: &str, remote: bool) -> Result<(), Error> {
    if !is_trimmed_text(value, MAX_MEDIA_SOURCE_BYTES) {
        return Err(invalid("ARK media source is invalid"));
    }
    let valid = if remote {
        if let Some(id) = value.strip_prefix("asset://") {
            !id.is_empty()
                && id
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        } else {
            portable::is_request_http_url(value)
        }
    } else {
        portable::is_base64_data_uri(value)
    };
    if !valid {
        return Err(invalid("ARK media source is invalid or unsupported"));
    }
    Ok(())
}

fn validate_small_string(value: &str, message: &'static str) -> Result<(), Error> {
    if !is_trimmed_text(value, 128) {
        return Err(invalid(message));
    }
    Ok(())
}

fn request_error(source: siumai_transport::RequestBuildError) -> Error {
    Error::new(
        ErrorKind::Configuration,
        "ARK video request violates the transport contract",
    )
    .with_source(source)
}

fn invalid(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_metadata_preserves_wire_types_and_checks_duration_range() {
        use serde_json::json;
        let mut task: ArkVideoTask = serde_json::from_value(json!({
            "id": "task-1", "status": "succeeded", "resolution": "720p", "ratio": "16:9", "duration": 5
        })).unwrap();
        assert_eq!(task.resolution(), Some("720p"));
        assert_eq!(task.ratio(), Some("16:9"));
        assert_eq!(task.duration(), Some(5));
        for invalid in [
            json!(-1),
            json!(5.0),
            json!(4294967296_u64),
            json!("5"),
            Value::Null,
        ] {
            task.extra.insert("duration".into(), invalid);
            assert_eq!(task.duration(), None);
        }
    }

    #[test]
    fn create_request_debug_redacts_text_and_media_sources() {
        let content = ArkVideoContent::text("private prompt").unwrap();
        let debug = format!("{content:?}");
        assert!(debug.contains("text_bytes: 14"));
        assert!(!debug.contains("private prompt"));

        let source =
            ArkMediaSource::remote("https://example.com/image.png?token=private-token").unwrap();
        let request = ArkVideoCreateRequest::new(
            "future-video-model",
            [
                content,
                ArkVideoContent::image(source.clone(), Some(ArkVideoImageRole::FirstFrame)),
                ArkVideoContent::reference_video(source.clone()),
                ArkVideoContent::reference_audio(source),
            ],
        )
        .unwrap();
        let debug = format!("{request:?}");
        assert!(debug.contains("text_bytes: 14"));
        assert!(!debug.contains("private prompt"));
        assert!(!debug.contains("private-token"));
    }

    #[test]
    fn media_source_constructors_validate_http_data_and_assets() {
        for valid in [
            "http://example.com/image.png",
            "https://example.com/image.png?signature=example",
            "asset://asset-20261210-example",
        ] {
            assert_eq!(ArkMediaSource::remote(valid).unwrap().as_str(), valid);
        }
        for invalid in [
            "file:///image.png",
            "https:/example.com/image.png",
            "https://user:pass@example.com/image.png",
            "asset://",
            "asset://asset-id/path",
            "asset://asset-id?query=example",
        ] {
            assert_eq!(
                ArkMediaSource::remote(invalid).unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
        let valid = "data:image/png;base64,YQ==";
        assert_eq!(ArkMediaSource::data_uri(valid).unwrap().as_str(), valid);
        for invalid in [
            "data:image/png;base64,",
            "data:image/png;base64,abc!",
            "data:image/png;base64,Y===",
            "data:;base64,YQ==",
        ] {
            assert_eq!(
                ArkMediaSource::data_uri(invalid).unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
    }

    #[test]
    fn create_revalidates_media_deserialized_under_the_response_contract() {
        let source: ArkMediaSource = serde_json::from_str(r#""opaque-provider-value""#).unwrap();
        assert_eq!(source.as_str(), "opaque-provider-value");

        for content in [
            ArkVideoContent::image(source.clone(), None),
            ArkVideoContent::reference_video(source.clone()),
            ArkVideoContent::reference_audio(source),
        ] {
            let error = ArkVideoCreateRequest::new("future-video-model", [content]).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
        }
    }

    #[test]
    fn video_content_validates_inline_sources_by_role() {
        let audio = ArkMediaSource::data_uri("data:audio/wav;base64,YQ==").unwrap();
        let video = ArkMediaSource::data_uri("data:video/mp4;base64,YQ==").unwrap();
        for content in [
            ArkVideoContent::image(audio.clone(), None),
            ArkVideoContent::reference_video(video),
        ] {
            let error = ArkVideoCreateRequest::new("future-video-model", [content]).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
        }
        let image = ArkMediaSource::data_uri("data:image/png;base64,YQ==").unwrap();
        assert!(
            ArkVideoCreateRequest::new(
                "future-video-model",
                [
                    ArkVideoContent::image(image, Some(ArkVideoImageRole::ReferenceImage)),
                    ArkVideoContent::reference_audio(audio),
                ],
            )
            .is_ok()
        );
    }

    #[test]
    fn seedance_2_6_options_serialize_4k_mov_and_omni_reference_task_type() {
        let request = ArkVideoCreateRequest::text(
            crate::volcengine::models::DREAMINA_SEEDANCE_2_6_261215,
            "Extend the scene",
        )
        .unwrap()
        .with_resolution(ArkVideoResolution::K4)
        .with_ratio("adaptive")
        .unwrap()
        .with_auto_duration()
        .with_omni_reference_task_type(ArkVideoOmniReferenceTaskType::Edit)
        .with_output_format(ArkVideoOutputFormat::Mov);

        let wire = serde_json::to_value(&request).unwrap();
        assert_eq!(wire["model"], "dreamina-seedance-2-6-261215");
        assert_eq!(wire["resolution"], "4k");
        assert_eq!(wire["ratio"], "adaptive");
        assert_eq!(wire["duration"], -1);
        assert_eq!(wire["omni_reference_task_type"], "edit");
        assert_eq!(wire["output_format"], "mov");
        assert_eq!(ArkVideoOutputFormat::Mov.media_type(), "video/quicktime");
        assert_eq!(ArkVideoOutputFormat::Mp4.media_type(), "video/mp4");
    }
}
