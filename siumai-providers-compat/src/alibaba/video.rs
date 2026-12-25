use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use async_trait::async_trait;
use http::Method;
use http::header::{HeaderName, HeaderValue};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use siumai_core::{
    CallOptions, Error, ErrorContext, ErrorKind, Model, ModelDescriptor, ModelFamily, ModelId,
    ModelOperation, ProviderId, ProviderInstanceId, ProviderScope, PublicDiagnosticText,
    VideoJobId, VideoJobState, VideoJobStatus, VideoModel, VideoRequest,
};
use siumai_transport::{
    ProviderTransport, ReplaySafety, RequestBuildError, RequestPlan, RequestTarget,
    ResourceDownloadOptions, ResourceDownloader, ResourceUrl, ResourceUrlError, TransportResponse,
};
use thiserror::Error as ThisError;

use crate::alibaba::native_error::{self, response_request_id};
use crate::internal::video as portable;
use siumai_compat_core::http::decode_json;
use siumai_compat_core::media::{accept_headers, contextualize, execute, post_json};

pub const LEGACY_SINGAPORE_VIDEO_BASE_URL: &str = "https://dashscope-intl.aliyuncs.com/api/v1";
pub const VIDEO_API_MODE_ID: &str = "video-job";
pub const VIDEO_PROTOCOL_ID: &str = "alibaba-native";
pub const VIDEO_TEXT_SOURCE: &str =
    "https://www.alibabacloud.com/help/en/model-studio/text-to-video-api-reference";
pub const VIDEO_IMAGE_SOURCE: &str =
    "https://www.alibabacloud.com/help/en/model-studio/image-to-video-general-api-reference";
pub const VIDEO_REFERENCE_SOURCE: &str =
    "https://www.alibabacloud.com/help/en/model-studio/reference-to-video-api-reference";
pub const VIDEO_CANCEL_SOURCE: &str =
    "https://www.alibabacloud.com/help/en/model-studio/cancel-api-task";
pub const VIDEO_HAPPYWAN_SOURCE: &str =
    "https://www.alibabacloud.com/help/en/model-studio/happywan-video-generation-api-reference";

/// All-in-one HappyWan video generation, editing, and extension model (wan3 protocol).
pub const HAPPYWAN: &str = "happywan";
/// Faster HappyWan Prime video generation model (wan3 protocol).
pub const HAPPYWAN_PRIME: &str = "happywan-prime";
/// US-hosted HappyWan Prime video generation model (wan3 protocol).
pub const HAPPYWAN_PRIME_US: &str = "happywan-prime-us";

pub const WAN_2_7_T2V: &str = "wan2.7-t2v";
pub const WAN_2_7_T2V_SNAPSHOT: &str = "wan2.7-t2v-2026-06-12";
pub const WAN_2_7_I2V: &str = "wan2.7-i2v";
pub const WAN_2_7_I2V_SNAPSHOT: &str = "wan2.7-i2v-2026-04-25";
pub const WAN_2_7_R2V: &str = "wan2.7-r2v";
pub const WAN_2_7_R2V_SNAPSHOT: &str = "wan2.7-r2v-2026-06-12";

const VIDEO_CREATE_TARGET: &str = "services/aigc/video-generation/video-synthesis";
const ASYNC_HEADER: HeaderName = HeaderName::from_static("x-dashscope-async");
const MAX_VIDEO_JOB_ID_BYTES: usize = 512;

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum AlibabaVideoMediaType {
    FirstFrame,
    LastFrame,
    ReferenceImage,
    ReferenceVideo,
    FirstClip,
    DrivingAudio,
    ReferenceAudio,
    ReferenceVoice,
    Other(String),
}

impl AlibabaVideoMediaType {
    pub fn as_str(&self) -> &str {
        match self {
            Self::FirstFrame => "first_frame",
            Self::LastFrame => "last_frame",
            Self::ReferenceImage => "reference_image",
            Self::ReferenceVideo => "reference_video",
            Self::FirstClip => "first_clip",
            Self::DrivingAudio => "driving_audio",
            Self::ReferenceAudio => "reference_audio",
            Self::ReferenceVoice => "reference_voice",
            Self::Other(value) => value,
        }
    }
}

impl Serialize for AlibabaVideoMediaType {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for AlibabaVideoMediaType {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Ok(match value.as_str() {
            "first_frame" => Self::FirstFrame,
            "last_frame" => Self::LastFrame,
            "reference_image" => Self::ReferenceImage,
            "reference_video" => Self::ReferenceVideo,
            "first_clip" => Self::FirstClip,
            "driving_audio" => Self::DrivingAudio,
            "reference_audio" => Self::ReferenceAudio,
            "reference_voice" => Self::ReferenceVoice,
            _ => Self::Other(value),
        })
    }
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct AlibabaVideoMedia {
    #[serde(rename = "type")]
    media_type: AlibabaVideoMediaType,
    url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    duration: Option<f32>,
}

impl AlibabaVideoMedia {
    pub fn new(media_type: AlibabaVideoMediaType, url: impl Into<String>) -> Self {
        Self {
            media_type,
            url: url.into(),
            duration: None,
        }
    }

    pub fn first_frame(url: impl Into<String>) -> Self {
        Self::new(AlibabaVideoMediaType::FirstFrame, url)
    }

    pub fn last_frame(url: impl Into<String>) -> Self {
        Self::new(AlibabaVideoMediaType::LastFrame, url)
    }

    pub fn reference_image(url: impl Into<String>) -> Self {
        Self::new(AlibabaVideoMediaType::ReferenceImage, url)
    }

    pub fn reference_video(url: impl Into<String>) -> Self {
        Self::new(AlibabaVideoMediaType::ReferenceVideo, url)
    }

    pub fn driving_audio(url: impl Into<String>) -> Self {
        Self::new(AlibabaVideoMediaType::DrivingAudio, url)
    }

    pub fn reference_audio(url: impl Into<String>) -> Self {
        Self::new(AlibabaVideoMediaType::ReferenceAudio, url)
    }

    pub fn with_duration(mut self, duration: f32) -> Self {
        self.duration = Some(duration);
        self
    }

    pub fn media_type(&self) -> &AlibabaVideoMediaType {
        &self.media_type
    }

    /// Explicit access to a provider-fetched URL. Avoid logging signed URLs.
    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn duration(&self) -> Option<f32> {
        self.duration
    }
}

impl fmt::Debug for AlibabaVideoMedia {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AlibabaVideoMedia")
            .field("media_type", &self.media_type)
            .field("url", &"[REDACTED]")
            .field("duration", &self.duration)
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AlibabaVideoShotType {
    Single,
    Multi,
}

/// Task intent for HappyWan / wan3 multi-reference video tasks (`reference_task_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum AlibabaVideoReferenceTaskType {
    Auto,
    Reference,
    Edit,
    Extend,
}

/// Container format for HappyWan / wan3 video outputs (`output_format`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum AlibabaVideoOutputFormat {
    Mp4,
    Mov,
}

impl AlibabaVideoOutputFormat {
    pub const fn media_type(self) -> &'static str {
        match self {
            Self::Mp4 => "video/mp4",
            Self::Mov => "video/quicktime",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlibabaVideoParameters {
    #[serde(skip_serializing_if = "Option::is_none")]
    size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resolution: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ratio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    duration: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_extend: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    watermark: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    shot_type: Option<AlibabaVideoShotType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reference_task_type: Option<AlibabaVideoReferenceTaskType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    return_last_frame: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_format: Option<AlibabaVideoOutputFormat>,
}

impl AlibabaVideoParameters {
    pub const fn new() -> Self {
        Self {
            size: None,
            resolution: None,
            ratio: None,
            duration: None,
            prompt_extend: None,
            watermark: None,
            seed: None,
            audio: None,
            shot_type: None,
            reference_task_type: None,
            return_last_frame: None,
            output_format: None,
        }
    }

    pub fn with_size(mut self, size: impl Into<String>) -> Self {
        self.size = Some(size.into());
        self.resolution = None;
        self.ratio = None;
        self
    }

    pub fn with_resolution(
        mut self,
        resolution: impl Into<String>,
        ratio: impl Into<String>,
    ) -> Self {
        self.size = None;
        self.resolution = Some(resolution.into());
        self.ratio = Some(ratio.into());
        self
    }

    pub const fn with_duration(mut self, duration: u16) -> Self {
        self.duration = Some(duration as i32);
        self
    }

    /// Request provider-determined duration (`duration: -1`), required for HappyWan `edit` tasks.
    pub const fn with_auto_duration(mut self) -> Self {
        self.duration = Some(-1);
        self
    }

    pub const fn with_prompt_extension(mut self, enabled: bool) -> Self {
        self.prompt_extend = Some(enabled);
        self
    }

    pub const fn with_watermark(mut self, enabled: bool) -> Self {
        self.watermark = Some(enabled);
        self
    }

    pub const fn with_seed(mut self, seed: u32) -> Self {
        self.seed = Some(seed);
        self
    }

    pub const fn with_audio(mut self, enabled: bool) -> Self {
        self.audio = Some(enabled);
        self
    }

    pub const fn with_shot_type(mut self, shot_type: AlibabaVideoShotType) -> Self {
        self.shot_type = Some(shot_type);
        self
    }

    pub const fn with_reference_task_type(
        mut self,
        task_type: AlibabaVideoReferenceTaskType,
    ) -> Self {
        self.reference_task_type = Some(task_type);
        self
    }

    pub const fn with_return_last_frame(mut self, enabled: bool) -> Self {
        self.return_last_frame = Some(enabled);
        self
    }

    pub const fn with_output_format(mut self, format: AlibabaVideoOutputFormat) -> Self {
        self.output_format = Some(format);
        self
    }
}

#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AlibabaVideoRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    negative_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    media: Vec<AlibabaVideoMedia>,
    #[serde(rename = "img_url", skip_serializing_if = "Option::is_none")]
    legacy_image_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_url: Option<String>,
    #[serde(default)]
    parameters: AlibabaVideoParameters,
}

impl AlibabaVideoRequest {
    pub const fn new() -> Self {
        Self {
            prompt: None,
            negative_prompt: None,
            media: Vec::new(),
            legacy_image_url: None,
            audio_url: None,
            parameters: AlibabaVideoParameters::new(),
        }
    }

    pub fn text(prompt: impl Into<String>) -> Self {
        Self::new().with_prompt(prompt)
    }

    pub fn image(prompt: impl Into<String>, image_url: impl Into<String>) -> Self {
        Self::text(prompt).with_media(AlibabaVideoMedia::first_frame(image_url))
    }

    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt = Some(prompt.into());
        self
    }

    pub fn with_negative_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.negative_prompt = Some(prompt.into());
        self
    }

    pub fn with_media(mut self, media: AlibabaVideoMedia) -> Self {
        self.media.push(media);
        self
    }

    pub fn with_legacy_image_url(mut self, image_url: impl Into<String>) -> Self {
        self.legacy_image_url = Some(image_url.into());
        self
    }

    pub fn with_audio_url(mut self, audio_url: impl Into<String>) -> Self {
        self.audio_url = Some(audio_url.into());
        self
    }

    pub fn with_parameters(mut self, parameters: AlibabaVideoParameters) -> Self {
        self.parameters = parameters;
        self
    }

    pub fn validate(&self) -> Result<(), AlibabaVideoRequestError> {
        if self
            .prompt
            .as_ref()
            .is_some_and(|value| value.trim().is_empty())
        {
            return Err(AlibabaVideoRequestError::EmptyPrompt);
        }
        if self
            .negative_prompt
            .as_ref()
            .is_some_and(|value| value.trim().is_empty())
        {
            return Err(AlibabaVideoRequestError::EmptyNegativePrompt);
        }
        if self.prompt.is_none()
            && self.media.is_empty()
            && self.legacy_image_url.is_none()
            && self.audio_url.is_none()
        {
            return Err(AlibabaVideoRequestError::MissingInput);
        }
        for (index, media) in self.media.iter().enumerate() {
            if media.media_type.as_str().trim().is_empty() {
                return Err(AlibabaVideoRequestError::EmptyMediaType { index });
            }
            if media.url.trim().is_empty() {
                return Err(AlibabaVideoRequestError::EmptyMediaUrl { index });
            }
            let is_inline = match &media.media_type {
                AlibabaVideoMediaType::FirstFrame
                | AlibabaVideoMediaType::LastFrame
                | AlibabaVideoMediaType::ReferenceImage => is_inline_image(&media.url),
                AlibabaVideoMediaType::ReferenceAudio => is_inline_audio(&media.url),
                AlibabaVideoMediaType::Other(_) => portable::is_base64_data_uri(&media.url),
                _ => false,
            };
            if !is_inline && !portable::is_request_http_url(&media.url) {
                return Err(AlibabaVideoRequestError::InvalidMediaUrl { index });
            }
            if media
                .duration
                .is_some_and(|value| !value.is_finite() || value <= 0.0)
            {
                return Err(AlibabaVideoRequestError::InvalidMediaDuration { index });
            }
        }
        if self
            .legacy_image_url
            .as_ref()
            .is_some_and(|value| value.trim().is_empty())
        {
            return Err(AlibabaVideoRequestError::EmptyLegacyImageUrl);
        }
        if self
            .legacy_image_url
            .as_deref()
            .is_some_and(|value| !is_inline_image(value) && !portable::is_request_http_url(value))
        {
            return Err(AlibabaVideoRequestError::InvalidLegacyImageUrl);
        }
        if self
            .audio_url
            .as_ref()
            .is_some_and(|value| value.trim().is_empty())
        {
            return Err(AlibabaVideoRequestError::EmptyAudioUrl);
        }
        if self
            .audio_url
            .as_deref()
            .is_some_and(|value| !portable::is_request_http_url(value))
        {
            return Err(AlibabaVideoRequestError::InvalidAudioUrl);
        }
        self.parameters.validate()
    }
}

fn is_inline_image(value: &str) -> bool {
    value.starts_with("data:image/") && portable::is_base64_data_uri(value)
}

fn is_inline_audio(value: &str) -> bool {
    value.starts_with("data:audio/") && portable::is_base64_data_uri(value)
}

impl fmt::Debug for AlibabaVideoRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AlibabaVideoRequest")
            .field("has_prompt", &self.prompt.is_some())
            .field("has_negative_prompt", &self.negative_prompt.is_some())
            .field("media_count", &self.media.len())
            .field("has_legacy_image_url", &self.legacy_image_url.is_some())
            .field("has_audio_url", &self.audio_url.is_some())
            .field("parameters", &self.parameters)
            .finish()
    }
}

impl AlibabaVideoParameters {
    fn validate(&self) -> Result<(), AlibabaVideoRequestError> {
        if self
            .size
            .as_ref()
            .is_some_and(|value| value.trim().is_empty())
        {
            return Err(AlibabaVideoRequestError::EmptySize);
        }
        if self
            .resolution
            .as_ref()
            .is_some_and(|value| value.trim().is_empty())
        {
            return Err(AlibabaVideoRequestError::EmptyResolution);
        }
        if self
            .ratio
            .as_ref()
            .is_some_and(|value| value.trim().is_empty())
        {
            return Err(AlibabaVideoRequestError::EmptyRatio);
        }
        if self.size.is_some() && (self.resolution.is_some() || self.ratio.is_some()) {
            return Err(AlibabaVideoRequestError::ConflictingGeometry);
        }
        if self.resolution.is_some() != self.ratio.is_some() {
            return Err(AlibabaVideoRequestError::IncompleteResolution);
        }
        if self
            .duration
            .is_some_and(|duration| duration == 0 || duration < -1)
        {
            return Err(AlibabaVideoRequestError::ZeroDuration);
        }
        if self.seed.is_some_and(|seed| seed > i32::MAX as u32) {
            return Err(AlibabaVideoRequestError::SeedOutOfRange);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, ThisError)]
#[non_exhaustive]
pub enum AlibabaVideoRequestError {
    #[error("Alibaba video request requires prompt, media, image, or audio input")]
    MissingInput,
    #[error("Alibaba video prompt must not be empty")]
    EmptyPrompt,
    #[error("Alibaba video negative prompt must not be empty")]
    EmptyNegativePrompt,
    #[error("Alibaba video media item {index} has an empty type")]
    EmptyMediaType { index: usize },
    #[error("Alibaba video media item {index} has an empty URL")]
    EmptyMediaUrl { index: usize },
    #[error("Alibaba video media item {index} has an invalid media source")]
    InvalidMediaUrl { index: usize },
    #[error("Alibaba video media item {index} has an invalid duration")]
    InvalidMediaDuration { index: usize },
    #[error("Alibaba legacy image URL must not be empty")]
    EmptyLegacyImageUrl,
    #[error("Alibaba legacy image URL has an invalid media source")]
    InvalidLegacyImageUrl,
    #[error("Alibaba video audio URL must not be empty")]
    EmptyAudioUrl,
    #[error("Alibaba video audio URL has an invalid media source")]
    InvalidAudioUrl,
    #[error("Alibaba video size must not be empty")]
    EmptySize,
    #[error("Alibaba video resolution must not be empty")]
    EmptyResolution,
    #[error("Alibaba video ratio must not be empty")]
    EmptyRatio,
    #[error("Alibaba video size conflicts with resolution and ratio")]
    ConflictingGeometry,
    #[error("Alibaba video resolution and ratio must be configured together")]
    IncompleteResolution,
    #[error("Alibaba video duration must be greater than zero")]
    ZeroDuration,
    #[error("Alibaba video seed exceeds the provider wire range")]
    SeedOutOfRange,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum AlibabaVideoDownloadPolicy {
    #[default]
    PublicOnly,
    LoopbackExplicit,
    PrivateNetworkExplicit,
    LinkLocalExplicit,
}

impl AlibabaVideoDownloadPolicy {
    fn resource(self, value: &str) -> Result<ResourceUrl, ResourceUrlError> {
        match self {
            Self::PublicOnly => ResourceUrl::public(value),
            Self::LoopbackExplicit => ResourceUrl::local_explicit(value),
            Self::PrivateNetworkExplicit => ResourceUrl::private_network_explicit(value),
            Self::LinkLocalExplicit => ResourceUrl::link_local_explicit(value),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AlibabaVideoUsage {
    pub duration: Option<f32>,
    pub output_video_duration: Option<f32>,
    #[serde(rename = "SR")]
    pub super_resolution: Option<f32>,
    size: Option<PublicDiagnosticText>,
}

impl AlibabaVideoUsage {
    pub fn size(&self) -> Option<&str> {
        self.size.as_ref().map(PublicDiagnosticText::as_str)
    }
}

/// A bounded Alibaba video task identifier that is safe in task request paths.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct AlibabaVideoJobId(String);

impl AlibabaVideoJobId {
    pub fn new(value: impl Into<String>) -> Result<Self, AlibabaVideoJobIdError> {
        let value = value.into();
        if value.is_empty() {
            return Err(AlibabaVideoJobIdError::Empty);
        }
        if value.len() > MAX_VIDEO_JOB_ID_BYTES {
            return Err(AlibabaVideoJobIdError::TooLong {
                maximum: MAX_VIDEO_JOB_ID_BYTES,
            });
        }
        if value.chars().any(|character| {
            character.is_control()
                || character.is_whitespace()
                || matches!(character, '/' | '\\' | '?' | '#')
        }) {
            return Err(AlibabaVideoJobIdError::InvalidCharacter);
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn into_inner(self) -> String {
        self.0
    }
}

impl fmt::Display for AlibabaVideoJobId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl FromStr for AlibabaVideoJobId {
    type Err = AlibabaVideoJobIdError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::new(value)
    }
}

impl<'de> Deserialize<'de> for AlibabaVideoJobId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, ThisError)]
#[non_exhaustive]
pub enum AlibabaVideoJobIdError {
    #[error("Alibaba video job identifier must not be empty")]
    Empty,
    #[error("Alibaba video job identifier exceeds {maximum} bytes")]
    TooLong { maximum: usize },
    #[error("Alibaba video job identifier contains a character that is unsafe in a request path")]
    InvalidCharacter,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum AlibabaVideoJobStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
    Expired,
}

impl AlibabaVideoJobStatus {
    pub const fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Cancelled | Self::Expired
        )
    }

    pub const fn is_successful(&self) -> bool {
        matches!(self, Self::Completed)
    }
}

/// A serializable Alibaba video-job snapshot.
///
/// Provider-signed download URLs are deliberately excluded. Materializing a restored completed
/// job polls the task once to obtain a fresh URL.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct AlibabaVideoJob {
    id: AlibabaVideoJobId,
    model: ModelId,
    status: AlibabaVideoJobStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    request_id: Option<PublicDiagnosticText>,
    #[serde(skip)]
    video_url: Option<String>,
    #[serde(skip)]
    last_frame_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provider_code: Option<PublicDiagnosticText>,
    #[serde(default)]
    usage: AlibabaVideoUsage,
}

impl AlibabaVideoJob {
    pub fn id(&self) -> &AlibabaVideoJobId {
        &self.id
    }

    pub fn model_id(&self) -> &ModelId {
        &self.model
    }

    pub fn status(&self) -> &AlibabaVideoJobStatus {
        &self.status
    }

    pub fn request_id(&self) -> Option<&str> {
        self.request_id.as_ref().map(PublicDiagnosticText::as_str)
    }

    /// Explicit access to the provider-returned download URL. Avoid logging signed URLs.
    pub fn video_url(&self) -> Option<&str> {
        self.video_url.as_deref()
    }

    /// Explicit access to the returned last-frame URL when `return_last_frame` was requested.
    /// Avoid logging signed URLs.
    pub fn last_frame_url(&self) -> Option<&str> {
        self.last_frame_url.as_deref()
    }

    pub fn provider_code(&self) -> Option<&str> {
        self.provider_code
            .as_ref()
            .map(PublicDiagnosticText::as_str)
    }

    pub fn usage(&self) -> &AlibabaVideoUsage {
        &self.usage
    }
}

impl fmt::Debug for AlibabaVideoJob {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AlibabaVideoJob")
            .field("id", &self.id)
            .field("model", &self.model)
            .field("status", &self.status)
            .field("request_id", &self.request_id)
            .field("video_url", &self.video_url.as_ref().map(|_| "[REDACTED]"))
            .field(
                "last_frame_url",
                &self.last_frame_url.as_ref().map(|_| "[REDACTED]"),
            )
            .field("provider_code", &self.provider_code)
            .field("usage", &self.usage)
            .finish()
    }
}

pub(crate) struct AlibabaVideoRuntime {
    pub(crate) instance_id: ProviderInstanceId,
    pub(crate) scope: Arc<ProviderScope>,
    pub(crate) transport: ProviderTransport,
    pub(crate) downloader: ResourceDownloader,
    pub(crate) download_policy: AlibabaVideoDownloadPolicy,
}

impl fmt::Debug for AlibabaVideoRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AlibabaVideoRuntime")
            .field("scope", &self.scope)
            .field("transport", &"shared")
            .field("downloader", &"shared")
            .field("download_policy", &self.download_policy)
            .finish()
    }
}

/// A Wan video model backed by the native DashScope task API.
///
/// Portable image input uses a remote URL. The native API exposes additional media roles.
/// The portable aspect ratio selects the native ratio at 720P.
#[derive(Clone)]
pub struct AlibabaVideoModel {
    runtime: Arc<AlibabaVideoRuntime>,
    descriptor: ModelDescriptor,
}

impl AlibabaVideoModel {
    pub(crate) fn new(runtime: Arc<AlibabaVideoRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.scope.clone(),
            model,
            ModelFamily::Video,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }

    pub fn scope(&self) -> &ProviderScope {
        &self.runtime.scope
    }

    pub fn provider_id(&self) -> &ProviderId {
        self.runtime.scope.provider_id()
    }

    pub fn model_id(&self) -> &ModelId {
        self.descriptor.model()
    }

    pub async fn create(
        &self,
        request: AlibabaVideoRequest,
        options: CallOptions,
    ) -> Result<AlibabaVideoJob, Error> {
        reject_provider_options(&options).map_err(|error| self.contextualize(error))?;
        request
            .validate()
            .map_err(request_validation_error)
            .map_err(|error| self.contextualize(error))?;
        let body = AlibabaVideoWireRequest {
            model: self.model_id().as_str(),
            input: AlibabaVideoWireInput::from(&request),
            parameters: &request.parameters,
        };
        let plan = create_plan(&body).map_err(|error| self.contextualize(error))?;
        self.execute_job(plan, options, None).await
    }

    pub async fn poll(
        &self,
        job: &AlibabaVideoJob,
        options: CallOptions,
    ) -> Result<AlibabaVideoJob, Error> {
        self.validate_job(job)?;
        self.update_job(
            job.id(),
            options,
            Method::GET,
            "",
            ReplaySafety::SemanticallyIdempotent,
        )
        .await
    }

    pub async fn cancel(
        &self,
        job: &AlibabaVideoJob,
        options: CallOptions,
    ) -> Result<AlibabaVideoJob, Error> {
        self.validate_job(job)?;
        self.update_job(
            job.id(),
            options,
            Method::POST,
            "/cancel",
            ReplaySafety::Never,
        )
        .await
    }

    pub async fn materialize(
        &self,
        job: &AlibabaVideoJob,
        options: CallOptions,
    ) -> Result<Vec<u8>, Error> {
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(error))?;
        self.validate_job(job)?;
        reject_provider_options(&options).map_err(|error| self.contextualize(error))?;
        let refreshed = if job.status().is_successful() && job.video_url().is_none() {
            Some(self.poll(job, options.clone()).await?)
        } else {
            None
        };
        let job = refreshed.as_ref().unwrap_or(job);
        if !job.status().is_successful() {
            return Err(self.contextualize(Error::new(
                ErrorKind::InvalidInput,
                "Alibaba video job must be completed before materialization",
            )));
        }
        let video_url = job.video_url().ok_or_else(|| {
            self.contextualize(Error::protocol_violation(
                "completed Alibaba video job has no materialization URL",
            ))
        })?;
        let resource = self
            .runtime
            .download_policy
            .resource(video_url)
            .map_err(resource_url_error)
            .map_err(|error| self.contextualize(error))?;
        let mut download_options =
            ResourceDownloadOptions::default().with_cancellation(options.cancellation().clone());
        if let Some(deadline) = options.deadline() {
            download_options = download_options.with_deadline(deadline);
        }
        let resource = self
            .runtime
            .downloader
            .download(resource, download_options)
            .await
            .map_err(|error| self.contextualize(error))?;
        Ok(resource.data().to_vec())
    }

    fn validate_job(&self, job: &AlibabaVideoJob) -> Result<(), Error> {
        if job.model_id() != self.model_id() {
            return Err(self.contextualize(Error::new(
                ErrorKind::InvalidInput,
                "Alibaba video job belongs to a different model handle",
            )));
        }
        Ok(())
    }

    async fn update_job(
        &self,
        id: &AlibabaVideoJobId,
        options: CallOptions,
        method: Method,
        suffix: &str,
        replay: ReplaySafety,
    ) -> Result<AlibabaVideoJob, Error> {
        let context = |error| self.contextualize(error);
        reject_provider_options(&options).map_err(context)?;
        let plan = RequestTarget::new(format!("tasks/{}{suffix}", id.as_str()))
            .map_err(request_build_error)
            .and_then(|target| empty_plan(method, target, replay))
            .map_err(context)?;
        self.execute_job(plan, options, Some(id)).await
    }

    async fn execute_job(
        &self,
        plan: RequestPlan,
        options: CallOptions,
        expected_job: Option<&AlibabaVideoJobId>,
    ) -> Result<AlibabaVideoJob, Error> {
        let response = execute(&self.runtime.transport, plan, options, |response| {
            native_error::provider_status_error(
                response,
                "Alibaba rejected the native video request",
                ErrorKind::Timeout,
            )
        })
        .await
        .map_err(|error| self.contextualize(error))?;
        self.decode_job_response(response, expected_job)
    }

    fn decode_job_response(
        &self,
        response: TransportResponse,
        expected_job: Option<&AlibabaVideoJobId>,
    ) -> Result<AlibabaVideoJob, Error> {
        let header_request_id = response_request_id(response.headers());
        let decoded: AlibabaVideoTaskResponse = decode_json(
            response.body(),
            "Alibaba returned an invalid native video response",
        )
        .map_err(|error| self.contextualize(error))?;
        let output = decoded.output.ok_or_else(|| {
            self.contextualize(Error::protocol_violation(
                "Alibaba video response is missing task output",
            ))
        })?;
        let id = match (output.task_id, expected_job) {
            (Some(id), expected) => {
                let id = AlibabaVideoJobId::new(id).map_err(|error| {
                    self.contextualize(
                        Error::protocol_violation(
                            "Alibaba video response contains an invalid task identifier",
                        )
                        .with_source(error),
                    )
                })?;
                if expected.is_some_and(|expected| expected != &id) {
                    return Err(self.contextualize(Error::protocol_violation(
                        "Alibaba video response changed the task identifier",
                    )));
                }
                id
            }
            (None, Some(expected)) => expected.clone(),
            (None, None) => {
                return Err(self.contextualize(Error::protocol_violation(
                    "Alibaba video creation response is missing a task identifier",
                )));
            }
        };
        let status = decode_status(output.task_status.as_deref(), expected_job.is_none())
            .map_err(|error| self.contextualize(error))?;
        Ok(AlibabaVideoJob {
            id,
            model: self.model_id().clone(),
            status,
            request_id: safe_optional_text(decoded.request_id.or(header_request_id)),
            video_url: output.video_url.filter(|value| !value.trim().is_empty()),
            last_frame_url: output
                .last_frame_url
                .filter(|value| !value.trim().is_empty()),
            provider_code: safe_optional_text(output.code),
            usage: decoded.usage.unwrap_or_default(),
        })
    }

    fn contextualize(&self, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: None,
            provider: Some(self.provider_id().clone()),
            route: None,
            model: Some(self.model_id().clone()),
        })
    }
}

impl Model for AlibabaVideoModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl VideoModel for AlibabaVideoModel {
    async fn submit_video(
        &self,
        request: VideoRequest,
        options: CallOptions,
    ) -> Result<VideoJobStatus, Error> {
        async {
            let mut native = AlibabaVideoRequest::text(request.prompt());
            if let Some(image) = request.reference_image() {
                let url = portable::reference_url(image, 16 * 1024)?;
                let media = match self.model_id().as_str() {
                    WAN_2_7_R2V | WAN_2_7_R2V_SNAPSHOT => AlibabaVideoMedia::reference_image(url),
                    _ => AlibabaVideoMedia::first_frame(url),
                };
                native = native.with_media(media);
            }
            let mut parameters = AlibabaVideoParameters::new();
            if request.fps().is_some() {
                return Err(Error::unsupported(
                    "Alibaba Wan video generation does not support portable fps",
                ));
            }
            match (request.resolution(), request.aspect_ratio()) {
                (Some(resolution), Some(ratio)) => {
                    parameters = parameters
                        .with_resolution(normalize_alibaba_video_resolution(resolution)?, ratio);
                }
                (Some(resolution), None) => {
                    parameters = parameters
                        .with_resolution(normalize_alibaba_video_resolution(resolution)?, "16:9");
                }
                (None, Some(ratio)) => {
                    parameters = parameters.with_resolution("720P", ratio);
                }
                (None, None) => {}
            }
            if let Some(seed) = request.seed() {
                let seed = u32::try_from(seed).map_err(|_| {
                    Error::invalid_input("Alibaba video seed exceeds the native range")
                })?;
                parameters = parameters.with_seed(seed);
            }
            if let Some(seconds) = request.duration_seconds() {
                let seconds = u16::try_from(seconds).map_err(|_| {
                    Error::invalid_input("Alibaba video duration exceeds the native range")
                })?;
                parameters = parameters.with_duration(seconds);
            }
            let job = self
                .create(native.with_parameters(parameters), options)
                .await?;
            self.portable_status(&job)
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
            let id = AlibabaVideoJobId::new(id.as_str()).map_err(|source| {
                Error::invalid_input("Alibaba video job identifier is invalid").with_source(source)
            })?;
            let job = self
                .update_job(
                    &id,
                    options,
                    Method::GET,
                    "",
                    ReplaySafety::SemanticallyIdempotent,
                )
                .await?;
            self.portable_status(&job)
        }
        .await
        .map_err(|error| contextualize(error, ModelOperation::GetVideoStatus, self.descriptor()))
    }
}

fn normalize_alibaba_video_resolution(value: &str) -> Result<&'static str, Error> {
    match value.to_ascii_lowercase().as_str() {
        "480p" => Ok("480P"),
        "720p" => Ok("720P"),
        "1080p" => Ok("1080P"),
        _ => Err(Error::unsupported(
            "Alibaba Wan video resolution must be 480P, 720P, or 1080P",
        )),
    }
}

impl AlibabaVideoModel {
    fn portable_status(&self, job: &AlibabaVideoJob) -> Result<VideoJobStatus, Error> {
        let state = match job.status() {
            AlibabaVideoJobStatus::Queued => VideoJobState::Queued,
            AlibabaVideoJobStatus::Running => VideoJobState::Running,
            AlibabaVideoJobStatus::Completed => VideoJobState::Succeeded,
            AlibabaVideoJobStatus::Failed | AlibabaVideoJobStatus::Expired => VideoJobState::Failed,
            AlibabaVideoJobStatus::Cancelled => VideoJobState::Cancelled,
        };
        let mut status = portable::status(self, job.id().as_str(), state)?;
        status.metadata.request_id = job.request_id().map(str::to_owned);
        let usage = job.usage();
        for (key, value) in [("duration", usage.duration), ("SR", usage.super_resolution)] {
            if let Some(value) = value {
                status.usage = status
                    .usage
                    .with_provider_value(key, serde_json::json!(value));
            }
        }
        match job.status() {
            AlibabaVideoJobStatus::Completed => {
                let media_type = infer_video_media_type(job.video_url());
                status.videos.push(portable::artifact_with_media_type(
                    job.video_url(),
                    usage
                        .output_video_duration
                        .and_then(|seconds| portable::whole_seconds(f64::from(seconds))),
                    media_type,
                )?);
            }
            AlibabaVideoJobStatus::Failed => {
                status.failure_message = Some("Alibaba video generation failed".to_owned())
            }
            AlibabaVideoJobStatus::Expired => {
                status.failure_message = Some("Alibaba video job expired".to_owned())
            }
            _ => {}
        }
        Ok(status)
    }
}

impl fmt::Debug for AlibabaVideoModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AlibabaVideoModel")
            .field("scope", &self.runtime.scope)
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

#[derive(Debug, Serialize)]
struct AlibabaVideoWireRequest<'a> {
    model: &'a str,
    input: AlibabaVideoWireInput<'a>,
    parameters: &'a AlibabaVideoParameters,
}

#[derive(Debug, Serialize)]
struct AlibabaVideoWireInput<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt: Option<&'a String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    negative_prompt: Option<&'a String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    media: &'a Vec<AlibabaVideoMedia>,
    #[serde(rename = "img_url", skip_serializing_if = "Option::is_none")]
    legacy_image_url: Option<&'a String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_url: Option<&'a String>,
}

impl<'a> From<&'a AlibabaVideoRequest> for AlibabaVideoWireInput<'a> {
    fn from(request: &'a AlibabaVideoRequest) -> Self {
        Self {
            prompt: request.prompt.as_ref(),
            negative_prompt: request.negative_prompt.as_ref(),
            media: &request.media,
            legacy_image_url: request.legacy_image_url.as_ref(),
            audio_url: request.audio_url.as_ref(),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct AlibabaVideoTaskResponse {
    #[serde(default)]
    request_id: Option<String>,
    #[serde(default)]
    output: Option<AlibabaVideoTaskOutput>,
    #[serde(default)]
    usage: Option<AlibabaVideoUsage>,
}

#[derive(Debug, Default, Deserialize)]
struct AlibabaVideoTaskOutput {
    #[serde(default)]
    task_id: Option<String>,
    #[serde(default)]
    task_status: Option<String>,
    #[serde(default)]
    video_url: Option<String>,
    #[serde(default)]
    last_frame_url: Option<String>,
    #[serde(default)]
    code: Option<String>,
}

fn infer_video_media_type(url: Option<&str>) -> &'static str {
    let is_mov = url
        .and_then(|raw| url::Url::parse(raw).ok())
        .is_some_and(|parsed| {
            parsed
                .path()
                .rsplit('/')
                .next()
                .is_some_and(|segment| segment.to_ascii_lowercase().ends_with(".mov"))
        });
    if is_mov {
        AlibabaVideoOutputFormat::Mov.media_type()
    } else {
        AlibabaVideoOutputFormat::Mp4.media_type()
    }
}

fn create_plan(body: &impl Serialize) -> Result<RequestPlan, Error> {
    let headers = accept_headers("application/json")
        .and_then(|headers| headers.try_insert(ASYNC_HEADER, HeaderValue::from_static("enable")))
        .map_err(request_build_error)?;
    post_json(VIDEO_CREATE_TARGET, headers, body, ReplaySafety::Never).map_err(request_build_error)
}

fn empty_plan(
    method: Method,
    target: RequestTarget,
    replay_safety: ReplaySafety,
) -> Result<RequestPlan, Error> {
    let headers = accept_headers("application/json").map_err(request_build_error)?;
    RequestPlan::new(method, target)
        .with_headers(headers)
        .with_replay_safety(replay_safety)
        .map_err(request_build_error)
}

fn decode_status(value: Option<&str>, creation: bool) -> Result<AlibabaVideoJobStatus, Error> {
    match value.map(|value| value.to_ascii_uppercase()) {
        Some(value) if value == "PENDING" || value == "QUEUED" => Ok(AlibabaVideoJobStatus::Queued),
        Some(value) if value == "RUNNING" || value == "PROCESSING" => {
            Ok(AlibabaVideoJobStatus::Running)
        }
        Some(value) if value == "SUCCEEDED" || value == "SUCCESS" => {
            Ok(AlibabaVideoJobStatus::Completed)
        }
        Some(value) if value == "FAILED" || value == "FAIL" => Ok(AlibabaVideoJobStatus::Failed),
        Some(value) if value == "CANCELED" || value == "CANCELLED" => {
            Ok(AlibabaVideoJobStatus::Cancelled)
        }
        Some(value) if value == "UNKNOWN" || value == "EXPIRED" => {
            Ok(AlibabaVideoJobStatus::Expired)
        }
        None if creation => Ok(AlibabaVideoJobStatus::Queued),
        _ => Err(Error::protocol_violation(
            "Alibaba video response contains an unknown task status",
        )),
    }
}

fn safe_optional_text(value: Option<String>) -> Option<PublicDiagnosticText> {
    value.and_then(|value| PublicDiagnosticText::new(value).ok())
}

fn reject_provider_options(options: &CallOptions) -> Result<(), Error> {
    if options.has_provider_options() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Alibaba video job options must be expressed by AlibabaVideoRequest",
        ));
    }
    Ok(())
}

fn request_validation_error(source: AlibabaVideoRequestError) -> Error {
    Error::new(ErrorKind::InvalidInput, "Alibaba video request is invalid").with_source(source)
}

fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Alibaba video request violates the transport contract",
    )
    .with_source(source)
}

fn resource_url_error(source: ResourceUrlError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Alibaba video materialization URL violates the configured resource policy",
    )
    .with_source(source)
}

#[cfg(test)]
mod tests {
    use super::{
        AlibabaVideoJobId, AlibabaVideoJobStatus, AlibabaVideoMedia, AlibabaVideoMediaType,
        AlibabaVideoParameters, AlibabaVideoRequest, AlibabaVideoRequestError,
    };

    #[test]
    fn request_validation_is_structural_and_future_model_safe() {
        let request = AlibabaVideoRequest::image("hello", "https://example.com/first.png")
            .with_media(AlibabaVideoMedia::new(
                AlibabaVideoMediaType::Other("future_media".to_string()),
                "https://example.com/future.bin",
            ))
            .with_parameters(
                AlibabaVideoParameters::new()
                    .with_resolution("1080P", "16:9")
                    .with_duration(5),
            );
        request.validate().unwrap();
        let debug = format!("{request:?}");
        assert!(!debug.contains("hello"));
        assert!(!debug.contains("first.png"));
    }

    #[test]
    fn request_validation_rejects_ambiguous_or_empty_wire_values() {
        let mut invalid = AlibabaVideoParameters::new().with_size("1280*720");
        invalid.resolution = Some("1080P".to_string());
        invalid.ratio = Some("16:9".to_string());
        assert_eq!(
            AlibabaVideoRequest::text("hello")
                .with_parameters(invalid)
                .validate(),
            Err(AlibabaVideoRequestError::ConflictingGeometry)
        );
        assert!(AlibabaVideoRequest::new().validate().is_err());
    }

    #[test]
    fn video_inputs_require_http_urls_or_nonempty_base64_data() {
        for valid in [
            "http://example.com/image.png",
            "https://example.com/image.png?signature=example",
            "data:image/png;base64,cmVm",
            "data:image/png;base64,YQ==",
        ] {
            AlibabaVideoRequest::image("prompt", valid)
                .validate()
                .unwrap();
        }
        for invalid in [
            "/relative/image.png",
            "https:/example.com/image.png",
            "https:/example.com/image.png?redirect=https://example.com",
            "https:///example.com/image.png",
            "https://user:pass@example.com/image.png",
            "https://@example.com/image.png",
            "file:///image.png",
            "data:image/png;base64,",
            "data:image/png;base64,Y===",
            "data:image/png;base64,not+base64!",
            "data:;base64,YQ==",
        ] {
            assert_eq!(
                AlibabaVideoRequest::image("prompt", invalid).validate(),
                Err(AlibabaVideoRequestError::InvalidMediaUrl { index: 0 })
            );
            assert_eq!(
                AlibabaVideoRequest::new()
                    .with_legacy_image_url(invalid)
                    .validate(),
                Err(AlibabaVideoRequestError::InvalidLegacyImageUrl)
            );
            assert_eq!(
                AlibabaVideoRequest::new()
                    .with_audio_url(invalid)
                    .validate(),
                Err(AlibabaVideoRequestError::InvalidAudioUrl)
            );
        }
        assert_eq!(
            AlibabaVideoRequest::new()
                .with_audio_url("data:audio/wav;base64,YQ==")
                .validate(),
            Err(AlibabaVideoRequestError::InvalidAudioUrl)
        );
        for media in [
            AlibabaVideoMedia::driving_audio("data:audio/wav;base64,YQ=="),
            AlibabaVideoMedia::reference_video("data:video/mp4;base64,YQ=="),
            AlibabaVideoMedia::first_frame("data:audio/wav;base64,YQ=="),
        ] {
            assert_eq!(
                AlibabaVideoRequest::new().with_media(media).validate(),
                Err(AlibabaVideoRequestError::InvalidMediaUrl { index: 0 })
            );
        }
    }

    #[test]
    fn job_identifiers_are_bounded_and_path_safe() {
        assert_eq!(
            AlibabaVideoJobId::new("task-42").unwrap().as_str(),
            "task-42"
        );
        assert!(AlibabaVideoJobId::new("").is_err());
        assert!(AlibabaVideoJobId::new("task/42").is_err());
        assert!(AlibabaVideoJobId::new("task?secret=value").is_err());
        assert!(AlibabaVideoJobId::new("x".repeat(513)).is_err());
        assert!(AlibabaVideoJobStatus::Completed.is_terminal());
        assert!(AlibabaVideoJobStatus::Completed.is_successful());
    }

    #[test]
    fn happywan_options_reference_audio_and_mov_media_type_validate_cleanly() {
        use super::{
            AlibabaVideoOutputFormat, AlibabaVideoReferenceTaskType, HAPPYWAN, HAPPYWAN_PRIME,
            HAPPYWAN_PRIME_US, infer_video_media_type,
        };

        assert_eq!(HAPPYWAN, "happywan");
        assert_eq!(HAPPYWAN_PRIME, "happywan-prime");
        assert_eq!(HAPPYWAN_PRIME_US, "happywan-prime-us");

        let request = AlibabaVideoRequest::text("Edit clip with soundtrack")
            .with_media(AlibabaVideoMedia::reference_audio(
                "data:audio/mpeg;base64,YQ==",
            ))
            .with_media(AlibabaVideoMedia::reference_video(
                "https://example.com/source.mp4",
            ))
            .with_parameters(
                AlibabaVideoParameters::new()
                    .with_resolution("1080P", "adaptive")
                    .with_auto_duration()
                    .with_reference_task_type(AlibabaVideoReferenceTaskType::Edit)
                    .with_return_last_frame(true)
                    .with_output_format(AlibabaVideoOutputFormat::Mov),
            );
        request.validate().unwrap();
        let wire = serde_json::to_value(&request).unwrap();
        assert_eq!(wire["media"][0]["type"], "reference_audio");
        assert_eq!(wire["parameters"]["duration"], -1);
        assert_eq!(wire["parameters"]["reference_task_type"], "edit");
        assert_eq!(wire["parameters"]["return_last_frame"], true);
        assert_eq!(wire["parameters"]["output_format"], "mov");

        assert_eq!(
            infer_video_media_type(Some("https://example.com/out/render.mov?token=sig")),
            "video/quicktime"
        );
        assert_eq!(
            infer_video_media_type(Some("https://example.com/out/render.mp4")),
            "video/mp4"
        );
    }
}
