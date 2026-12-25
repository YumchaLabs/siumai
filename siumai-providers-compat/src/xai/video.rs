//! Provider-owned typed xAI video-generation jobs.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use http::{Method, StatusCode};
use serde::Deserialize;
use serde_json::{Map, Value};
use siumai_core::{
    CallOptions, Error, ErrorKind, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation,
    PublicDiagnosticText, VideoJobId, VideoJobState, VideoJobStatus, VideoModel, VideoRequest,
};
use siumai_transport::{
    ProviderTransport, ReplaySafety, RequestBuildError, RequestHeaders, RequestPlan, RequestTarget,
    TransportResponse,
};

use super::files::XaiFileId;
use crate::internal::media::{is_https_without_credentials, validate_ascii_id, validate_text};
use crate::internal::video as portable;
use siumai_compat_core::http::decode_json;
use siumai_compat_core::media::{
    MediaRuntime, contextualize, execute, post_json, status_error_kind, status_response_error,
};

pub const VIDEO_SOURCE: &str =
    "https://docs.grok.com/developers/model-capabilities/video/generation";
pub const VIDEO_VERIFIED_ON: &str = "2026-12-07";

const CREATE_TARGET: &str = "videos/generations";
const MAX_PROMPT_BYTES: usize = 16 * 1024;

/// xAI video output resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XaiVideoResolution {
    P480,
    P720,
    P1080,
}

/// xAI video aspect ratio for text/image-to-video generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XaiVideoAspectRatio {
    Landscape16By9,
    Portrait9By16,
    Square,
    Standard4By3,
    Portrait3By4,
    Landscape3By2,
    Portrait2By3,
}

impl XaiVideoAspectRatio {
    fn as_str(self) -> &'static str {
        match self {
            Self::Landscape16By9 => "16:9",
            Self::Portrait9By16 => "9:16",
            Self::Square => "1:1",
            Self::Standard4By3 => "4:3",
            Self::Portrait3By4 => "3:4",
            Self::Landscape3By2 => "3:2",
            Self::Portrait2By3 => "2:3",
        }
    }

    fn parse(value: &str) -> Result<Self, Error> {
        [
            Self::Landscape16By9,
            Self::Portrait9By16,
            Self::Square,
            Self::Standard4By3,
            Self::Portrait3By4,
            Self::Landscape3By2,
            Self::Portrait2By3,
        ]
        .into_iter()
        .find(|ratio| ratio.as_str() == value)
        .ok_or_else(|| Error::invalid_input("xAI video aspect ratio is unsupported"))
    }
}

/// Optional first-frame input for video generation.
#[derive(Clone, PartialEq, Eq)]
pub enum XaiVideoImage {
    Url(String),
    FileId(XaiFileId),
}

impl fmt::Debug for XaiVideoImage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Url(_) => formatter.debug_tuple("Url").field(&"<redacted>").finish(),
            Self::FileId(id) => formatter.debug_tuple("FileId").field(id).finish(),
        }
    }
}

/// Typed creation request for one xAI video job.
#[derive(Clone, PartialEq, Eq)]
pub struct XaiVideoCreateRequest {
    model: ModelId,
    prompt: String,
    duration_seconds: Option<u8>,
    aspect_ratio: Option<XaiVideoAspectRatio>,
    resolution: Option<XaiVideoResolution>,
    image: Option<XaiVideoImage>,
}

impl fmt::Debug for XaiVideoCreateRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("XaiVideoCreateRequest")
            .field("model", &self.model)
            .field("prompt_bytes", &self.prompt.len())
            .field("duration_seconds", &self.duration_seconds)
            .field("aspect_ratio", &self.aspect_ratio)
            .field("resolution", &self.resolution)
            .field("image", &self.image)
            .finish()
    }
}

impl XaiVideoCreateRequest {
    pub fn new(model: impl Into<String>, prompt: impl Into<String>) -> Result<Self, Error> {
        let model = ModelId::new(model.into()).map_err(|source| {
            Error::new(ErrorKind::InvalidInput, "xAI video model ID is invalid").with_source(source)
        })?;
        let prompt = prompt.into();
        validate_text(&prompt, MAX_PROMPT_BYTES, "xAI video prompt is invalid")?;
        Ok(Self {
            model,
            prompt,
            duration_seconds: None,
            aspect_ratio: None,
            resolution: None,
            image: None,
        })
    }

    pub fn with_duration_seconds(mut self, seconds: u8) -> Result<Self, Error> {
        if seconds == 0 || seconds > 15 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "xAI video duration must be between one and 15 seconds",
            ));
        }
        self.duration_seconds = Some(seconds);
        Ok(self)
    }

    pub const fn with_aspect_ratio(mut self, aspect_ratio: XaiVideoAspectRatio) -> Self {
        self.aspect_ratio = Some(aspect_ratio);
        self
    }

    pub const fn with_resolution(mut self, resolution: XaiVideoResolution) -> Self {
        self.resolution = Some(resolution);
        self
    }

    pub fn with_image_url(mut self, url: impl Into<String>) -> Result<Self, Error> {
        let url = url.into();
        validate_remote_url(&url)?;
        self.image = Some(XaiVideoImage::Url(url));
        Ok(self)
    }

    pub fn with_image_file(mut self, file_id: XaiFileId) -> Self {
        self.image = Some(XaiVideoImage::FileId(file_id));
        self
    }
}

/// Validated video request identity.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct XaiVideoJobId(String);

impl XaiVideoJobId {
    pub fn new(value: impl Into<String>) -> Result<Self, Error> {
        let value = value.into();
        validate_ascii_id(&value, 256, "xAI video request ID is invalid")?;
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Created xAI video job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XaiVideoJob {
    pub id: XaiVideoJobId,
}

/// Completed video artifact. The generated URL is redacted from `Debug`.
#[derive(Clone, PartialEq)]
pub struct XaiVideoArtifact {
    pub url: String,
    pub duration_seconds: Option<f64>,
    pub respect_moderation: Option<bool>,
}

impl fmt::Debug for XaiVideoArtifact {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("XaiVideoArtifact")
            .field("url", &"<redacted>")
            .field("duration_seconds", &self.duration_seconds)
            .field("respect_moderation", &self.respect_moderation)
            .finish()
    }
}

/// Current provider-owned xAI video job state.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum XaiVideoJobState {
    Pending {
        progress: Option<f64>,
    },
    Completed {
        video: XaiVideoArtifact,
        progress: Option<f64>,
        cost_in_usd_ticks: Option<u64>,
    },
    Failed {
        code: Option<String>,
    },
    Expired,
}

/// Provider-owned xAI Videos job resource.
#[derive(Clone)]
pub struct XaiVideoJobs {
    transport: ProviderTransport,
}

impl XaiVideoJobs {
    pub(crate) fn new(transport: ProviderTransport) -> Self {
        Self { transport }
    }

    pub async fn create(
        &self,
        request: XaiVideoCreateRequest,
        call: CallOptions,
    ) -> Result<XaiVideoJob, Error> {
        let plan = create_plan(request)?;
        let response = execute(&self.transport, plan, call, |response| {
            status_response_error(response, "xAI video creation failed", status_error_kind)
        })
        .await?;
        let wire: CreateResponseWire = decode_json(
            response.body(),
            "xAI returned malformed video creation JSON",
        )?;
        Ok(XaiVideoJob {
            id: XaiVideoJobId::new(wire.request_id)?,
        })
    }

    pub async fn get(
        &self,
        id: &XaiVideoJobId,
        call: CallOptions,
    ) -> Result<XaiVideoJobState, Error> {
        let plan = RequestPlan::new(
            Method::GET,
            RequestTarget::new(format!("videos/{}", id.as_str())).map_err(request_build_error)?,
        )
        .with_replay_safety(ReplaySafety::SemanticallyIdempotent)
        .map_err(request_build_error)?;
        let response = execute(&self.transport, plan, call, |response| {
            status_response_error(
                response,
                "xAI video status request failed",
                status_error_kind,
            )
        })
        .await?;
        decode_state(response)
    }
}

impl fmt::Debug for XaiVideoJobs {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("XaiVideoJobs")
            .field("transport", &"shared")
            .finish()
    }
}

/// A portable Grok Video model backed by xAI's native video jobs.
///
/// Portable image input uses an HTTPS URL for the first frame.
#[derive(Debug, Clone)]
pub struct XaiVideoModel {
    jobs: XaiVideoJobs,
    descriptor: ModelDescriptor,
}

impl XaiVideoModel {
    pub(crate) fn new(runtime: Arc<MediaRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.scope.clone(),
            model,
            ModelFamily::Video,
            runtime.instance_id.clone(),
        );
        Self {
            jobs: XaiVideoJobs::new(runtime.transport.clone()),
            descriptor,
        }
    }
}

impl Model for XaiVideoModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl VideoModel for XaiVideoModel {
    async fn submit_video(
        &self,
        request: VideoRequest,
        options: CallOptions,
    ) -> Result<VideoJobStatus, Error> {
        async {
            portable::validate_call(&options)?;
            if request.seed().is_some() {
                return Err(Error::unsupported(
                    "xAI video generation does not support portable seed",
                ));
            }
            if request.fps().is_some() {
                return Err(Error::unsupported(
                    "xAI video generation does not support portable fps",
                ));
            }
            let mut native =
                XaiVideoCreateRequest::new(self.model_id().as_str(), request.prompt())?;
            if let Some(ratio) = request.aspect_ratio() {
                native = native.with_aspect_ratio(XaiVideoAspectRatio::parse(ratio)?);
            }
            if let Some(resolution) = request.resolution() {
                let resolution = match resolution.to_ascii_lowercase().as_str() {
                    "480p" => XaiVideoResolution::P480,
                    "720p" => XaiVideoResolution::P720,
                    "1080p" => XaiVideoResolution::P1080,
                    _ => {
                        return Err(Error::unsupported(
                            "xAI video resolution must be 480p, 720p, or 1080p",
                        ));
                    }
                };
                native = native.with_resolution(resolution);
            }
            if let Some(seconds) = request.duration_seconds() {
                let seconds = u8::try_from(seconds).map_err(|_| {
                    Error::invalid_input("xAI video duration must be between one and 15 seconds")
                })?;
                native = native.with_duration_seconds(seconds)?;
            }
            if let Some(image) = request.reference_image() {
                let url = portable::reference_url(image, 4_096)?;
                native = native.with_image_url(url).map_err(|source| {
                    Error::invalid_input("xAI video reference image must be an HTTPS URL")
                        .with_source(source)
                })?;
            }
            let job = self.jobs.create(native, options).await?;
            portable::status(self, job.id.as_str(), VideoJobState::Queued)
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
            let job = self
                .jobs
                .get(&XaiVideoJobId::new(id.as_str())?, options)
                .await?;
            let state = match &job {
                XaiVideoJobState::Pending { progress }
                    if progress.is_some_and(|value| value > 0.0) =>
                {
                    VideoJobState::Running
                }
                XaiVideoJobState::Pending { .. } => VideoJobState::Queued,
                XaiVideoJobState::Completed { .. } => VideoJobState::Succeeded,
                XaiVideoJobState::Failed { .. } | XaiVideoJobState::Expired => {
                    VideoJobState::Failed
                }
            };
            let mut status = portable::status(self, id.as_str(), state)?;
            match job {
                XaiVideoJobState::Pending { progress } => {
                    status.progress_percent = percent(progress)
                }
                XaiVideoJobState::Completed {
                    video,
                    progress,
                    cost_in_usd_ticks,
                } => {
                    status.progress_percent = percent(progress);
                    if let Some(cost) = cost_in_usd_ticks {
                        status
                            .provider
                            .insert("cost_in_usd_ticks".to_string(), Value::from(cost));
                    }
                    status.videos.push(portable::artifact(
                        Some(&video.url),
                        video.duration_seconds.and_then(portable::whole_seconds),
                    )?);
                }
                XaiVideoJobState::Failed { .. } => {
                    status.failure_message = Some("xAI video generation failed".to_owned())
                }
                XaiVideoJobState::Expired => {
                    status.failure_message = Some("xAI video job expired".to_owned())
                }
            }
            Ok(status)
        }
        .await
        .map_err(|error| contextualize(error, ModelOperation::GetVideoStatus, self.descriptor()))
    }
}

fn percent(progress: Option<f64>) -> Option<u8> {
    progress
        .filter(|value| *value <= 1.0)
        .map(|value| (value * 100.0).round() as u8)
}

fn create_plan(request: XaiVideoCreateRequest) -> Result<RequestPlan, Error> {
    let mut body = Map::from_iter([
        (
            "model".to_string(),
            Value::String(request.model.to_string()),
        ),
        ("prompt".to_string(), Value::String(request.prompt)),
    ]);
    if let Some(duration) = request.duration_seconds {
        body.insert("duration".to_string(), Value::from(duration));
    }
    if let Some(aspect_ratio) = request.aspect_ratio {
        body.insert(
            "aspect_ratio".to_string(),
            Value::String(aspect_ratio.as_str().to_owned()),
        );
    }
    if let Some(resolution) = request.resolution {
        body.insert(
            "resolution".to_string(),
            Value::String(
                match resolution {
                    XaiVideoResolution::P480 => "480p",
                    XaiVideoResolution::P720 => "720p",
                    XaiVideoResolution::P1080 => "1080p",
                }
                .to_string(),
            ),
        );
    }
    if let Some(image) = request.image {
        body.insert(
            "image".to_string(),
            match image {
                XaiVideoImage::Url(url) => serde_json::json!({"url":url}),
                XaiVideoImage::FileId(id) => serde_json::json!({"file_id":id.as_str()}),
            },
        );
    }
    post_json(
        CREATE_TARGET,
        RequestHeaders::new(),
        &Value::Object(body),
        ReplaySafety::Never,
    )
    .map_err(request_build_error)
}

#[derive(Debug, Deserialize)]
struct CreateResponseWire {
    request_id: String,
}

#[derive(Debug, Deserialize)]
struct StatusResponseWire {
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    video: Option<VideoWire>,
    #[serde(default)]
    usage: Option<UsageWire>,
    #[serde(default)]
    progress: Option<f64>,
    #[serde(default)]
    error: Option<ErrorWire>,
}

#[derive(Debug, Deserialize)]
struct VideoWire {
    url: String,
    #[serde(default)]
    duration: Option<f64>,
    #[serde(default)]
    respect_moderation: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct UsageWire {
    #[serde(default)]
    cost_in_usd_ticks: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ErrorWire {
    #[serde(default)]
    code: Option<String>,
}

fn decode_state(response: TransportResponse) -> Result<XaiVideoJobState, Error> {
    let body = response.body();
    if response.status() == StatusCode::ACCEPTED && body.iter().all(u8::is_ascii_whitespace) {
        return Ok(XaiVideoJobState::Pending { progress: None });
    }
    let wire: StatusResponseWire = decode_json(body, "xAI returned malformed video status JSON")?;
    if wire
        .progress
        .is_some_and(|progress| !progress.is_finite() || progress < 0.0)
    {
        return Err(Error::protocol_violation(
            "xAI video status contains invalid progress",
        ));
    }
    match wire.status.as_deref() {
        Some("pending") | None if wire.video.is_none() => Ok(XaiVideoJobState::Pending {
            progress: wire.progress,
        }),
        Some("done") | None if wire.video.is_some() => {
            let video = wire.video.expect("matched present video");
            validate_remote_url(&video.url)?;
            if video
                .duration
                .is_some_and(|duration| !duration.is_finite() || duration < 0.0)
            {
                return Err(Error::protocol_violation(
                    "xAI video status contains invalid duration",
                ));
            }
            Ok(XaiVideoJobState::Completed {
                video: XaiVideoArtifact {
                    url: video.url,
                    duration_seconds: video.duration,
                    respect_moderation: video.respect_moderation,
                },
                progress: wire.progress,
                cost_in_usd_ticks: wire.usage.and_then(|usage| usage.cost_in_usd_ticks),
            })
        }
        Some("failed") => Ok(XaiVideoJobState::Failed {
            code: wire
                .error
                .and_then(|error| error.code)
                .and_then(public_code),
        }),
        Some("expired") => Ok(XaiVideoJobState::Expired),
        _ => Err(Error::protocol_violation(
            "xAI video status contains an unknown terminal state",
        )),
    }
}

fn public_code(value: String) -> Option<String> {
    PublicDiagnosticText::new(value.clone()).ok().map(|_| value)
}

fn validate_remote_url(value: &str) -> Result<(), Error> {
    if value.len() > 4_096 || value.chars().any(char::is_control) {
        return Err(Error::new(
            ErrorKind::Protocol,
            "xAI video URL is invalid or too long",
        ));
    }
    let url = url::Url::parse(value).map_err(|source| {
        Error::new(ErrorKind::Protocol, "xAI video URL is invalid").with_source(source)
    })?;
    if !is_https_without_credentials(&url) {
        return Err(Error::protocol_violation(
            "xAI video URL must be HTTPS without embedded credentials",
        ));
    }
    Ok(())
}

fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "xAI video request violates the transport contract",
    )
    .with_source(source)
}

#[cfg(test)]
mod tests {
    use siumai_core::{ReplayDomain, ReplayDomainId};
    use siumai_transport::EndpointConfig;
    use wiremock::matchers::{body_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::xai::{XaiCredential, XaiProvider};

    #[test]
    fn create_request_debug_redacts_prompt_and_image_url() {
        let request = XaiVideoCreateRequest::new("future-video-model", "private prompt")
            .unwrap()
            .with_image_url("https://example.com/image.png?token=private-token")
            .unwrap();
        let debug = format!("{request:?}");
        assert!(debug.contains("prompt_bytes: 14"));
        assert!(!debug.contains("private prompt"));
        assert!(!debug.contains("private-token"));
    }

    #[tokio::test]
    async fn create_and_retrieve_typed_video_job() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/videos/generations"))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .and(body_json(serde_json::json!({
                "model":"grok-imagine-video-1.5",
                "prompt":"a crab walking through tokyo",
                "duration":5,
                "aspect_ratio":"4:3",
                "resolution":"1080p"
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"request_id":"video_job_1"})),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/videos/video_job_1"))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "status":"done",
                    "progress":1.0,
                    "video":{
                        "url":"https://vidgen.example.com/video.mp4",
                        "duration":5.0,
                        "respect_moderation":true
                    },
                    "usage":{"cost_in_usd_ticks":25}
            })))
            .expect(1)
            .mount(&server)
            .await;
        let provider = XaiProvider::builder(XaiCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("test-xai-video").unwrap(),
            ))
            .build()
            .unwrap();
        let request =
            XaiVideoCreateRequest::new("grok-imagine-video-1.5", "a crab walking through tokyo")
                .unwrap()
                .with_duration_seconds(5)
                .unwrap()
                .with_aspect_ratio(XaiVideoAspectRatio::Standard4By3)
                .with_resolution(XaiVideoResolution::P1080);
        let job = provider
            .video_jobs()
            .create(request, CallOptions::default())
            .await
            .unwrap();
        let state = provider
            .video_jobs()
            .get(&job.id, CallOptions::default())
            .await
            .unwrap();

        server.verify().await;
        let XaiVideoJobState::Completed { video, .. } = state else {
            panic!("expected completed video");
        };
        assert_eq!(video.duration_seconds, Some(5.0));
        assert!(!format!("{video:?}").contains("vidgen.example.com"));
    }
}
