use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use base64::Engine as _;
use bytes::Bytes;
use http::Method;
use http::header::{ACCEPT, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{
    CallOptions, Error, ErrorContext, ErrorKind, MediaData, Model, ModelDescriptor, ModelFamily,
    ModelId, ModelOperation, ProviderProvenance, ProviderScope, ResponseMetadata,
    TypedProviderOptions, VideoArtifact, VideoJobId, VideoJobState, VideoJobStatus, VideoModel,
    VideoRequest,
};
use siumai_transport::{
    ProviderTransport, ReplaySafety, RequestBody, RequestBuildError, RequestHeaders, RequestPlan,
    RequestTarget,
};

use crate::http::{response_error, response_request_id};
use crate::provider::ProviderRuntime;

/// Historical Gemini API Veo 3.1 preview ID.
pub const VEO_3_1_GENERATE_PREVIEW: &str = "veo-3.1-generate-preview";
/// Historical Gemini API low-latency Veo 3.1 preview ID.
pub const VEO_3_1_FAST_GENERATE_PREVIEW: &str = "veo-3.1-fast-generate-preview";
/// Historical Gemini API cost-efficient Veo 3.1 preview ID.
pub const VEO_3_1_LITE_GENERATE_PREVIEW: &str = "veo-3.1-lite-generate-preview";

/// Veo 3.1 shorthand for deployments that expose this identifier.
pub const VEO_3_1_GENERATE: &str = "veo-3.1-generate";
/// Stable Veo 3.1 publisher model on Vertex AI.
pub const VEO_3_1_GENERATE_001: &str = "veo-3.1-generate-001";
pub const VEO_3_0_GENERATE_001: &str = "veo-3.0-generate-001";
pub const VEO_3_0_FAST_GENERATE_001: &str = "veo-3.0-fast-generate-001";
pub const VEO_2_0_GENERATE_001: &str = "veo-2.0-generate-001";

pub(crate) const VEO_PROTOCOL_ID: &str = "gemini-veo";
pub(crate) const VEO_API_MODE_ID: &str = "predict-long-running-v1beta";

const MAX_PROMPT_BYTES: usize = 1024 * 1024;
const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const MAX_OPERATION_NAME_BYTES: usize = 4 * 1024;
const MAX_URI_BYTES: usize = 16 * 1024;
const MAX_METADATA_BYTES: usize = 64 * 1024;
const MAX_FILTER_REASONS: usize = 32;
const MAX_FILTER_REASON_BYTES: usize = 4 * 1024;

/// Inline image input accepted by the bounded Veo text/image slice.
#[derive(Clone, PartialEq, Eq)]
pub struct GeminiVeoImage {
    mime_type: String,
    bytes: Bytes,
}

impl GeminiVeoImage {
    pub fn new(mime_type: impl Into<String>, bytes: impl Into<Bytes>) -> Result<Self, Error> {
        let mime_type = mime_type.into();
        let bytes = bytes.into();
        if !valid_image_mime_type(&mime_type) || bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Gemini Veo image must contain bounded non-empty PNG, JPEG, or WebP bytes",
            ));
        }
        Ok(Self { mime_type, bytes })
    }

    pub fn mime_type(&self) -> &str {
        &self.mime_type
    }

    pub fn bytes(&self) -> &Bytes {
        &self.bytes
    }
}

impl fmt::Debug for GeminiVeoImage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiVeoImage")
            .field("mime_type", &self.mime_type)
            .field("bytes", &self.bytes.len())
            .finish()
    }
}

/// Mutually exclusive input modes supported by the initial Veo job API.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GeminiVeoSource {
    Text {
        prompt: String,
    },
    Image {
        prompt: Option<String>,
        first_frame: GeminiVeoImage,
        last_frame: Option<GeminiVeoImage>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum GeminiVeoAspectRatio {
    #[serde(rename = "16:9")]
    Landscape,
    #[serde(rename = "9:16")]
    Portrait,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum GeminiVeoResolution {
    #[serde(rename = "720p")]
    Hd720,
    #[serde(rename = "1080p")]
    Hd1080,
    #[serde(rename = "4k")]
    FourK,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GeminiVeoPersonGeneration {
    AllowAll,
    AllowAdult,
    DontAllow,
}

/// Typed Veo request configuration for the documented text/image subset.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct GeminiVeoConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    aspect_ratio: Option<GeminiVeoAspectRatio>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resolution: Option<GeminiVeoResolution>,
    #[serde(skip_serializing_if = "Option::is_none")]
    duration_seconds: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    person_generation: Option<GeminiVeoPersonGeneration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    negative_prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    enhance_prompt: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generate_audio: Option<bool>,
}

impl GeminiVeoConfig {
    pub const fn new() -> Self {
        Self {
            aspect_ratio: None,
            resolution: None,
            duration_seconds: None,
            person_generation: None,
            negative_prompt: None,
            enhance_prompt: None,
            seed: None,
            generate_audio: None,
        }
    }

    pub const fn with_aspect_ratio(mut self, aspect_ratio: GeminiVeoAspectRatio) -> Self {
        self.aspect_ratio = Some(aspect_ratio);
        self
    }

    pub const fn with_resolution(mut self, resolution: GeminiVeoResolution) -> Self {
        self.resolution = Some(resolution);
        self
    }

    pub fn with_duration_seconds(mut self, duration_seconds: u8) -> Result<Self, Error> {
        if !matches!(duration_seconds, 4 | 6 | 8) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Gemini Veo duration must be 4, 6, or 8 seconds",
            ));
        }
        self.duration_seconds = Some(duration_seconds);
        Ok(self)
    }

    pub const fn with_person_generation(
        mut self,
        person_generation: GeminiVeoPersonGeneration,
    ) -> Self {
        self.person_generation = Some(person_generation);
        self
    }

    pub fn with_negative_prompt(mut self, prompt: impl Into<String>) -> Result<Self, Error> {
        let prompt = prompt.into();
        validate_optional_prompt(&prompt)?;
        self.negative_prompt = Some(prompt);
        Ok(self)
    }

    pub const fn with_enhance_prompt(mut self, enhance_prompt: bool) -> Self {
        self.enhance_prompt = Some(enhance_prompt);
        self
    }

    pub const fn with_seed(mut self, seed: u32) -> Self {
        self.seed = Some(seed);
        self
    }

    pub const fn with_generate_audio(mut self, generate_audio: bool) -> Self {
        self.generate_audio = Some(generate_audio);
        self
    }
}

impl fmt::Debug for GeminiVeoConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiVeoConfig")
            .field("aspect_ratio", &self.aspect_ratio)
            .field("resolution", &self.resolution)
            .field("duration_seconds", &self.duration_seconds)
            .field("person_generation", &self.person_generation)
            .field("has_negative_prompt", &self.negative_prompt.is_some())
            .field("enhance_prompt", &self.enhance_prompt)
            .field("seed", &self.seed)
            .field("generate_audio", &self.generate_audio)
            .finish()
    }
}

impl TypedProviderOptions for GeminiVeoConfig {
    const NAMESPACE: &'static str = "google";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Video;
    const API_MODE: Option<&'static str> = Some(VEO_API_MODE_ID);
}

/// One typed Veo long-running request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeminiVeoRequest {
    model: ModelId,
    source: GeminiVeoSource,
    config: GeminiVeoConfig,
}

impl GeminiVeoRequest {
    pub fn text(model: ModelId, prompt: impl Into<String>) -> Result<Self, Error> {
        let prompt = prompt.into();
        validate_prompt(&prompt)?;
        Ok(Self {
            model,
            source: GeminiVeoSource::Text { prompt },
            config: GeminiVeoConfig::default(),
        })
    }

    pub fn image(
        model: ModelId,
        prompt: Option<String>,
        first_frame: GeminiVeoImage,
        last_frame: Option<GeminiVeoImage>,
    ) -> Result<Self, Error> {
        if let Some(prompt) = &prompt {
            validate_optional_prompt(prompt)?;
        }
        Ok(Self {
            model,
            source: GeminiVeoSource::Image {
                prompt,
                first_frame,
                last_frame,
            },
            config: GeminiVeoConfig::default(),
        })
    }

    pub fn with_config(mut self, config: GeminiVeoConfig) -> Result<Self, Error> {
        validate_config(has_last_frame(&self.source), &config)?;
        self.config = config;
        Ok(self)
    }

    pub fn model(&self) -> &ModelId {
        &self.model
    }

    pub fn source(&self) -> &GeminiVeoSource {
        &self.source
    }

    pub fn config(&self) -> &GeminiVeoConfig {
        &self.config
    }
}

/// Replay-bound reference to one Veo long-running operation.
#[derive(Clone, PartialEq, Eq)]
pub struct GeminiVeoOperationRef {
    name: String,
    provenance: ProviderProvenance,
}

impl GeminiVeoOperationRef {
    pub fn from_parts(
        scope: &ProviderScope,
        model: ModelId,
        name: impl Into<String>,
    ) -> Result<Self, Error> {
        let name = name.into();
        validate_operation_name(&name, &model)?;
        let provenance = ProviderProvenance::from_scope(scope, model).map_err(|source| {
            Error::new(
                ErrorKind::Configuration,
                "Gemini Veo operation provenance is invalid",
            )
            .with_source(source)
        })?;
        Ok(Self { name, provenance })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn provenance(&self) -> &ProviderProvenance {
        &self.provenance
    }
}

impl fmt::Debug for GeminiVeoOperationRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiVeoOperationRef")
            .field("name", &"[REDACTED]")
            .field("provenance", &self.provenance)
            .finish()
    }
}

/// One potentially signed generated-video URI.
#[derive(Clone, PartialEq, Eq)]
pub struct GeminiGeneratedVideoUri(String);

impl GeminiGeneratedVideoUri {
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for GeminiGeneratedVideoUri {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("GeminiGeneratedVideoUri([REDACTED])")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeminiGeneratedVideo {
    pub uri: GeminiGeneratedVideoUri,
    pub media_type: String,
}

#[derive(Clone, PartialEq, Eq)]
pub struct GeminiVeoResult {
    pub videos: Vec<GeminiGeneratedVideo>,
    pub filtered_count: Option<u32>,
    pub filtered_reasons: Vec<String>,
}

impl fmt::Debug for GeminiVeoResult {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiVeoResult")
            .field("videos", &self.videos)
            .field("filtered_count", &self.filtered_count)
            .field("filtered_reason_count", &self.filtered_reasons.len())
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeminiVeoFailure {
    pub code: Option<i32>,
    pub details_present: bool,
}

#[derive(Clone, PartialEq)]
pub struct GeminiVeoOperationMetadata {
    value: Value,
}

impl GeminiVeoOperationMetadata {
    pub fn value(&self) -> &Value {
        &self.value
    }
}

impl fmt::Debug for GeminiVeoOperationMetadata {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("GeminiVeoOperationMetadata([REDACTED])")
    }
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum GeminiVeoOperationState {
    Pending,
    Succeeded(GeminiVeoResult),
    Cancelled(GeminiVeoFailure),
    Failed(GeminiVeoFailure),
}

#[derive(Debug, Clone, PartialEq)]
pub struct GeminiVeoOperation {
    pub reference: GeminiVeoOperationRef,
    pub state: GeminiVeoOperationState,
    pub metadata: Option<GeminiVeoOperationMetadata>,
}

/// Shared Veo 3.1 submit/status handle.
#[derive(Clone)]
pub struct GeminiVeo {
    runtime: Arc<ProviderRuntime>,
}

impl GeminiVeo {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>) -> Self {
        Self { runtime }
    }

    pub async fn submit(&self, request: GeminiVeoRequest) -> Result<GeminiVeoOperation, Error> {
        self.submit_with_options(request, CallOptions::default())
            .await
    }

    pub async fn submit_with_options(
        &self,
        request: GeminiVeoRequest,
        options: CallOptions,
    ) -> Result<GeminiVeoOperation, Error> {
        reject_provider_options(&options)?;
        validate_config(has_last_frame(request.source()), request.config())?;
        let body = encode_request(&request)?;
        let target = VeoApi::Gemini.model_target(request.model(), "predictLongRunning")?;
        let wire: OperationWire = self
            .execute_json(
                Method::POST,
                target,
                RequestBody::json(&body).map_err(request_error)?,
                ReplaySafety::Never,
                options,
            )
            .await?;
        decode_operation(wire, &self.runtime.veo_scope, request.model(), None)
    }

    pub async fn get(
        &self,
        operation: &GeminiVeoOperationRef,
    ) -> Result<GeminiVeoOperation, Error> {
        self.get_with_options(operation, CallOptions::default())
            .await
    }

    pub async fn get_with_options(
        &self,
        operation: &GeminiVeoOperationRef,
        options: CallOptions,
    ) -> Result<GeminiVeoOperation, Error> {
        reject_provider_options(&options)?;
        if !operation
            .provenance()
            .matches_replay_target(&self.runtime.veo_scope)
        {
            return Err(self.contextualize(Error::new(
                ErrorKind::InvalidInput,
                "Gemini Veo operation belongs to another replay domain",
            )));
        }
        let (method, target, body) =
            VeoApi::Gemini.status_request(operation.provenance().model(), operation.name())?;
        let wire: OperationWire = self
            .execute_json(
                method,
                target,
                body,
                ReplaySafety::SemanticallyIdempotent,
                options,
            )
            .await?;
        decode_operation(
            wire,
            &self.runtime.veo_scope,
            operation.provenance().model(),
            Some(operation.name()),
        )
    }

    async fn execute_json(
        &self,
        method: Method,
        target: RequestTarget,
        body: RequestBody,
        replay_safety: ReplaySafety,
        options: CallOptions,
    ) -> Result<OperationWire, Error> {
        execute_operation(
            &self.runtime.transport,
            method,
            target,
            body,
            replay_safety,
            options,
        )
        .await
        .map(|(wire, _)| wire)
        .map_err(|error| self.contextualize(error))
    }

    fn contextualize(&self, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: None,
            provider: Some(self.runtime.veo_scope.provider_id().clone()),
            route: None,
            model: None,
        })
    }
}

impl fmt::Debug for GeminiVeo {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiVeo")
            .field("runtime", &"shared")
            .finish()
    }
}

/// A Veo model supporting asynchronous video submission and status checks.
///
/// Use the job ID with a model handle configured for the same endpoint and model.
/// Returned video URLs are provider resources and are exposed without adding credentials.
#[derive(Debug, Clone)]
pub struct GeminiVideoModel {
    transport: ProviderTransport,
    descriptor: ModelDescriptor,
    api: VeoApi,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum VeoApi {
    Gemini,
    #[cfg(feature = "vertex")]
    Vertex,
}

#[cfg(feature = "vertex")]
pub(crate) const VERTEX_VEO_API_MODE_ID: &str = "veo-predict-long-running-v1";

/// Typed Vertex Veo request options for [`GeminiVideoModel`].
#[cfg(feature = "vertex")]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct VertexVeoOptions(pub GeminiVeoConfig);

#[cfg(feature = "vertex")]
impl TypedProviderOptions for VertexVeoOptions {
    const NAMESPACE: &'static str = crate::vertex::VERTEX_GEMINI_PROVIDER_ID;
    const MODEL_FAMILY: ModelFamily = ModelFamily::Video;
    const API_MODE: Option<&'static str> = Some(VERTEX_VEO_API_MODE_ID);
}

impl VeoApi {
    fn model_target(self, model: &ModelId, action: &str) -> Result<RequestTarget, Error> {
        let prefix = match self {
            Self::Gemini => "v1beta/",
            #[cfg(feature = "vertex")]
            Self::Vertex => "",
        };
        RequestTarget::new(format!(
            "{prefix}models/{}:{action}",
            urlencoding::encode(model.as_str())
        ))
        .map_err(request_error)
    }

    fn status_request(
        self,
        model: &ModelId,
        name: &str,
    ) -> Result<(Method, RequestTarget, RequestBody), Error> {
        self.validate_operation_name(name, model)
            .map_err(|_| Error::invalid_input("Veo job ID does not match the configured model"))?;
        match self {
            Self::Gemini => Ok((
                Method::GET,
                RequestTarget::new(format!("v1beta/{name}")).map_err(request_error)?,
                RequestBody::Empty,
            )),
            #[cfg(feature = "vertex")]
            Self::Vertex => Ok((
                Method::POST,
                self.model_target(model, "fetchPredictOperation")?,
                RequestBody::json(&serde_json::json!({"operationName": name}))
                    .map_err(request_error)?,
            )),
        }
    }

    fn validate_operation_name(self, name: &str, model: &ModelId) -> Result<(), Error> {
        match self {
            Self::Gemini => validate_operation_name(name, model),
            #[cfg(feature = "vertex")]
            Self::Vertex => {
                let invalid =
                    || Error::protocol_violation("Vertex Veo returned an invalid operation name");
                let (publisher, resource) =
                    name.split_once("/publishers/google/").ok_or_else(invalid)?;
                let segments: Vec<_> = publisher.split('/').collect();
                if !matches!(segments.as_slice(), ["projects", project, "locations", location]
                    if !project.is_empty() && !location.is_empty())
                {
                    return Err(invalid());
                }
                validate_operation_name(resource, model)?;
                validate_operation_path(name)
            }
        }
    }
}

impl GeminiVideoModel {
    pub(crate) fn new(
        transport: ProviderTransport,
        descriptor: ModelDescriptor,
        api: VeoApi,
    ) -> Self {
        Self {
            transport,
            descriptor,
            api,
        }
    }

    fn config(&self, options: &CallOptions) -> Result<GeminiVeoConfig, Error> {
        let selection = options.provider_options_for(self).map_err(|source| {
            Error::invalid_input("Veo options do not match the selected model").with_source(source)
        })?;
        if selection.raw_override().is_some() {
            return Err(Error::invalid_input("Veo accepts typed provider options"));
        }
        let mut config = serde_json::Map::new();
        for entry in selection.typed() {
            config.extend(entry.value().clone());
        }
        serde_json::from_value(Value::Object(config)).map_err(|_| {
            Error::invalid_input("Veo options do not match the video parameters schema")
        })
    }

    fn contextualize(&self, operation: ModelOperation, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: Some(operation),
            provider: Some(self.provider_id().clone()),
            route: None,
            model: Some(self.model_id().clone()),
        })
    }

    fn status(
        &self,
        wire: OperationWire,
        request_id: Option<String>,
        expected_name: Option<&str>,
    ) -> Result<VideoJobStatus, Error> {
        check_operation_name(&wire, expected_name)?;
        self.api
            .validate_operation_name(&wire.name, self.model_id())?;
        let id = VideoJobId::new(wire.name.clone())?;
        let mut provider = BTreeMap::new();
        let (state, videos, failure_message) = match wire.decode_state(self.api)? {
            DecodedVeoState::Pending => (VideoJobState::Running, Vec::new(), None),
            DecodedVeoState::Succeeded(result) => {
                if let Some(count) = result.filtered_count {
                    provider.insert("google.rai_media_filtered_count".to_string(), count.into());
                }
                (VideoJobState::Succeeded, result.videos, None)
            }
            DecodedVeoState::Cancelled(failure) => {
                if let Some(code) = failure.code {
                    provider.insert("google.video_error_code".to_string(), code.into());
                }
                (
                    VideoJobState::Cancelled,
                    Vec::new(),
                    Some("Veo video generation was cancelled".to_string()),
                )
            }
            DecodedVeoState::Failed(failure) => {
                if let Some(code) = failure.code {
                    provider.insert("google.video_error_code".to_string(), code.into());
                }
                (
                    VideoJobState::Failed,
                    Vec::new(),
                    Some("Veo video generation failed".to_string()),
                )
            }
        };
        Ok(VideoJobStatus {
            metadata: ResponseMetadata {
                response_id: Some(id.as_str().to_owned()),
                request_id,
                model: Some(self.model_id().clone()),
            },
            id,
            state,
            progress_percent: None,
            videos,
            failure_message,
            usage: Default::default(),
            warnings: Vec::new(),
            provider,
        })
    }
}

impl Model for GeminiVideoModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl VideoModel for GeminiVideoModel {
    async fn submit_video(
        &self,
        request: VideoRequest,
        options: CallOptions,
    ) -> Result<VideoJobStatus, Error> {
        let context = |error| self.contextualize(ModelOperation::SubmitVideo, error);
        let config = self.config(&options).map_err(context)?;
        let body = encode_video_request(&request, config).map_err(context)?;
        let target = self
            .api
            .model_target(self.model_id(), "predictLongRunning")
            .map_err(context)?;
        let (wire, request_id) = execute_operation(
            &self.transport,
            Method::POST,
            target,
            RequestBody::json(&body)
                .map_err(request_error)
                .map_err(context)?,
            ReplaySafety::Never,
            options,
        )
        .await
        .map_err(context)?;
        self.status(wire, request_id, None).map_err(context)
    }

    async fn video_status(
        &self,
        job_id: &VideoJobId,
        options: CallOptions,
    ) -> Result<VideoJobStatus, Error> {
        let context = |error| self.contextualize(ModelOperation::GetVideoStatus, error);
        reject_provider_options(&options).map_err(context)?;
        let (method, target, body) = self
            .api
            .status_request(self.model_id(), job_id.as_str())
            .map_err(context)?;
        let (wire, request_id) = execute_operation(
            &self.transport,
            method,
            target,
            body,
            ReplaySafety::SemanticallyIdempotent,
            options,
        )
        .await
        .map_err(context)?;
        self.status(wire, request_id, Some(job_id.as_str()))
            .map_err(context)
    }
}

async fn execute_operation(
    transport: &ProviderTransport,
    method: Method,
    target: RequestTarget,
    body: RequestBody,
    replay_safety: ReplaySafety,
    options: CallOptions,
) -> Result<(OperationWire, Option<String>), Error> {
    let headers = RequestHeaders::new()
        .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
        .map_err(request_error)?;
    let plan = RequestPlan::new(method, target)
        .with_headers(headers)
        .with_body(body)
        .with_replay_safety(replay_safety)
        .map_err(request_error)?;
    let response = transport.execute(plan, options).await?;
    if !response.status().is_success() {
        return Err(response_error(
            response,
            "Google rejected the Veo job request",
        ));
    }
    let (_, headers, body) = response.into_parts();
    let wire = serde_json::from_slice(&body).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "Google returned malformed Veo job JSON",
        )
        .with_source(source)
    })?;
    Ok((wire, response_request_id(&headers)))
}

fn encode_video_request(
    request: &VideoRequest,
    mut config: GeminiVeoConfig,
) -> Result<Value, Error> {
    validate_prompt(request.prompt())?;
    if let Some(ratio) = request.aspect_ratio() {
        let ratio = match ratio {
            "16:9" => GeminiVeoAspectRatio::Landscape,
            "9:16" => GeminiVeoAspectRatio::Portrait,
            _ => {
                return Err(Error::invalid_input(
                    "Veo aspect ratio must be 16:9 or 9:16",
                ));
            }
        };
        if config.aspect_ratio.is_some_and(|value| value != ratio) {
            return Err(Error::invalid_input(
                "Veo aspect ratio conflicts with the video request",
            ));
        }
        config.aspect_ratio = Some(ratio);
    }
    if let Some(seconds) = request.duration_seconds() {
        let seconds = u8::try_from(seconds)
            .map_err(|_| Error::invalid_input("Veo duration is outside the supported range"))?;
        if config
            .duration_seconds
            .is_some_and(|value| value != seconds)
        {
            return Err(Error::invalid_input(
                "Veo duration conflicts with the video request",
            ));
        }
        config.duration_seconds = Some(seconds);
    }
    if let Some(resolution) = request.resolution() {
        let resolution = match resolution.to_ascii_lowercase().as_str() {
            "720p" => GeminiVeoResolution::Hd720,
            "1080p" => GeminiVeoResolution::Hd1080,
            "4k" => GeminiVeoResolution::FourK,
            _ => {
                return Err(Error::invalid_input(
                    "Veo resolution must be 720p, 1080p, or 4k",
                ));
            }
        };
        if config.resolution.is_some_and(|value| value != resolution) {
            return Err(Error::invalid_input(
                "Veo resolution conflicts with the video request",
            ));
        }
        config.resolution = Some(resolution);
    }
    if let Some(seed) = request.seed() {
        let seed = u32::try_from(seed)
            .map_err(|_| Error::invalid_input("Veo seed is outside the supported 32-bit range"))?;
        if config.seed.is_some_and(|value| value != seed) {
            return Err(Error::invalid_input(
                "Veo seed conflicts with the video request",
            ));
        }
        config.seed = Some(seed);
    }
    if request.fps().is_some() {
        return Err(Error::unsupported(
            "Veo does not expose a configurable frame-rate control",
        ));
    }
    validate_config(false, &config)?;
    let mut instance =
        serde_json::Map::from_iter([("prompt".to_string(), request.prompt().into())]);
    if let Some(image) = request.reference_image() {
        let encoded = match &image.data {
            MediaData::Bytes(bytes) => {
                encode_image(&GeminiVeoImage::new(&image.media_type, bytes.clone())?)
            }
            MediaData::Url(uri)
                if valid_image_mime_type(&image.media_type) && valid_gcs_uri(uri) =>
            {
                serde_json::json!({"mimeType": image.media_type, "gcsUri": uri})
            }
            _ => {
                return Err(Error::invalid_input(
                    "Veo reference image requires inline image bytes or a Cloud Storage URI",
                ));
            }
        };
        instance.insert("image".to_string(), encoded);
    }
    encode_instances(instance, &config)
}

fn valid_gcs_uri(uri: &str) -> bool {
    uri.len() <= MAX_URI_BYTES
        && !uri.chars().any(|c| c.is_control() || c.is_whitespace())
        && !uri.contains(['?', '#', '\\'])
        && uri
            .strip_prefix("gs://")
            .and_then(|path| path.split_once('/'))
            .is_some_and(|(bucket, object)| !bucket.is_empty() && !object.is_empty())
}

fn encode_request(request: &GeminiVeoRequest) -> Result<Value, Error> {
    let mut instance = serde_json::Map::new();
    match request.source() {
        GeminiVeoSource::Text { prompt } => {
            instance.insert("prompt".to_string(), Value::String(prompt.clone()));
        }
        GeminiVeoSource::Image {
            prompt,
            first_frame,
            last_frame,
        } => {
            if let Some(prompt) = prompt {
                instance.insert("prompt".to_string(), Value::String(prompt.clone()));
            }
            instance.insert("image".to_string(), encode_image(first_frame));
            if let Some(last_frame) = last_frame {
                instance.insert("lastFrame".to_string(), encode_image(last_frame));
            }
        }
    }

    encode_instances(instance, request.config())
}

fn encode_instances(
    instance: serde_json::Map<String, Value>,
    config: &GeminiVeoConfig,
) -> Result<Value, Error> {
    let parameters = serde_json::to_value(config).map_err(|source| {
        Error::invalid_input("Gemini Veo parameters could not be encoded").with_source(source)
    })?;
    Ok(serde_json::json!({"instances": [instance], "parameters": parameters}))
}

fn valid_image_mime_type(mime_type: &str) -> bool {
    matches!(
        mime_type.to_ascii_lowercase().as_str(),
        "image/png" | "image/jpeg" | "image/webp"
    )
}

fn encode_image(image: &GeminiVeoImage) -> Value {
    serde_json::json!({
        "mimeType": image.mime_type(),
        "bytesBase64Encoded": base64::engine::general_purpose::STANDARD.encode(image.bytes())
    })
}

fn decode_operation(
    mut wire: OperationWire,
    scope: &ProviderScope,
    model: &ModelId,
    expected_name: Option<&str>,
) -> Result<GeminiVeoOperation, Error> {
    check_operation_name(&wire, expected_name)?;
    let reference = GeminiVeoOperationRef::from_parts(scope, model.clone(), wire.name.clone())?;
    let metadata = wire
        .metadata
        .take()
        .map(|value| {
            let size = serde_json::to_vec(&value)
                .map_err(|source| {
                    Error::protocol_violation("Gemini Veo metadata could not be measured")
                        .with_source(source)
                })?
                .len();
            if size > MAX_METADATA_BYTES {
                return Err(Error::new(
                    ErrorKind::ResponseLimit,
                    "Gemini Veo operation metadata exceeded the response limit",
                ));
            }
            Ok(GeminiVeoOperationMetadata { value })
        })
        .transpose()?;

    let state = match wire.decode_state(VeoApi::Gemini)? {
        DecodedVeoState::Pending => GeminiVeoOperationState::Pending,
        DecodedVeoState::Cancelled(failure) => GeminiVeoOperationState::Cancelled(failure),
        DecodedVeoState::Failed(failure) => GeminiVeoOperationState::Failed(failure),
        DecodedVeoState::Succeeded(result) => {
            let videos = result
                .videos
                .into_iter()
                .map(|video| {
                    let MediaData::Url(uri) = video.data else {
                        return Err(Error::unsupported(
                            "use GeminiVideoModel to retrieve inline Veo video bytes",
                        ));
                    };
                    Ok(GeminiGeneratedVideo {
                        uri: GeminiGeneratedVideoUri(uri),
                        media_type: video.media_type,
                    })
                })
                .collect::<Result<_, Error>>()?;
            GeminiVeoOperationState::Succeeded(GeminiVeoResult {
                videos,
                filtered_count: result.filtered_count,
                filtered_reasons: result.filtered_reasons,
            })
        }
    };
    Ok(GeminiVeoOperation {
        reference,
        state,
        metadata,
    })
}

fn check_operation_name(wire: &OperationWire, expected_name: Option<&str>) -> Result<(), Error> {
    if expected_name.is_some_and(|expected| expected != wire.name) {
        return Err(Error::protocol_violation(
            "Veo returned a different operation name",
        ));
    }
    Ok(())
}

enum DecodedVeoState {
    Pending,
    Succeeded(DecodedVeoResult),
    Cancelled(GeminiVeoFailure),
    Failed(GeminiVeoFailure),
}

struct DecodedVeoResult {
    videos: Vec<VideoArtifact>,
    filtered_count: Option<u32>,
    filtered_reasons: Vec<String>,
}

impl OperationWire {
    fn decode_state(self, api: VeoApi) -> Result<DecodedVeoState, Error> {
        match (self.done.unwrap_or(false), self.response, self.error) {
            (false, None, None) => Ok(DecodedVeoState::Pending),
            (true, Some(response), None) => {
                Ok(DecodedVeoState::Succeeded(response.decode_result(api)?))
            }
            (true, None, Some(error)) => {
                let failure = GeminiVeoFailure {
                    code: error.code,
                    details_present: error.details.is_some_and(|details| !details.is_empty()),
                };
                if failure.code == Some(1) {
                    Ok(DecodedVeoState::Cancelled(failure))
                } else {
                    Ok(DecodedVeoState::Failed(failure))
                }
            }
            _ => Err(Error::protocol_violation(
                "Veo operation status contradicts its terminal payload",
            )),
        }
    }
}

impl OperationResponseWire {
    fn decode_result(self, api: VeoApi) -> Result<DecodedVeoResult, Error> {
        let (videos, filtered_count, filtered_reasons) = match api {
            VeoApi::Gemini => {
                let response = self.generate_video_response.ok_or_else(|| {
                    Error::protocol_violation("Gemini Veo operation omitted generateVideoResponse")
                })?;
                let videos = response
                    .generated_samples
                    .into_iter()
                    .map(|sample| {
                        sample.video.ok_or_else(|| {
                            Error::protocol_violation("Gemini Veo sample omitted video")
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                (
                    videos,
                    response.rai_media_filtered_count,
                    response.rai_media_filtered_reasons,
                )
            }
            #[cfg(feature = "vertex")]
            VeoApi::Vertex => (
                self.videos,
                self.rai_media_filtered_count,
                self.rai_media_filtered_reasons,
            ),
        };
        if filtered_reasons.len() > MAX_FILTER_REASONS
            || filtered_reasons.iter().any(|reason| {
                reason.is_empty()
                    || reason.len() > MAX_FILTER_REASON_BYTES
                    || reason.chars().any(char::is_control)
            })
        {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Veo filter diagnostics exceeded the response limit",
            ));
        }
        if videos.is_empty() && filtered_count.unwrap_or(0) == 0 {
            return Err(Error::protocol_violation(
                "Veo succeeded without video or a filtering outcome",
            ));
        }
        if videos.len() > 16 {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Veo returned too many videos",
            ));
        }
        Ok(DecodedVeoResult {
            videos: videos
                .into_iter()
                .map(GeneratedVideoWire::decode)
                .collect::<Result<_, _>>()?,
            filtered_count,
            filtered_reasons,
        })
    }
}

impl GeneratedVideoWire {
    fn decode(self) -> Result<VideoArtifact, Error> {
        let data = match (self.video_bytes, self.uri.or(self.gcs_uri)) {
            (Some(encoded), _) => {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(encoded)
                    .map_err(|_| {
                        Error::protocol_violation("Veo generated video contains invalid base64")
                    })?;
                if bytes.is_empty() {
                    return Err(Error::protocol_violation(
                        "Veo generated video contains empty bytes",
                    ));
                }
                MediaData::Bytes(bytes.into())
            }
            (None, Some(uri))
                if !uri.trim().is_empty()
                    && uri.len() <= MAX_URI_BYTES
                    && !uri.chars().any(char::is_control) =>
            {
                MediaData::Url(uri)
            }
            _ => {
                return Err(Error::protocol_violation(
                    "Veo generated video omitted usable bytes or URI",
                ));
            }
        };
        let media_type = self
            .mime_type
            .or(self.encoding)
            .unwrap_or_else(|| "video/mp4".to_string());
        if !media_type.to_ascii_lowercase().starts_with("video/")
            || media_type.len() > 256
            || media_type.chars().any(char::is_control)
        {
            return Err(Error::protocol_violation(
                "Veo generated video encoding is invalid",
            ));
        }
        Ok(VideoArtifact {
            media_type,
            data,
            duration_seconds: self.duration_seconds,
        })
    }
}

fn has_last_frame(source: &GeminiVeoSource) -> bool {
    matches!(
        source,
        GeminiVeoSource::Image {
            last_frame: Some(_),
            ..
        }
    )
}

fn validate_config(last_frame: bool, config: &GeminiVeoConfig) -> Result<(), Error> {
    if config
        .duration_seconds
        .is_some_and(|duration| !matches!(duration, 4 | 6 | 8))
    {
        return Err(Error::invalid_input(
            "Veo duration must be 4, 6, or 8 seconds",
        ));
    }
    if let Some(prompt) = &config.negative_prompt {
        validate_prompt(prompt)?;
    }
    if matches!(
        config.resolution,
        Some(GeminiVeoResolution::Hd1080 | GeminiVeoResolution::FourK)
    ) && config
        .duration_seconds
        .is_some_and(|duration| duration != 8)
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Gemini Veo 1080p and 4K output requires an 8-second duration",
        ));
    }
    if last_frame
        && config
            .duration_seconds
            .is_some_and(|duration| duration != 8)
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Gemini Veo frame interpolation requires an 8-second duration",
        ));
    }
    Ok(())
}

fn validate_prompt(prompt: &str) -> Result<(), Error> {
    if prompt.trim().is_empty()
        || prompt.len() > MAX_PROMPT_BYTES
        || prompt.chars().any(|character| character == '\0')
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Gemini Veo prompt is invalid",
        ));
    }
    Ok(())
}

fn validate_optional_prompt(prompt: &str) -> Result<(), Error> {
    validate_prompt(prompt)
}

fn validate_operation_path(name: &str) -> Result<(), Error> {
    if name.is_empty()
        || name.len() > MAX_OPERATION_NAME_BYTES
        || name.chars().any(|c| c.is_control() || c.is_whitespace())
        || name.contains('?')
        || RequestTarget::new(name).is_err()
    {
        return Err(Error::protocol_violation(
            "Gemini Veo returned an invalid operation name",
        ));
    }
    Ok(())
}

fn validate_operation_name(name: &str, model: &ModelId) -> Result<(), Error> {
    validate_operation_path(name)?;
    let expected_prefix = format!("models/{}/operations/", model.as_str());
    let Some(operation_id) = name.strip_prefix(&expected_prefix) else {
        return Err(Error::protocol_violation(
            "Gemini Veo operation does not match the requested model",
        ));
    };
    if operation_id.is_empty() || operation_id.contains(['/', '?', '#']) {
        return Err(Error::protocol_violation(
            "Gemini Veo returned an invalid operation identifier",
        ));
    }
    Ok(())
}

fn reject_provider_options(options: &CallOptions) -> Result<(), Error> {
    if options.has_provider_options() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "provider options belong on a modeled Veo submission or GeminiVeoRequest",
        ));
    }
    Ok(())
}

fn request_error(source: RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Gemini Veo request violates the transport contract",
    )
    .with_source(source)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct OperationWire {
    name: String,
    #[serde(default)]
    metadata: Option<Value>,
    #[serde(default)]
    done: Option<bool>,
    #[serde(default)]
    error: Option<OperationErrorWire>,
    #[serde(default)]
    response: Option<OperationResponseWire>,
}

#[derive(Deserialize)]
struct OperationErrorWire {
    #[serde(default)]
    code: Option<i32>,
    #[serde(default)]
    details: Option<Vec<Value>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct OperationResponseWire {
    #[serde(default)]
    generate_video_response: Option<GenerateVideoResponseWire>,
    #[cfg(feature = "vertex")]
    #[serde(default)]
    videos: Vec<GeneratedVideoWire>,
    #[cfg(feature = "vertex")]
    #[serde(default)]
    rai_media_filtered_count: Option<u32>,
    #[cfg(feature = "vertex")]
    #[serde(default)]
    rai_media_filtered_reasons: Vec<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GenerateVideoResponseWire {
    #[serde(default)]
    generated_samples: Vec<GeneratedSampleWire>,
    #[serde(default)]
    rai_media_filtered_count: Option<u32>,
    #[serde(default)]
    rai_media_filtered_reasons: Vec<String>,
}

#[derive(Deserialize)]
struct GeneratedSampleWire {
    #[serde(default)]
    video: Option<GeneratedVideoWire>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeneratedVideoWire {
    #[serde(default)]
    gcs_uri: Option<String>,
    #[serde(default, rename = "bytesBase64Encoded", alias = "videoBytes")]
    video_bytes: Option<String>,
    #[serde(default)]
    mime_type: Option<String>,
    #[serde(default)]
    duration_seconds: Option<u32>,
    #[serde(default)]
    uri: Option<String>,
    #[serde(default)]
    encoding: Option<String>,
}

#[cfg(test)]
mod tests {
    use crate::request_target;
    use serde_json::json;
    use siumai_core::{
        ApiModeId, PlatformId, ProtocolId, ProviderId, ReplayDomain, ReplayDomainId,
    };
    use siumai_transport::EndpointConfig;
    use wiremock::matchers::{body_json, body_string_contains, header, method};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::{GeminiCredential, GeminiProvider};

    fn provider(base_url: String) -> GeminiProvider {
        GeminiProvider::builder(GeminiCredential::api_key("test-key"))
            .with_endpoint(EndpointConfig::local_explicit(base_url).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("gemini-veo-test").unwrap(),
            ))
            .build()
            .unwrap()
    }

    fn scope() -> ProviderScope {
        ProviderScope::new(ProviderId::new("google").unwrap())
            .with_platform(PlatformId::new("gemini-api").unwrap())
            .with_protocol(ProtocolId::new(VEO_PROTOCOL_ID).unwrap())
            .with_api_mode(ApiModeId::new(VEO_API_MODE_ID).unwrap())
            .with_replay_domain(ReplayDomain::official(
                ReplayDomainId::new("google-gemini-api").unwrap(),
            ))
    }

    #[test]
    fn text_request_has_one_typed_instance() {
        let request = GeminiVeoRequest::text(
            ModelId::new(VEO_3_1_GENERATE_PREVIEW).unwrap(),
            "A paper boat on a river",
        )
        .unwrap()
        .with_config(
            GeminiVeoConfig::new()
                .with_aspect_ratio(GeminiVeoAspectRatio::Landscape)
                .with_resolution(GeminiVeoResolution::Hd1080)
                .with_duration_seconds(8)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            encode_request(&request).unwrap(),
            json!({
                "instances": [{"prompt": "A paper boat on a river"}],
                "parameters": {
                    "aspectRatio": "16:9",
                    "resolution": "1080p",
                    "durationSeconds": 8
                }
            })
        );
    }

    #[test]
    fn structural_duration_and_frame_relationships_fail_closed() {
        assert!(GeminiVeoConfig::new().with_duration_seconds(5).is_err());

        let duration_error = GeminiVeoRequest::text(
            ModelId::new("private-veo-next").expect("future model ID"),
            "A paper boat",
        )
        .expect("Veo request")
        .with_config(
            GeminiVeoConfig::new()
                .with_resolution(GeminiVeoResolution::FourK)
                .with_duration_seconds(6)
                .expect("supported duration value"),
        )
        .unwrap_err();
        assert_eq!(duration_error.kind(), ErrorKind::InvalidInput);

        let first_frame = GeminiVeoImage::new("image/png", vec![1_u8]).expect("first frame");
        let last_frame = GeminiVeoImage::new("image/png", vec![2_u8]).expect("last frame");
        let interpolation_error = GeminiVeoRequest::image(
            ModelId::new("private-veo-next").expect("future model ID"),
            None,
            first_frame,
            Some(last_frame),
        )
        .expect("Veo image request")
        .with_config(
            GeminiVeoConfig::new()
                .with_duration_seconds(6)
                .expect("supported duration value"),
        )
        .unwrap_err();
        assert_eq!(interpolation_error.kind(), ErrorKind::InvalidInput);
    }

    #[tokio::test]
    async fn known_and_future_model_configs_reach_the_exact_veo_wire() {
        const FUTURE_MODEL: &str = "private-veo-next";

        let server = MockServer::start().await;
        let known_operation = format!("models/{VEO_3_1_LITE_GENERATE_PREVIEW}/operations/known-op");
        Mock::given(method("POST"))
            .and(request_target(
                "/v1beta/models/veo-3.1-lite-generate-preview:predictLongRunning",
            ))
            .and(body_json(json!({
                "instances": [{"prompt": "A paper boat"}],
                "parameters": {
                    "aspectRatio": "9:16",
                    "resolution": "4k",
                    "durationSeconds": 8
                }
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(json!({"name": known_operation, "done": false}).to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        let future_operation = format!("models/{FUTURE_MODEL}/operations/future-op");
        Mock::given(method("POST"))
            .and(request_target(
                "/v1beta/models/private-veo-next:predictLongRunning",
            ))
            .and(body_json(json!({
                "instances": [{"prompt": "A paper boat"}],
                "parameters": {
                    "resolution": "1080p",
                    "durationSeconds": 8,
                    "enhancePrompt": true
                }
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(json!({"name": future_operation, "done": false}).to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        let veo = provider(server.uri()).veo();

        let known_request = GeminiVeoRequest::text(
            ModelId::new(VEO_3_1_LITE_GENERATE_PREVIEW).expect("known model ID"),
            "A paper boat",
        )
        .expect("known-model request")
        .with_config(
            GeminiVeoConfig::new()
                .with_aspect_ratio(GeminiVeoAspectRatio::Portrait)
                .with_resolution(GeminiVeoResolution::FourK)
                .with_duration_seconds(8)
                .expect("supported duration"),
        )
        .expect("known-model config");
        let known_result = veo.submit(known_request).await.expect("known-model submit");
        assert!(matches!(
            known_result.state,
            GeminiVeoOperationState::Pending
        ));

        let future_request = GeminiVeoRequest::text(
            ModelId::new(FUTURE_MODEL).expect("future model ID"),
            "A paper boat",
        )
        .expect("future-model request")
        .with_config(
            GeminiVeoConfig::new()
                .with_resolution(GeminiVeoResolution::Hd1080)
                .with_duration_seconds(8)
                .expect("supported duration")
                .with_enhance_prompt(true),
        )
        .expect("future-model config");
        let future_result = veo
            .submit(future_request)
            .await
            .expect("future-model submit");
        assert!(matches!(
            future_result.state,
            GeminiVeoOperationState::Pending
        ));

        server.verify().await;
    }

    #[test]
    fn operation_states_preserve_success_filtering_and_failure() {
        let model = ModelId::new(VEO_3_1_GENERATE_PREVIEW).unwrap();
        let name = format!("models/{}/operations/op-1", model.as_str());
        let success = serde_json::from_value::<OperationWire>(json!({
            "name": name.clone(),
            "done": true,
            "response": {
                "generateVideoResponse": {
                    "generatedSamples": [{
                        "video": {"uri": "https://example.invalid/video?secret=sentinel", "encoding": "video/mp4"}
                    }]
                }
            }
        }))
        .unwrap();
        let success = decode_operation(success, &scope(), &model, None).unwrap();
        let GeminiVeoOperationState::Succeeded(result) = success.state else {
            panic!("expected success");
        };
        assert_eq!(result.videos.len(), 1);
        assert!(!format!("{result:?}").contains("secret=sentinel"));

        let filtered = serde_json::from_value::<OperationWire>(json!({
            "name": name.clone(),
            "done": true,
            "response": {
                "generateVideoResponse": {
                    "generatedSamples": [],
                    "raiMediaFilteredCount": 1,
                    "raiMediaFilteredReasons": ["safety"]
                }
            }
        }))
        .unwrap();
        let filtered = decode_operation(filtered, &scope(), &model, None).unwrap();
        assert!(matches!(
            filtered.state,
            GeminiVeoOperationState::Succeeded(_)
        ));

        let failed = serde_json::from_value::<OperationWire>(json!({
            "name": name,
            "done": true,
            "error": {"code": 8, "message": "sentinel", "details": [{"secret": "sentinel"}]}
        }))
        .unwrap();
        let failed = decode_operation(failed, &scope(), &model, None).unwrap();
        assert!(!format!("{failed:?}").contains("sentinel"));
    }

    #[test]
    fn operation_terminal_invariants_fail_closed() {
        let model = ModelId::new(VEO_3_1_GENERATE_PREVIEW).unwrap();
        let name = format!("models/{}/operations/op-1", model.as_str());
        for value in [
            json!({"name": name.clone(), "done": true}),
            json!({
                "name": name.clone(),
                "done": true,
                "response": {},
                "error": {"code": 13}
            }),
            json!({"name": name, "done": false, "response": {}}),
        ] {
            let wire = serde_json::from_value::<OperationWire>(value).unwrap();
            assert!(decode_operation(wire, &scope(), &model, None).is_err());
        }
    }

    #[tokio::test]
    async fn registered_veo_returns_running_then_uri_and_inline_video_artifacts() {
        use siumai_core::{ImageEditInput, UsageValue};

        let server = MockServer::start().await;
        let model_id = ModelId::new("private-veo-model").unwrap();
        let name = "models/private-veo-model/operations/video-1";
        Mock::given(method("POST"))
            .and(request_target("/v1beta/models/private-veo-model:predictLongRunning"))
            .and(body_json(json!({
                "instances": [{"prompt": "A paper boat", "image": {"mimeType": "image/png", "bytesBase64Encoded": "AQID"}}],
                "parameters": {"aspectRatio": "16:9", "durationSeconds": 8, "resolution": "1080p",
                    "personGeneration": "allow_adult", "negativePrompt": "blur", "seed": 42, "generateAudio": true}
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_bytes(json!({"name": name, "done": false}).to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target(format!("/v1beta/{name}")))
            .respond_with(
                ResponseTemplate::new(200).set_body_bytes(
                    json!({"name": name, "done": true, "response": {
                        "generateVideoResponse": {"generatedSamples": [
                            {"video": {"uri": "https://example.invalid/video?signature=fixture"}},
                            {"video": {"bytesBase64Encoded": "AQID", "mimeType": "video/mp4"}}
                        ]}
                    }})
                    .to_string(),
                ),
            )
            .expect(1)
            .mount(&server)
            .await;
        let provider = provider(server.uri());
        let model = provider
            .registration()
            .video_model(model_id.clone())
            .unwrap();
        assert_eq!(
            provider.video_model(model_id).unwrap().descriptor(),
            model.descriptor()
        );
        let config = GeminiVeoConfig::new()
            .with_resolution(GeminiVeoResolution::Hd1080)
            .with_person_generation(GeminiVeoPersonGeneration::AllowAdult)
            .with_negative_prompt("blur")
            .unwrap()
            .with_seed(42)
            .with_generate_audio(true);
        let call = CallOptions::default()
            .with_provider_options_for(model.as_ref(), &config)
            .unwrap();
        let request = VideoRequest::new("A paper boat")
            .unwrap()
            .with_aspect_ratio("16:9")
            .unwrap()
            .with_duration_seconds(8)
            .unwrap()
            .with_reference_image(
                ImageEditInput::from_bytes("image/png", vec![1_u8, 2, 3]).unwrap(),
            );
        let running = model.submit_video(request, call).await.unwrap();
        assert_eq!(running.id.as_str(), name);
        assert_eq!(running.state, VideoJobState::Running);
        assert_eq!(running.usage.output_tokens, UsageValue::Unknown);
        let status = model
            .video_status(&running.id, CallOptions::default())
            .await
            .unwrap();
        assert_eq!(status.state, VideoJobState::Succeeded);
        assert_eq!(status.videos.len(), 2);
        assert_eq!(status.videos[0].media_type, "video/mp4");
        assert!(matches!(status.videos[0].data, MediaData::Url(_)));
        assert_eq!(
            status.videos[1].data,
            MediaData::Bytes(Bytes::from_static(&[1, 2, 3]))
        );
        assert!(!format!("{status:?}").contains("signature=fixture"));
        server.verify().await;
    }

    #[tokio::test]
    async fn veo_done_with_error_returns_sanitized_failed_state() {
        let server = MockServer::start().await;
        let name = "models/private-veo-model/operations/failure";
        Mock::given(method("POST"))
            .and(request_target(
                "/v1beta/models/private-veo-model:predictLongRunning",
            ))
            .respond_with(
                ResponseTemplate::new(200).set_body_bytes(json!({"name": name}).to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target(format!("/v1beta/{name}")))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_bytes(json!({"name": name, "done": true,
                "error": {"code": 8, "message": "private sentinel", "details": [{"secret": "details sentinel"}]}
            }).to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        let model = provider(server.uri()).video("private-veo-model").unwrap();
        let running = model
            .submit_video(
                VideoRequest::new("A paper boat").unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(running.state, VideoJobState::Running);
        let failed = model
            .video_status(&running.id, CallOptions::default())
            .await
            .unwrap();
        assert_eq!(failed.state, VideoJobState::Failed);
        assert_eq!(
            failed.failure_message.as_deref(),
            Some("Veo video generation failed")
        );
        assert_eq!(failed.provider["google.video_error_code"], 8);
        assert!(!serde_json::to_string(&failed).unwrap().contains("sentinel"));
        server.verify().await;
    }

    #[tokio::test]
    async fn submit_and_get_preserve_the_typed_operation_lifecycle() {
        let server = MockServer::start().await;
        let operation_name = format!("models/{VEO_3_1_GENERATE_PREVIEW}/operations/op-1");
        Mock::given(method("POST"))
            .and(request_target(
                "/v1beta/models/veo-3.1-generate-preview:predictLongRunning",
            ))
            .and(header("x-goog-api-key", "test-key"))
            .and(body_string_contains(r#""prompt":"A paper boat""#))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(json!({"name": operation_name, "done": false}).to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target(
                "/v1beta/models/veo-3.1-generate-preview/operations/op-1",
            ))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(
                        json!({
                            "name": operation_name,
                            "done": true,
                            "response": {
                                "generateVideoResponse": {
                                    "generatedSamples": [{
                                        "video": {
                                            "uri": "https://example.invalid/video",
                                            "encoding": "video/mp4"
                                        }
                                    }]
                                }
                            }
                        })
                        .to_string(),
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;
        let veo = provider(server.uri()).veo();
        let request = GeminiVeoRequest::text(
            ModelId::new(VEO_3_1_GENERATE_PREVIEW).unwrap(),
            "A paper boat",
        )
        .unwrap();

        let pending = veo.submit(request).await.unwrap();
        assert!(matches!(pending.state, GeminiVeoOperationState::Pending));
        let completed = veo.get(&pending.reference).await.unwrap();
        assert!(matches!(
            completed.state,
            GeminiVeoOperationState::Succeeded(_)
        ));

        server.verify().await;
    }

    #[tokio::test]
    async fn cancelled_lro_error_code_maps_to_portable_cancelled_state() {
        let server = MockServer::start().await;
        let operation_name = format!("models/{VEO_3_1_GENERATE_PREVIEW}/operations/op-cancel");
        let portable_poll = Mock::given(method("GET"))
            .and(request_target(
                "/v1beta/models/veo-3.1-generate-preview/operations/op-cancel",
            ))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(
                        json!({
                            "name": operation_name,
                            "done": true,
                            "error": {"code": 1, "message": "Operation cancelled"}
                        })
                        .to_string(),
                    ),
            )
            .expect(1)
            .mount_as_scoped(&server)
            .await;

        let model = provider(server.uri())
            .video(VEO_3_1_GENERATE_PREVIEW)
            .unwrap();
        let status = model
            .video_status(
                &VideoJobId::new(operation_name).unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(status.state, VideoJobState::Cancelled);
        assert_eq!(status.provider["google.video_error_code"], 1);
        drop(portable_poll);

        Mock::given(method("GET"))
            .and(request_target("/v1beta/models/veo-3.1-generate-preview/operations/op-cancel"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(json!({
                    "name": format!("models/{VEO_3_1_GENERATE_PREVIEW}/operations/op-cancel"),
                    "done": true,
                    "error": {"code": 1, "message": "Operation cancelled"}
                })
                .to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        let provider = provider(server.uri());
        let reference = GeminiVeoOperationRef::from_parts(
            &provider.profile().veo_scope(),
            ModelId::new(VEO_3_1_GENERATE_PREVIEW).unwrap(),
            format!("models/{VEO_3_1_GENERATE_PREVIEW}/operations/op-cancel"),
        )
        .unwrap();
        let op = provider.veo().get(&reference).await.unwrap();
        assert!(matches!(
            op.state,
            GeminiVeoOperationState::Cancelled(GeminiVeoFailure { code: Some(1), .. })
        ));
        server.verify().await;
    }

    #[test]
    fn portable_video_request_resolution_seed_and_fps_are_handled() {
        let request = VideoRequest::new("A sunrise over mountains")
            .unwrap()
            .with_resolution("1080p")
            .unwrap()
            .with_seed(12345);
        let wire = encode_video_request(&request, GeminiVeoConfig::new()).unwrap();
        assert_eq!(wire["parameters"]["resolution"], "1080p");
        assert_eq!(wire["parameters"]["seed"], 12345);

        let with_fps = VideoRequest::new("A sunrise")
            .unwrap()
            .with_fps(24)
            .unwrap();
        assert_eq!(
            encode_video_request(&with_fps, GeminiVeoConfig::new())
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );

        let bad_res = VideoRequest::new("A sunrise")
            .unwrap()
            .with_resolution("480p")
            .unwrap();
        assert_eq!(
            encode_video_request(&bad_res, GeminiVeoConfig::new())
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
}
