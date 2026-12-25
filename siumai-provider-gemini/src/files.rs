use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::Method;
use http::header::{ACCEPT, HeaderName, HeaderValue};
use jiff::Timestamp;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::json;
use siumai_core::{CallOptions, Error, ErrorContext, ErrorKind};
use siumai_transport::{
    EndpointConfig, ReplaySafety, RequestBody, RequestBuildError, RequestHeaders, RequestPlan,
    RequestTarget,
};
use thiserror::Error as ThisError;
use url::Url;

use crate::http::response_error;
use crate::provider::ProviderRuntime;

const FILES_TARGET: &str = "v1/files";
const UPLOAD_FILES_TARGET: &str = "upload/v1beta/files";
const MAX_FILE_ID_BYTES: usize = 40;
const MAX_PAGE_TOKEN_BYTES: usize = 16 * 1024;
const MAX_DISPLAY_NAME_CHARS: usize = 512;
const MAX_METADATA_TEXT_BYTES: usize = 16 * 1024;
const MAX_UPLOAD_BYTES: usize = 256 * 1024 * 1024;
const MAX_UPLOAD_URL_BYTES: usize = 16 * 1024;
const MAX_POLL_WAIT: Duration = Duration::from_secs(3_600);
const MAX_POLL_INTERVAL: Duration = Duration::from_secs(60);
const MAX_POLL_ATTEMPTS: usize = 1_000;

const X_GOOG_UPLOAD_PROTOCOL: HeaderName = HeaderName::from_static("x-goog-upload-protocol");
const X_GOOG_UPLOAD_COMMAND: HeaderName = HeaderName::from_static("x-goog-upload-command");
const X_GOOG_UPLOAD_HEADER_CONTENT_LENGTH: HeaderName =
    HeaderName::from_static("x-goog-upload-header-content-length");
const X_GOOG_UPLOAD_HEADER_CONTENT_TYPE: HeaderName =
    HeaderName::from_static("x-goog-upload-header-content-type");
const X_GOOG_UPLOAD_OFFSET: HeaderName = HeaderName::from_static("x-goog-upload-offset");
const X_GOOG_UPLOAD_URL: &str = "x-goog-upload-url";

/// A validated Gemini File resource name in the form `files/{id}`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GeminiFileName(String);

impl GeminiFileName {
    pub fn new(value: impl Into<String>) -> Result<Self, GeminiFileNameError> {
        let value = value.into();
        let Some(id) = value.strip_prefix("files/") else {
            return Err(GeminiFileNameError::InvalidPrefix);
        };
        if id.is_empty() || id.len() > MAX_FILE_ID_BYTES {
            return Err(GeminiFileNameError::InvalidLength);
        }
        if id.starts_with('-')
            || id.ends_with('-')
            || !id
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
        {
            return Err(GeminiFileNameError::InvalidId);
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for GeminiFileName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("GeminiFileName")
            .field(&self.0)
            .finish()
    }
}

impl fmt::Display for GeminiFileName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ThisError)]
#[non_exhaustive]
pub enum GeminiFileNameError {
    #[error("Gemini file name must start with `files/`")]
    InvalidPrefix,
    #[error("Gemini file ID must contain between 1 and 40 bytes")]
    InvalidLength,
    #[error("Gemini file ID must use lowercase ASCII letters, digits, or interior dashes")]
    InvalidId,
}

/// Processing state returned for a Gemini File resource.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GeminiFileState {
    Unspecified,
    Processing,
    Active,
    Failed,
    Unknown(String),
}

/// Origin of a Gemini File resource.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GeminiFileSource {
    Unspecified,
    Uploaded,
    Generated,
    Registered,
    Unknown(String),
}

/// Bounded processing failure metadata attached to a File resource.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeminiFileProcessingError {
    code: Option<i32>,
    status: Option<String>,
    details_present: bool,
}

impl GeminiFileProcessingError {
    pub const fn code(&self) -> Option<i32> {
        self.code
    }

    pub fn status(&self) -> Option<&str> {
        self.status.as_deref()
    }

    pub const fn details_present(&self) -> bool {
        self.details_present
    }
}

/// A potentially signed provider URL that is redacted from default diagnostics.
#[derive(Clone, PartialEq, Eq)]
pub struct GeminiDownloadUri(String);

impl GeminiDownloadUri {
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for GeminiDownloadUri {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("GeminiDownloadUri([REDACTED])")
    }
}

/// Stable-v1 Gemini File metadata.
#[derive(Clone, PartialEq, Eq)]
pub struct GeminiFile {
    pub name: GeminiFileName,
    pub display_name: Option<String>,
    pub mime_type: Option<String>,
    pub size_bytes: Option<u64>,
    pub state: GeminiFileState,
    pub source: GeminiFileSource,
    pub uri: Option<String>,
    pub download_uri: Option<GeminiDownloadUri>,
    pub created_at: Option<Timestamp>,
    pub updated_at: Option<Timestamp>,
    pub expires_at: Option<Timestamp>,
    pub sha256_base64: Option<String>,
    pub video_duration: Option<String>,
    pub processing_error: Option<GeminiFileProcessingError>,
}

impl fmt::Debug for GeminiFile {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiFile")
            .field("name", &self.name)
            .field("display_name", &self.display_name)
            .field("mime_type", &self.mime_type)
            .field("size_bytes", &self.size_bytes)
            .field("state", &self.state)
            .field("source", &self.source)
            .field("uri", &self.uri.as_ref().map(|_| "[REDACTED]"))
            .field("download_uri", &self.download_uri)
            .field("created_at", &self.created_at)
            .field("updated_at", &self.updated_at)
            .field("expires_at", &self.expires_at)
            .field("sha256_base64", &self.sha256_base64)
            .field("video_duration", &self.video_duration)
            .field("processing_error", &self.processing_error)
            .finish()
    }
}

/// Bounded stable-v1 Files list request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GeminiFileListQuery {
    page_size: Option<u16>,
    page_token: Option<String>,
}

impl GeminiFileListQuery {
    pub const fn new() -> Self {
        Self {
            page_size: None,
            page_token: None,
        }
    }

    pub fn with_page_size(mut self, page_size: u16) -> Result<Self, Error> {
        if !(1..=100).contains(&page_size) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Gemini Files page size must be between 1 and 100",
            ));
        }
        self.page_size = Some(page_size);
        Ok(self)
    }

    pub fn with_page_token(mut self, page_token: impl Into<String>) -> Result<Self, Error> {
        let page_token = page_token.into();
        if page_token.is_empty()
            || page_token.len() > MAX_PAGE_TOKEN_BYTES
            || page_token.chars().any(char::is_control)
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Gemini Files page token is invalid",
            ));
        }
        self.page_token = Some(page_token);
        Ok(self)
    }
}

/// One stable-v1 Files page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeminiFilePage {
    pub files: Vec<GeminiFile>,
    pub next_page_token: Option<String>,
}

/// Bounded resumable upload payload for Gemini Files (`/upload/v1beta/files`).
#[derive(Clone, PartialEq, Eq)]
pub struct GeminiFileUploadRequest {
    mime_type: String,
    bytes: Bytes,
    display_name: Option<String>,
}

impl GeminiFileUploadRequest {
    pub fn new(mime_type: impl Into<String>, bytes: impl Into<Bytes>) -> Result<Self, Error> {
        let mime_type = mime_type.into();
        let bytes = bytes.into();
        if !valid_upload_mime_type(&mime_type) {
            return Err(Error::invalid_input(
                "Gemini file upload MIME type must be a bounded ASCII type/subtype",
            ));
        }
        if bytes.is_empty() || bytes.len() > MAX_UPLOAD_BYTES {
            return Err(Error::invalid_input(
                "Gemini file upload payload must be non-empty and within the 256 MiB bound",
            ));
        }
        Ok(Self {
            mime_type,
            bytes,
            display_name: None,
        })
    }

    pub fn with_display_name(mut self, display_name: impl Into<String>) -> Result<Self, Error> {
        let display_name = display_name.into();
        if display_name.is_empty()
            || display_name.chars().count() > MAX_DISPLAY_NAME_CHARS
            || display_name.chars().any(char::is_control)
        {
            return Err(Error::invalid_input(
                "Gemini file display name must be non-empty, printable, and at most 512 characters",
            ));
        }
        self.display_name = Some(display_name);
        Ok(self)
    }

    pub fn mime_type(&self) -> &str {
        &self.mime_type
    }

    pub fn bytes(&self) -> &Bytes {
        &self.bytes
    }

    pub fn display_name(&self) -> Option<&str> {
        self.display_name.as_deref()
    }
}

impl fmt::Debug for GeminiFileUploadRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiFileUploadRequest")
            .field("mime_type", &self.mime_type)
            .field("byte_len", &self.bytes.len())
            .field("has_display_name", &self.display_name.is_some())
            .finish()
    }
}

/// Bounded polling settings for [`GeminiFiles::wait_until_active`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeminiFilePollOptions {
    poll_interval: Duration,
    max_wait: Duration,
    max_polls: usize,
}

impl Default for GeminiFilePollOptions {
    fn default() -> Self {
        Self {
            poll_interval: Duration::from_secs(1),
            max_wait: Duration::from_secs(60),
            max_polls: 60,
        }
    }
}

impl GeminiFilePollOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_poll_interval(mut self, poll_interval: Duration) -> Result<Self, Error> {
        if poll_interval > MAX_POLL_INTERVAL {
            return Err(Error::invalid_input(
                "Gemini file poll interval exceeds the 60-second bound",
            ));
        }
        self.poll_interval = poll_interval;
        Ok(self)
    }

    pub fn with_max_wait(mut self, max_wait: Duration) -> Result<Self, Error> {
        if max_wait.is_zero() || max_wait > MAX_POLL_WAIT {
            return Err(Error::invalid_input(
                "Gemini file max wait must be greater than zero and at most 1 hour",
            ));
        }
        self.max_wait = max_wait;
        Ok(self)
    }

    pub fn with_max_polls(mut self, max_polls: usize) -> Result<Self, Error> {
        if max_polls == 0 || max_polls > MAX_POLL_ATTEMPTS {
            return Err(Error::invalid_input(
                "Gemini file max polls must be between 1 and 1000",
            ));
        }
        self.max_polls = max_polls;
        Ok(self)
    }

    pub const fn poll_interval(self) -> Duration {
        self.poll_interval
    }

    pub const fn max_wait(self) -> Duration {
        self.max_wait
    }

    pub const fn max_polls(self) -> usize {
        self.max_polls
    }
}

/// Shared, lightweight handle for stable-v1 Gemini File metadata lifecycle operations.
#[derive(Clone)]
pub struct GeminiFiles {
    runtime: Arc<ProviderRuntime>,
}

impl GeminiFiles {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>) -> Self {
        Self { runtime }
    }

    /// Upload bytes using Gemini's bounded resumable upload protocol (`/upload/v1beta/files`).
    pub async fn upload(&self, request: GeminiFileUploadRequest) -> Result<GeminiFile, Error> {
        self.upload_with_options(request, CallOptions::default())
            .await
    }

    /// Upload bytes with explicit call controls using Gemini's resumable upload protocol.
    pub async fn upload_with_options(
        &self,
        request: GeminiFileUploadRequest,
        options: CallOptions,
    ) -> Result<GeminiFile, Error> {
        if options.has_provider_options() {
            return Err(self.contextualize(Error::new(
                ErrorKind::InvalidInput,
                "Gemini Files operations do not accept language-model provider options",
            )));
        }
        let max_request_bytes = self.runtime.transport.limits().max_request_bytes;
        if request.bytes.len() > max_request_bytes {
            return Err(self.contextualize(Error::new(
                ErrorKind::LimitExceeded,
                "Gemini file upload exceeds the configured transport request byte limit",
            )));
        }
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(error))?;

        let content_length = HeaderValue::from_str(&request.bytes.len().to_string())
            .map_err(|_| Error::invalid_input("Gemini file upload length header is invalid"))
            .map_err(|error| self.contextualize(error))?;
        let content_type = HeaderValue::from_str(&request.mime_type)
            .map_err(|_| Error::invalid_input("Gemini file upload MIME type header is invalid"))
            .map_err(|error| self.contextualize(error))?;
        let start_headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
            .map_err(request_error)
            .map_err(|error| self.contextualize(error))?
            .try_insert(
                X_GOOG_UPLOAD_PROTOCOL,
                HeaderValue::from_static("resumable"),
            )
            .map_err(request_error)
            .map_err(|error| self.contextualize(error))?
            .try_insert(X_GOOG_UPLOAD_COMMAND, HeaderValue::from_static("start"))
            .map_err(request_error)
            .map_err(|error| self.contextualize(error))?
            .try_insert(X_GOOG_UPLOAD_HEADER_CONTENT_LENGTH, content_length)
            .map_err(request_error)
            .map_err(|error| self.contextualize(error))?
            .try_insert(X_GOOG_UPLOAD_HEADER_CONTENT_TYPE, content_type.clone())
            .map_err(request_error)
            .map_err(|error| self.contextualize(error))?;
        let metadata = match &request.display_name {
            Some(display_name) => json!({ "file": { "display_name": display_name } }),
            None => json!({ "file": {} }),
        };
        let start_plan = RequestPlan::new(
            Method::POST,
            RequestTarget::new(UPLOAD_FILES_TARGET)
                .map_err(request_error)
                .map_err(|error| self.contextualize(error))?,
        )
        .with_headers(start_headers)
        .with_body(
            RequestBody::json(&metadata)
                .map_err(request_error)
                .map_err(|error| self.contextualize(error))?,
        )
        .with_replay_safety(ReplaySafety::Never)
        .map_err(request_error)
        .map_err(|error| self.contextualize(error))?;

        let start_response = self
            .runtime
            .transport
            .execute(start_plan, options.clone())
            .await
            .map_err(|error| self.contextualize(error))?;
        if !start_response.status().is_success() {
            return Err(self.contextualize(response_error(
                start_response,
                "Gemini rejected the resumable file upload initiation request",
            )));
        }
        let (_, start_headers, _) = start_response.into_parts();
        let upload_target = validate_same_origin_upload_target(
            start_headers.expose().get(X_GOOG_UPLOAD_URL),
            self.runtime.transport.endpoint(),
        )
        .map_err(|error| self.contextualize(error))?;

        let finalize_headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
            .map_err(request_error)
            .map_err(|error| self.contextualize(error))?
            .try_insert(X_GOOG_UPLOAD_OFFSET, HeaderValue::from_static("0"))
            .map_err(request_error)
            .map_err(|error| self.contextualize(error))?
            .try_insert(
                X_GOOG_UPLOAD_COMMAND,
                HeaderValue::from_static("upload, finalize"),
            )
            .map_err(request_error)
            .map_err(|error| self.contextualize(error))?;
        let finalize_plan = RequestPlan::new(Method::POST, upload_target.into_target())
            .with_headers(finalize_headers)
            .with_body(RequestBody::bytes_with_content_type(
                request.bytes,
                content_type,
            ))
            .with_replay_safety(ReplaySafety::Never)
            .map_err(request_error)
            .map_err(|error| self.contextualize(error))?;

        let finalize_response = self
            .runtime
            .transport
            .execute(finalize_plan, options)
            .await
            .map_err(|error| self.contextualize(error))?;
        if !finalize_response.status().is_success() {
            return Err(self.contextualize(response_error(
                finalize_response,
                "Gemini rejected the resumable file upload finalization request",
            )));
        }
        let (_, _, body) = finalize_response.into_parts();
        let envelope: UploadedFileEnvelope = serde_json::from_slice(&body).map_err(|source| {
            self.contextualize(
                Error::new(
                    ErrorKind::Protocol,
                    "Gemini returned malformed file upload response JSON",
                )
                .with_source(source),
            )
        })?;
        decode_file(envelope.into_wire()).map_err(|error| self.contextualize(error))
    }

    /// Poll a Gemini File resource until its processing state becomes [`GeminiFileState::Active`].
    pub async fn wait_until_active(
        &self,
        name: &GeminiFileName,
        poll: GeminiFilePollOptions,
    ) -> Result<GeminiFile, Error> {
        self.wait_until_active_with_options(name, poll, CallOptions::default())
            .await
    }

    /// Poll a Gemini File resource until [`GeminiFileState::Active`] under explicit call controls.
    pub async fn wait_until_active_with_options(
        &self,
        name: &GeminiFileName,
        poll: GeminiFilePollOptions,
        options: CallOptions,
    ) -> Result<GeminiFile, Error> {
        if options.has_provider_options() {
            return Err(self.contextualize(Error::new(
                ErrorKind::InvalidInput,
                "Gemini Files operations do not accept language-model provider options",
            )));
        }
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(error))?;
        let poll_deadline = Instant::now() + poll.max_wait;
        let effective_deadline = options
            .deadline()
            .map_or(poll_deadline, |deadline| deadline.min(poll_deadline));

        let poll_options = options.clone().with_deadline(effective_deadline);

        for attempt in 1..=poll.max_polls {
            if options.cancellation().is_cancelled() {
                return Err(
                    self.contextualize(Error::cancelled("Gemini file polling was cancelled"))
                );
            }
            if Instant::now() >= effective_deadline {
                return Err(self.contextualize(Error::new(
                    ErrorKind::Timeout,
                    "Gemini file did not become active before the polling deadline",
                )));
            }
            let file = self.get_with_options(name, poll_options.clone()).await?;
            match file.state {
                GeminiFileState::Active => return Ok(file),
                GeminiFileState::Failed => {
                    return Err(self.contextualize(Error::new(
                        ErrorKind::Provider,
                        "Gemini file processing failed",
                    )));
                }
                _ => {}
            }
            if attempt == poll.max_polls {
                break;
            }
            let remaining = effective_deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let delay = poll.poll_interval.min(remaining);
            if !delay.is_zero() {
                tokio::select! {
                    () = options.cancellation().cancelled() => {
                        return Err(self.contextualize(Error::cancelled(
                            "Gemini file polling was cancelled",
                        )));
                    }
                    () = tokio::time::sleep(delay) => {}
                }
            }
        }
        Err(self.contextualize(Error::new(
            ErrorKind::Timeout,
            "Gemini file did not become active within the bounded polling limit",
        )))
    }

    pub async fn get(&self, name: &GeminiFileName) -> Result<GeminiFile, Error> {
        self.get_with_options(name, CallOptions::default()).await
    }

    pub async fn get_with_options(
        &self,
        name: &GeminiFileName,
        options: CallOptions,
    ) -> Result<GeminiFile, Error> {
        let wire = self
            .execute_json::<GeminiFileWire>(
                Method::GET,
                RequestTarget::new(format!("v1/{}", name.as_str())).map_err(request_error)?,
                ReplaySafety::SemanticallyIdempotent,
                options,
            )
            .await?;
        decode_file(wire)
    }

    pub async fn list(&self, query: GeminiFileListQuery) -> Result<GeminiFilePage, Error> {
        self.list_with_options(query, CallOptions::default()).await
    }

    pub async fn list_with_options(
        &self,
        query: GeminiFileListQuery,
        options: CallOptions,
    ) -> Result<GeminiFilePage, Error> {
        let target = list_target(&query)?;
        let wire = self
            .execute_json::<GeminiFilePageWire>(
                Method::GET,
                target,
                ReplaySafety::SemanticallyIdempotent,
                options,
            )
            .await?;
        let files = wire
            .files
            .into_iter()
            .map(decode_file)
            .collect::<Result<Vec<_>, _>>()?;
        let next_page_token = checked_optional_text(
            wire.next_page_token,
            MAX_PAGE_TOKEN_BYTES,
            "Gemini Files next-page token is invalid",
        )?;
        Ok(GeminiFilePage {
            files,
            next_page_token,
        })
    }

    pub async fn delete(&self, name: &GeminiFileName) -> Result<(), Error> {
        self.delete_with_options(name, CallOptions::default()).await
    }

    pub async fn delete_with_options(
        &self,
        name: &GeminiFileName,
        options: CallOptions,
    ) -> Result<(), Error> {
        let _: EmptyWire = self
            .execute_json(
                Method::DELETE,
                RequestTarget::new(format!("v1/{}", name.as_str())).map_err(request_error)?,
                ReplaySafety::SemanticallyIdempotent,
                options,
            )
            .await?;
        Ok(())
    }

    async fn execute_json<T>(
        &self,
        method: Method,
        target: RequestTarget,
        replay_safety: ReplaySafety,
        options: CallOptions,
    ) -> Result<T, Error>
    where
        T: DeserializeOwned,
    {
        if options.has_provider_options() {
            return Err(self.contextualize(Error::new(
                ErrorKind::InvalidInput,
                "Gemini Files operations do not accept language-model provider options",
            )));
        }
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
            .map_err(request_error)?;
        let plan = RequestPlan::new(method, target)
            .with_headers(headers)
            .with_body(RequestBody::Empty)
            .with_replay_safety(replay_safety)
            .map_err(request_error)?;
        let response = self
            .runtime
            .transport
            .execute(plan, options)
            .await
            .map_err(|error| self.contextualize(error))?;
        if !response.status().is_success() {
            return Err(self.contextualize(response_error(
                response,
                "Gemini rejected the Files resource request",
            )));
        }
        let (_, _, body) = response.into_parts();
        serde_json::from_slice(&body).map_err(|source| {
            self.contextualize(
                Error::new(
                    ErrorKind::Protocol,
                    "Gemini returned malformed Files resource JSON",
                )
                .with_source(source),
            )
        })
    }

    fn contextualize(&self, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: None,
            provider: Some(self.runtime.interactions_scope.provider_id().clone()),
            route: None,
            model: None,
        })
    }
}

impl fmt::Debug for GeminiFiles {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiFiles")
            .field("runtime", &"shared")
            .finish()
    }
}

struct RedactedUploadTarget(RequestTarget);

impl RedactedUploadTarget {
    fn into_target(self) -> RequestTarget {
        self.0
    }
}

impl fmt::Debug for RedactedUploadTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("RedactedUploadTarget([REDACTED])")
    }
}

fn valid_upload_mime_type(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 256
        && value.is_ascii()
        && value.contains('/')
        && !value
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
}

fn validate_same_origin_upload_target(
    header: Option<&HeaderValue>,
    endpoint: &EndpointConfig,
) -> Result<RedactedUploadTarget, Error> {
    let invalid =
        || Error::protocol_violation("Gemini returned an unsafe or invalid resumable upload URL");
    let raw = header
        .ok_or_else(|| {
            Error::protocol_violation("Gemini resumable upload response omitted x-goog-upload-url")
        })?
        .to_str()
        .map_err(|_| invalid())?;
    if raw.is_empty() || raw.len() > MAX_UPLOAD_URL_BYTES || raw.chars().any(char::is_control) {
        return Err(invalid());
    }
    let parsed = Url::parse(raw).map_err(|_| invalid())?;
    let base = endpoint.expose_base_url();
    if endpoint.policy().requires_tls() && parsed.scheme() != "https" {
        return Err(invalid());
    }
    if !parsed.origin().is_tuple() || parsed.origin() != base.origin() {
        return Err(invalid());
    }
    if !parsed.username().is_empty() || parsed.password().is_some() || parsed.fragment().is_some() {
        return Err(invalid());
    }
    let path = parsed.path();
    if path.contains('\\') || path.split('/').any(|segment| segment == "..") {
        return Err(invalid());
    }
    let base_path = base.path();
    let relative_path = if base_path == "/" {
        path.trim_start_matches('/')
    } else {
        let prefix = format!("{}/", base_path.trim_end_matches('/'));
        path.strip_prefix(&prefix).ok_or_else(invalid)?
    };
    if relative_path.is_empty() {
        return Err(invalid());
    }
    let relative = match parsed.query() {
        Some(query) => format!("{relative_path}?{query}"),
        None => relative_path.to_string(),
    };
    let target = RequestTarget::new(relative).map_err(|_| invalid())?;
    let resolved = endpoint.request_url(&target).map_err(|_| invalid())?;
    if resolved.origin() != base.origin()
        || resolved.path() != parsed.path()
        || resolved.query() != parsed.query()
    {
        return Err(invalid());
    }
    Ok(RedactedUploadTarget(target))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum UploadedFileEnvelope {
    Wrapped { file: GeminiFileWire },
    Direct(GeminiFileWire),
}

impl UploadedFileEnvelope {
    fn into_wire(self) -> GeminiFileWire {
        match self {
            Self::Wrapped { file } | Self::Direct(file) => file,
        }
    }
}

fn list_target(query: &GeminiFileListQuery) -> Result<RequestTarget, Error> {
    let mut pairs = Vec::new();
    if let Some(page_size) = query.page_size {
        pairs.push(format!("pageSize={page_size}"));
    }
    if let Some(page_token) = &query.page_token {
        pairs.push(format!("pageToken={}", urlencoding::encode(page_token)));
    }
    let target = if pairs.is_empty() {
        FILES_TARGET.to_string()
    } else {
        format!("{FILES_TARGET}?{}", pairs.join("&"))
    };
    RequestTarget::new(target).map_err(request_error)
}

fn decode_file(wire: GeminiFileWire) -> Result<GeminiFile, Error> {
    let name = GeminiFileName::new(wire.name).map_err(|source| {
        Error::protocol_violation("Gemini returned an invalid File resource name")
            .with_source(source)
    })?;
    let display_name = checked_optional_chars(
        wire.display_name,
        MAX_DISPLAY_NAME_CHARS,
        "Gemini returned an invalid File display name",
    )?;
    let mime_type = checked_optional_text(
        wire.mime_type,
        256,
        "Gemini returned an invalid File MIME type",
    )?;
    let uri = checked_optional_text(
        wire.uri,
        MAX_METADATA_TEXT_BYTES,
        "Gemini returned an invalid File URI",
    )?;
    let download_uri = checked_optional_text(
        wire.download_uri,
        MAX_METADATA_TEXT_BYTES,
        "Gemini returned an invalid File download URI",
    )?
    .map(GeminiDownloadUri);
    let sha256_base64 = checked_optional_text(
        wire.sha256_hash,
        256,
        "Gemini returned an invalid File SHA-256 hash",
    )?;
    let video_duration = wire
        .video_metadata
        .and_then(|metadata| metadata.video_duration)
        .map(|value| {
            if value.is_empty() || value.len() > 128 || value.chars().any(char::is_control) {
                Err(Error::protocol_violation(
                    "Gemini returned an invalid File video duration",
                ))
            } else {
                Ok(value)
            }
        })
        .transpose()?;
    Ok(GeminiFile {
        name,
        display_name,
        mime_type,
        size_bytes: wire
            .size_bytes
            .map(|value| {
                value.parse::<u64>().map_err(|source| {
                    Error::protocol_violation("Gemini returned an invalid File size")
                        .with_source(source)
                })
            })
            .transpose()?,
        state: decode_state(wire.state),
        source: decode_source(wire.source),
        uri,
        download_uri,
        created_at: decode_time(wire.create_time)?,
        updated_at: decode_time(wire.update_time)?,
        expires_at: decode_time(wire.expiration_time)?,
        sha256_base64,
        video_duration,
        processing_error: wire.error.map(decode_processing_error).transpose()?,
    })
}

fn decode_state(value: Option<String>) -> GeminiFileState {
    match value.as_deref() {
        None | Some("STATE_UNSPECIFIED") => GeminiFileState::Unspecified,
        Some("PROCESSING") => GeminiFileState::Processing,
        Some("ACTIVE") => GeminiFileState::Active,
        Some("FAILED") => GeminiFileState::Failed,
        Some(value) => GeminiFileState::Unknown(value.to_string()),
    }
}

fn decode_source(value: Option<String>) -> GeminiFileSource {
    match value.as_deref() {
        None | Some("SOURCE_UNSPECIFIED") => GeminiFileSource::Unspecified,
        Some("UPLOADED") => GeminiFileSource::Uploaded,
        Some("GENERATED") => GeminiFileSource::Generated,
        Some("REGISTERED") => GeminiFileSource::Registered,
        Some(value) => GeminiFileSource::Unknown(value.to_string()),
    }
}

fn decode_processing_error(
    wire: GeminiFileProcessingErrorWire,
) -> Result<GeminiFileProcessingError, Error> {
    let status = checked_optional_text(
        wire.status,
        256,
        "Gemini returned an invalid File processing status",
    )?;
    Ok(GeminiFileProcessingError {
        code: wire.code,
        status,
        details_present: wire.details.is_some_and(|details| !details.is_empty()),
    })
}

fn decode_time(value: Option<String>) -> Result<Option<Timestamp>, Error> {
    value
        .map(|value| {
            value.parse::<Timestamp>().map_err(|source| {
                Error::protocol_violation("Gemini returned an invalid File timestamp")
                    .with_source(source)
            })
        })
        .transpose()
}

fn checked_optional_text(
    value: Option<String>,
    maximum: usize,
    message: &'static str,
) -> Result<Option<String>, Error> {
    value
        .map(|value| {
            if value.is_empty() || value.len() > maximum || value.chars().any(char::is_control) {
                Err(Error::protocol_violation(message))
            } else {
                Ok(value)
            }
        })
        .transpose()
}

fn checked_optional_chars(
    value: Option<String>,
    maximum: usize,
    message: &'static str,
) -> Result<Option<String>, Error> {
    value
        .map(|value| {
            if value.chars().count() > maximum || value.chars().any(char::is_control) {
                Err(Error::protocol_violation(message))
            } else {
                Ok(value)
            }
        })
        .transpose()
}

fn request_error(source: RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Gemini Files request violates the transport contract",
    )
    .with_source(source)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiFilePageWire {
    #[serde(default)]
    files: Vec<GeminiFileWire>,
    #[serde(default)]
    next_page_token: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiFileWire {
    name: String,
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    mime_type: Option<String>,
    #[serde(default)]
    size_bytes: Option<String>,
    #[serde(default)]
    state: Option<String>,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    uri: Option<String>,
    #[serde(default)]
    download_uri: Option<String>,
    #[serde(default)]
    create_time: Option<String>,
    #[serde(default)]
    update_time: Option<String>,
    #[serde(default)]
    expiration_time: Option<String>,
    #[serde(default)]
    sha256_hash: Option<String>,
    #[serde(default)]
    video_metadata: Option<GeminiVideoMetadataWire>,
    #[serde(default)]
    error: Option<GeminiFileProcessingErrorWire>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiVideoMetadataWire {
    #[serde(default)]
    video_duration: Option<String>,
}

#[derive(Deserialize)]
struct GeminiFileProcessingErrorWire {
    #[serde(default)]
    code: Option<i32>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    details: Option<Vec<serde_json::Value>>,
}

#[derive(Deserialize)]
struct EmptyWire {}

#[cfg(test)]
mod tests {
    use crate::request_target;
    use serde_json::json;
    use siumai_core::{ReplayDomain, ReplayDomainId};
    use siumai_transport::EndpointConfig;
    use wiremock::matchers::{header, method};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::{GeminiCredential, GeminiProvider};

    fn provider(base_url: String) -> GeminiProvider {
        GeminiProvider::builder(GeminiCredential::api_key("test-key"))
            .with_endpoint(EndpointConfig::local_explicit(base_url).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("gemini-files-test").unwrap(),
            ))
            .build()
            .unwrap()
    }

    #[test]
    fn file_name_enforces_the_stable_resource_contract() {
        assert!(GeminiFileName::new("files/abc-123").is_ok());
        assert!(GeminiFileName::new("abc-123").is_err());
        assert!(GeminiFileName::new("files/ABC").is_err());
        assert!(GeminiFileName::new("files/-abc").is_err());
        assert!(GeminiFileName::new("files/abc/def").is_err());
    }

    #[test]
    fn file_decoder_preserves_unknown_lifecycle_values_and_redacts_download_url() {
        let wire = serde_json::from_value::<GeminiFileWire>(json!({
            "name": "files/abc-123",
            "displayName": "fixture",
            "sizeBytes": "42",
            "state": "PAUSED",
            "source": "MIRRORED",
            "downloadUri": "https://example.invalid/file?secret=sentinel",
            "createTime": "2026-08-08T12:00:00Z",
            "error": {
                "code": 13,
                "status": "INTERNAL",
                "message": "sentinel provider detail",
                "details": [{"private": "sentinel"}]
            }
        }))
        .unwrap();

        let file = decode_file(wire).unwrap();
        assert_eq!(file.size_bytes, Some(42));
        assert_eq!(file.state, GeminiFileState::Unknown("PAUSED".to_string()));
        assert_eq!(
            file.source,
            GeminiFileSource::Unknown("MIRRORED".to_string())
        );
        assert!(
            file.download_uri
                .as_ref()
                .unwrap()
                .expose()
                .contains("sentinel")
        );
        let debug = format!("{file:?}");
        assert!(!debug.contains("secret=sentinel"));
        assert!(!debug.contains("provider detail"));
        assert!(!debug.contains("private"));
    }

    #[test]
    fn list_query_is_bounded_and_percent_encoded() {
        let query = GeminiFileListQuery::new()
            .with_page_size(2)
            .unwrap()
            .with_page_token("next token/+")
            .unwrap();
        let target = list_target(&query).unwrap();
        assert_eq!(
            target.as_str(),
            "v1/files?pageSize=2&pageToken=next%20token%2F%2B"
        );
    }

    #[tokio::test]
    async fn metadata_lifecycle_uses_stable_v1_shared_transport() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(request_target("/v1/files/abc-123"))
            .and(header("x-goog-api-key", "test-key"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(
                        json!({
                            "name": "files/abc-123",
                            "state": "ACTIVE",
                            "source": "UPLOADED"
                        })
                        .to_string(),
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target("/v1/files?pageSize=1"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(
                        json!({
                            "files": [{
                                "name": "files/abc-123",
                                "state": "ACTIVE",
                                "source": "UPLOADED"
                            }],
                            "nextPageToken": "next"
                        })
                        .to_string(),
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(request_target("/v1/files/abc-123"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes("{}"),
            )
            .expect(1)
            .mount(&server)
            .await;
        let files = provider(server.uri()).files();
        let name = GeminiFileName::new("files/abc-123").unwrap();

        assert_eq!(files.get(&name).await.unwrap().name, name);
        let page = files
            .list(GeminiFileListQuery::new().with_page_size(1).unwrap())
            .await
            .unwrap();
        assert_eq!(page.files.len(), 1);
        assert_eq!(page.next_page_token.as_deref(), Some("next"));
        files.delete(&name).await.unwrap();

        server.verify().await;
    }

    #[test]
    fn gemini_file_debug_redacts_uri() {
        let file = GeminiFile {
            name: GeminiFileName::new("files/abc-123").unwrap(),
            display_name: None,
            mime_type: Some("text/plain".to_string()),
            size_bytes: Some(12),
            state: GeminiFileState::Active,
            source: GeminiFileSource::Uploaded,
            uri: Some("https://gateway.example/files/abc?sig=uri-secret-canary".to_string()),
            download_uri: Some(GeminiDownloadUri(
                "https://gateway.example/download/abc?sig=download-secret-canary".to_string(),
            )),
            created_at: None,
            updated_at: None,
            expires_at: None,
            sha256_base64: None,
            video_duration: None,
            processing_error: None,
        };
        let debug = format!("{file:?}");
        assert!(!debug.contains("uri-secret-canary"));
        assert!(!debug.contains("download-secret-canary"));
        assert!(debug.contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn resumable_upload_validates_same_origin_and_redacts_session_url() {
        let server = MockServer::start().await;
        let upload_session_url = format!(
            "{}/upload/v1beta/files?upload_id=session-secret-canary-123",
            server.uri()
        );
        Mock::given(method("POST"))
            .and(request_target("/upload/v1beta/files"))
            .and(header("x-goog-upload-protocol", "resumable"))
            .and(header("x-goog-upload-command", "start"))
            .and(header("x-goog-upload-header-content-length", "11"))
            .and(header("x-goog-upload-header-content-type", "text/plain"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-goog-upload-url", upload_session_url.as_str()),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(request_target(
                "/upload/v1beta/files?upload_id=session-secret-canary-123",
            ))
            .and(header("x-goog-upload-offset", "0"))
            .and(|req: &wiremock::Request| {
                req.headers
                    .get("x-goog-upload-command")
                    .and_then(|value| value.to_str().ok())
                    == Some("upload, finalize")
            })
            .and(header("content-type", "text/plain"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(
                        json!({
                            "file": {
                                "name": "files/uploaded-1",
                                "displayName": "hello.txt",
                                "mimeType": "text/plain",
                                "sizeBytes": "11",
                                "state": "PROCESSING",
                                "source": "UPLOADED"
                            }
                        })
                        .to_string(),
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;

        let files = provider(server.uri()).files();
        let req = GeminiFileUploadRequest::new("text/plain", Bytes::from_static(b"hello world"))
            .unwrap()
            .with_display_name("hello.txt")
            .unwrap();
        assert!(!format!("{req:?}").contains("hello world"));
        assert!(!format!("{req:?}").contains("hello.txt"));

        let uploaded = files.upload(req).await.unwrap();
        assert_eq!(uploaded.name.as_str(), "files/uploaded-1");
        assert_eq!(uploaded.state, GeminiFileState::Processing);
        server.verify().await;

        // SSRF check: cross-origin x-goog-upload-url must be rejected and NEVER leaked in errors.
        let evil_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/upload/v1beta/files"))
            .respond_with(ResponseTemplate::new(200).insert_header(
                "x-goog-upload-url",
                "https://evil.example.invalid/steal?token=ssrf-secret-canary",
            ))
            .expect(1)
            .mount(&evil_server)
            .await;
        let evil_files = provider(evil_server.uri()).files();
        let err = evil_files
            .upload(GeminiFileUploadRequest::new("text/plain", Bytes::from_static(b"abc")).unwrap())
            .await
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ProtocolViolation);
        let rendered = format!("{err:?} {err}");
        assert!(!rendered.contains("ssrf-secret-canary"));
        assert!(!rendered.contains("evil.example.invalid"));
        evil_server.verify().await;
    }

    #[tokio::test]
    async fn wait_until_active_polls_until_active_and_handles_failed_or_timeout() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(request_target("/v1/files/poll-ok"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(
                json!({"name": "files/poll-ok", "state": "PROCESSING"}).to_string(),
            ))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target("/v1/files/poll-ok"))
            .respond_with(
                ResponseTemplate::new(200).set_body_bytes(
                    json!({"name": "files/poll-ok", "state": "ACTIVE"}).to_string(),
                ),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target("/v1/files/poll-fail"))
            .respond_with(
                ResponseTemplate::new(200).set_body_bytes(
                    json!({"name": "files/poll-fail", "state": "FAILED"}).to_string(),
                ),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target("/v1/files/poll-slow"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(
                json!({"name": "files/poll-slow", "state": "PROCESSING"}).to_string(),
            ))
            .expect(2)
            .mount(&server)
            .await;

        let files = provider(server.uri()).files();
        let poll = GeminiFilePollOptions::new()
            .with_poll_interval(Duration::from_millis(5))
            .unwrap()
            .with_max_wait(Duration::from_secs(5))
            .unwrap()
            .with_max_polls(2)
            .unwrap();

        let active = files
            .wait_until_active(&GeminiFileName::new("files/poll-ok").unwrap(), poll)
            .await
            .unwrap();
        assert_eq!(active.state, GeminiFileState::Active);

        let failed = files
            .wait_until_active(&GeminiFileName::new("files/poll-fail").unwrap(), poll)
            .await
            .unwrap_err();
        assert_eq!(failed.kind(), ErrorKind::Provider);

        let timed_out = files
            .wait_until_active(&GeminiFileName::new("files/poll-slow").unwrap(), poll)
            .await
            .unwrap_err();
        assert_eq!(timed_out.kind(), ErrorKind::Timeout);
        server.verify().await;
    }
}
