//! Sanitized, matchable errors for the Siumai model contracts.

use std::collections::BTreeMap;
use std::error::Error as StdError;
use std::fmt;
use std::time::Duration;

use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize, Serializer};

use crate::language::PartialLanguageOutput;
use crate::provider::{ModelId, ModelOperation, ProviderId, RouteId};

const MAX_PUBLIC_DIAGNOSTIC_TEXT_BYTES: usize = 4096;
/// Largest provider-supplied retry delay retained in public diagnostics.
pub const MAX_RETRY_AFTER_HINT: Duration = Duration::from_secs(24 * 60 * 60);

/// Invalid text requested for a default logging or serialization surface.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum DiagnosticTextError {
    /// Text exceeded the maximum allowed UTF-8 byte length.
    #[error("public diagnostic text exceeds {maximum} bytes")]
    TooLong {
        /// Maximum permitted byte length.
        maximum: usize,
    },
    /// Text contained ASCII or Unicode control characters.
    #[error("public diagnostic text contains control characters")]
    ControlCharacter,
}

/// Bounded text explicitly approved for default diagnostic surfaces.
///
/// This type enforces size and control-character safety, not semantic secrecy.
/// Provider response text, credentials, and payload fragments belong in
/// [`SensitiveResponse`] even when they pass these structural checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct PublicDiagnosticText(String);

impl PublicDiagnosticText {
    /// Validate and wrap dynamic text for use in public diagnostics.
    pub fn new(value: impl Into<String>) -> Result<Self, DiagnosticTextError> {
        let value = value.into();
        if value.len() > MAX_PUBLIC_DIAGNOSTIC_TEXT_BYTES {
            return Err(DiagnosticTextError::TooLong {
                maximum: MAX_PUBLIC_DIAGNOSTIC_TEXT_BYTES,
            });
        }
        if value.chars().any(char::is_control) {
            return Err(DiagnosticTextError::ControlCharacter);
        }
        Ok(Self(value))
    }

    /// Borrow the validated diagnostic text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PublicDiagnosticText {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl From<&'static str> for PublicDiagnosticText {
    fn from(value: &'static str) -> Self {
        let mut sanitized = value
            .chars()
            .map(|character| {
                if character.is_control() {
                    ' '
                } else {
                    character
                }
            })
            .collect::<String>();
        sanitized.truncate(floor_char_boundary(
            &sanitized,
            MAX_PUBLIC_DIAGNOSTIC_TEXT_BYTES,
        ));
        Self(sanitized)
    }
}

impl<'de> Deserialize<'de> for PublicDiagnosticText {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

/// Stable failure classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Caller supplied an invalid request, parameter, or identifier.
    InvalidInput,
    /// Provider, endpoint, transport, or model configuration is invalid.
    Configuration,
    /// Provider rejected credentials or authentication failed.
    Authentication,
    /// Authenticated caller lacks permission for the requested resource or model.
    Authorization,
    /// Requested capability, option, or model family is unsupported by the target.
    Unsupported,
    /// Provider throttled the request due to rate limits.
    RateLimited,
    /// Account quota, billing balance, or usage cap has been exhausted.
    QuotaExceeded,
    /// Input and requested output exceeded the model's context window.
    ContextWindowExceeded,
    /// Operation exceeded its configured deadline or timeout.
    Timeout,
    /// Upstream service is temporarily unavailable or overloaded.
    Unavailable,
    /// Caller cancelled the operation before completion.
    Cancelled,
    /// Network, TLS, proxy, or connection-level failure occurred.
    Transport,
    /// Wire payload could not be decoded or failed protocol validation.
    Protocol,
    /// Provider returned an explicit server-side failure.
    Provider,
    /// Established stream ended before emitting a canonical terminal event.
    UnexpectedEof,
    /// Provider response or stream exceeded local safety size bounds.
    ResponseLimit,
    /// Request exceeded a declared model or resource cardinality limit.
    LimitExceeded,
    /// Provider returned fewer results or items than requested.
    PartialResult,
    /// Provider violated an expected protocol state-machine invariant.
    ProtocolViolation,
    /// Structured output parsing or JSON Schema validation failed.
    StructuredOutput,
    /// Tool lookup, validation, approval, or execution failed.
    Tool,
    /// Unexpected internal invariant failure inside the SDK or runtime.
    Internal,
}

/// A provider-neutral resource whose limit or result cardinality was violated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ResourceKind {
    /// Number of input items in an embedding batch.
    EmbeddingInputs,
    /// Input token count for an embedding request.
    EmbeddingTokens,
    /// Number of candidate documents in a rerank request.
    RerankCandidates,
    /// Number of generated images in an image request.
    ImageOutputs,
    /// Input text length in UTF-8 bytes for speech synthesis.
    SpeechTextBytes,
    /// Input text length in Unicode scalar values for speech synthesis.
    SpeechTextCharacters,
    /// Input audio payload size in bytes for transcription.
    TranscriptionAudioBytes,
    /// Input audio duration in seconds for transcription.
    TranscriptionDurationSeconds,
}

/// Structured, sanitized details for failures callers commonly branch on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ErrorDetail {
    /// A request exceeded a published resource cap.
    LimitExceeded {
        /// The bounded resource that was exceeded.
        resource: ResourceKind,
        /// Observed count or size.
        actual: u64,
        /// Maximum permitted count or size.
        maximum: u64,
    },
    /// A response returned fewer items than required.
    PartialResult {
        /// The resource whose cardinality fell short.
        resource: ResourceKind,
        /// Expected item count.
        expected: u64,
        /// Actual item count returned by the provider.
        actual: u64,
    },
}

/// Where a failure occurred.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorContext {
    /// Model operation that failed, if known.
    pub operation: Option<ModelOperation>,
    /// Canonical provider identifier, if known.
    pub provider: Option<ProviderId>,
    /// Registry route identifier that handled the call, if routed.
    pub route: Option<RouteId>,
    /// Target model identifier, if known.
    pub model: Option<ModelId>,
}

/// Response details with bounded typed accessors.
///
/// Provider request identifiers remain available through [`Self::request_id`]
/// but are redacted from default `Debug` and serialization surfaces. The
/// serialized diagnostic projection is intentionally not a lossless replay
/// representation: deserialization accepts trusted internal snapshots, while
/// serialization emits only whether a request identifier was present.
#[derive(Clone, Default, PartialEq, Eq, Deserialize)]
pub struct ResponseDiagnostics {
    status: Option<u16>,
    provider_code: Option<PublicDiagnosticText>,
    provider_type: Option<PublicDiagnosticText>,
    provider_param: Option<PublicDiagnosticText>,
    request_id: Option<PublicDiagnosticText>,
    #[serde(default, deserialize_with = "duration_millis::deserialize")]
    retry_after: Option<Duration>,
    body_truncated: bool,
}

impl fmt::Debug for ResponseDiagnostics {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResponseDiagnostics")
            .field("status", &self.status)
            .field("provider_code", &self.provider_code)
            .field("provider_type", &self.provider_type)
            .field("provider_param", &self.provider_param)
            .field("request_id_present", &self.request_id.is_some())
            .field("retry_after", &self.retry_after)
            .field("body_truncated", &self.body_truncated)
            .finish()
    }
}

impl Serialize for ResponseDiagnostics {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer.serialize_struct("ResponseDiagnostics", 7)?;
        state.serialize_field("status", &self.status)?;
        state.serialize_field("provider_code", &self.provider_code)?;
        state.serialize_field("provider_type", &self.provider_type)?;
        state.serialize_field("provider_param", &self.provider_param)?;
        state.serialize_field("request_id_present", &self.request_id.is_some())?;
        state.serialize_field(
            "retry_after",
            &self
                .retry_after
                .map(|duration| duration.as_millis().min(u128::from(u64::MAX)) as u64),
        )?;
        state.serialize_field("body_truncated", &self.body_truncated)?;
        state.end()
    }
}

impl ResponseDiagnostics {
    /// Return the HTTP status code reported by the provider, if any.
    pub fn status(&self) -> Option<u16> {
        self.status
    }

    /// Return the sanitized provider-specific error code, if any.
    pub fn provider_code(&self) -> Option<&str> {
        self.provider_code
            .as_ref()
            .map(PublicDiagnosticText::as_str)
    }

    /// Return the sanitized provider-specific error type, if any.
    pub fn provider_type(&self) -> Option<&str> {
        self.provider_type
            .as_ref()
            .map(PublicDiagnosticText::as_str)
    }

    /// Return the sanitized parameter name blamed by the provider, if any.
    pub fn provider_param(&self) -> Option<&str> {
        self.provider_param
            .as_ref()
            .map(PublicDiagnosticText::as_str)
    }

    /// Return the provider-assigned request identifier for support correlation, if any.
    pub fn request_id(&self) -> Option<&str> {
        self.request_id.as_ref().map(PublicDiagnosticText::as_str)
    }

    /// Return the bounded retry delay suggested by the provider, if any.
    pub fn retry_after(&self) -> Option<Duration> {
        self.retry_after
    }

    /// Return `true` when the raw error body was truncated to fit local bounds.
    pub fn body_truncated(&self) -> bool {
        self.body_truncated
    }

    /// Record the HTTP status code.
    pub fn with_status(mut self, status: u16) -> Self {
        self.status = Some(status);
        self
    }

    /// Record the sanitized provider error code.
    pub fn with_provider_code(mut self, code: PublicDiagnosticText) -> Self {
        self.provider_code = Some(code);
        self
    }

    /// Record the sanitized provider error type.
    pub fn with_provider_type(mut self, provider_type: PublicDiagnosticText) -> Self {
        self.provider_type = Some(provider_type);
        self
    }

    /// Record the sanitized provider error parameter name.
    pub fn with_provider_param(mut self, provider_param: PublicDiagnosticText) -> Self {
        self.provider_param = Some(provider_param);
        self
    }

    /// Record the provider request identifier.
    pub fn with_request_id(mut self, request_id: PublicDiagnosticText) -> Self {
        self.request_id = Some(request_id);
        self
    }

    /// Record a retry delay hint when it does not exceed [`MAX_RETRY_AFTER_HINT`].
    pub fn with_retry_after(mut self, retry_after: Duration) -> Self {
        if retry_after <= MAX_RETRY_AFTER_HINT {
            self.retry_after = Some(retry_after);
        }
        self
    }

    /// Remove a retry hint when independent provider signals disagree.
    pub fn without_retry_after(mut self) -> Self {
        self.retry_after = None;
        self
    }

    /// Mark whether the underlying error body was truncated.
    pub fn with_body_truncated(mut self, body_truncated: bool) -> Self {
        self.body_truncated = body_truncated;
        self
    }
}

mod duration_millis {
    use std::time::Duration;

    use serde::{Deserialize, Deserializer};

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Option<Duration>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Option::<u64>::deserialize(deserializer)?.map(Duration::from_millis);
        if value.is_some_and(|duration| duration > super::MAX_RETRY_AFTER_HINT) {
            return Err(serde::de::Error::custom(
                "response retry hint exceeds the maximum duration",
            ));
        }
        Ok(value)
    }
}

/// Explicitly sensitive response material excluded from default diagnostics.
pub struct SensitiveResponse {
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
    headers_truncated: bool,
    body_truncated: bool,
}

/// An underlying error retained for explicit inspection but redacted from
/// default source-chain reporting.
pub struct SensitiveErrorSource {
    source: Box<dyn StdError + Send + Sync + 'static>,
}

impl fmt::Debug for SensitiveErrorSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("SensitiveErrorSource([REDACTED])")
    }
}

impl fmt::Display for SensitiveErrorSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("underlying error source is redacted")
    }
}

impl StdError for SensitiveErrorSource {}

impl SensitiveErrorSource {
    /// Explicitly expose the original source to a trusted caller.
    pub fn expose(&self) -> &(dyn StdError + Send + Sync + 'static) {
        self.source.as_ref()
    }
}

/// Default byte limit for retained sensitive error response bodies (64 KiB).
pub const DEFAULT_SENSITIVE_BODY_LIMIT: usize = 64 * 1024;
/// Default maximum number of headers retained in a [`SensitiveResponse`].
pub const DEFAULT_SENSITIVE_HEADER_COUNT_LIMIT: usize = 64;
/// Default byte limit per header value retained in a [`SensitiveResponse`] (4 KiB).
pub const DEFAULT_SENSITIVE_HEADER_VALUE_LIMIT: usize = 4 * 1024;

impl fmt::Debug for SensitiveResponse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SensitiveResponse")
            .field("headers", &"[REDACTED]")
            .field("body", &"[REDACTED]")
            .field("body_bytes", &self.body.len())
            .field("headers_truncated", &self.headers_truncated)
            .field("body_truncated", &self.body_truncated)
            .finish()
    }
}

impl SensitiveResponse {
    /// Capture raw response headers and body using the default retention limits.
    pub fn new(headers: BTreeMap<String, String>, body: Vec<u8>) -> Self {
        Self::with_limit(headers, body, DEFAULT_SENSITIVE_BODY_LIMIT)
    }

    /// Capture raw response headers and body with a custom maximum body byte length.
    pub fn with_limit(
        headers: BTreeMap<String, String>,
        body: Vec<u8>,
        body_maximum: usize,
    ) -> Self {
        Self::with_limits(
            headers,
            body,
            DEFAULT_SENSITIVE_HEADER_COUNT_LIMIT,
            DEFAULT_SENSITIVE_HEADER_VALUE_LIMIT,
            body_maximum,
        )
    }

    /// Capture raw response headers and body with explicit header and body bounds.
    pub fn with_limits(
        headers: BTreeMap<String, String>,
        mut body: Vec<u8>,
        header_count_maximum: usize,
        header_value_maximum: usize,
        body_maximum: usize,
    ) -> Self {
        let mut bounded_headers = BTreeMap::new();
        let mut headers_truncated = headers.len() > header_count_maximum;
        for (name, mut value) in headers.into_iter().take(header_count_maximum) {
            if value.len() > header_value_maximum {
                value.truncate(floor_char_boundary(&value, header_value_maximum));
                headers_truncated = true;
            }
            bounded_headers.insert(name, value);
        }
        let body_truncated = body.len() > body_maximum;
        body.truncate(body_maximum);
        Self {
            headers: bounded_headers,
            body,
            headers_truncated,
            body_truncated,
        }
    }

    /// Explicitly expose raw response material to a trusted caller.
    pub fn expose(&self) -> (&BTreeMap<String, String>, &[u8]) {
        (&self.headers, &self.body)
    }

    /// Return `true` if either headers or body were truncated to satisfy retention bounds.
    pub fn was_truncated(&self) -> bool {
        self.headers_truncated || self.body_truncated
    }
}

fn floor_char_boundary(value: &str, maximum: usize) -> usize {
    let mut boundary = maximum.min(value.len());
    while !value.is_char_boundary(boundary) {
        boundary -= 1;
    }
    boundary
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamProbeFailure {
    Terminal,
    Interrupted,
}

/// The canonical model and runtime error.
pub struct Error {
    kind: ErrorKind,
    message: PublicDiagnosticText,
    context: Box<ErrorContext>,
    detail: Option<Box<ErrorDetail>>,
    diagnostics: Option<Box<ResponseDiagnostics>>,
    sensitive_response: Option<Box<SensitiveResponse>>,
    partial: Option<Box<PartialLanguageOutput>>,
    source: Option<Box<SensitiveErrorSource>>,
    stream_probe_failure: Option<StreamProbeFailure>,
}

impl Error {
    /// Create an error with text approved for public diagnostics.
    ///
    /// String literals are accepted directly. Dynamic text must first pass
    /// [`PublicDiagnosticText::new`], making the logging decision explicit.
    pub fn new(kind: ErrorKind, message: impl Into<PublicDiagnosticText>) -> Self {
        Self {
            kind,
            message: message.into(),
            context: Box::new(ErrorContext::default()),
            detail: None,
            diagnostics: None,
            sensitive_response: None,
            partial: None,
            source: None,
            stream_probe_failure: None,
        }
    }

    /// Construct an [`ErrorKind::InvalidInput`] error.
    pub fn invalid_input(message: impl Into<PublicDiagnosticText>) -> Self {
        Self::new(ErrorKind::InvalidInput, message)
    }

    /// Construct an [`ErrorKind::Configuration`] error.
    pub fn configuration(message: impl Into<PublicDiagnosticText>) -> Self {
        Self::new(ErrorKind::Configuration, message)
    }

    /// Construct an [`ErrorKind::Unsupported`] error.
    pub fn unsupported(message: impl Into<PublicDiagnosticText>) -> Self {
        Self::new(ErrorKind::Unsupported, message)
    }

    /// Construct an [`ErrorKind::Tool`] error.
    pub fn tool(message: impl Into<PublicDiagnosticText>) -> Self {
        Self::new(ErrorKind::Tool, message)
    }

    /// Construct an [`ErrorKind::StructuredOutput`] error.
    pub fn structured_output(message: impl Into<PublicDiagnosticText>) -> Self {
        Self::new(ErrorKind::StructuredOutput, message)
    }

    /// Construct an [`ErrorKind::UnexpectedEof`] error for an unterminated stream.
    pub fn unexpected_eof() -> Self {
        Self::new(
            ErrorKind::UnexpectedEof,
            "established stream ended without a protocol terminal event",
        )
    }

    /// Construct an [`ErrorKind::Cancelled`] error.
    pub fn cancelled(message: impl Into<PublicDiagnosticText>) -> Self {
        Self::new(ErrorKind::Cancelled, message)
    }

    /// Construct an [`ErrorKind::LimitExceeded`] error with structured [`ErrorDetail::LimitExceeded`] metadata.
    pub fn limit_exceeded(resource: ResourceKind, actual: u64, maximum: u64) -> Self {
        Self::new(ErrorKind::LimitExceeded, "provider model limit exceeded").with_detail(
            ErrorDetail::LimitExceeded {
                resource,
                actual,
                maximum,
            },
        )
    }

    /// Construct an [`ErrorKind::PartialResult`] error with structured [`ErrorDetail::PartialResult`] metadata.
    pub fn partial_result(resource: ResourceKind, expected: u64, actual: u64) -> Self {
        Self::new(
            ErrorKind::PartialResult,
            "provider returned an incomplete result",
        )
        .with_detail(ErrorDetail::PartialResult {
            resource,
            expected,
            actual,
        })
    }

    /// Construct an [`ErrorKind::ProtocolViolation`] error.
    pub fn protocol_violation(message: impl Into<PublicDiagnosticText>) -> Self {
        Self::new(ErrorKind::ProtocolViolation, message)
    }

    /// Return the stable classification of this error.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// Whether this error came from a failed terminal during fallback's pre-output probe.
    /// Such failures have not reported any stream output or usage.
    #[doc(hidden)]
    pub fn is_pre_output_stream_failure(&self) -> bool {
        self.stream_probe_failure == Some(StreamProbeFailure::Terminal)
    }

    pub(crate) fn stream_probe_failure(&self) -> Option<StreamProbeFailure> {
        self.stream_probe_failure
    }

    pub(crate) fn with_stream_probe_failure(mut self, failure: StreamProbeFailure) -> Self {
        if self.stream_probe_failure != Some(StreamProbeFailure::Interrupted) {
            self.stream_probe_failure = Some(failure);
        }
        self
    }

    /// Return the sanitized diagnostic message.
    pub fn message(&self) -> &str {
        self.message.as_str()
    }

    /// Return the provider, route, model, and operation context for this error.
    pub fn context(&self) -> &ErrorContext {
        self.context.as_ref()
    }

    /// Return structured failure details for limit or cardinality errors, if present.
    pub fn detail(&self) -> Option<&ErrorDetail> {
        self.detail.as_deref()
    }

    /// Return sanitized HTTP and provider response diagnostics, if available.
    pub fn diagnostics(&self) -> Option<&ResponseDiagnostics> {
        self.diagnostics.as_deref()
    }

    /// Convenience accessor for the HTTP status code recorded in response diagnostics.
    pub fn status(&self) -> Option<u16> {
        self.diagnostics.as_deref().and_then(|diag| diag.status())
    }

    /// Convenience accessor for the bounded provider retry-after hint, if present.
    pub fn retry_after(&self) -> Option<Duration> {
        self.diagnostics
            .as_deref()
            .and_then(|diag| diag.retry_after())
    }

    /// Convenience accessor for the sanitized provider error code, if present.
    pub fn provider_code(&self) -> Option<&str> {
        self.diagnostics
            .as_deref()
            .and_then(|diag| diag.provider_code())
    }

    /// Convenience accessor for the sanitized provider error type, if present.
    pub fn provider_type(&self) -> Option<&str> {
        self.diagnostics
            .as_deref()
            .and_then(|diag| diag.provider_type())
    }

    /// Convenience accessor for the sanitized provider request identifier, if present.
    pub fn request_id(&self) -> Option<&str> {
        self.diagnostics
            .as_deref()
            .and_then(|diag| diag.request_id())
    }

    /// Return `true` when this error kind is commonly transient and may be retried
    /// when submission safety permits.
    pub fn is_retryable(&self) -> bool {
        matches!(
            self.kind,
            ErrorKind::RateLimited
                | ErrorKind::Unavailable
                | ErrorKind::Timeout
                | ErrorKind::Transport
                | ErrorKind::UnexpectedEof
        )
    }

    /// Explicitly access raw response details. Never log this value implicitly.
    pub fn sensitive_response(&self) -> Option<&SensitiveResponse> {
        self.sensitive_response.as_deref()
    }

    /// Explicitly access the original error source. Never log it implicitly.
    pub fn sensitive_source(&self) -> Option<&SensitiveErrorSource> {
        self.source.as_deref()
    }

    /// Return bounded observational partial output captured before failure, if any.
    pub fn partial(&self) -> Option<&PartialLanguageOutput> {
        self.partial.as_deref()
    }

    /// Take and remove any bounded observational partial output stored on this error.
    pub fn take_partial(&mut self) -> Option<PartialLanguageOutput> {
        self.partial.take().map(|partial| *partial)
    }

    /// Attach bounded observational partial output captured before the failure.
    pub fn with_partial(mut self, partial: PartialLanguageOutput) -> Self {
        self.partial = Some(Box::new(partial));
        self
    }

    /// Attach optional bounded partial output when `Some`.
    pub fn with_optional_partial(mut self, partial: Option<PartialLanguageOutput>) -> Self {
        if let Some(partial) = partial {
            self.partial = Some(Box::new(partial));
        }
        self
    }

    /// Attach provider, model, route, and operation context to this error.
    pub fn with_context(mut self, context: ErrorContext) -> Self {
        self.context = Box::new(context);
        self
    }

    /// Attach the configured Registry route that handled this operation.
    ///
    /// Provider implementations normally do not know which application route
    /// selected their shared runtime, so the Registry adds this field at the
    /// outer model boundary. The rest of the provider/model context is kept
    /// intact.
    pub fn with_route(mut self, route: crate::RouteId) -> Self {
        self.context.route = Some(route);
        self
    }

    /// Attach structured [`ErrorDetail`] metadata.
    pub fn with_detail(mut self, detail: ErrorDetail) -> Self {
        self.detail = Some(Box::new(detail));
        self
    }

    /// Attach sanitized [`ResponseDiagnostics`].
    pub fn with_diagnostics(mut self, diagnostics: ResponseDiagnostics) -> Self {
        self.diagnostics = Some(Box::new(diagnostics));
        self
    }

    /// Attach redacted [`SensitiveResponse`] material for explicit trusted inspection.
    pub fn with_sensitive_response(mut self, response: SensitiveResponse) -> Self {
        self.sensitive_response = Some(Box::new(response));
        self
    }

    /// Attach an underlying source error redacted from default `Display`/`Debug` output.
    pub fn with_source(mut self, source: impl StdError + Send + Sync + 'static) -> Self {
        self.source = Some(Box::new(SensitiveErrorSource {
            source: Box::new(source),
        }));
        self
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?}: {}", self.kind, self.message)?;
        let mut first = true;
        let mut write_field = |formatter: &mut fmt::Formatter<'_>,
                               key: &str,
                               value: &dyn fmt::Display|
         -> fmt::Result {
            if first {
                formatter.write_str(" (")?;
                first = false;
            } else {
                formatter.write_str(", ")?;
            }
            write!(formatter, "{key}={value}")
        };
        if let Some(provider) = &self.context.provider {
            write_field(formatter, "provider", provider)?;
        }
        if let Some(model) = &self.context.model {
            write_field(formatter, "model", model)?;
        }
        if let Some(status) = self.status() {
            write_field(formatter, "status", &status)?;
        }
        if let Some(code) = self.provider_code() {
            write_field(formatter, "code", &code)?;
        }
        if let Some(retry_after) = self.retry_after() {
            write_field(formatter, "retry_after_ms", &retry_after.as_millis())?;
        }
        if !first {
            formatter.write_str(")")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Error")
            .field("kind", &self.kind)
            .field("message", &self.message)
            .field("context", &self.context)
            .field("detail", &self.detail)
            .field("diagnostics", &self.diagnostics)
            .field(
                "sensitive_response",
                &self.sensitive_response.as_ref().map(|_| "[REDACTED]"),
            )
            .field("has_partial", &self.partial.is_some())
            .field("has_source", &self.source.is_some())
            .finish()
    }
}

impl From<crate::fallback::FallbackConfigError> for Error {
    fn from(error: crate::fallback::FallbackConfigError) -> Self {
        Self::configuration("invalid fallback language model configuration").with_source(error)
    }
}

impl From<crate::provider::InvalidId> for Error {
    fn from(error: crate::provider::InvalidId) -> Self {
        Self::invalid_input("invalid identifier").with_source(error)
    }
}

impl From<crate::provider::ModelLookupError> for Error {
    fn from(error: crate::provider::ModelLookupError) -> Self {
        let kind = match &error {
            crate::provider::ModelLookupError::UnsupportedFamily { .. } => ErrorKind::Unsupported,
            crate::provider::ModelLookupError::InvalidModelId(_)
            | crate::provider::ModelLookupError::InvalidModelReference { .. } => {
                ErrorKind::InvalidInput
            }
            crate::provider::ModelLookupError::Construction { source } => source.kind(),
            crate::provider::ModelLookupError::IdentityMismatch { .. } => ErrorKind::Configuration,
        };
        Self::new(kind, "failed to resolve provider model").with_source(error)
    }
}

impl From<crate::options::ProviderOptionError> for Error {
    fn from(error: crate::options::ProviderOptionError) -> Self {
        Self::invalid_input("invalid provider options").with_source(error)
    }
}

impl From<crate::annotations::ProviderAnnotationError> for Error {
    fn from(error: crate::annotations::ProviderAnnotationError) -> Self {
        Self::invalid_input("invalid provider annotation").with_source(error)
    }
}

impl From<crate::language::LanguageRequestError> for Error {
    fn from(error: crate::language::LanguageRequestError) -> Self {
        Self::invalid_input("invalid language request").with_source(error)
    }
}

impl From<crate::language::LanguageResponseError> for Error {
    fn from(error: crate::language::LanguageResponseError) -> Self {
        Self::protocol_violation("invalid language response").with_source(error)
    }
}

impl From<crate::language::MessageValidationError> for Error {
    fn from(error: crate::language::MessageValidationError) -> Self {
        Self::invalid_input("invalid message").with_source(error)
    }
}

impl From<crate::language::GenerationConfigError> for Error {
    fn from(error: crate::language::GenerationConfigError) -> Self {
        Self::invalid_input("invalid generation configuration").with_source(error)
    }
}

impl From<crate::tool::InvalidToolSpec> for Error {
    fn from(error: crate::tool::InvalidToolSpec) -> Self {
        Self::invalid_input("invalid tool specification").with_source(error)
    }
}

impl From<crate::tool::InvalidToolCall> for Error {
    fn from(error: crate::tool::InvalidToolCall) -> Self {
        Self::invalid_input("invalid tool call").with_source(error)
    }
}

impl From<crate::tool::InvalidToolInput> for Error {
    fn from(error: crate::tool::InvalidToolInput) -> Self {
        Self::invalid_input("invalid tool input").with_source(error)
    }
}

impl From<crate::language::OpaqueProviderItemError> for Error {
    fn from(error: crate::language::OpaqueProviderItemError) -> Self {
        Self::invalid_input("invalid opaque provider item").with_source(error)
    }
}

impl From<crate::language::PartialLanguageOutputError> for Error {
    fn from(error: crate::language::PartialLanguageOutputError) -> Self {
        Self::invalid_input("invalid partial language output").with_source(error)
    }
}

impl StdError for Error {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.source
            .as_deref()
            .map(|source| source as &(dyn StdError + 'static))
    }
}

impl Serialize for Error {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer.serialize_struct("Error", 5)?;
        state.serialize_field("kind", &self.kind)?;
        state.serialize_field("message", &self.message)?;
        state.serialize_field("context", &self.context)?;
        state.serialize_field("detail", &self.detail)?;
        state.serialize_field("diagnostics", &self.diagnostics)?;
        state.end()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_surfaces_do_not_expose_raw_response_material() {
        let error = Error::new(ErrorKind::Provider, "provider rejected the request")
            .with_sensitive_response(SensitiveResponse::new(
                BTreeMap::from([("authorization".to_string(), "secret-header".to_string())]),
                b"secret-body".to_vec(),
            ));

        let debug = format!("{error:?}");
        let display = error.to_string();
        let serialized = serde_json::to_string(&error).unwrap();
        for surface in [debug, display, serialized] {
            assert!(!surface.contains("secret-header"));
            assert!(!surface.contains("secret-body"));
        }
    }

    #[test]
    fn response_diagnostics_preserve_matchable_provider_fields() {
        let diagnostics = ResponseDiagnostics::default()
            .with_provider_code(PublicDiagnosticText::new("invalid_parameter").unwrap())
            .with_provider_type(PublicDiagnosticText::new("invalid_request_error").unwrap())
            .with_provider_param(PublicDiagnosticText::new("thinking.keep").unwrap())
            .with_request_id(PublicDiagnosticText::new("request-private-canary").unwrap())
            .with_retry_after(Duration::from_secs(3));

        assert_eq!(diagnostics.provider_code(), Some("invalid_parameter"));
        assert_eq!(diagnostics.provider_type(), Some("invalid_request_error"));
        assert_eq!(diagnostics.provider_param(), Some("thinking.keep"));
        assert_eq!(diagnostics.request_id(), Some("request-private-canary"));
        assert_eq!(diagnostics.retry_after(), Some(Duration::from_secs(3)));
        let debug = format!("{diagnostics:?}");
        let serialized = serde_json::to_string(&diagnostics).unwrap();
        assert!(!debug.contains("request-private-canary"));
        assert!(!serialized.contains("request-private-canary"));
        assert!(debug.contains("request_id_present: true"));
        assert!(serialized.contains("\"request_id_present\":true"));
        assert_eq!(
            diagnostics
                .clone()
                .with_retry_after(MAX_RETRY_AFTER_HINT + Duration::from_secs(1))
                .retry_after(),
            Some(Duration::from_secs(3))
        );
        assert_eq!(diagnostics.without_retry_after().retry_after(), None);
        assert!(
            serde_json::from_value::<ResponseDiagnostics>(serde_json::json!({
                "retry_after": (MAX_RETRY_AFTER_HINT + Duration::from_secs(1)).as_millis()
            }))
            .is_err()
        );
    }

    #[test]
    fn error_owns_partial_output_and_exposes_diagnostic_helpers() {
        use crate::{PartialLanguageOutput, PartialLanguageOutputPart, Usage};

        let partial = PartialLanguageOutput::new(
            vec![PartialLanguageOutputPart::Text {
                text: "partial answer".to_string(),
            }],
            Usage::default().with_output_tokens(3),
        )
        .unwrap();

        let diagnostics = ResponseDiagnostics::default()
            .with_status(429)
            .with_provider_code("rate_limit".into())
            .with_provider_type("rate_limit_error".into())
            .with_request_id("req-123".into())
            .with_retry_after(Duration::from_secs(5));
        let mut err = Error::new(ErrorKind::RateLimited, "interrupted")
            .with_partial(partial.clone())
            .with_diagnostics(diagnostics);
        assert_eq!(err.provider_type(), Some("rate_limit_error"));
        assert_eq!(err.request_id(), Some("req-123"));
        assert_eq!(err.partial(), Some(&partial));
        assert_eq!(err.status(), Some(429));
        assert_eq!(err.provider_code(), Some("rate_limit"));
        assert_eq!(err.retry_after(), Some(Duration::from_secs(5)));
        assert!(err.is_retryable());

        assert_eq!(err.take_partial(), Some(partial));
        assert!(err.partial().is_none());
    }

    #[test]
    fn sensitive_response_requires_explicit_access() {
        let error = Error::new(ErrorKind::Provider, "safe")
            .with_sensitive_response(SensitiveResponse::new(BTreeMap::new(), b"raw".to_vec()));
        assert_eq!(error.sensitive_response().unwrap().expose().1, b"raw");
    }

    #[test]
    fn sensitive_response_is_bounded_at_construction() {
        let response = SensitiveResponse::with_limit(BTreeMap::new(), vec![7; 16], 4);
        assert_eq!(response.expose().1, &[7; 4]);
        assert!(response.was_truncated());
    }

    #[test]
    fn limit_details_are_matchable_and_safe_to_serialize() {
        let error = Error::limit_exceeded(ResourceKind::ImageOutputs, 5, 4);

        assert_eq!(error.kind(), ErrorKind::LimitExceeded);
        assert_eq!(
            error.detail(),
            Some(&ErrorDetail::LimitExceeded {
                resource: ResourceKind::ImageOutputs,
                actual: 5,
                maximum: 4,
            })
        );
        let serialized = serde_json::to_value(&error).unwrap();
        assert_eq!(serialized["detail"]["LimitExceeded"]["maximum"], 4);
    }

    #[test]
    fn sensitive_response_bounds_raw_headers_as_well_as_body() {
        let response = SensitiveResponse::with_limits(
            BTreeMap::from([
                ("first".to_string(), "long-value".to_string()),
                ("second".to_string(), "ignored".to_string()),
            ]),
            Vec::new(),
            1,
            4,
            0,
        );
        let (headers, _) = response.expose();
        assert_eq!(headers.len(), 1);
        assert_eq!(headers["first"], "long");
        assert!(response.was_truncated());
    }

    #[test]
    fn default_source_chain_is_redacted_but_explicit_source_is_retained() {
        #[derive(Debug, thiserror::Error)]
        #[error("secret source payload")]
        struct SecretSource;

        let error =
            Error::new(ErrorKind::Transport, "safe transport failure").with_source(SecretSource);
        let default_source = StdError::source(&error).unwrap().to_string();
        let explicit_source = error.sensitive_source().unwrap().expose().to_string();

        assert!(!default_source.contains("secret source payload"));
        assert!(explicit_source.contains("secret source payload"));
    }

    #[test]
    fn dynamic_default_diagnostic_text_requires_bounded_control_free_opt_in() {
        assert!(PublicDiagnosticText::new("provider\nraw body").is_err());
        assert!(
            PublicDiagnosticText::new("x".repeat(MAX_PUBLIC_DIAGNOSTIC_TEXT_BYTES + 1)).is_err()
        );

        let approved = PublicDiagnosticText::new("request rejected").unwrap();
        let error = Error::new(ErrorKind::Provider, approved);
        assert_eq!(error.message(), "request rejected");
    }

    #[test]
    fn route_context_preserves_provider_context() {
        let error = Error::new(ErrorKind::Provider, "request failed").with_context(ErrorContext {
            operation: Some(ModelOperation::Generate),
            provider: Some(ProviderId::new("openai").unwrap()),
            route: None,
            model: Some(ModelId::new("gpt-5.6-sol").unwrap()),
        });

        let error = error.with_route(RouteId::new("production").unwrap());
        assert_eq!(
            error.context().route.as_ref().map(RouteId::as_str),
            Some("production")
        );
        assert_eq!(
            error.context().provider.as_ref().map(ProviderId::as_str),
            Some("openai")
        );
        assert_eq!(
            error.context().model.as_ref().map(ModelId::as_str),
            Some("gpt-5.6-sol")
        );
    }
}
