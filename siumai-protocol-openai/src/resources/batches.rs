use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use super::common::deserialize_object;
use super::{OpenAiFileExpiresAfter, OpenAiMetadata, OpenAiResourceCodecError};

const MAX_BATCH_ENDPOINT_BYTES: usize = 256;

/// The API path targeted by the requests in an uploaded batch file.
/// See the [OpenAI Batch create reference](https://developers.openai.com/api/reference/resources/batches/methods/create), verified on 2026-12-06.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum OpenAiBatchEndpoint {
    Responses,
    ChatCompletions,
    Embeddings,
    Completions,
    Moderations,
    ImageGenerations,
    ImageEdits,
    /// A path returned by the API or configured for a custom endpoint.
    Custom(String),
}

impl OpenAiBatchEndpoint {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Responses => "/v1/responses",
            Self::ChatCompletions => "/v1/chat/completions",
            Self::Embeddings => "/v1/embeddings",
            Self::Completions => "/v1/completions",
            Self::Moderations => "/v1/moderations",
            Self::ImageGenerations => "/v1/images/generations",
            Self::ImageEdits => "/v1/images/edits",
            Self::Custom(path) => path,
        }
    }

    /// Check whether the path is documented for creation on the official Batch API.
    pub fn is_documented(&self) -> bool {
        Self::from_documented_path(self.as_str()).is_some()
    }

    fn from_documented_path(path: &str) -> Option<Self> {
        Some(match path {
            "/v1/responses" => Self::Responses,
            "/v1/chat/completions" => Self::ChatCompletions,
            "/v1/embeddings" => Self::Embeddings,
            "/v1/completions" => Self::Completions,
            "/v1/moderations" => Self::Moderations,
            "/v1/images/generations" => Self::ImageGenerations,
            "/v1/images/edits" => Self::ImageEdits,
            _ => return None,
        })
    }

    /// Check that the value is a `/v1/` path of at most 256 bytes with
    /// unreserved characters in each segment.
    pub fn validate(&self) -> Result<(), OpenAiResourceCodecError> {
        let path = self.as_str();
        if path.len() <= MAX_BATCH_ENDPOINT_BYTES
            && let Some(suffix) = path.strip_prefix("/v1/")
            && suffix.split('/').all(|segment| {
                !matches!(segment, "" | "." | "..")
                    && segment.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~')
                    })
            })
        {
            Ok(())
        } else {
            Err(OpenAiResourceCodecError::InvalidBatchEndpoint)
        }
    }
}

impl fmt::Debug for OpenAiBatchEndpoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Custom(_) => "Custom(<redacted>)",
            endpoint => endpoint.as_str(),
        })
    }
}

impl Serialize for OpenAiBatchEndpoint {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for OpenAiBatchEndpoint {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        Ok(Self::from_documented_path(&value).unwrap_or(Self::Custom(value)))
    }
}

/// The time window for a batch to complete.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum OpenAiBatchCompletionWindow {
    Hours24,
    /// A value returned by the API. Creation currently supports `Hours24`.
    Unknown(String),
}

impl OpenAiBatchCompletionWindow {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Hours24 => "24h",
            Self::Unknown(value) => value,
        }
    }
}

impl fmt::Debug for OpenAiBatchCompletionWindow {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Hours24 => "Hours24",
            Self::Unknown(_) => "Unknown(<redacted>)",
        })
    }
}

impl Serialize for OpenAiBatchCompletionWindow {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for OpenAiBatchCompletionWindow {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        Ok(match value.as_str() {
            "24h" => Self::Hours24,
            _ => Self::Unknown(value),
        })
    }
}

/// The lifecycle status of an OpenAI batch.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum OpenAiBatchStatus {
    Validating,
    Failed,
    InProgress,
    Finalizing,
    Completed,
    Expired,
    Cancelling,
    Cancelled,
    Unknown(String),
}

impl OpenAiBatchStatus {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Validating => "validating",
            Self::Failed => "failed",
            Self::InProgress => "in_progress",
            Self::Finalizing => "finalizing",
            Self::Completed => "completed",
            Self::Expired => "expired",
            Self::Cancelling => "cancelling",
            Self::Cancelled => "cancelled",
            Self::Unknown(value) => value,
        }
    }
}

impl fmt::Debug for OpenAiBatchStatus {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Unknown(_) => "Unknown(<redacted>)",
            status => status.as_str(),
        })
    }
}

impl Serialize for OpenAiBatchStatus {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for OpenAiBatchStatus {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        Ok(match value.as_str() {
            "validating" => Self::Validating,
            "failed" => Self::Failed,
            "in_progress" => Self::InProgress,
            "finalizing" => Self::Finalizing,
            "completed" => Self::Completed,
            "expired" => Self::Expired,
            "cancelling" => Self::Cancelling,
            "cancelled" => Self::Cancelled,
            _ => Self::Unknown(value),
        })
    }
}

/// Request body for starting a batch from an uploaded JSONL file with purpose `batch`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiBatchCreateRequest {
    pub input_file_id: String,
    pub endpoint: OpenAiBatchEndpoint,
    pub completion_window: OpenAiBatchCompletionWindow,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<OpenAiMetadata>,
    /// Expiration of the generated output and error files, relative to file creation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_expires_after: Option<OpenAiFileExpiresAfter>,
}

impl OpenAiBatchCreateRequest {
    /// Create a request with the supported 24-hour completion window.
    pub fn new(input_file_id: impl Into<String>, endpoint: OpenAiBatchEndpoint) -> Self {
        Self {
            input_file_id: input_file_id.into(),
            endpoint,
            completion_window: OpenAiBatchCompletionWindow::Hours24,
            metadata: None,
            output_expires_after: None,
        }
    }

    /// Attach up to 16 entries with nonempty keys of at most 64 Unicode characters
    /// and values of at most 512 Unicode characters. The request body also has a transport byte limit.
    pub fn with_metadata(mut self, metadata: OpenAiMetadata) -> Self {
        self.metadata = Some(metadata);
        self
    }

    /// Set the generated files' lifetime to between one hour and 30 days.
    pub fn with_output_expiration(mut self, expires_after: OpenAiFileExpiresAfter) -> Self {
        self.output_expires_after = Some(expires_after);
        self
    }
}

impl fmt::Debug for OpenAiBatchCreateRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiBatchCreateRequest")
            .field("endpoint", &self.endpoint)
            .field("completion_window", &self.completion_window)
            .field(
                "metadata_entries",
                &self.metadata.as_ref().map(BTreeMap::len),
            )
            .field("output_expires_after", &self.output_expires_after)
            .finish_non_exhaustive()
    }
}

/// Request count summary reported by OpenAI for a batch.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiBatchRequestCounts {
    pub total: u64,
    pub completed: u64,
    pub failed: u64,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl fmt::Debug for OpenAiBatchRequestCounts {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiBatchRequestCounts")
            .field("total", &self.total)
            .field("completed", &self.completed)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

/// One diagnostic reported by OpenAI while processing a batch.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiBatchError {
    pub code: Option<String>,
    pub message: Option<String>,
    pub param: Option<String>,
    pub line: Option<u64>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl fmt::Debug for OpenAiBatchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiBatchError")
            .field("line", &self.line)
            .finish_non_exhaustive()
    }
}

/// Diagnostics attached to an OpenAI batch resource.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiBatchErrors {
    pub object: Option<String>,
    #[serde(default)]
    pub data: Vec<OpenAiBatchError>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl fmt::Debug for OpenAiBatchErrors {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiBatchErrors")
            .field("data_len", &self.data.len())
            .finish_non_exhaustive()
    }
}

/// Token usage reported for a batch when available.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiBatchUsage {
    pub input_tokens: u64,
    pub input_tokens_details: OpenAiBatchInputTokenDetails,
    pub output_tokens: u64,
    pub output_tokens_details: OpenAiBatchOutputTokenDetails,
    pub total_tokens: u64,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl fmt::Debug for OpenAiBatchUsage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiBatchUsage")
            .field("input_tokens", &self.input_tokens)
            .field("output_tokens", &self.output_tokens)
            .field("total_tokens", &self.total_tokens)
            .finish_non_exhaustive()
    }
}

/// Batch input token breakdown.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiBatchInputTokenDetails {
    pub cached_tokens: u64,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl fmt::Debug for OpenAiBatchInputTokenDetails {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiBatchInputTokenDetails")
            .field("cached_tokens", &self.cached_tokens)
            .finish_non_exhaustive()
    }
}

/// Batch output token breakdown.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiBatchOutputTokenDetails {
    pub reasoning_tokens: u64,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl fmt::Debug for OpenAiBatchOutputTokenDetails {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiBatchOutputTokenDetails")
            .field("reasoning_tokens", &self.reasoning_tokens)
            .finish_non_exhaustive()
    }
}

/// OpenAI Batch metadata, status and generated file IDs.
///
/// Unknown fields are kept within the configured response byte limit when
/// obtained through the OpenAI provider.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiBatch {
    pub id: String,
    #[serde(deserialize_with = "deserialize_batch_object")]
    pub object: String,
    pub endpoint: OpenAiBatchEndpoint,
    pub errors: Option<OpenAiBatchErrors>,
    pub input_file_id: String,
    pub completion_window: OpenAiBatchCompletionWindow,
    pub status: OpenAiBatchStatus,
    pub output_file_id: Option<String>,
    pub error_file_id: Option<String>,
    pub created_at: i64,
    pub in_progress_at: Option<i64>,
    pub expires_at: Option<i64>,
    pub finalizing_at: Option<i64>,
    pub completed_at: Option<i64>,
    pub failed_at: Option<i64>,
    pub expired_at: Option<i64>,
    pub cancelling_at: Option<i64>,
    pub cancelled_at: Option<i64>,
    pub request_counts: Option<OpenAiBatchRequestCounts>,
    pub metadata: Option<OpenAiMetadata>,
    pub model: Option<String>,
    pub usage: Option<OpenAiBatchUsage>,
    /// Future fields retained within the provider transport's response byte limit.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

fn deserialize_batch_object<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<String, D::Error> {
    deserialize_object(deserializer, "batch")
}

impl fmt::Debug for OpenAiBatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiBatch")
            .field("status", &self.status)
            .field("request_counts", &self.request_counts)
            .field("has_errors", &self.errors.is_some())
            .field("has_usage", &self.usage.is_some())
            .field(
                "metadata_entries",
                &self.metadata.as_ref().map(BTreeMap::len),
            )
            .field("extra_fields", &self.extra.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn batch_payload() -> Value {
        json!({
            "id": "batch_123",
            "object": "batch",
            "input_file_id": "file_123",
            "endpoint": "/v1/responses",
            "completion_window": "24h",
            "status": "validating",
            "created_at": 1_714_501_000
        })
    }

    #[test]
    fn batch_endpoints_use_the_documented_strings() {
        for (path, endpoint) in [
            ("/v1/responses", OpenAiBatchEndpoint::Responses),
            ("/v1/chat/completions", OpenAiBatchEndpoint::ChatCompletions),
            ("/v1/embeddings", OpenAiBatchEndpoint::Embeddings),
            ("/v1/completions", OpenAiBatchEndpoint::Completions),
            ("/v1/moderations", OpenAiBatchEndpoint::Moderations),
            (
                "/v1/images/generations",
                OpenAiBatchEndpoint::ImageGenerations,
            ),
            ("/v1/images/edits", OpenAiBatchEndpoint::ImageEdits),
        ] {
            assert_eq!(serde_json::to_value(&endpoint).unwrap(), path);
            assert_eq!(
                serde_json::from_value::<OpenAiBatchEndpoint>(json!(path)).unwrap(),
                endpoint
            );
            endpoint.validate().unwrap();
        }
    }

    #[test]
    fn custom_batch_endpoint_must_be_a_bounded_versioned_path() {
        OpenAiBatchEndpoint::Custom("/v1/future-endpoint/run".into())
            .validate()
            .unwrap();
        let at_limit = format!(
            "/v1/{}",
            "x".repeat(MAX_BATCH_ENDPOINT_BYTES - "/v1/".len())
        );
        OpenAiBatchEndpoint::Custom(at_limit.clone())
            .validate()
            .unwrap();

        for path in [
            String::new(),
            "https://api.example.test/v1/responses".into(),
            "//api.example.test/v1/responses".into(),
            "/v1/".into(),
            "/v1/new//path".into(),
            "/v1/../new".into(),
            "/v1/./new".into(),
            "/v1/new%2Fpath".into(),
            "/v1/new?query=1".into(),
            "/v1/new#fragment".into(),
            "/v1/new\npath".into(),
            "/v1/new\\path".into(),
            format!("{at_limit}x"),
        ] {
            assert_eq!(
                OpenAiBatchEndpoint::Custom(path).validate(),
                Err(OpenAiResourceCodecError::InvalidBatchEndpoint),
            );
        }
    }

    #[test]
    fn batch_statuses_use_the_documented_strings() {
        for (name, status) in [
            ("validating", OpenAiBatchStatus::Validating),
            ("failed", OpenAiBatchStatus::Failed),
            ("in_progress", OpenAiBatchStatus::InProgress),
            ("finalizing", OpenAiBatchStatus::Finalizing),
            ("completed", OpenAiBatchStatus::Completed),
            ("expired", OpenAiBatchStatus::Expired),
            ("cancelling", OpenAiBatchStatus::Cancelling),
            ("cancelled", OpenAiBatchStatus::Cancelled),
        ] {
            let decoded = serde_json::from_value::<OpenAiBatchStatus>(json!(name)).unwrap();
            assert_eq!(decoded, status);
            assert_eq!(serde_json::to_value(&status).unwrap(), name);
        }
    }

    #[test]
    fn batch_create_request_defaults_to_the_24_hour_wire_shape() {
        let request = OpenAiBatchCreateRequest::new("file_123", OpenAiBatchEndpoint::Responses);
        let payload = serde_json::to_value(&request).unwrap();
        assert_eq!(
            payload,
            json!({
                "input_file_id": "file_123",
                "endpoint": "/v1/responses",
                "completion_window": "24h"
            })
        );
        assert_eq!(
            serde_json::from_value::<OpenAiBatchCreateRequest>(payload).unwrap(),
            request
        );
    }

    #[test]
    fn batch_accepts_omitted_and_nullable_observations() {
        let mut payload = batch_payload();
        let batch: OpenAiBatch = serde_json::from_value(payload.clone()).unwrap();
        assert_eq!(batch.status, OpenAiBatchStatus::Validating);
        assert!(batch.request_counts.is_none());
        assert!(batch.model.is_none());
        assert!(batch.usage.is_none());

        payload["errors"] = json!({});
        payload["metadata"] = Value::Null;
        payload["output_file_id"] = Value::Null;
        payload["expires_at"] = Value::Null;
        payload["usage"] = Value::Null;
        payload["request_counts"] = Value::Null;
        let batch: OpenAiBatch = serde_json::from_value(payload).unwrap();
        let errors = batch.errors.unwrap();
        assert!(errors.object.is_none());
        assert!(errors.data.is_empty());
        assert!(batch.metadata.is_none());
        assert!(batch.output_file_id.is_none());
        assert!(batch.expires_at.is_none());
        assert!(batch.usage.is_none());
        assert!(batch.request_counts.is_none());
    }

    #[test]
    fn batch_preserves_provider_fields_and_future_values() {
        let mut payload = batch_payload();
        payload["endpoint"] = json!("/v1/future");
        payload["status"] = json!("future_status");
        payload["completion_window"] = json!("48h");
        payload["model"] = json!("future-model");
        payload["output_file_id"] = json!("file_output");
        payload["error_file_id"] = json!("file_errors");
        payload["in_progress_at"] = json!(1_714_501_001);
        payload["expires_at"] = json!(1_714_587_400);
        payload["completed_at"] = json!(1_714_501_100);
        payload["request_counts"] = json!({"total": 2, "completed": 1, "failed": 1});
        payload["errors"] = json!({"object": "list", "data": [{"line": 2, "param": null}]});
        payload["usage"] = json!({
            "input_tokens": 12,
            "input_tokens_details": {"cached_tokens": 4},
            "output_tokens": 8,
            "output_tokens_details": {"reasoning_tokens": 2, "future_detail": true},
            "total_tokens": 20
        });
        payload["future_field"] = json!({"nested": true});

        let batch: OpenAiBatch = serde_json::from_value(payload).unwrap();
        assert_eq!(
            batch.endpoint,
            OpenAiBatchEndpoint::Custom("/v1/future".into())
        );
        assert_eq!(
            batch.status,
            OpenAiBatchStatus::Unknown("future_status".into())
        );
        assert_eq!(
            batch.completion_window,
            OpenAiBatchCompletionWindow::Unknown("48h".into())
        );
        assert_eq!(batch.model.as_deref(), Some("future-model"));
        assert_eq!(batch.output_file_id.as_deref(), Some("file_output"));
        assert_eq!(batch.error_file_id.as_deref(), Some("file_errors"));
        assert_eq!(batch.in_progress_at, Some(1_714_501_001));
        assert_eq!(batch.expires_at, Some(1_714_587_400));
        assert_eq!(batch.completed_at, Some(1_714_501_100));
        assert_eq!(batch.request_counts.as_ref().unwrap().failed, 1);
        let error = &batch.errors.as_ref().unwrap().data[0];
        assert_eq!(error.line, Some(2));
        assert!(error.param.is_none());
        let usage = batch.usage.as_ref().unwrap();
        assert_eq!(usage.input_tokens_details.cached_tokens, 4);
        assert_eq!(usage.output_tokens_details.reasoning_tokens, 2);
        assert_eq!(usage.output_tokens_details.extra["future_detail"], true);
        assert_eq!(usage.total_tokens, 20);

        let encoded = serde_json::to_value(&batch).unwrap();
        assert_eq!(encoded["future_field"], json!({"nested": true}));
        assert_eq!(
            serde_json::from_value::<OpenAiBatch>(encoded).unwrap(),
            batch
        );
    }

    #[test]
    fn batch_debug_redacts_metadata_errors_and_unknown_strings() {
        let sentinel = "private-batch-data";
        let request =
            OpenAiBatchCreateRequest::new(sentinel, OpenAiBatchEndpoint::Custom(sentinel.into()))
                .with_metadata(BTreeMap::from([(sentinel.into(), sentinel.into())]));
        let mut payload = batch_payload();
        payload["id"] = json!(sentinel);
        payload["status"] = json!(sentinel);
        payload["completion_window"] = json!(sentinel);
        payload["output_file_id"] = json!(sentinel);
        payload["metadata"] = json!({"private": sentinel});
        payload["errors"] = json!({
            "object": sentinel,
            "data": [{"code": sentinel, "message": sentinel, "param": sentinel, "extra": sentinel}]
        });
        payload["future"] = json!(sentinel);
        let batch: OpenAiBatch = serde_json::from_value(payload).unwrap();
        let errors = batch.errors.as_ref().unwrap();
        assert_eq!(errors.data[0].message.as_deref(), Some(sentinel));

        for diagnostic in [
            format!("{request:?}"),
            format!("{batch:?}"),
            format!("{errors:?}"),
            format!("{:?}", errors.data[0]),
            format!("{:?}", batch.completion_window),
        ] {
            assert!(!diagnostic.contains(sentinel));
        }
    }
}
