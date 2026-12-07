use std::fmt;
use std::sync::Arc;

use http::Method;
use siumai_core::{CallOptions, Error};
use siumai_protocol_openai::resources::{
    OpenAiBatch, OpenAiBatchCompletionWindow, OpenAiBatchCreateRequest, OpenAiCursorPage,
};
use siumai_transport::{ReplaySafety, RequestBody};

use super::super::mode::OpenAiApiMode;
use super::super::provider::OpenAiRuntime;
use super::common::{
    OpenAiNativeRuntime, invalid_input, json_body, target, target_with_query, target_with_segments,
    validate_file_expiration, validate_metadata, validate_resource_id,
    validate_resource_id_with_message,
};

/// Cursor pagination options for OpenAI Batches.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct OpenAiBatchListOptions {
    /// Return batches after this batch ID.
    pub after: Option<String>,
    /// Page size from 1 to 100. OpenAI defaults to 20 when omitted.
    pub limit: Option<u16>,
}

impl OpenAiBatchListOptions {
    fn query(self) -> Result<Vec<(&'static str, String)>, Error> {
        let mut pairs = Vec::new();
        if let Some(after) = self.after {
            validate_resource_id(&after)?;
            pairs.push(("after", after));
        }
        if let Some(limit) = self.limit {
            if !(1..=100).contains(&limit) {
                return Err(invalid_input(
                    "OpenAI batch list limit must be between 1 and 100",
                ));
            }
            pairs.push(("limit", limit.to_string()));
        }
        Ok(pairs)
    }
}

impl fmt::Debug for OpenAiBatchListOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiBatchListOptions")
            .field("after_present", &self.after.is_some())
            .field("limit", &self.limit)
            .finish()
    }
}

/// Provider-owned client for the [OpenAI Batch API].
///
/// Upload a JSONL input using [`super::OpenAiFiles`] with purpose `batch`.
/// Use [`super::OpenAiFiles::content_stream`] to read results using `output_file_id`
/// or `error_file_id` from the batch, or [`super::OpenAiFiles::content`] to buffer them.
///
/// The default transport limits are 64 MiB for the entire multipart upload and
/// 128 MiB for a downloaded response body, including streamed downloads. Raise these
/// with `TransportLimits::max_request_bytes` and `max_response_bytes` via
/// [`ProviderHttpTransportSettings::with_limits`](siumai_transport::ProviderHttpTransportSettings::with_limits)
/// and pass the settings to [`crate::OpenAiProviderBuilder::with_http_transport_settings`].
/// The Batch API accepts input files up to 200 MB.
///
/// [OpenAI Batch API]: https://developers.openai.com/api/docs/guides/batch
#[derive(Clone, Debug)]
pub struct OpenAiBatches {
    runtime: OpenAiNativeRuntime,
}

impl OpenAiBatches {
    pub(crate) fn new(runtime: Arc<OpenAiRuntime>) -> Self {
        Self {
            runtime: OpenAiNativeRuntime::new(runtime),
        }
    }

    /// Create a batch from a file already uploaded with purpose `batch`.
    /// The official API accepts documented endpoints. A caller-configured endpoint
    /// also accepts a shape-validated [`OpenAiBatchEndpoint::Custom`](super::OpenAiBatchEndpoint::Custom) path.
    pub async fn create(&self, request: OpenAiBatchCreateRequest) -> Result<OpenAiBatch, Error> {
        self.create_with_options(request, CallOptions::default())
            .await
    }

    pub async fn create_with_options(
        &self,
        request: OpenAiBatchCreateRequest,
        options: CallOptions,
    ) -> Result<OpenAiBatch, Error> {
        validate_resource_id_with_message(
            &request.input_file_id,
            "OpenAI batch input file identifier is invalid",
        )?;
        request.endpoint.validate().map_err(|source| {
            invalid_input("OpenAI batch endpoint is invalid").with_source(source)
        })?;
        if !request.endpoint.is_documented()
            && self
                .runtime
                .inner
                .scope(OpenAiApiMode::Responses)
                .replay_domain()
                .is_some_and(|domain| domain.audience().is_official())
        {
            return Err(invalid_input(
                "The official OpenAI Batch API requires a documented endpoint",
            ));
        }
        if request.completion_window != OpenAiBatchCompletionWindow::Hours24 {
            return Err(invalid_input("OpenAI batch completion window must be 24h"));
        }
        if let Some(metadata) = &request.metadata {
            validate_metadata(metadata)?;
        }
        if let Some(expires_after) = &request.output_expires_after {
            validate_file_expiration(expires_after)?;
        }
        self.runtime
            .execute_json(
                Method::POST,
                target("batches")?,
                json_body(&request)?,
                ReplaySafety::Never,
                options,
            )
            .await
    }

    /// Retrieve the current state of one batch.
    pub async fn retrieve(&self, batch_id: &str) -> Result<OpenAiBatch, Error> {
        self.retrieve_with_options(batch_id, CallOptions::default())
            .await
    }

    pub async fn retrieve_with_options(
        &self,
        batch_id: &str,
        options: CallOptions,
    ) -> Result<OpenAiBatch, Error> {
        self.runtime
            .execute_json(
                Method::GET,
                target_with_segments("batches", [batch_id])?,
                RequestBody::Empty,
                ReplaySafety::SemanticallyIdempotent,
                options,
            )
            .await
    }

    /// Request cancellation of an existing batch and return its current state.
    /// OpenAI can report `cancelling` before the batch reaches `cancelled`.
    /// Use [`Self::retrieve`] to check the current state after an ambiguous failure.
    pub async fn cancel(&self, batch_id: &str) -> Result<OpenAiBatch, Error> {
        self.cancel_with_options(batch_id, CallOptions::default())
            .await
    }

    pub async fn cancel_with_options(
        &self,
        batch_id: &str,
        options: CallOptions,
    ) -> Result<OpenAiBatch, Error> {
        self.runtime
            .execute_json(
                Method::POST,
                target_with_segments("batches", [batch_id, "cancel"])?,
                RequestBody::Empty,
                ReplaySafety::Never,
                options,
            )
            .await
    }

    /// List one page of batches in the current organization.
    pub async fn list(
        &self,
        list: OpenAiBatchListOptions,
    ) -> Result<OpenAiCursorPage<OpenAiBatch>, Error> {
        self.list_with_options(list, CallOptions::default()).await
    }

    pub async fn list_with_options(
        &self,
        list: OpenAiBatchListOptions,
        options: CallOptions,
    ) -> Result<OpenAiCursorPage<OpenAiBatch>, Error> {
        self.runtime
            .execute_json(
                Method::GET,
                target_with_query("batches", list.query()?)?,
                RequestBody::Empty,
                ReplaySafety::SemanticallyIdempotent,
                options,
            )
            .await
    }
}
