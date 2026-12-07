use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use http::Method;
use http::header::{ACCEPT, HeaderName, HeaderValue};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use siumai_core::{CallOptions, Error, ErrorContext, ErrorKind};
use siumai_protocol_openai::resources::{
    OpenAiChunkingStrategy, OpenAiFileExpiresAfter, OpenAiMetadata, OpenAiVectorStoreExpiration,
};
use siumai_transport::{
    ReplaySafety, RequestBody, RequestHeaders, RequestPlan, RequestTarget, TransportByteStream,
    TransportResponse,
};

use super::super::http_error;
use super::super::mode::OpenAiApiMode;
use super::super::provider::OpenAiRuntime;

pub(crate) const MAX_RESOURCE_ID_BYTES: usize = 512;
pub(crate) const MAX_METADATA_ENTRIES: usize = 16;
const MAX_METADATA_KEY_CHARS: usize = 64;
const MAX_METADATA_VALUE_CHARS: usize = 512;
const MAX_ATTRIBUTE_KEY_BYTES: usize = 64;
const MAX_ATTRIBUTE_VALUE_BYTES: usize = 512;
pub(crate) const MAX_FILE_EXPIRATION_SECONDS: u32 = 2_592_000;
pub(crate) const MIN_FILE_EXPIRATION_SECONDS: u32 = 3_600;
const MAX_VECTOR_STORE_EXPIRATION_DAYS: u32 = 365;

#[derive(Clone, Copy)]
enum OpenAiResourceApiHeaders {
    Default,
    VectorStoresV2,
}

/// Bounded provider-native binary content with payload-redacted diagnostics.
#[derive(Clone, PartialEq, Eq)]
pub struct OpenAiBinaryContent {
    bytes: Vec<u8>,
}

impl OpenAiBinaryContent {
    pub(crate) fn new(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

impl fmt::Debug for OpenAiBinaryContent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiBinaryContent")
            .field("bytes", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

#[derive(Clone)]
pub(crate) struct OpenAiNativeRuntime {
    pub(crate) inner: Arc<OpenAiRuntime>,
}

impl OpenAiNativeRuntime {
    pub(crate) fn new(inner: Arc<OpenAiRuntime>) -> Self {
        Self { inner }
    }

    pub(crate) async fn execute_json<T: DeserializeOwned>(
        &self,
        method: Method,
        target: RequestTarget,
        body: RequestBody,
        replay_safety: ReplaySafety,
        options: CallOptions,
    ) -> Result<T, Error> {
        self.execute_json_with_api_headers(
            method,
            target,
            body,
            replay_safety,
            OpenAiResourceApiHeaders::Default,
            options,
        )
        .await
    }

    pub(crate) async fn execute_vector_store_json<T: DeserializeOwned>(
        &self,
        method: Method,
        target: RequestTarget,
        body: RequestBody,
        replay_safety: ReplaySafety,
        options: CallOptions,
    ) -> Result<T, Error> {
        self.execute_json_with_api_headers(
            method,
            target,
            body,
            replay_safety,
            OpenAiResourceApiHeaders::VectorStoresV2,
            options,
        )
        .await
    }

    async fn execute_json_with_api_headers<T: DeserializeOwned>(
        &self,
        method: Method,
        target: RequestTarget,
        body: RequestBody,
        replay_safety: ReplaySafety,
        api_headers: OpenAiResourceApiHeaders,
        options: CallOptions,
    ) -> Result<T, Error> {
        let response = self
            .execute(
                method,
                target,
                body,
                replay_safety,
                "application/json",
                api_headers,
                options,
            )
            .await?;
        serde_json::from_slice(response.body()).map_err(|source| {
            self.contextualize(
                Error::new(
                    ErrorKind::Protocol,
                    "OpenAI resource response was not valid JSON",
                )
                .with_source(source),
            )
        })
    }

    pub(crate) async fn execute_bytes(
        &self,
        target: RequestTarget,
        accept: &'static str,
        options: CallOptions,
    ) -> Result<OpenAiBinaryContent, Error> {
        let response = self
            .execute(
                Method::GET,
                target,
                RequestBody::Empty,
                ReplaySafety::SemanticallyIdempotent,
                accept,
                OpenAiResourceApiHeaders::Default,
                options,
            )
            .await?;
        Ok(OpenAiBinaryContent::new(response.body().to_vec()))
    }

    pub(crate) async fn execute_byte_stream(
        &self,
        target: RequestTarget,
        accept: &'static str,
        options: CallOptions,
    ) -> Result<TransportByteStream, Error> {
        let plan = Self::request_plan(
            Method::GET,
            target,
            RequestBody::Empty,
            ReplaySafety::SemanticallyIdempotent,
            accept,
            OpenAiResourceApiHeaders::Default,
        )?;
        let response = self
            .inner
            .transport
            .execute_stream(plan, options)
            .await
            .map_err(|error| self.contextualize(error))?;
        if response.status().is_success() {
            Ok(response.into_body())
        } else {
            Err(self.contextualize(
                http_error::stream_response_error("OpenAI rejected the resource request", response)
                    .await,
            ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute(
        &self,
        method: Method,
        target: RequestTarget,
        body: RequestBody,
        replay_safety: ReplaySafety,
        accept: &'static str,
        api_headers: OpenAiResourceApiHeaders,
        options: CallOptions,
    ) -> Result<TransportResponse, Error> {
        let plan = Self::request_plan(method, target, body, replay_safety, accept, api_headers)?;
        let response = self
            .inner
            .transport
            .execute(plan, options)
            .await
            .map_err(|error| self.contextualize(error))?;
        if response.status().is_success() {
            Ok(response)
        } else {
            Err(self.contextualize(http_error::response_error(
                "OpenAI rejected the resource request",
                response,
            )))
        }
    }

    fn request_plan(
        method: Method,
        target: RequestTarget,
        body: RequestBody,
        replay_safety: ReplaySafety,
        accept: &'static str,
        api_headers: OpenAiResourceApiHeaders,
    ) -> Result<RequestPlan, Error> {
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static(accept))
            .and_then(|headers| match api_headers {
                OpenAiResourceApiHeaders::Default => Ok(headers),
                OpenAiResourceApiHeaders::VectorStoresV2 => headers.try_insert(
                    HeaderName::from_static("openai-beta"),
                    HeaderValue::from_static("assistants=v2"),
                ),
            })
            .map_err(|source| {
                http_error::request_build_error(
                    "OpenAI resource request violates the transport contract",
                    source,
                )
            })?;
        RequestPlan::new(method, target)
            .with_headers(headers)
            .with_body(body)
            .with_replay_safety(replay_safety)
            .map_err(|source| {
                http_error::request_build_error(
                    "OpenAI resource request violates the transport contract",
                    source,
                )
            })
    }

    fn contextualize(&self, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: None,
            provider: Some(
                self.inner
                    .scope(OpenAiApiMode::Responses)
                    .provider_id()
                    .clone(),
            ),
            route: None,
            model: None,
        })
    }
}

impl fmt::Debug for OpenAiNativeRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiNativeRuntime")
            .field("transport", &"shared")
            .finish()
    }
}

pub(crate) fn json_body(value: &impl Serialize) -> Result<RequestBody, Error> {
    RequestBody::json(value).map_err(|source| {
        http_error::request_build_error(
            "OpenAI resource JSON body violates the transport contract",
            source,
        )
    })
}

pub(crate) fn target(path: impl Into<String>) -> Result<RequestTarget, Error> {
    RequestTarget::new(path.into()).map_err(target_error)
}

pub(crate) fn target_with_query(
    path: &str,
    pairs: impl IntoIterator<Item = (&'static str, String)>,
) -> Result<RequestTarget, Error> {
    let pairs = pairs.into_iter().collect::<Vec<_>>();
    if pairs.is_empty() {
        return target(path);
    }
    let query = pairs
        .into_iter()
        .map(|(name, value)| format!("{name}={}", urlencoding::encode(&value)))
        .collect::<Vec<_>>()
        .join("&");
    target(format!("{path}?{query}"))
}

pub(crate) fn target_with_segments<I, S>(path: &str, segments: I) -> Result<RequestTarget, Error>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    append_segments(target(path)?, segments)
}

pub(crate) fn target_with_segments_and_query<I, S>(
    path: &str,
    segments: I,
    pairs: impl IntoIterator<Item = (&'static str, String)>,
) -> Result<RequestTarget, Error>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    append_segments(target_with_query(path, pairs)?, segments)
}

fn append_segments<I, S>(mut target: RequestTarget, segments: I) -> Result<RequestTarget, Error>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    for segment in segments {
        let segment = segment.as_ref();
        validate_resource_id(segment)?;
        target = target
            .with_opaque_path_segment(segment)
            .map_err(target_error)?;
    }
    Ok(target)
}

fn target_error(source: siumai_transport::RequestBuildError) -> Error {
    http_error::request_build_error(
        "OpenAI resource target violates the transport contract",
        source,
    )
}

pub(crate) fn validate_resource_id(value: &str) -> Result<(), Error> {
    validate_resource_id_with_message(value, "OpenAI resource identifier is invalid")
}

pub(crate) fn validate_resource_id_with_message(
    value: &str,
    message: &'static str,
) -> Result<(), Error> {
    if value.is_empty()
        || value.len() > MAX_RESOURCE_ID_BYTES
        || value.chars().any(char::is_control)
    {
        return Err(invalid_input(message));
    }
    Ok(())
}

pub(crate) fn validate_metadata(metadata: &OpenAiMetadata) -> Result<(), Error> {
    if metadata.len() > MAX_METADATA_ENTRIES
        || metadata.iter().any(|(key, value)| {
            key.is_empty()
                || key.chars().count() > MAX_METADATA_KEY_CHARS
                || value.chars().count() > MAX_METADATA_VALUE_CHARS
        })
    {
        return Err(invalid_input("OpenAI resource metadata is invalid"));
    }
    Ok(())
}

pub(crate) fn validate_attributes(attributes: &BTreeMap<String, Value>) -> Result<(), Error> {
    if attributes.len() > MAX_METADATA_ENTRIES
        || attributes.iter().any(|(key, value)| {
            key.is_empty()
                || key.len() > MAX_ATTRIBUTE_KEY_BYTES
                || match value {
                    Value::String(value) => value.len() > MAX_ATTRIBUTE_VALUE_BYTES,
                    Value::Bool(_) | Value::Number(_) => false,
                    _ => true,
                }
        })
    {
        return Err(invalid_input(
            "OpenAI vector-store file attributes are invalid",
        ));
    }
    Ok(())
}

pub(crate) fn validate_chunking(strategy: OpenAiChunkingStrategy) -> Result<(), Error> {
    if let OpenAiChunkingStrategy::Static { settings } = strategy
        && (!(100..=4096).contains(&settings.max_chunk_size_tokens)
            || settings.chunk_overlap_tokens > settings.max_chunk_size_tokens / 2)
    {
        return Err(invalid_input(
            "OpenAI vector-store chunking strategy is invalid",
        ));
    }
    Ok(())
}

pub(crate) fn validate_file_expiration(expires: &OpenAiFileExpiresAfter) -> Result<(), Error> {
    if !(MIN_FILE_EXPIRATION_SECONDS..=MAX_FILE_EXPIRATION_SECONDS).contains(&expires.seconds) {
        return Err(invalid_input(
            "OpenAI file expiration is outside the supported range",
        ));
    }
    Ok(())
}

pub(crate) fn validate_vector_store_expiration(
    expires: OpenAiVectorStoreExpiration,
) -> Result<(), Error> {
    if !(1..=MAX_VECTOR_STORE_EXPIRATION_DAYS).contains(&expires.days) {
        return Err(invalid_input(
            "OpenAI vector-store expiration must be between 1 and 365 days",
        ));
    }
    Ok(())
}

pub(crate) fn validate_bounded_text(
    value: &str,
    maximum: usize,
    message: &'static str,
) -> Result<(), Error> {
    if value.is_empty()
        || value.len() > maximum
        || value != value.trim()
        || value.chars().any(char::is_control)
    {
        return Err(invalid_input(message));
    }
    Ok(())
}

pub(crate) fn invalid_input(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_resource_segments_encode_once_across_resource_families() {
        let raw = "opaque/\\?#%2F%252F资源";
        let encoded = "opaque%2F%5C%3F%23%252F%25252F%E8%B5%84%E6%BA%90";

        for root in [
            "conversations",
            "files",
            "vector_stores",
            "skills",
            "responses",
        ] {
            let target = target_with_segments_and_query(
                root,
                [raw],
                [("after", "cursor/value".to_string())],
            )
            .unwrap();
            assert_eq!(
                target.as_str(),
                format!("{root}/{encoded}?after=cursor%2Fvalue")
            );
            assert!(!format!("{target:?}").contains(raw));
        }
    }

    #[test]
    fn opaque_resource_id_validation_keeps_only_structural_bounds() {
        for valid in [
            "resource_123",
            "resource/part",
            "resource\\part",
            ".",
            "..",
            "resource?query#fragment",
            "resource%2Fpart",
            "resource%252Fpart",
            "资源-识别符",
        ] {
            validate_resource_id(valid).unwrap();
        }

        for invalid in ["", "control\nvalue", "control\u{7f}value"] {
            validate_resource_id(invalid).unwrap_err();
        }
        for segment in [".", ".."] {
            target_with_segments("resources", [segment]).unwrap_err();
        }
        let sentinel = "opaque-resource-secret\n";
        let error = validate_resource_id(sentinel).unwrap_err();
        assert!(!format!("{error:?}").contains("opaque-resource-secret"));
        assert!(!error.to_string().contains("opaque-resource-secret"));
        validate_resource_id(&"x".repeat(MAX_RESOURCE_ID_BYTES + 1)).unwrap_err();
    }
}
