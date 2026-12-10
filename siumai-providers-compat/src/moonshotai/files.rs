//! Provider-owned Kimi Files lifecycle.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use http::Method;
use http::header::HeaderValue;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use siumai_core::{CallOptions, Error, ErrorKind};
use siumai_transport::{
    MultipartBody, MultipartPart, ProviderTransport, ReplaySafety, RequestBody, RequestPlan,
    RequestTarget, TransportResponse,
};

use crate::internal::media::{is_trimmed_text, validate_resource_id};
use siumai_compat_core::http::openai::resource_error as openai_resource_error;
use siumai_compat_core::http::{decode_json, request_plan};
use siumai_compat_core::media::{accept_headers, execute, multipart_content_type, multipart_text};

const MAX_FILE_BYTES: usize = 100 * 1024 * 1024;
const MAX_FILE_NAME_BYTES: usize = 1_024;
const MAX_FILE_ID_BYTES: usize = 512;
const MULTIPART_ERROR: &str = "Kimi file multipart body is invalid";

/// Purpose accepted by Kimi's current Files upload endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum KimiFileUploadPurpose {
    FileExtract,
    Image,
    Video,
    Batch,
}

impl KimiFileUploadPurpose {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FileExtract => "file-extract",
            Self::Image => "image",
            Self::Video => "video",
            Self::Batch => "batch",
        }
    }
}

/// One bounded, owned Kimi file upload.
#[derive(Clone)]
pub struct KimiFileUpload {
    filename: String,
    media_type: String,
    data: Vec<u8>,
    purpose: KimiFileUploadPurpose,
}

impl KimiFileUpload {
    pub fn new(
        filename: impl Into<String>,
        media_type: impl Into<String>,
        data: impl Into<Vec<u8>>,
        purpose: KimiFileUploadPurpose,
    ) -> Result<Self, Error> {
        let upload = Self {
            filename: filename.into(),
            media_type: media_type.into(),
            data: data.into(),
            purpose,
        };
        upload.validate()?;
        Ok(upload)
    }

    pub fn filename(&self) -> &str {
        &self.filename
    }

    pub fn media_type(&self) -> &str {
        &self.media_type
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }

    pub const fn purpose(&self) -> KimiFileUploadPurpose {
        self.purpose
    }

    fn validate(&self) -> Result<HeaderValue, Error> {
        if !is_trimmed_text(&self.filename, MAX_FILE_NAME_BYTES) {
            return Err(invalid("Kimi upload filename is invalid"));
        }
        if self.data.is_empty() || self.data.len() > MAX_FILE_BYTES {
            return Err(Error::new(
                ErrorKind::LimitExceeded,
                "Kimi upload must contain between 1 byte and 100 MiB",
            ));
        }
        multipart_content_type(&self.media_type, "Kimi upload media type is invalid")
    }
}

impl fmt::Debug for KimiFileUpload {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("KimiFileUpload")
            .field("filename", &self.filename)
            .field("media_type", &self.media_type)
            .field("data_bytes", &self.data.len())
            .field("purpose", &self.purpose)
            .finish()
    }
}

/// Kimi file metadata. Additive future response fields remain available in `extra`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KimiFile {
    pub id: String,
    #[serde(rename = "object")]
    pub object_type: String,
    pub bytes: u64,
    pub created_at: u64,
    pub filename: String,
    #[serde(default)]
    pub purpose: Option<String>,
    pub status: String,
    #[serde(default)]
    pub status_details: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Current non-paginated Kimi file list response.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct KimiFileList {
    #[serde(rename = "object")]
    pub object_type: String,
    #[serde(default)]
    pub data: Vec<KimiFile>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Result returned after permanently deleting one Kimi file.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct KimiFileDeleteResult {
    pub id: String,
    #[serde(rename = "object")]
    pub object_type: String,
    pub deleted: bool,
}

#[derive(Clone)]
pub(crate) struct MoonshotNativeRuntime {
    transport: ProviderTransport,
}

impl MoonshotNativeRuntime {
    pub(crate) fn new(transport: ProviderTransport) -> Self {
        Self { transport }
    }
}

/// Shared, lightweight Kimi Files lifecycle client.
#[derive(Clone)]
pub struct KimiFiles {
    runtime: Arc<MoonshotNativeRuntime>,
}

impl KimiFiles {
    pub(crate) fn new(runtime: Arc<MoonshotNativeRuntime>) -> Self {
        Self { runtime }
    }

    pub async fn upload(&self, upload: KimiFileUpload) -> Result<KimiFile, Error> {
        self.upload_with_options(upload, CallOptions::default())
            .await
    }

    pub async fn upload_with_options(
        &self,
        upload: KimiFileUpload,
        options: CallOptions,
    ) -> Result<KimiFile, Error> {
        let media_type = upload.validate()?;
        let parts = vec![
            MultipartPart::file("file", upload.filename, media_type, upload.data)
                .map_err(|source| invalid(MULTIPART_ERROR).with_source(source))?,
            multipart_text("purpose", upload.purpose.as_str(), MULTIPART_ERROR)?,
        ];
        self.execute_json(
            Method::POST,
            target("files")?,
            RequestBody::multipart(MultipartBody::new(parts)),
            ReplaySafety::Never,
            options,
        )
        .await
    }

    pub async fn list(&self) -> Result<KimiFileList, Error> {
        self.list_with_options(CallOptions::default()).await
    }

    pub async fn list_with_options(&self, options: CallOptions) -> Result<KimiFileList, Error> {
        self.execute_json(
            Method::GET,
            target("files")?,
            RequestBody::Empty,
            ReplaySafety::SemanticallyIdempotent,
            options,
        )
        .await
    }

    pub async fn retrieve(&self, file_id: &str) -> Result<KimiFile, Error> {
        self.retrieve_with_options(file_id, CallOptions::default())
            .await
    }

    pub async fn retrieve_with_options(
        &self,
        file_id: &str,
        options: CallOptions,
    ) -> Result<KimiFile, Error> {
        self.execute_json(
            Method::GET,
            file_target(file_id, "")?,
            RequestBody::Empty,
            ReplaySafety::SemanticallyIdempotent,
            options,
        )
        .await
    }

    pub async fn content(&self, file_id: &str) -> Result<String, Error> {
        self.content_with_options(file_id, CallOptions::default())
            .await
    }

    pub async fn content_with_options(
        &self,
        file_id: &str,
        options: CallOptions,
    ) -> Result<String, Error> {
        let plan = plan(
            Method::GET,
            file_target(file_id, "/content")?,
            RequestBody::Empty,
            ReplaySafety::SemanticallyIdempotent,
            "text/plain",
        )?;
        let response = self.execute(plan, options).await?;
        String::from_utf8(response.body().to_vec()).map_err(|source| {
            Error::new(ErrorKind::Protocol, "Kimi file content was not UTF-8 text")
                .with_source(source)
        })
    }

    pub async fn delete(&self, file_id: &str) -> Result<KimiFileDeleteResult, Error> {
        self.delete_with_options(file_id, CallOptions::default())
            .await
    }

    pub async fn delete_with_options(
        &self,
        file_id: &str,
        options: CallOptions,
    ) -> Result<KimiFileDeleteResult, Error> {
        self.execute_json(
            Method::DELETE,
            file_target(file_id, "")?,
            RequestBody::Empty,
            ReplaySafety::SemanticallyIdempotent,
            options,
        )
        .await
    }

    async fn execute_json<T: DeserializeOwned>(
        &self,
        method: Method,
        target: RequestTarget,
        body: RequestBody,
        replay_safety: ReplaySafety,
        options: CallOptions,
    ) -> Result<T, Error> {
        let plan = plan(method, target, body, replay_safety, "application/json")?;
        let response = self.execute(plan, options).await?;
        decode_json(response.body(), "Kimi Files response was not valid JSON")
    }

    async fn execute(
        &self,
        plan: RequestPlan,
        options: CallOptions,
    ) -> Result<TransportResponse, Error> {
        execute(&self.runtime.transport, plan, options, |response| {
            openai_resource_error(response, "Kimi Files request was rejected")
        })
        .await
    }
}

impl fmt::Debug for KimiFiles {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("KimiFiles")
            .field("runtime", &"shared")
            .finish()
    }
}

fn plan(
    method: Method,
    target: RequestTarget,
    body: RequestBody,
    replay_safety: ReplaySafety,
    accept: &'static str,
) -> Result<RequestPlan, Error> {
    let headers = accept_headers(accept).map_err(|source| {
        Error::new(
            ErrorKind::Configuration,
            "Kimi Files request headers are invalid",
        )
        .with_source(source)
    })?;
    request_plan(
        method,
        target,
        headers,
        body,
        replay_safety,
        "Kimi Files request is not replay-safe",
    )
}

fn target(value: impl Into<String>) -> Result<RequestTarget, Error> {
    RequestTarget::new(value)
        .map_err(|source| invalid("Kimi Files target is invalid").with_source(source))
}

fn file_target(file_id: &str, suffix: &str) -> Result<RequestTarget, Error> {
    validate_resource_id(
        file_id,
        MAX_FILE_ID_BYTES,
        "Kimi file identifier is invalid",
    )?;
    target(format!("files/{file_id}{suffix}"))
}

fn invalid(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_debug_redacts_file_bytes_and_enforces_the_official_limit() {
        let upload = KimiFileUpload::new(
            "notes.txt",
            "text/plain",
            b"sentinel-private-file".to_vec(),
            KimiFileUploadPurpose::FileExtract,
        )
        .expect("upload");
        let debug = format!("{upload:?}");
        assert!(!debug.contains("sentinel-private-file"));
        assert!(debug.contains("21"));

        assert!(
            KimiFileUpload::new(
                "large.bin",
                "application/octet-stream",
                vec![0; MAX_FILE_BYTES + 1],
                KimiFileUploadPurpose::Batch,
            )
            .is_err()
        );
    }
}
