//! Provider-owned xAI Files lifecycle.

use std::fmt;

use bytes::Bytes;
use http::Method;
use serde::{Deserialize, Deserializer, Serialize};
use siumai_core::{CallOptions, Error, ErrorKind};
use siumai_transport::{
    MultipartPart, ProviderTransport, ReplaySafety, RequestBuildError, RequestHeaders, RequestPlan,
    RequestTarget, TransportResponse,
};

use crate::internal::media::{validate_ascii_id, validate_text};
use siumai_compat_core::http::decode_json;
use siumai_compat_core::media::{
    accept_headers, execute, multipart_content_type, multipart_text, post_multipart,
    response_media_type, response_request_id, status_error_kind, status_response_error,
};

pub const FILES_SOURCE: &str = "https://docs.x.ai/developers/files/managing-files";
pub const FILES_VERIFIED_ON: &str = "2026-08-09";

const FILES_TARGET: &str = "files";
const REQUEST_ERROR: &str = "xAI Files request violates the transport contract";
const MAX_FILE_BYTES: usize = 48 * 1024 * 1024;
const MIN_EXPIRY_SECONDS: u32 = 3_600;
const MAX_EXPIRY_SECONDS: u32 = 2_592_000;

/// Validated xAI file identity.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct XaiFileId(String);

impl XaiFileId {
    pub fn new(value: impl Into<String>) -> Result<Self, Error> {
        let value = value.into();
        validate_ascii_id(&value, 256, "xAI file ID is invalid")?;
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for XaiFileId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::new(String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Typed xAI file upload with optional time-to-live.
#[derive(Clone)]
pub struct XaiFileUpload {
    data: Bytes,
    media_type: String,
    filename: String,
    purpose: String,
    expires_after_seconds: Option<u32>,
}

impl XaiFileUpload {
    pub fn new(
        data: impl Into<Bytes>,
        media_type: impl Into<String>,
        filename: impl Into<String>,
    ) -> Result<Self, Error> {
        let data = data.into();
        if data.is_empty() || data.len() > MAX_FILE_BYTES {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "xAI file upload must contain at most 48 MiB",
            ));
        }
        let media_type = media_type.into();
        validate_text(&media_type, 256, "xAI file media type is invalid")?;
        let filename = filename.into();
        validate_text(&filename, 512, "xAI file name is invalid")?;
        Ok(Self {
            data,
            media_type,
            filename,
            purpose: "assistants".to_string(),
            expires_after_seconds: None,
        })
    }

    pub fn with_purpose(mut self, purpose: impl Into<String>) -> Result<Self, Error> {
        let purpose = purpose.into();
        validate_text(&purpose, 128, "xAI file purpose is invalid")?;
        self.purpose = purpose;
        Ok(self)
    }

    pub fn with_expires_after_seconds(mut self, seconds: u32) -> Result<Self, Error> {
        if !(MIN_EXPIRY_SECONDS..=MAX_EXPIRY_SECONDS).contains(&seconds) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "xAI file expiry must be between one hour and 30 days",
            ));
        }
        self.expires_after_seconds = Some(seconds);
        Ok(self)
    }
}

impl fmt::Debug for XaiFileUpload {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("XaiFileUpload")
            .field("data_bytes", &self.data.len())
            .field("media_type", &self.media_type)
            .field("filename_bytes", &self.filename.len())
            .field("purpose", &self.purpose)
            .field("expires_after_seconds", &self.expires_after_seconds)
            .finish()
    }
}

/// One xAI file metadata object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaiFile {
    pub id: XaiFileId,
    #[serde(default)]
    pub object: Option<String>,
    #[serde(default)]
    pub bytes: Option<u64>,
    #[serde(default)]
    pub created_at: Option<i64>,
    #[serde(default)]
    pub expires_at: Option<i64>,
    #[serde(default)]
    pub filename: Option<String>,
    #[serde(default)]
    pub purpose: Option<String>,
}

/// Pagination direction for the Files API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XaiFileOrder {
    Ascending,
    Descending,
}

/// Typed file-list controls.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct XaiFileListOptions {
    pub limit: Option<u32>,
    pub order: Option<XaiFileOrder>,
    pub pagination_token: Option<String>,
    pub filter: Option<String>,
}

/// One paginated xAI file listing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaiFileList {
    pub data: Vec<XaiFile>,
    #[serde(default)]
    pub pagination_token: Option<String>,
}

/// Result returned by file deletion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaiDeletedFile {
    pub id: XaiFileId,
    pub deleted: bool,
    #[serde(default)]
    pub object: Option<String>,
}

/// Downloaded xAI file content.
#[derive(Clone, PartialEq, Eq)]
pub struct XaiFileContent {
    pub media_type: Option<String>,
    pub data: Bytes,
    pub request_id: Option<String>,
}

impl fmt::Debug for XaiFileContent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("XaiFileContent")
            .field("media_type", &self.media_type)
            .field("data_bytes", &self.data.len())
            .field("request_id", &self.request_id)
            .finish()
    }
}

/// Provider-owned xAI Files resource.
#[derive(Clone)]
pub struct XaiFiles {
    transport: ProviderTransport,
}

impl XaiFiles {
    pub(crate) fn new(transport: ProviderTransport) -> Self {
        Self { transport }
    }

    pub async fn upload(&self, upload: XaiFileUpload, call: CallOptions) -> Result<XaiFile, Error> {
        let text_part = |name: &str, value: &str| multipart_text(name, value, REQUEST_ERROR);
        let mut parts = vec![text_part("purpose", &upload.purpose)?];
        if let Some(seconds) = upload.expires_after_seconds {
            parts.push(text_part("expires_after", &seconds.to_string())?);
        }
        let content_type = multipart_content_type(
            &upload.media_type,
            "xAI file media type cannot be encoded as multipart",
        )?;
        // xAI requires expiry metadata before the file part.
        parts.push(
            MultipartPart::file("file", upload.filename, content_type, upload.data)
                .map_err(request_build_error)?,
        );
        let plan = post_multipart(FILES_TARGET, RequestHeaders::new(), parts)
            .map_err(request_build_error)?;
        self.execute_json(plan, call, "xAI file upload failed")
            .await
    }

    pub async fn list(
        &self,
        options: XaiFileListOptions,
        call: CallOptions,
    ) -> Result<XaiFileList, Error> {
        let mut query = url::form_urlencoded::Serializer::new(String::new());
        if let Some(limit) = options.limit {
            if limit == 0 || limit > 1_000 {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "xAI file list limit must be between one and 1000",
                ));
            }
            query.append_pair("limit", &limit.to_string());
        }
        if let Some(order) = options.order {
            query.append_pair(
                "order",
                match order {
                    XaiFileOrder::Ascending => "asc",
                    XaiFileOrder::Descending => "desc",
                },
            );
        }
        if let Some(token) = options.pagination_token {
            validate_text(&token, 512, "xAI pagination token is invalid")?;
            query.append_pair("pagination_token", &token);
        }
        if let Some(filter) = options.filter {
            validate_text(&filter, 4_096, "xAI file filter is invalid")?;
            query.append_pair("filter", &filter);
        }
        let query = query.finish();
        let target = if query.is_empty() {
            FILES_TARGET.to_string()
        } else {
            format!("{FILES_TARGET}?{query}")
        };
        let plan = RequestPlan::new(
            Method::GET,
            RequestTarget::new(target).map_err(request_build_error)?,
        )
        .with_replay_safety(ReplaySafety::SemanticallyIdempotent)
        .map_err(request_build_error)?;
        self.execute_json(plan, call, "xAI file list failed").await
    }

    pub async fn retrieve(&self, id: &XaiFileId, call: CallOptions) -> Result<XaiFile, Error> {
        self.get_json(id, Method::GET, call, "xAI file retrieval failed")
            .await
    }

    pub async fn delete(&self, id: &XaiFileId, call: CallOptions) -> Result<XaiDeletedFile, Error> {
        self.get_json(id, Method::DELETE, call, "xAI file deletion failed")
            .await
    }

    pub async fn download(
        &self,
        id: &XaiFileId,
        call: CallOptions,
    ) -> Result<XaiFileContent, Error> {
        let headers = accept_headers("*/*").map_err(request_build_error)?;
        let plan = RequestPlan::new(
            Method::GET,
            RequestTarget::new(format!("files/{}/content", id.as_str()))
                .map_err(request_build_error)?,
        )
        .with_headers(headers)
        .with_replay_safety(ReplaySafety::SemanticallyIdempotent)
        .map_err(request_build_error)?;
        let response = self.execute(plan, call, "xAI file download failed").await?;
        let (_, headers, data) = response.into_parts();
        if data.is_empty() {
            return Err(Error::protocol_violation(
                "xAI file download returned an empty body",
            ));
        }
        Ok(XaiFileContent {
            media_type: response_media_type(&headers).map(str::to_string),
            data,
            request_id: response_request_id(&headers),
        })
    }

    async fn get_json<T: serde::de::DeserializeOwned>(
        &self,
        id: &XaiFileId,
        method: Method,
        call: CallOptions,
        message: &'static str,
    ) -> Result<T, Error> {
        let replay = if method == Method::GET {
            ReplaySafety::SemanticallyIdempotent
        } else {
            ReplaySafety::Never
        };
        let plan = RequestPlan::new(
            method,
            RequestTarget::new(format!("files/{}", id.as_str())).map_err(request_build_error)?,
        )
        .with_replay_safety(replay)
        .map_err(request_build_error)?;
        self.execute_json(plan, call, message).await
    }

    async fn execute_json<T: serde::de::DeserializeOwned>(
        &self,
        plan: RequestPlan,
        call: CallOptions,
        message: &'static str,
    ) -> Result<T, Error> {
        let response = self.execute(plan, call, message).await?;
        decode_json(response.body(), "xAI Files returned malformed JSON")
    }

    async fn execute(
        &self,
        plan: RequestPlan,
        call: CallOptions,
        message: &'static str,
    ) -> Result<TransportResponse, Error> {
        execute(&self.transport, plan, call, |response| {
            status_response_error(response, message, status_error_kind)
        })
        .await
    }
}

impl fmt::Debug for XaiFiles {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("XaiFiles")
            .field("transport", &"shared")
            .finish()
    }
}

fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(ErrorKind::InvalidInput, REQUEST_ERROR).with_source(source)
}

#[cfg(test)]
mod tests {
    use regex::Regex;
    use siumai_core::{ReplayDomain, ReplayDomainId};
    use siumai_transport::EndpointConfig;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, Request, ResponseTemplate};

    use super::*;
    use crate::xai::{XaiCredential, XaiProvider};

    #[tokio::test]
    async fn upload_orders_ttl_before_file_and_lifecycle_is_typed() {
        let server = MockServer::start().await;
        let multipart = Regex::new(
            r#"name="purpose"[\s\S]*assistants[\s\S]*name="expires_after"[\s\S]*7200[\s\S]*name="file""#,
        )
        .unwrap();
        Mock::given(method("POST"))
            .and(path("/v1/files"))
            .and(|request: &Request| request.url.query().is_none())
            .and(move |request: &Request| {
                multipart.is_match(&String::from_utf8_lossy(&request.body))
            })
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "id":"file_123",
                    "object":"file",
                    "bytes":4,
                    "created_at":1,
                    "expires_at":7201,
                    "filename":"doc.txt",
                    "purpose":"assistants"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/files/file_123"))
            .and(|request: &Request| request.url.query().is_none())
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "id":"file_123",
                    "bytes":4,
                    "filename":"doc.txt"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(path("/v1/files/file_123"))
            .and(|request: &Request| request.url.query().is_none())
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"id":"file_123","deleted":true})),
            )
            .expect(1)
            .mount(&server)
            .await;
        let provider = XaiProvider::builder(XaiCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("test-xai-files").unwrap(),
            ))
            .build()
            .unwrap();
        let files = provider.files();
        let file = files
            .upload(
                XaiFileUpload::new(Bytes::from_static(b"test"), "text/plain", "doc.txt")
                    .unwrap()
                    .with_expires_after_seconds(7_200)
                    .unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap();
        let retrieved = files
            .retrieve(&file.id, CallOptions::default())
            .await
            .unwrap();
        let deleted = files
            .delete(&file.id, CallOptions::default())
            .await
            .unwrap();

        server.verify().await;
        assert_eq!(retrieved.filename.as_deref(), Some("doc.txt"));
        assert!(deleted.deleted);
        assert!(serde_json::from_str::<XaiFileId>(r#""../escape""#).is_err());
        let content = XaiFileContent {
            media_type: Some("text/plain".to_string()),
            data: Bytes::from_static(b"private-file-canary"),
            request_id: Some("request-1".to_string()),
        };
        assert!(!format!("{content:?}").contains("private-file-canary"));
    }
}
