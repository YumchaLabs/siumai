//! Gemini Developer API explicit context cache lifecycle over v1beta.
//!
//! The [CachedContent API](https://ai.google.dev/api/caching) wire contract was
//! verified on 2026-12-06. Attach a returned name with
//! [`crate::GeminiGenerateContentOptions::with_cached_content`].

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Datelike, SecondsFormat, Utc};
use http::Method;
use http::header::{ACCEPT, HeaderValue};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use siumai_core::{CallOptions, Error, ErrorContext, ErrorKind, Message, ModelId, ToolSpec};
use siumai_protocol_gemini::generate_content::{
    encode_cached_content_context, valid_developer_cached_content_name,
};
use siumai_transport::{
    ReplaySafety, RequestBody, RequestBuildError, RequestHeaders, RequestPlan, RequestTarget,
};
use thiserror::Error as ThisError;

use crate::GeminiGenerateContentHostedTool;
use crate::generate_content::validate_platform_hosted_tools;
use crate::http::response_error;
use crate::provider::ProviderRuntime;

const CACHED_CONTENTS_TARGET: &str = "v1beta/cachedContents";
const MAX_PAGE_SIZE: u16 = 1000;
const MAX_PAGE_TOKEN_BYTES: usize = 16 * 1024;
const MAX_DISPLAY_NAME_CHARS: usize = 128;
const MAX_MODEL_ID_BYTES: usize = 256;
const MAX_TTL_SECONDS: u64 = 315_576_000_000;

/// A validated Developer API `cachedContents/{id}` resource name.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GeminiCachedContentName(String);

impl GeminiCachedContentName {
    pub fn new(value: impl Into<String>) -> Result<Self, GeminiCachedContentNameError> {
        let value = value.into();
        if !valid_developer_cached_content_name(&value) {
            return Err(GeminiCachedContentNameError);
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for GeminiCachedContentName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("GeminiCachedContentName(<redacted>)")
    }
}

/// An invalid or out-of-scope Gemini cached content name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ThisError)]
#[error("Gemini cached content name must be `cachedContents/` followed by one bounded ASCII ID")]
pub struct GeminiCachedContentNameError;

/// Relative or absolute expiration for a Gemini context cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeminiCachedContentExpiration {
    /// A positive whole-second interval within the protobuf duration range.
    Ttl(Duration),
    ExpireTime(DateTime<Utc>),
}

impl GeminiCachedContentExpiration {
    fn encode(self) -> Result<(&'static str, String), Error> {
        match self {
            Self::Ttl(ttl) => {
                if ttl.is_zero() || ttl.subsec_nanos() != 0 || ttl.as_secs() > MAX_TTL_SECONDS {
                    return Err(Error::invalid_input(
                        "Gemini cached content TTL must be a positive, bounded whole-second duration",
                    ));
                }
                Ok(("ttl", format!("{}s", ttl.as_secs())))
            }
            Self::ExpireTime(time) => {
                if !(1..=9999).contains(&time.year()) {
                    return Err(Error::invalid_input(
                        "Gemini cache expiration must have a year between 1 and 9999",
                    ));
                }
                Ok((
                    "expireTime",
                    time.to_rfc3339_opts(SecondsFormat::AutoSi, true),
                ))
            }
        }
    }
}

/// Content, instructions, and tools to cache for one Gemini model.
#[derive(Clone, PartialEq)]
pub struct GeminiCreateCachedContentRequest {
    /// A Gemini model ID or `models/{id}` resource name.
    pub model: String,
    pub display_name: Option<String>,
    pub system_instruction: Option<String>,
    pub contents: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub hosted_tools: Vec<GeminiGenerateContentHostedTool>,
    pub expiration: Option<GeminiCachedContentExpiration>,
}

impl GeminiCreateCachedContentRequest {
    pub fn new(model: impl Into<String>, contents: Vec<Message>) -> Self {
        Self {
            model: model.into(),
            display_name: None,
            system_instruction: None,
            contents,
            tools: Vec::new(),
            hosted_tools: Vec::new(),
            expiration: None,
        }
    }

    pub fn with_display_name(mut self, name: impl Into<String>) -> Self {
        self.display_name = Some(name.into());
        self
    }

    pub fn with_system_instruction(mut self, instruction: impl Into<String>) -> Self {
        self.system_instruction = Some(instruction.into());
        self
    }

    pub fn with_tools(mut self, tools: impl IntoIterator<Item = ToolSpec>) -> Self {
        self.tools = tools.into_iter().collect();
        self
    }

    pub fn with_hosted_tool(mut self, tool: GeminiGenerateContentHostedTool) -> Self {
        self.hosted_tools.push(tool);
        self
    }

    pub const fn with_expiration(mut self, expiration: GeminiCachedContentExpiration) -> Self {
        self.expiration = Some(expiration);
        self
    }

    fn encode(mut self, runtime: &ProviderRuntime) -> Result<RequestBody, Error> {
        let model = ModelId::new(cache_model_id(&self.model).ok_or_else(|| {
            Error::invalid_input("Gemini cached content model must be one bounded model ID")
        })?)
        .map_err(|source| {
            Error::invalid_input("Gemini cached content model is invalid").with_source(source)
        })?;
        if self
            .display_name
            .as_deref()
            .is_some_and(|name| !valid_display_name(name))
        {
            return Err(Error::invalid_input(
                "Gemini cached content display name is invalid",
            ));
        }
        validate_platform_hosted_tools(&self.hosted_tools, false)?;
        let expiration = self
            .expiration
            .map(GeminiCachedContentExpiration::encode)
            .transpose()?;
        if let Some(instruction) = self.system_instruction {
            self.contents.insert(0, Message::system(instruction));
        }
        let mut body = encode_cached_content_context(
            &model,
            &runtime.generate_content_scope,
            self.contents,
            self.tools,
            &self.hosted_tools,
        )?;
        body.insert("model".to_owned(), Value::from(format!("models/{model}")));
        if let Some(name) = self.display_name {
            body.insert("displayName".to_owned(), Value::from(name));
        }
        if let Some((field, value)) = expiration {
            body.insert(field.to_owned(), Value::from(value));
        }
        RequestBody::json(&body).map_err(request_error)
    }
}

impl fmt::Debug for GeminiCreateCachedContentRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiCreateCachedContentRequest")
            .field("display_name_present", &self.display_name.is_some())
            .field(
                "system_instruction_present",
                &self.system_instruction.is_some(),
            )
            .field("content_count", &self.contents.len())
            .field("tool_count", &self.tools.len())
            .field("hosted_tools", &self.hosted_tools)
            .field("expiration", &self.expiration)
            .finish_non_exhaustive()
    }
}

/// Metadata returned for a Gemini Developer API context cache.
#[derive(Clone, PartialEq, Eq)]
pub struct GeminiCachedContent {
    pub name: GeminiCachedContentName,
    pub model: String,
    pub display_name: Option<String>,
    pub created_at: Option<DateTime<Utc>>,
    pub updated_at: Option<DateTime<Utc>>,
    pub expires_at: Option<DateTime<Utc>>,
    pub usage_metadata: Option<GeminiCachedContentUsageMetadata>,
}

impl fmt::Debug for GeminiCachedContent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiCachedContent")
            .field("display_name_present", &self.display_name.is_some())
            .field("created_at", &self.created_at)
            .field("updated_at", &self.updated_at)
            .field("expires_at", &self.expires_at)
            .field("usage_metadata", &self.usage_metadata)
            .finish_non_exhaustive()
    }
}

/// Token count reported for cached content.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiCachedContentUsageMetadata {
    pub total_token_count: Option<u64>,
}

/// Bounded list arguments for Gemini cached content.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct GeminiCachedContentListQuery {
    page_size: Option<u16>,
    page_token: Option<String>,
}

impl GeminiCachedContentListQuery {
    pub const fn new() -> Self {
        Self {
            page_size: None,
            page_token: None,
        }
    }

    pub fn with_page_size(mut self, page_size: u16) -> Result<Self, Error> {
        if !(1..=MAX_PAGE_SIZE).contains(&page_size) {
            return Err(Error::invalid_input(
                "Gemini cached content page size must be between 1 and 1000",
            ));
        }
        self.page_size = Some(page_size);
        Ok(self)
    }

    pub fn with_page_token(mut self, page_token: impl Into<String>) -> Result<Self, Error> {
        let token = page_token.into();
        if !valid_page_token(&token) {
            return Err(Error::invalid_input(
                "Gemini cached content page token is invalid",
            ));
        }
        self.page_token = Some(token);
        Ok(self)
    }

    fn target(&self) -> Result<RequestTarget, Error> {
        let mut query = Vec::new();
        if let Some(size) = self.page_size {
            query.push(format!("pageSize={size}"));
        }
        if let Some(token) = &self.page_token {
            query.push(format!("pageToken={}", urlencoding::encode(token)));
        }
        let target = if query.is_empty() {
            CACHED_CONTENTS_TARGET.to_owned()
        } else {
            format!("{CACHED_CONTENTS_TARGET}?{}", query.join("&"))
        };
        RequestTarget::new(target).map_err(request_error)
    }
}

impl fmt::Debug for GeminiCachedContentListQuery {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiCachedContentListQuery")
            .field("page_size", &self.page_size)
            .field("page_token_present", &self.page_token.is_some())
            .finish()
    }
}

/// One page of cached content metadata.
#[derive(Clone, PartialEq, Eq)]
pub struct GeminiCachedContentPage {
    pub cached_contents: Vec<GeminiCachedContent>,
    pub next_page_token: Option<String>,
}

impl fmt::Debug for GeminiCachedContentPage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiCachedContentPage")
            .field("content_count", &self.cached_contents.len())
            .field("next_page_token_present", &self.next_page_token.is_some())
            .finish()
    }
}

/// A lightweight handle for the Gemini Developer API cached content lifecycle.
#[derive(Clone)]
pub struct GeminiCachedContents {
    runtime: Arc<ProviderRuntime>,
}

impl GeminiCachedContents {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>) -> Self {
        Self { runtime }
    }

    pub async fn create(
        &self,
        request: GeminiCreateCachedContentRequest,
    ) -> Result<GeminiCachedContent, Error> {
        self.create_with_options(request, CallOptions::default())
            .await
    }

    pub async fn create_with_options(
        &self,
        request: GeminiCreateCachedContentRequest,
        options: CallOptions,
    ) -> Result<GeminiCachedContent, Error> {
        self.execute_json::<CachedContentWire>(
            Method::POST,
            RequestTarget::new(CACHED_CONTENTS_TARGET).map_err(request_error)?,
            request.encode(&self.runtime)?,
            ReplaySafety::Never,
            options,
        )
        .await?
        .try_into()
    }

    pub async fn get(&self, name: &GeminiCachedContentName) -> Result<GeminiCachedContent, Error> {
        self.get_with_options(name, CallOptions::default()).await
    }

    pub async fn get_with_options(
        &self,
        name: &GeminiCachedContentName,
        options: CallOptions,
    ) -> Result<GeminiCachedContent, Error> {
        self.execute_json::<CachedContentWire>(
            Method::GET,
            named_target(name, None)?,
            RequestBody::Empty,
            ReplaySafety::SemanticallyIdempotent,
            options,
        )
        .await?
        .try_into()
    }

    pub async fn list(
        &self,
        query: GeminiCachedContentListQuery,
    ) -> Result<GeminiCachedContentPage, Error> {
        self.list_with_options(query, CallOptions::default()).await
    }

    pub async fn list_with_options(
        &self,
        query: GeminiCachedContentListQuery,
        options: CallOptions,
    ) -> Result<GeminiCachedContentPage, Error> {
        let wire = self
            .execute_json::<CachedContentPageWire>(
                Method::GET,
                query.target()?,
                RequestBody::Empty,
                ReplaySafety::SemanticallyIdempotent,
                options,
            )
            .await?;
        if wire.cached_contents.len() > usize::from(MAX_PAGE_SIZE) {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Gemini cached content page exceeded the item limit",
            ));
        }
        if wire
            .next_page_token
            .as_deref()
            .is_some_and(|token| !valid_page_token(token))
        {
            return Err(Error::protocol_violation(
                "Gemini returned an invalid cached content page token",
            ));
        }
        Ok(GeminiCachedContentPage {
            cached_contents: wire
                .cached_contents
                .into_iter()
                .map(TryInto::try_into)
                .collect::<Result<_, _>>()?,
            next_page_token: wire.next_page_token,
        })
    }

    /// Update expiration using either a new TTL or an absolute expiration time.
    pub async fn update_ttl(
        &self,
        name: &GeminiCachedContentName,
        expiration: GeminiCachedContentExpiration,
    ) -> Result<GeminiCachedContent, Error> {
        self.update_ttl_with_options(name, expiration, CallOptions::default())
            .await
    }

    pub async fn update_ttl_with_options(
        &self,
        name: &GeminiCachedContentName,
        expiration: GeminiCachedContentExpiration,
        options: CallOptions,
    ) -> Result<GeminiCachedContent, Error> {
        let (field, value) = expiration.encode()?;
        self.execute_json::<CachedContentWire>(
            Method::PATCH,
            named_target(name, Some(field))?,
            RequestBody::json(&json!({field: value})).map_err(request_error)?,
            ReplaySafety::SemanticallyIdempotent,
            options,
        )
        .await?
        .try_into()
    }

    pub async fn delete(&self, name: &GeminiCachedContentName) -> Result<(), Error> {
        self.delete_with_options(name, CallOptions::default()).await
    }

    pub async fn delete_with_options(
        &self,
        name: &GeminiCachedContentName,
        options: CallOptions,
    ) -> Result<(), Error> {
        let _: EmptyWire = self
            .execute_json(
                Method::DELETE,
                named_target(name, None)?,
                RequestBody::Empty,
                ReplaySafety::SemanticallyIdempotent,
                options,
            )
            .await?;
        Ok(())
    }

    async fn execute_json<T: DeserializeOwned>(
        &self,
        method: Method,
        target: RequestTarget,
        body: RequestBody,
        replay_safety: ReplaySafety,
        options: CallOptions,
    ) -> Result<T, Error> {
        if options.has_provider_options() {
            return Err(self.contextualize(Error::invalid_input(
                "Gemini cached content operations do not accept language-model provider options",
            )));
        }
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
            .map_err(request_error)?;
        let plan = RequestPlan::new(method, target)
            .with_headers(headers)
            .with_body(body)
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
                "Gemini rejected the cached content resource request",
            )));
        }
        serde_json::from_slice(response.body()).map_err(|source| {
            self.contextualize(
                Error::protocol_violation("Gemini returned malformed cached content JSON")
                    .with_source(source),
            )
        })
    }

    fn contextualize(&self, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: None,
            provider: Some(self.runtime.generate_content_scope.provider_id().clone()),
            route: None,
            model: None,
        })
    }
}

impl fmt::Debug for GeminiCachedContents {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiCachedContents")
            .field("runtime", &"shared")
            .finish()
    }
}

fn request_error(source: RequestBuildError) -> Error {
    Error::invalid_input("Gemini cached content request violates the transport contract")
        .with_source(source)
}

fn named_target(
    name: &GeminiCachedContentName,
    update_mask: Option<&str>,
) -> Result<RequestTarget, Error> {
    let mut target = format!("v1beta/{}", name.as_str());
    if let Some(mask) = update_mask {
        target.push_str("?updateMask=");
        target.push_str(mask);
    }
    RequestTarget::new(target).map_err(request_error)
}

fn valid_page_token(token: &str) -> bool {
    !token.is_empty() && token.len() <= MAX_PAGE_TOKEN_BYTES && !token.chars().any(char::is_control)
}

fn valid_display_name(name: &str) -> bool {
    name.chars().count() <= MAX_DISPLAY_NAME_CHARS && !name.chars().any(char::is_control)
}

fn cache_model_id(model: &str) -> Option<&str> {
    let id = model.strip_prefix("models/").unwrap_or(model);
    (!id.is_empty()
        && id.len() <= MAX_MODEL_ID_BYTES
        && !matches!(id, "." | "..")
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'@')))
    .then_some(id)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CachedContentWire {
    name: String,
    model: String,
    display_name: Option<String>,
    create_time: Option<DateTime<Utc>>,
    update_time: Option<DateTime<Utc>>,
    expire_time: Option<DateTime<Utc>>,
    usage_metadata: Option<GeminiCachedContentUsageMetadata>,
}

impl TryFrom<CachedContentWire> for GeminiCachedContent {
    type Error = Error;

    fn try_from(wire: CachedContentWire) -> Result<Self, Error> {
        let name = GeminiCachedContentName::new(wire.name).map_err(|source| {
            Error::protocol_violation("Gemini returned an invalid cached content name")
                .with_source(source)
        })?;
        if !wire.model.starts_with("models/") || cache_model_id(&wire.model).is_none() {
            return Err(Error::protocol_violation(
                "Gemini returned an invalid cached content model",
            ));
        }
        if wire
            .display_name
            .as_deref()
            .is_some_and(|name| !valid_display_name(name))
        {
            return Err(Error::protocol_violation(
                "Gemini returned an invalid cached content display name",
            ));
        }
        Ok(Self {
            name,
            model: wire.model,
            display_name: wire.display_name,
            created_at: wire.create_time,
            updated_at: wire.update_time,
            expires_at: wire.expire_time,
            usage_metadata: wire.usage_metadata,
        })
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CachedContentPageWire {
    #[serde(default)]
    cached_contents: Vec<CachedContentWire>,
    next_page_token: Option<String>,
}

#[derive(Deserialize)]
struct EmptyWire {}

#[cfg(test)]
mod tests {
    use chrono::TimeZone;
    use mockito::{Matcher, Server};
    use siumai_core::{ReplayDomain, ReplayDomainId};
    use siumai_transport::{
        EndpointConfig, ProviderHttpTransportSettings, RetryPolicy, TransportLimits,
    };

    use super::*;
    use crate::{
        GeminiCredential, GeminiGenerateContentGoogleSearchConfig, GeminiGenerateContentOptions,
        GeminiGenerateContentPhishBlockThreshold, GeminiProvider, GeminiProviderBuilder,
    };

    const NAME: &str = "cachedContents/cache-private-001";
    const PATH: &str = "/v1beta/cachedContents/cache-private-001";

    fn provider(server: &Server) -> GeminiProviderBuilder {
        GeminiProvider::builder(GeminiCredential::api_key("offline-test-key"))
            .with_endpoint(EndpointConfig::local_explicit(server.url()).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("cache-fixture").unwrap(),
            ))
    }

    fn cache_wire() -> Value {
        json!({
            "name": NAME,
            "model": "models/future-cache-model",
            "displayName": "display-private",
            "createTime": "2026-07-04T00:00:00Z",
            "updateTime": "2026-07-04T00:01:00Z",
            "expireTime": "2099-01-01T01:30:00.500Z",
            "usageMetadata": {"totalTokenCount": 1234}
        })
    }

    #[tokio::test]
    async fn cached_content_lifecycle_uses_developer_v1beta_wire_contract() {
        let mut server = Server::new_async().await;
        let wire = cache_wire();
        let create = server.mock("POST", "/v1beta/cachedContents")
            .match_header("x-goog-api-key", "offline-test-key")
            .match_header("content-type", "application/json")
            .match_header("accept", "application/json")
            .match_body(Matcher::Json(json!({
                "model":"models/future-cache-model",
                "displayName":"display-private",
                "systemInstruction":{"parts":[{"text":"instruction-private"},{"text":"second instruction"}]},
                "contents":[{"role":"user","parts":[{"text":"cached-private"},{"inlineData":{"mimeType":"image/png","data":"aW1hZ2U="}}]}],
                "tools":[{"functionDeclarations":[{"name":"lookup","parameters":{"type":"object"}}]},{"googleSearch":{}}],
                "toolConfig":{"includeServerSideToolInvocations":true},
                "ttl":"7200s"
            })))
            .with_body(wire.to_string()).create_async().await;
        let get = server
            .mock("GET", PATH)
            .with_body(wire.to_string())
            .create_async()
            .await;
        let list = server
            .mock("GET", "/v1beta/cachedContents")
            .match_query("pageSize=1&pageToken=input%20token%2F%2B%3D")
            .with_body(
                json!({"cachedContents":[wire],"nextPageToken":"cursor-private"}).to_string(),
            )
            .create_async()
            .await;
        let patch_ttl = server
            .mock("PATCH", PATH)
            .match_query("updateMask=ttl")
            .match_body(Matcher::Json(json!({"ttl":"300s"})))
            .with_body(wire.to_string())
            .create_async()
            .await;
        let patch_absolute = server
            .mock("PATCH", PATH)
            .match_query("updateMask=expireTime")
            .match_body(Matcher::Json(
                json!({"expireTime":"2099-01-01T01:30:00.500Z"}),
            ))
            .with_body(wire.to_string())
            .create_async()
            .await;
        let delete = server
            .mock("DELETE", PATH)
            .with_body("{}")
            .create_async()
            .await;

        let caches = provider(&server).build().unwrap().cached_contents();
        let request = GeminiCreateCachedContentRequest::new(
            "future-cache-model",
            vec![
                Message::system("second instruction"),
                Message::user_parts([
                    siumai_core::ContentPart::text("cached-private"),
                    siumai_core::ContentPart::image_bytes("image/png", "image"),
                ])
                .unwrap(),
            ],
        )
        .with_display_name("display-private")
        .with_system_instruction("instruction-private")
        .with_tools([ToolSpec::new("lookup", None, json!({"type":"object"})).unwrap()])
        .with_hosted_tool(GeminiGenerateContentHostedTool::google_search())
        .with_expiration(GeminiCachedContentExpiration::Ttl(Duration::from_secs(
            7200,
        )));
        assert!(!format!("{request:?}").contains("private"));
        let created = caches.create(request).await.unwrap();
        assert_eq!(created.name.as_str(), NAME);
        assert_eq!(created.model, "models/future-cache-model");
        assert_eq!(created.display_name.as_deref(), Some("display-private"));
        assert!(created.updated_at.unwrap() > created.created_at.unwrap());
        assert_eq!(
            created.usage_metadata.as_ref().unwrap().total_token_count,
            Some(1234)
        );
        assert!(!format!("{created:?} {:?}", created.name).contains("private"));
        assert_eq!(caches.get(&created.name).await.unwrap(), created);
        let list_query = GeminiCachedContentListQuery::new()
            .with_page_size(1)
            .unwrap()
            .with_page_token("input token/+=")
            .unwrap();
        assert!(!format!("{list_query:?}").contains("input token"));
        let page = caches.list(list_query).await.unwrap();
        assert_eq!(page.cached_contents, std::slice::from_ref(&created));
        assert_eq!(page.next_page_token.as_deref(), Some("cursor-private"));
        assert!(!format!("{page:?}").contains("private"));
        for expiration in [
            GeminiCachedContentExpiration::Ttl(Duration::from_secs(300)),
            GeminiCachedContentExpiration::ExpireTime(created.expires_at.unwrap()),
        ] {
            assert_eq!(
                caches.update_ttl(&created.name, expiration).await.unwrap(),
                created
            );
        }
        caches.delete(&created.name).await.unwrap();
        for mock in [create, get, list, patch_ttl, patch_absolute, delete] {
            mock.assert_async().await;
        }
    }

    #[test]
    fn cache_names_expiration_and_page_tokens_are_checked() {
        for invalid in [
            "",
            "cachedContents/",
            "cachedContents/..",
            "cachedContents/a/b",
            "cachedContents/a%2Fb",
            "cachedContents/a#x",
            "cachedContents/a?x",
            "cachedContents/a\\b",
            "cachedContents/a\n",
            "projects/my-project/locations/global/cachedContents/a",
            &format!("cachedContents/{}", "a".repeat(257)),
        ] {
            assert!(GeminiCachedContentName::new(invalid).is_err());
        }
        assert!(GeminiCachedContentName::new("cachedContents/Ab_12-xy").is_ok());
        for invalid in ["", "cursor\u{7f}", &"x".repeat(MAX_PAGE_TOKEN_BYTES + 1)] {
            assert!(
                GeminiCachedContentListQuery::new()
                    .with_page_token(invalid)
                    .is_err()
            );
        }
        for size in [0, MAX_PAGE_SIZE + 1] {
            assert!(
                GeminiCachedContentListQuery::new()
                    .with_page_size(size)
                    .is_err()
            );
        }
        assert!(
            GeminiCachedContentListQuery::new()
                .with_page_size(MAX_PAGE_SIZE)
                .is_ok()
        );
        for span in [
            Duration::ZERO,
            Duration::from_millis(1500),
            Duration::from_secs(MAX_TTL_SECONDS + 1),
        ] {
            assert!(GeminiCachedContentExpiration::Ttl(span).encode().is_err());
        }
        for year in [0, 10000] {
            let time = Utc.with_ymd_and_hms(year, 1, 1, 0, 0, 0).unwrap();
            assert!(
                GeminiCachedContentExpiration::ExpireTime(time)
                    .encode()
                    .is_err()
            );
        }
    }

    #[tokio::test]
    async fn invalid_cache_inputs_fail_before_transport() {
        let mut server = Server::new_async().await;
        let create = server
            .mock("POST", "/v1beta/cachedContents")
            .expect(0)
            .create_async()
            .await;
        let get = server.mock("GET", PATH).expect(0).create_async().await;
        let patch = server
            .mock("PATCH", PATH)
            .match_query(Matcher::Any)
            .expect(0)
            .create_async()
            .await;
        let provider = provider(&server).build().unwrap();
        let caches = provider.cached_contents();
        let request = || {
            GeminiCreateCachedContentRequest::new(
                "models/future-model",
                vec![Message::user("hello")],
            )
        };
        for invalid in [
            GeminiCreateCachedContentRequest::new(
                "models/not/a-model",
                vec![Message::user("hello")],
            ),
            GeminiCreateCachedContentRequest::new("future-model", Vec::new()),
            request().with_display_name("n".repeat(MAX_DISPLAY_NAME_CHARS + 1)),
            request().with_display_name("name\n"),
            request().with_expiration(GeminiCachedContentExpiration::Ttl(Duration::ZERO)),
            request().with_hosted_tool(GeminiGenerateContentHostedTool::GoogleSearch(
                GeminiGenerateContentGoogleSearchConfig::BlockingConfidence {
                    blocking_confidence:
                        GeminiGenerateContentPhishBlockThreshold::BlockHighAndAbove,
                },
            )),
        ] {
            assert_eq!(
                caches.create(invalid).await.unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
        let name = GeminiCachedContentName::new(NAME).unwrap();
        let model = provider.generate_content("future-model").unwrap();
        let call = CallOptions::default()
            .with_provider_options_for(&model, &GeminiGenerateContentOptions::new().with_top_k(10))
            .unwrap();
        assert_eq!(
            caches
                .get_with_options(&name, call)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            caches
                .update_ttl(&name, GeminiCachedContentExpiration::Ttl(Duration::ZERO))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        for mock in [create, get, patch] {
            mock.assert_async().await;
        }
    }

    #[tokio::test]
    async fn response_limits_and_provider_error_redaction_apply_to_cache_operations() {
        let mut server = Server::new_async().await;
        let huge_body = server
            .mock("GET", PATH)
            .with_body("a".repeat(300))
            .create_async()
            .await;
        let invalid = server
            .mock("GET", "/v1beta/cachedContents/invalid")
            .with_body(r#"{"name":"fake/secret-value","model":"models/future-model"}"#)
            .create_async()
            .await;
        let failure = server
            .mock("GET", "/v1beta/cachedContents/failed")
            .with_status(403)
            .with_body(r#"{"error":{"message":"secret-value"}}"#)
            .create_async()
            .await;
        let provider = provider(&server)
            .with_http_transport_settings(
                ProviderHttpTransportSettings::default()
                    .with_limits(TransportLimits {
                        max_response_bytes: 256,
                        ..TransportLimits::default()
                    })
                    .unwrap(),
            )
            .build()
            .unwrap();
        for (name, kind) in [
            (NAME, ErrorKind::ResponseLimit),
            ("cachedContents/invalid", ErrorKind::ProtocolViolation),
            ("cachedContents/failed", ErrorKind::Authorization),
        ] {
            let error = provider
                .cached_contents()
                .get(&GeminiCachedContentName::new(name).unwrap())
                .await
                .unwrap_err();
            assert_eq!(error.kind(), kind);
            assert!(!format!("{error:?} {error}").contains("secret-value"));
        }
        for mock in [huge_body, invalid, failure] {
            mock.assert_async().await;
        }
    }

    #[tokio::test]
    async fn retry_policy_never_resubmits_create_but_retries_a_safe_read() {
        let mut server = Server::new_async().await;
        let create = server
            .mock("POST", "/v1beta/cachedContents")
            .with_status(503)
            .expect(1)
            .create_async()
            .await;
        let get = server
            .mock("GET", PATH)
            .with_status(503)
            .expect(2)
            .create_async()
            .await;
        let caches = provider(&server)
            .with_http_transport_settings(
                ProviderHttpTransportSettings::default().with_retry_policy(
                    RetryPolicy::new(2)
                        .unwrap()
                        .with_backoff(Duration::ZERO, Duration::ZERO),
                ),
            )
            .build()
            .unwrap()
            .cached_contents();
        let request = GeminiCreateCachedContentRequest::new("models/future-model", Vec::new())
            .with_system_instruction("cacheable system prefix");
        assert_eq!(
            caches.create(request).await.unwrap_err().kind(),
            ErrorKind::Unavailable
        );
        assert_eq!(
            caches
                .get(&GeminiCachedContentName::new(NAME).unwrap())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Unavailable
        );
        create.assert_async().await;
        get.assert_async().await;
    }
}
