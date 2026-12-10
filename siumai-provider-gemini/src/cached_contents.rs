//! Gemini Developer API explicit context cache lifecycle over v1beta.
//!
//! The [CachedContent API](https://ai.google.dev/api/caching) wire contract was
//! verified on 2026-12-06. Attach a returned name with
//! [`crate::GeminiGenerateContentOptions::with_cached_content`].

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use http::Method;
use http::header::{ACCEPT, HeaderValue};
use jiff::Timestamp;
use jiff::tz::Offset;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use siumai_core::{CallOptions, Error, ErrorContext, ErrorKind, Message, ModelId, ToolSpec};
use siumai_protocol_gemini::generate_content::{
    encode_cached_content_context_with_limit, valid_developer_cached_content_name,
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
    /// A positive interval within the protobuf duration range, with nanosecond precision.
    Ttl(Duration),
    ExpireTime(Timestamp),
}

impl GeminiCachedContentExpiration {
    fn encode(self) -> Result<(&'static str, String), Error> {
        match self {
            Self::Ttl(ttl) => {
                if ttl.is_zero() || ttl.as_secs() > MAX_TTL_SECONDS {
                    return Err(Error::invalid_input(
                        "Gemini cached content TTL must be a positive, bounded duration",
                    ));
                }
                let seconds = ttl.as_secs();
                let nanos = ttl.subsec_nanos();
                let duration = match nanos {
                    0 => format!("{seconds}s"),
                    n if n.is_multiple_of(1_000_000) => format!("{seconds}.{:03}s", n / 1_000_000),
                    n if n.is_multiple_of(1_000) => format!("{seconds}.{:06}s", n / 1_000),
                    n => format!("{seconds}.{n:09}s"),
                };
                Ok(("ttl", duration))
            }
            Self::ExpireTime(time) => {
                let utc = Offset::UTC.to_datetime(time);
                if !(1..=9999).contains(&utc.year()) {
                    return Err(Error::invalid_input(
                        "Gemini cache expiration must have a year between 1 and 9999",
                    ));
                }
                let nanos = utc.subsec_nanosecond();
                let fraction = match nanos {
                    0 => String::new(),
                    n if n % 1_000_000 == 0 => format!(".{:03}", n / 1_000_000),
                    n if n % 1_000 == 0 => format!(".{:06}", n / 1_000),
                    n => format!(".{n:09}"),
                };
                Ok((
                    "expireTime",
                    format!(
                        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}{fraction}Z",
                        utc.year(),
                        utc.month(),
                        utc.day(),
                        utc.hour(),
                        utc.minute(),
                        utc.second()
                    ),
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
        let mut fields = serde_json::Map::new();
        fields.insert("model".to_owned(), Value::from(format!("models/{model}")));
        if let Some(name) = self.display_name {
            fields.insert("displayName".to_owned(), Value::from(name));
        }
        if let Some((field, value)) = expiration {
            fields.insert(field.to_owned(), Value::from(value));
        }
        // The joined object replaces the two adjacent braces with a comma.
        let field_overhead = serde_json::to_vec(&fields)
            .map_err(|source| {
                Error::invalid_input("Gemini cached content fields could not be encoded")
                    .with_source(source)
            })?
            .len()
            - 1;
        let context_budget = runtime
            .transport
            .limits()
            .max_request_bytes
            .saturating_sub(field_overhead);
        let mut body = encode_cached_content_context_with_limit(
            &model,
            &runtime.generate_content_scope,
            self.contents,
            self.tools,
            &self.hosted_tools,
            context_budget,
        )?;
        body.extend(fields);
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
    pub created_at: Option<Timestamp>,
    pub updated_at: Option<Timestamp>,
    pub expires_at: Option<Timestamp>,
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
        self.target()?;
        Ok(self)
    }

    pub fn with_page_token(mut self, page_token: impl Into<String>) -> Result<Self, Error> {
        self.page_token = Some(page_token.into());
        self.target()?;
        Ok(self)
    }

    fn target(&self) -> Result<RequestTarget, Error> {
        list_target(self.page_size, self.page_token.as_deref())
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
        // AIP-158 uses an empty token to signal the end of the collection.
        let next_page_token = wire.next_page_token.filter(|token| !token.is_empty());
        if let Some(token) = &next_page_token {
            list_target(query.page_size, Some(token)).map_err(|source| {
                self.contextualize(
                    Error::protocol_violation(
                        "Gemini returned an invalid cached content page token",
                    )
                    .with_source(source),
                )
            })?;
        }
        Ok(GeminiCachedContentPage {
            cached_contents: wire
                .cached_contents
                .into_iter()
                .map(TryInto::try_into)
                .collect::<Result<_, _>>()?,
            next_page_token,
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
        let replay_safety = match expiration {
            GeminiCachedContentExpiration::Ttl(_) => ReplaySafety::Never,
            GeminiCachedContentExpiration::ExpireTime(_) => ReplaySafety::SemanticallyIdempotent,
        };
        self.execute_json::<CachedContentWire>(
            Method::PATCH,
            named_target(name, Some(field))?,
            RequestBody::json(&json!({field: value})).map_err(request_error)?,
            replay_safety,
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

fn list_target(page_size: Option<u16>, page_token: Option<&str>) -> Result<RequestTarget, Error> {
    let mut query = Vec::new();
    if let Some(size) = page_size {
        query.push(format!("pageSize={size}"));
    }
    if let Some(token) = page_token {
        if token.is_empty()
            || token.len() > MAX_PAGE_TOKEN_BYTES
            || token.chars().any(char::is_control)
        {
            return Err(Error::invalid_input(
                "Gemini cached content page token is invalid",
            ));
        }
        query.push(format!("pageToken={}", urlencoding::encode(token)));
    }
    let target = if query.is_empty() {
        CACHED_CONTENTS_TARGET.to_owned()
    } else {
        format!("{CACHED_CONTENTS_TARGET}?{}", query.join("&"))
    };
    RequestTarget::new(target).map_err(request_error)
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
    create_time: Option<Timestamp>,
    update_time: Option<Timestamp>,
    expire_time: Timestamp,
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
            expires_at: Some(wire.expire_time),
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
    use crate::request_target;
    use jiff::civil::Date;
    use siumai_core::{ReplayDomain, ReplayDomainId};
    use siumai_transport::{
        EndpointConfig, ProviderHttpTransportSettings, RetryPolicy, TransportLimits,
    };
    use wiremock::matchers::{body_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::{
        GeminiCredential, GeminiGenerateContentGoogleSearchConfig, GeminiGenerateContentOptions,
        GeminiGenerateContentPhishBlockThreshold, GeminiProvider, GeminiProviderBuilder,
    };

    const NAME: &str = "cachedContents/cache-private-001";
    const PATH: &str = "/v1beta/cachedContents/cache-private-001";

    fn provider(server: &MockServer) -> GeminiProviderBuilder {
        GeminiProvider::builder(GeminiCredential::api_key("offline-test-key"))
            .with_endpoint(EndpointConfig::local_explicit(server.uri()).unwrap())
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
        let server = MockServer::start().await;
        let wire = cache_wire();
        let schema = json!({
            "type": "object",
            "properties": {"key": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
            "additionalProperties": false,
        });
        Mock::given(method("POST"))
            .and(request_target("/v1beta/cachedContents"))
            .and(header("x-goog-api-key", "offline-test-key"))
            .and(header("content-type", "application/json"))
            .and(header("accept", "application/json"))
            .and(body_json(json!({
                "model":"models/future-cache-model",
                "displayName":"display-private",
                "systemInstruction":{"parts":[{"text":"instruction-private"},{"text":"second instruction"}]},
                "contents":[{"role":"user","parts":[{"text":"cached-private"},{"inlineData":{"mimeType":"image/png","data":"aW1hZ2U="}}]}],
                "tools":[{"functionDeclarations":[{"name":"lookup","parametersJsonSchema":schema}]},{"googleSearch":{}}],
                "toolConfig":{"includeServerSideToolInvocations":true},
                "ttl":"7200s"
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_bytes(wire.to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target(PATH))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(wire.to_string()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target(
                "/v1beta/cachedContents?pageSize=1&pageToken=input%20token%2F%2B%3D",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(
                json!({"cachedContents":[wire],"nextPageToken":"cursor-private"}).to_string(),
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("PATCH"))
            .and(request_target(format!("{PATH}?updateMask=ttl")))
            .and(body_json(json!({"ttl":"1.500s"})))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(wire.to_string()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("PATCH"))
            .and(request_target(format!("{PATH}?updateMask=expireTime")))
            .and(body_json(json!({"expireTime":"2099-01-01T01:30:00.500Z"})))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(wire.to_string()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(request_target(PATH))
            .respond_with(ResponseTemplate::new(200).set_body_bytes("{}"))
            .expect(1)
            .mount(&server)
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
        .with_tools([ToolSpec::new("lookup", None, schema).unwrap()])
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
            GeminiCachedContentExpiration::Ttl(Duration::from_millis(1500)),
            GeminiCachedContentExpiration::ExpireTime(created.expires_at.unwrap()),
        ] {
            assert_eq!(
                caches.update_ttl(&created.name, expiration).await.unwrap(),
                created
            );
        }
        caches.delete(&created.name).await.unwrap();
        server.verify().await;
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
        for span in [Duration::ZERO, Duration::from_secs(MAX_TTL_SECONDS + 1)] {
            assert!(GeminiCachedContentExpiration::Ttl(span).encode().is_err());
        }
        for (span, wire) in [
            (Duration::from_secs(1), "1s"),
            (Duration::from_millis(1500), "1.500s"),
            (Duration::from_micros(1), "0.000001s"),
            (Duration::from_nanos(1), "0.000000001s"),
        ] {
            assert_eq!(
                GeminiCachedContentExpiration::Ttl(span).encode().unwrap(),
                ("ttl", wire.to_owned())
            );
        }
        for year in [-1, 0] {
            let time = Offset::UTC
                .to_timestamp(Date::new(year, 1, 1).unwrap().at(0, 0, 0, 0))
                .unwrap();
            assert!(
                GeminiCachedContentExpiration::ExpireTime(time)
                    .encode()
                    .is_err()
            );
        }
    }

    #[tokio::test]
    async fn cache_creation_checks_the_full_encoded_body_before_inlining_media() {
        let server = MockServer::start().await;
        let body = json!({
            "model":"models/future-cache-model",
            "displayName":"name\"",
            "contents":[
                {"role":"user","parts":[{"inlineData":{"mimeType":"image/png","data":"YWJj"}}]},
                {"role":"user","parts":[{"text":"line\nbreak"},{"inlineData":{"mimeType":"image/png","data":"YWJjZA=="}}]}
            ],
        });
        let max_request_bytes = serde_json::to_vec(&body).unwrap().len();
        Mock::given(method("POST"))
            .and(request_target("/v1beta/cachedContents"))
            .and(body_json(body))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(cache_wire().to_string()))
            .expect(1)
            .mount(&server)
            .await;
        let caches = provider(&server)
            .with_http_transport_settings(
                ProviderHttpTransportSettings::default()
                    .with_limits(TransportLimits {
                        max_request_bytes,
                        ..TransportLimits::default()
                    })
                    .unwrap(),
            )
            .build()
            .unwrap()
            .cached_contents();
        let request = |first_image: &'static str| {
            use siumai_core::ContentPart;

            GeminiCreateCachedContentRequest::new(
                "future-cache-model",
                vec![
                    Message::user_parts([ContentPart::image_bytes("image/png", first_image)])
                        .unwrap(),
                    Message::user_parts([
                        ContentPart::text("line\nbreak"),
                        ContentPart::image_bytes("image/png", "abcd"),
                    ])
                    .unwrap(),
                ],
            )
            .with_display_name("name\"")
        };
        let error = caches.create(request("abcd")).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(error.message().contains("configured body limit"));
        caches.create(request("abc")).await.unwrap();
        server.verify().await;
    }

    #[tokio::test]
    async fn list_normalizes_empty_cursors_and_checks_the_encoded_next_target() {
        let server = MockServer::start().await;
        let token_budget = 8 * 1024 - format!("{CACHED_CONTENTS_TARGET}?pageToken=").len();
        let token = format!(
            "{}{}",
            "/".repeat(token_budget / 3),
            "a".repeat(token_budget % 3)
        );
        let at_limit = GeminiCachedContentListQuery::new()
            .with_page_token(token.as_str())
            .unwrap();
        assert_eq!(at_limit.target().unwrap().as_str().len(), 8 * 1024);
        assert!(
            GeminiCachedContentListQuery::new()
                .with_page_token(format!("{token}a"))
                .is_err()
        );
        assert!(at_limit.with_page_size(1).is_err());
        assert!(
            GeminiCachedContentListQuery::new()
                .with_page_size(1)
                .unwrap()
                .with_page_token(token.as_str())
                .is_err()
        );

        Mock::given(method("GET"))
            .and(request_target("/v1beta/cachedContents?pageSize=1"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(
                json!({"cachedContents": [cache_wire()], "nextPageToken": ""}).to_string(),
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target("/v1beta/cachedContents?pageSize=2"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_bytes(json!({"nextPageToken": token}).to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        let caches = provider(&server).build().unwrap().cached_contents();
        let last_page = caches
            .list(
                GeminiCachedContentListQuery::new()
                    .with_page_size(1)
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(last_page.cached_contents.len(), 1);
        assert_eq!(last_page.next_page_token, None);
        let error = caches
            .list(
                GeminiCachedContentListQuery::new()
                    .with_page_size(2)
                    .unwrap(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
        server.verify().await;
    }

    #[tokio::test]
    async fn invalid_cache_inputs_fail_before_transport() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1beta/cachedContents"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target(PATH))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("PATCH"))
            .and(path(PATH))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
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
        server.verify().await;
    }

    #[tokio::test]
    async fn response_limits_and_provider_error_redaction_apply_to_cache_operations() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(request_target(PATH))
            .respond_with(ResponseTemplate::new(200).set_body_bytes("a".repeat(300)))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target("/v1beta/cachedContents/invalid"))
            .respond_with(
                ResponseTemplate::new(200).set_body_bytes(
                    r#"{"name":"fake/secret-value","model":"models/future-model"}"#,
                ),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target("/v1beta/cachedContents/failed"))
            .respond_with(
                ResponseTemplate::new(403)
                    .set_body_bytes(r#"{"error":{"message":"secret-value"}}"#),
            )
            .expect(1)
            .mount(&server)
            .await;
        let mut missing_expiration = cache_wire();
        missing_expiration
            .as_object_mut()
            .unwrap()
            .remove("expireTime");
        Mock::given(method("GET"))
            .and(request_target("/v1beta/cachedContents/no-expiration"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(missing_expiration.to_string()))
            .expect(1)
            .mount(&server)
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
            ("cachedContents/no-expiration", ErrorKind::ProtocolViolation),
        ] {
            let error = provider
                .cached_contents()
                .get(&GeminiCachedContentName::new(name).unwrap())
                .await
                .unwrap_err();
            assert_eq!(error.kind(), kind);
            assert!(!format!("{error:?} {error}").contains("secret-value"));
        }
        server.verify().await;
    }

    #[tokio::test]
    async fn retry_policy_replays_reads_and_absolute_expiration_only() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1beta/cachedContents"))
            .respond_with(ResponseTemplate::new(503))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target(PATH))
            .respond_with(ResponseTemplate::new(503).insert_header("connection", "close"))
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("PATCH"))
            .and(request_target(format!("{PATH}?updateMask=ttl")))
            .respond_with(ResponseTemplate::new(503))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("PATCH"))
            .and(request_target(format!("{PATH}?updateMask=expireTime")))
            .respond_with(ResponseTemplate::new(503).insert_header("connection", "close"))
            .expect(2)
            .mount(&server)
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
        let name = GeminiCachedContentName::new(NAME).unwrap();
        for expiration in [
            GeminiCachedContentExpiration::Ttl(Duration::from_secs(1)),
            GeminiCachedContentExpiration::ExpireTime(
                "2099-01-01T00:00:00Z".parse::<Timestamp>().unwrap(),
            ),
        ] {
            assert_eq!(
                caches
                    .update_ttl(&name, expiration)
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::Unavailable
            );
        }
        server.verify().await;
    }
}
