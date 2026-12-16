use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use http::Method;
use http::header::{ACCEPT, HeaderValue};
use serde::de::{self, DeserializeOwned, IgnoredAny, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use siumai_core::{
    CallOptions, Error, ModelId, ModelListPage, ModelListRequest, RemoteModelCatalog,
    RemoteModelInfo,
};
use siumai_transport::{
    ReplaySafety, RequestBuildError, RequestHeaders, RequestPlan, RequestTarget,
};

use crate::GeminiProvider;
use crate::http::response_error;
use crate::provider::ProviderRuntime;

const MODELS_TARGET: &str = "v1beta/models";

/// Pagination parameters for the Gemini Models API. Defaults to the first page.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct GeminiModelListRequest(ModelListRequest);

impl GeminiModelListRequest {
    pub const fn new() -> Self {
        Self(ModelListRequest::new())
    }

    /// Request between 1 and 1000 models per page.
    pub fn with_page_size(mut self, size: u32) -> Result<Self, Error> {
        self.0.limit = Some(size);
        self.checked()
    }

    /// Continue from an opaque `nextPageToken` returned by a previous list call.
    pub fn with_page_token(mut self, token: impl Into<String>) -> Result<Self, Error> {
        self.0.cursor = Some(token.into());
        self.checked()
    }

    fn checked(self) -> Result<Self, Error> {
        self.0.validate()?;
        list_target(&self.0)?;
        Ok(self)
    }
}

impl fmt::Debug for GeminiModelListRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiModelListRequest")
            .field("page_size", &self.0.limit)
            .field("page_token_present", &self.0.cursor.is_some())
            .finish()
    }
}

/// One model returned by the Gemini Developer API.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GeminiModelInfo {
    /// Resource name exactly as returned by the service, typically `models/{id}`.
    pub name: String,
    /// Callable ID with one leading `models/` removed.
    pub model_id: ModelId,
    pub display_name: Option<String>,
    pub description: Option<String>,
    pub version: Option<String>,
    pub input_token_limit: Option<u64>,
    pub output_token_limit: Option<u64>,
    pub supported_generation_methods: Vec<String>,
    pub thinking: Option<bool>,
}

impl fmt::Debug for GeminiModelInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiModelInfo")
            .field("method_count", &self.supported_generation_methods.len())
            .finish_non_exhaustive()
    }
}

/// A page of Gemini models and its optional continuation token.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GeminiModelListPage {
    pub models: Vec<GeminiModelInfo>,
    pub next_page_token: Option<String>,
}

impl fmt::Debug for GeminiModelListPage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiModelListPage")
            .field("model_count", &self.models.len())
            .field("next_page_token_present", &self.next_page_token.is_some())
            .finish()
    }
}

/// Native [Gemini Models](https://ai.google.dev/api/models) v1beta list and get operations.
/// Verified against the Developer API reference on 2026-12-16.
#[derive(Clone)]
pub struct GeminiModels {
    runtime: Arc<ProviderRuntime>,
}

impl fmt::Debug for GeminiModels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiModels")
            .field("runtime", &"shared")
            .finish()
    }
}

impl GeminiModels {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>) -> Self {
        Self { runtime }
    }

    /// List one page using default call options.
    pub async fn list(
        &self,
        request: GeminiModelListRequest,
    ) -> Result<GeminiModelListPage, Error> {
        self.list_with_options(request, CallOptions::default())
            .await
    }

    fn contextualize(&self, error: Error) -> Error {
        if error.context().provider.is_some() {
            return error;
        }
        let mut context = error.context().clone();
        context.provider = Some(self.runtime.generate_content_scope.provider_id().clone());
        error.with_context(context)
    }

    /// List one page with caller-supplied cancellation and deadline controls.
    pub async fn list_with_options(
        &self,
        request: GeminiModelListRequest,
        options: CallOptions,
    ) -> Result<GeminiModelListPage, Error> {
        let page = self.fetch_page(request.0, options).await?;
        Ok(GeminiModelListPage {
            models: page
                .models
                .into_iter()
                .map(ModelWire::into_native)
                .collect::<Result<_, _>>()
                .map_err(|error| self.contextualize(error))?,
            next_page_token: page.next_page_token,
        })
    }

    /// Fetch a model by callable ID or `models/{id}` resource name.
    pub async fn get(&self, model_id: &str) -> Result<GeminiModelInfo, Error> {
        self.get_with_options(model_id, CallOptions::default())
            .await
    }

    /// Fetch a model with caller-supplied cancellation and deadline controls.
    pub async fn get_with_options(
        &self,
        model_id: &str,
        options: CallOptions,
    ) -> Result<GeminiModelInfo, Error> {
        let id = callable_id(model_id).map_err(|error| self.contextualize(error))?;
        let target = RequestTarget::new(MODELS_TARGET)
            .and_then(|target| target.with_opaque_path_segment(id.as_str()))
            .map_err(request_error)
            .map_err(|error| self.contextualize(error))?;
        self.execute::<ModelWire>(target, options)
            .await?
            .into_native()
            .map_err(|error| self.contextualize(error))
    }

    async fn fetch_page(
        &self,
        request: ModelListRequest,
        options: CallOptions,
    ) -> Result<PageWire, Error> {
        let target = list_target(&request).map_err(|error| self.contextualize(error))?;
        let mut page: PageWire = self.execute(target, options).await?;
        if let Some(token) = page
            .next_page_token
            .take()
            .filter(|token| !token.is_empty())
        {
            let next = GeminiModelListRequest(request)
                .with_page_token(token)
                .map_err(|source| {
                    self.contextualize(
                        Error::protocol_violation("Gemini returned an invalid model page token")
                            .with_source(source),
                    )
                })?;
            page.next_page_token = next.0.cursor;
        }
        Ok(page)
    }

    async fn execute<T: DeserializeOwned>(
        &self,
        target: RequestTarget,
        options: CallOptions,
    ) -> Result<T, Error> {
        if options.has_provider_options() {
            return Err(self.contextualize(Error::invalid_input(
                "Gemini Models does not accept model provider options",
            )));
        }
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
            .map_err(request_error)
            .map_err(|error| self.contextualize(error))?;
        let plan = RequestPlan::new(Method::GET, target)
            .with_headers(headers)
            .with_replay_safety(ReplaySafety::SemanticallyIdempotent)
            .map_err(request_error)
            .map_err(|error| self.contextualize(error))?;
        let response = self
            .runtime
            .transport
            .execute(plan, options)
            .await
            .map_err(|error| self.contextualize(error))?;
        if !response.status().is_success() {
            return Err(self.contextualize(response_error(
                response,
                "Gemini rejected the Models request",
            )));
        }
        // Serde also accepts positional arrays for structs. Only objects are valid resources.
        if !response.body().trim_ascii_start().starts_with(b"{") {
            return Err(self.contextualize(Error::protocol_violation(
                "Gemini Models expected a JSON object",
            )));
        }
        serde_json::from_slice(response.body()).map_err(|source| {
            self.contextualize(
                Error::protocol_violation("Gemini returned malformed Models JSON")
                    .with_source(source),
            )
        })
    }
}

#[async_trait]
impl RemoteModelCatalog for GeminiProvider {
    async fn list_models_page(
        &self,
        request: ModelListRequest,
        options: CallOptions,
    ) -> Result<ModelListPage, Error> {
        let models_client = self.models();
        request
            .validate()
            .map_err(|error| models_client.contextualize(error))?;
        let page = models_client.fetch_page(request, options).await?;
        let models = page
            .models
            .into_iter()
            .map(ModelWire::into_remote)
            .collect::<Result<_, _>>()
            .map_err(|error| models_client.contextualize(error))?;
        let result = ModelListPage::new(models);
        Ok(match page.next_page_token {
            Some(token) => result.with_next_cursor(token),
            None => result,
        })
    }
}

fn list_target(request: &ModelListRequest) -> Result<RequestTarget, Error> {
    let mut target = String::from(MODELS_TARGET);
    if let Some(size) = request.limit {
        target.push_str(&format!("?pageSize={size}"));
    }
    if let Some(token) = &request.cursor {
        target.push(if request.limit.is_some() { '&' } else { '?' });
        target.push_str("pageToken=");
        target.push_str(&urlencoding::encode(token));
    }
    RequestTarget::new(target).map_err(request_error)
}

fn request_error(source: RequestBuildError) -> Error {
    Error::invalid_input("Gemini Models request violates the transport contract")
        .with_source(source)
}

fn callable_id(name: &str) -> Result<ModelId, Error> {
    let id = name.strip_prefix("models/").unwrap_or(name);
    if matches!(id, "." | "..") {
        return Err(Error::invalid_input("invalid Gemini model ID"));
    }
    ModelId::new(id).map_err(Error::from)
}

struct PageWire {
    models: Vec<ModelWire>,
    next_page_token: Option<String>,
}

// Accept empty `{}` or objects carrying `models` / `nextPageToken`, while rejecting
// HTTP 200 error envelopes (`{"error": ...}`) and unrelated foreign-dialect objects
// (`{"data": [...]}`) so connection probes never report a false positive.
impl<'de> Deserialize<'de> for PageWire {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PageVisitor;

        impl<'de> Visitor<'de> for PageVisitor {
            type Value = PageWire;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a Gemini models list JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut models: Option<Vec<ModelWire>> = None;
                let mut next_page_token: Option<Option<String>> = None;
                let mut saw_error = false;
                let mut saw_unknown = false;

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "models" => {
                            if models.is_some() {
                                return Err(de::Error::duplicate_field("models"));
                            }
                            models = Some(map.next_value()?);
                        }
                        "nextPageToken" => {
                            if next_page_token.is_some() {
                                return Err(de::Error::duplicate_field("nextPageToken"));
                            }
                            next_page_token = Some(map.next_value()?);
                        }
                        "error" => {
                            saw_error = true;
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                        _ => {
                            saw_unknown = true;
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }

                if saw_error {
                    return Err(de::Error::custom(
                        "Gemini models list response contained an error envelope",
                    ));
                }
                if models.is_none() && next_page_token.is_none() && saw_unknown {
                    return Err(de::Error::custom(
                        "JSON object does not match the Gemini models list schema",
                    ));
                }

                Ok(PageWire {
                    models: models.unwrap_or_default(),
                    next_page_token: next_page_token.flatten(),
                })
            }
        }

        deserializer.deserialize_map(PageVisitor)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelWire {
    name: String,
    display_name: Option<String>,
    description: Option<String>,
    #[serde(flatten)]
    metadata: MetadataWire,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct MetadataWire {
    version: Option<String>,
    input_token_limit: Option<u64>,
    output_token_limit: Option<u64>,
    supported_generation_methods: Option<Vec<String>>,
    thinking: Option<bool>,
}

impl ModelWire {
    fn model_id(&self) -> Result<ModelId, Error> {
        callable_id(&self.name).map_err(|source| {
            Error::protocol_violation("Gemini returned an invalid model name").with_source(source)
        })
    }

    fn into_native(self) -> Result<GeminiModelInfo, Error> {
        Ok(GeminiModelInfo {
            model_id: self.model_id()?,
            name: self.name,
            display_name: self.display_name,
            description: self.description,
            version: self.metadata.version,
            input_token_limit: self.metadata.input_token_limit,
            output_token_limit: self.metadata.output_token_limit,
            supported_generation_methods: self
                .metadata
                .supported_generation_methods
                .unwrap_or_default(),
            thinking: self.metadata.thinking,
        })
    }

    fn into_remote(self) -> Result<RemoteModelInfo, Error> {
        let mut info = RemoteModelInfo::new(self.model_id()?)
            .with_owned_by("google")
            .with_provider_value("raw_name", self.name.into());
        info.display_name = self.display_name;
        for (key, value) in [
            ("version", self.metadata.version.map(Value::from)),
            (
                "input_token_limit",
                self.metadata.input_token_limit.map(Value::from),
            ),
            (
                "output_token_limit",
                self.metadata.output_token_limit.map(Value::from),
            ),
            (
                "supported_generation_methods",
                self.metadata.supported_generation_methods.map(Value::from),
            ),
            ("thinking", self.metadata.thinking.map(Value::from)),
        ] {
            if let Some(value) = value {
                info.provider.insert(key.into(), value);
            }
        }
        Ok(info)
    }
}

#[cfg(test)]
mod tests;
