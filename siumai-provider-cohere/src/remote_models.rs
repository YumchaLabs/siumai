use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use http::Method;
use serde::Deserialize;
use serde_json::Value;
use siumai_compat_core::media::{accept_headers, execute};
use siumai_core::{
    CallOptions, Error, ModelId, ModelListPage, ModelListRequest, RemoteModelCatalog,
    RemoteModelInfo,
};
use siumai_transport::{ReplaySafety, RequestPlan, RequestTarget};

use crate::CohereProvider;
use crate::model::{provider_status_error, request_build_error};
use crate::provider::CohereRuntime;

/// One entry in Cohere's model catalog. Optional flags preserve unknown values.
#[derive(Clone, Deserialize, PartialEq, Eq)]
#[non_exhaustive]
pub struct CohereModelInfo {
    pub name: ModelId,
    pub endpoints: Option<Vec<String>>,
    pub context_length: Option<u64>,
    pub is_deprecated: Option<bool>,
    pub finetuned: Option<bool>,
    pub supports_vision: Option<bool>,
}

impl fmt::Debug for CohereModelInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CohereModelInfo")
            .field("endpoint_count", &self.endpoints.as_ref().map(Vec::len))
            .finish_non_exhaustive()
    }
}

impl From<CohereModelInfo> for RemoteModelInfo {
    fn from(model: CohereModelInfo) -> Self {
        let mut info = Self::new(model.name).with_owned_by("cohere");
        for (key, value) in [
            ("endpoints", model.endpoints.map(Value::from)),
            ("context_length", model.context_length.map(Value::from)),
            ("is_deprecated", model.is_deprecated.map(Value::from)),
            ("finetuned", model.finetuned.map(Value::from)),
            ("supports_vision", model.supports_vision.map(Value::from)),
        ] {
            if let Some(value) = value {
                info.provider.insert(key.into(), value);
            }
        }
        info
    }
}

/// One model page with the opaque token for the next request, if any.
#[derive(Clone, Deserialize, PartialEq, Eq)]
#[non_exhaustive]
pub struct CohereModelListPage {
    pub models: Vec<CohereModelInfo>,
    pub next_page_token: Option<String>,
}

impl fmt::Debug for CohereModelListPage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CohereModelListPage")
            .field("model_count", &self.models.len())
            .field("next_page_token_present", &self.next_page_token.is_some())
            .finish()
    }
}

/// Native [Cohere List Models](https://docs.cohere.com/v2/reference/list-models) v1 resource.
/// Verified against the public API reference on 2026-12-16.
#[derive(Clone)]
pub struct CohereModels {
    runtime: Arc<CohereRuntime>,
}

impl fmt::Debug for CohereModels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CohereModels")
            .field("transport", &"shared")
            .finish()
    }
}

impl CohereModels {
    pub(crate) fn new(runtime: Arc<CohereRuntime>) -> Self {
        Self { runtime }
    }

    /// List one page using `limit` as `page_size` and `cursor` as `page_token`.
    pub async fn list(&self, request: ModelListRequest) -> Result<CohereModelListPage, Error> {
        self.list_with_options(request, CallOptions::default())
            .await
    }

    fn contextualize(&self, error: Error) -> Error {
        if error.context().provider.is_some() {
            return error;
        }
        let mut context = error.context().clone();
        context.provider = Some(self.runtime.scope.provider_id().clone());
        error.with_context(context)
    }

    /// List one page with caller-supplied cancellation and deadline controls.
    pub async fn list_with_options(
        &self,
        request: ModelListRequest,
        options: CallOptions,
    ) -> Result<CohereModelListPage, Error> {
        request
            .validate()
            .map_err(|error| self.contextualize(error))?;
        self.fetch_page(request, options).await
    }

    async fn fetch_page(
        &self,
        mut request: ModelListRequest,
        options: CallOptions,
    ) -> Result<CohereModelListPage, Error> {
        if options.has_provider_options() {
            return Err(self.contextualize(Error::invalid_input(
                "Cohere Models does not accept model provider options",
            )));
        }
        let target = self
            .list_target(&request)
            .map_err(|error| self.contextualize(error))?;
        let headers = accept_headers("application/json")
            .map_err(request_build_error)
            .map_err(|error| self.contextualize(error))?;
        let plan = RequestPlan::new(Method::GET, target)
            .with_headers(headers)
            .with_replay_safety(ReplaySafety::SemanticallyIdempotent)
            .map_err(request_build_error)
            .map_err(|error| self.contextualize(error))?;
        let response = execute(
            &self.runtime.transport,
            plan,
            options,
            provider_status_error,
        )
        .await
        .map_err(|error| self.contextualize(error))?;
        // Serde also accepts positional arrays for structs. Cohere requires an object.
        if !response.body().trim_ascii_start().starts_with(b"{") {
            return Err(self.contextualize(Error::protocol_violation(
                "Cohere Models expected a JSON object",
            )));
        }
        let mut page: CohereModelListPage =
            serde_json::from_slice(response.body()).map_err(|source| {
                self.contextualize(
                    Error::protocol_violation("Cohere returned malformed Models JSON")
                        .with_source(source),
                )
            })?;
        request.cursor = page.next_page_token.filter(|token| !token.is_empty());
        if request.cursor.is_some() {
            request
                .validate()
                .and_then(|()| self.list_target(&request))
                .map_err(|source| {
                    self.contextualize(
                        Error::protocol_violation("Cohere returned an invalid model page token")
                            .with_source(source),
                    )
                })?;
        }
        page.next_page_token = request.cursor;
        Ok(page)
    }

    fn list_target(&self, request: &ModelListRequest) -> Result<RequestTarget, Error> {
        let mut target = self.runtime.routes.models.to_owned();
        // Use the URL serializer for opaque tokens. The transport inherits the base query separately.
        let mut url = self.runtime.transport.endpoint().expose_base_url().clone();
        url.set_query(None);
        if let Some(size) = request.limit {
            url.query_pairs_mut()
                .append_pair("page_size", &size.to_string());
        }
        if let Some(token) = &request.cursor {
            url.query_pairs_mut().append_pair("page_token", token);
        }
        if let Some(query) = url.query() {
            target.push('?');
            target.push_str(query);
        }
        RequestTarget::new(target).map_err(request_build_error)
    }
}

#[async_trait]
impl RemoteModelCatalog for CohereProvider {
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
        let result =
            ModelListPage::new(page.models.into_iter().map(RemoteModelInfo::from).collect());
        Ok(match page.next_page_token {
            Some(token) => result.with_next_cursor(token),
            None => result,
        })
    }
}

#[cfg(test)]
mod tests;
