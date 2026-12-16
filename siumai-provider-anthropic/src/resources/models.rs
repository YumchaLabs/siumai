use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use http::Method;
use serde::de::{self, DeserializeOwned, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use siumai_core::{
    CallOptions, DEFAULT_MODEL_LIST_MAX_CURSOR_BYTES, Error, ErrorKind, MAX_MODEL_LIST_PAGE_LIMIT,
    ModelId, ModelListPage, ModelListRequest, Provider, RemoteModelCatalog, RemoteModelInfo,
};
use siumai_transport::{ReplaySafety, RequestBody, RequestTarget};

use super::NativeRuntime;
use super::common::{execute_json, target};
use crate::AnthropicProvider;

const MAX_MODEL_ID_BYTES: usize = 512;

/// Pagination options for the Anthropic Models API.
#[derive(Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct AnthropicModelListRequest {
    /// Requested number of models, from 1 to 1000.
    pub limit: Option<u32>,
    /// Return models following this ID.
    pub after_id: Option<String>,
    /// Return models preceding this ID.
    pub before_id: Option<String>,
}

impl AnthropicModelListRequest {
    /// Use the endpoint's default page size and starting position.
    pub const fn new() -> Self {
        Self {
            limit: None,
            after_id: None,
            before_id: None,
        }
    }

    /// Request a page size between 1 and 1000.
    pub const fn with_limit(mut self, limit: u32) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Continue forward from a previous page's `last_id`.
    pub fn with_after_id(mut self, id: impl Into<String>) -> Self {
        self.after_id = Some(id.into());
        self
    }

    /// Continue backward from a previous page's `first_id`.
    pub fn with_before_id(mut self, id: impl Into<String>) -> Self {
        self.before_id = Some(id.into());
        self
    }

    fn target(self) -> Result<RequestTarget, Error> {
        let mut pairs = url::form_urlencoded::Serializer::new(String::new());
        if let Some(limit) = self.limit {
            if !(1..=MAX_MODEL_LIST_PAGE_LIMIT).contains(&limit) {
                return Err(Error::invalid_input(
                    "Anthropic model list limit must be between 1 and 1000",
                ));
            }
            pairs.append_pair("limit", &limit.to_string());
        }
        for (key, id) in [("after_id", self.after_id), ("before_id", self.before_id)] {
            if let Some(id) = id {
                if id.len() > DEFAULT_MODEL_LIST_MAX_CURSOR_BYTES
                    || id.trim().is_empty()
                    || id.chars().any(char::is_control)
                {
                    return Err(Error::invalid_input(
                        "Anthropic model list cursor is invalid",
                    ));
                }
                pairs.append_pair(key, &id);
            }
        }
        let query = pairs.finish();
        if query.is_empty() {
            target("models")
        } else {
            target(format!("models?{query}"))
        }
    }
}

impl fmt::Debug for AnthropicModelListRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AnthropicModelListRequest")
            .field("limit", &self.limit)
            .field("after_id_present", &self.after_id.is_some())
            .field("before_id_present", &self.before_id.is_some())
            .finish_non_exhaustive()
    }
}

/// Anthropic model metadata with the original timestamp and object type.
#[derive(Clone, PartialEq, Eq, Deserialize)]
#[non_exhaustive]
pub struct AnthropicModelInfo {
    /// Canonical model ID returned by the endpoint.
    #[serde(deserialize_with = "deserialize_model_id")]
    pub id: String,
    /// Human-readable model name.
    pub display_name: Option<String>,
    /// Original RFC 3339 timestamp, including any fractional seconds.
    pub created_at: Option<String>,
    /// Anthropic's `type` discriminator, normally `model`.
    #[serde(rename = "type")]
    pub object_type: Option<String>,
    /// Additional response fields retained only on the native object.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

fn validate_model_id(id: &str) -> Result<(), Error> {
    if id.is_empty()
        || id.len() > MAX_MODEL_ID_BYTES
        || id.trim() != id
        || id.chars().any(char::is_control)
    {
        return Err(Error::invalid_input(
            "Anthropic model identifier is invalid",
        ));
    }
    Ok(())
}

fn deserialize_model_id<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    let id = String::deserialize(deserializer)?;
    validate_model_id(&id).map_err(de::Error::custom)?;
    Ok(id)
}

impl AnthropicModelInfo {
    /// Return UTC Unix seconds, or `None` for an absent or unparseable timestamp.
    pub fn created_at_unix_seconds(&self) -> Option<i64> {
        Some(
            self.created_at
                .as_deref()?
                .parse::<jiff::Timestamp>()
                .ok()?
                .as_second(),
        )
    }

    fn into_remote(self) -> Result<RemoteModelInfo, Error> {
        let created_at = self.created_at_unix_seconds();
        let id = ModelId::new(self.id).map_err(|source| {
            Error::protocol_violation("Anthropic returned an invalid model ID").with_source(source)
        })?;
        let mut model = RemoteModelInfo::new(id).with_owned_by("anthropic");
        model.display_name = self.display_name;
        model.created_at = created_at;
        if let Some(raw) = self.created_at {
            model = model.with_provider_value("created_at_rfc3339", raw.into());
        }
        Ok(model)
    }
}

impl fmt::Debug for AnthropicModelInfo {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AnthropicModelInfo")
            .field("id_bytes", &self.id.len())
            .field("display_name_present", &self.display_name.is_some())
            .field("created_at_present", &self.created_at.is_some())
            .field("object_type_present", &self.object_type.is_some())
            .field("extra_fields", &self.extra.len())
            .finish_non_exhaustive()
    }
}

/// A page with native forward and backward pagination markers.
#[derive(Clone, PartialEq, Eq, Deserialize)]
#[non_exhaustive]
pub struct AnthropicModelListPage {
    /// Models in provider order.
    #[serde(deserialize_with = "deserialize_models")]
    pub data: Vec<AnthropicModelInfo>,
    /// Cursor for backward pagination.
    pub first_id: Option<String>,
    /// Cursor for forward pagination.
    pub last_id: Option<String>,
    /// Whether the server reports more models.
    pub has_more: bool,
    /// Additional page metadata returned by the endpoint.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

fn deserialize_models<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<AnthropicModelInfo>, D::Error> {
    struct Models;
    impl<'de> Visitor<'de> for Models {
        type Value = Vec<AnthropicModelInfo>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a bounded array of Anthropic models")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut models = Vec::new();
            while let Some(model) = seq.next_element()? {
                if models.len() == MAX_MODEL_LIST_PAGE_LIMIT as usize {
                    return Err(de::Error::custom(
                        "Anthropic model page exceeds the item limit",
                    ));
                }
                models.push(model);
            }
            Ok(models)
        }
    }
    deserializer.deserialize_seq(Models)
}

impl fmt::Debug for AnthropicModelListPage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AnthropicModelListPage")
            .field("model_count", &self.data.len())
            .field("first_id_present", &self.first_id.is_some())
            .field("last_id_present", &self.last_id.is_some())
            .field("has_more", &self.has_more)
            .field("extra_fields", &self.extra.len())
            .finish_non_exhaustive()
    }
}

/// Shared client for [listing](https://platform.claude.com/docs/en/api/models/list)
/// and [retrieving](https://platform.claude.com/docs/en/api/models/retrieve) models.
#[derive(Clone)]
pub struct AnthropicModels {
    runtime: Arc<NativeRuntime>,
}

impl fmt::Debug for AnthropicModels {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AnthropicModels")
            .field("runtime", &"shared")
            .finish()
    }
}

impl AnthropicModels {
    pub(crate) fn new(runtime: Arc<NativeRuntime>) -> Self {
        Self { runtime }
    }

    /// Fetch one page of models.
    pub async fn list(
        &self,
        request: AnthropicModelListRequest,
    ) -> Result<AnthropicModelListPage, Error> {
        self.list_with_options(request, CallOptions::default())
            .await
    }

    /// Fetch one page with per-call transport options.
    pub async fn list_with_options(
        &self,
        request: AnthropicModelListRequest,
        options: CallOptions,
    ) -> Result<AnthropicModelListPage, Error> {
        self.get(request.target()?, options).await
    }

    /// Retrieve a model by its raw, unescaped ID or alias.
    pub async fn retrieve(&self, model_id: &str) -> Result<AnthropicModelInfo, Error> {
        self.retrieve_with_options(model_id, CallOptions::default())
            .await
    }

    /// Retrieve a model with per-call transport options.
    pub async fn retrieve_with_options(
        &self,
        model_id: &str,
        options: CallOptions,
    ) -> Result<AnthropicModelInfo, Error> {
        validate_model_id(model_id)?;
        let target = target("models")?
            .with_opaque_path_segment(model_id)
            .map_err(|source| {
                Error::invalid_input("Anthropic model target is invalid").with_source(source)
            })?;
        self.get(target, options).await
    }

    async fn get<T: DeserializeOwned>(
        &self,
        target: RequestTarget,
        options: CallOptions,
    ) -> Result<T, Error> {
        let contextualize = |error: Error| {
            if error.context().provider.is_some() {
                return error;
            }
            let mut context = error.context().clone();
            context.provider = Some(self.runtime.scope.provider_id().clone());
            error.with_context(context)
        };
        if options.has_provider_options() {
            return Err(contextualize(Error::invalid_input(
                "Anthropic Models does not accept model provider options",
            )));
        }
        execute_json(
            &self.runtime,
            Method::GET,
            target,
            RequestBody::Empty,
            ReplaySafety::SemanticallyIdempotent,
            &[],
            options,
        )
        .await
        .map_err(|error| match error.kind() {
            ErrorKind::Protocol => contextualize(
                Error::protocol_violation("Anthropic returned an invalid Models response")
                    .with_context(error.context().clone())
                    .with_source(error),
            ),
            _ => contextualize(error),
        })
    }
}

#[async_trait]
impl RemoteModelCatalog for AnthropicProvider {
    async fn list_models_page(
        &self,
        request: ModelListRequest,
        options: CallOptions,
    ) -> Result<ModelListPage, Error> {
        let with_provider = |error: Error| {
            if error.context().provider.is_some() {
                return error;
            }
            let mut context = error.context().clone();
            context.provider = Some(self.provider_id().clone());
            error.with_context(context)
        };
        request.validate().map_err(with_provider)?;
        let request = AnthropicModelListRequest {
            limit: request.limit,
            after_id: request.cursor,
            before_id: None,
        };
        let page = self
            .models()
            .list_with_options(request, options)
            .await
            .map_err(with_provider)?;
        let models = page
            .data
            .into_iter()
            .map(AnthropicModelInfo::into_remote)
            .collect::<Result<_, _>>()
            .map_err(with_provider)?;
        let result = ModelListPage::new(models);
        if !page.has_more {
            return Ok(result);
        }
        let cursor = page.last_id.ok_or_else(|| {
            with_provider(Error::protocol_violation(
                "Anthropic model listing reported more models without a continuation cursor",
            ))
        })?;
        ModelListRequest::new()
            .with_cursor(&cursor)
            .validate()
            .and_then(|()| {
                AnthropicModelListRequest::new()
                    .with_after_id(&cursor)
                    .target()
                    .map(|_| ())
            })
            .map_err(|source| {
                with_provider(
                    Error::protocol_violation(
                        "Anthropic model listing returned an invalid continuation cursor",
                    )
                    .with_source(source),
                )
            })?;
        Ok(result.with_next_cursor(cursor))
    }
}
