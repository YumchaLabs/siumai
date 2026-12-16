use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use http::Method;
use serde::de::{self, DeserializeOwned, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use siumai_core::{
    CallOptions, DEFAULT_MODEL_LIST_MAX_MODELS, Error, ErrorKind, ModelId, ModelListPage,
    ModelListRequest, Provider, RemoteModelCatalog, RemoteModelInfo,
};
use siumai_transport::{ReplaySafety, RequestBody, RequestTarget};

use super::super::provider::{OpenAiProvider, OpenAiRuntime};
use super::common::{OpenAiNativeRuntime, target, target_with_segments, validate_resource_id};

/// Metadata returned by the OpenAI Models API, independent of local model hints.
#[derive(Clone, PartialEq, Eq, Deserialize)]
#[non_exhaustive]
pub struct OpenAiModelObject {
    /// Model identifier as returned by the endpoint.
    #[serde(deserialize_with = "deserialize_model_id")]
    pub id: String,
    /// Object discriminator. Defaults to `model` when omitted by a relay.
    #[serde(default = "model_object")]
    pub object: String,
    /// Creation time in Unix seconds.
    pub created: Option<i64>,
    /// Organization that owns the model.
    pub owned_by: Option<String>,
    /// Scheduled shutdown date, if reported by the endpoint.
    pub shutdown_date: Option<String>,
    /// Additional response fields retained only on the native object.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

fn model_object() -> String {
    "model".to_owned()
}

fn deserialize_model_id<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    let id = String::deserialize(deserializer)?;
    if id.trim() != id || validate_resource_id(&id).is_err() {
        return Err(de::Error::custom("invalid OpenAI model ID"));
    }
    Ok(id)
}

impl fmt::Debug for OpenAiModelObject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiModelObject")
            .field("id_bytes", &self.id.len())
            .field("created_present", &self.created.is_some())
            .field("owned_by_present", &self.owned_by.is_some())
            .field("shutdown_date_present", &self.shutdown_date.is_some())
            .field("extra_fields", &self.extra.len())
            .finish_non_exhaustive()
    }
}

impl OpenAiModelObject {
    fn into_remote(self) -> Result<RemoteModelInfo, Error> {
        let id = ModelId::new(self.id).map_err(|source| {
            Error::protocol_violation("OpenAI returned an invalid model ID").with_source(source)
        })?;
        let mut model = RemoteModelInfo::new(id);
        model.owned_by = self.owned_by;
        model.created_at = self.created;
        if self.object != "model" {
            model = model.with_provider_value("object", self.object.into());
        }
        if let Some(date) = self.shutdown_date {
            model = model.with_provider_value("shutdown_date", date.into());
        }
        Ok(model)
    }
}

#[derive(Deserialize)]
struct ModelList {
    #[serde(rename = "object", default)]
    _object: ListObject,
    #[serde(deserialize_with = "deserialize_models")]
    data: Vec<OpenAiModelObject>,
    #[serde(default)]
    has_more: bool,
    // Flattening requires a JSON object, excluding Serde's positional struct form.
    #[serde(flatten)]
    _extra: de::IgnoredAny,
}

#[derive(Default, Deserialize)]
enum ListObject {
    #[default]
    #[serde(rename = "list")]
    List,
}

// Enforce the count while decoding, before a large array can expand into a full Vec.
fn deserialize_models<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<OpenAiModelObject>, D::Error> {
    struct Models;
    impl<'de> Visitor<'de> for Models {
        type Value = Vec<OpenAiModelObject>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a bounded array of OpenAI models")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut models = Vec::new();
            while let Some(model) = seq.next_element()? {
                if models.len() == DEFAULT_MODEL_LIST_MAX_MODELS {
                    return Err(de::Error::custom(
                        "OpenAI model list exceeds the item limit",
                    ));
                }
                models.push(model);
            }
            Ok(models)
        }
    }
    deserializer.deserialize_seq(Models)
}

/// Shared client for [listing](https://developers.openai.com/api/reference/resources/models/methods/list)
/// and [retrieving](https://developers.openai.com/api/reference/resources/models/methods/retrieve) models.
#[derive(Clone, Debug)]
pub struct OpenAiModels {
    runtime: OpenAiNativeRuntime,
}

impl OpenAiModels {
    pub(crate) fn new(runtime: Arc<OpenAiRuntime>) -> Self {
        Self {
            runtime: OpenAiNativeRuntime::new(runtime),
        }
    }

    /// Fetch the single list returned by the configured endpoint.
    pub async fn list(&self) -> Result<Vec<OpenAiModelObject>, Error> {
        self.list_with_options(CallOptions::default()).await
    }

    /// Fetch up to [`DEFAULT_MODEL_LIST_MAX_MODELS`] entries, rejecting larger responses.
    pub async fn list_with_options(
        &self,
        options: CallOptions,
    ) -> Result<Vec<OpenAiModelObject>, Error> {
        Ok(self.list_envelope(options).await?.data)
    }

    async fn list_envelope(&self, options: CallOptions) -> Result<ModelList, Error> {
        self.get(target("models")?, options).await
    }

    /// Retrieve a model by its raw, unescaped identifier.
    pub async fn retrieve(&self, model_id: &str) -> Result<OpenAiModelObject, Error> {
        self.retrieve_with_options(model_id, CallOptions::default())
            .await
    }

    /// Retrieve a model with per-call transport options.
    pub async fn retrieve_with_options(
        &self,
        model_id: &str,
        options: CallOptions,
    ) -> Result<OpenAiModelObject, Error> {
        if model_id.trim() != model_id {
            return Err(Error::invalid_input(
                "OpenAI model ID has surrounding whitespace",
            ));
        }
        self.get(target_with_segments("models", [model_id])?, options)
            .await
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
            context.provider = Some(self.runtime.inner.support_manifest.provider_id().clone());
            error.with_context(context)
        };
        if options.has_provider_options() {
            return Err(contextualize(Error::invalid_input(
                "OpenAI Models does not accept model provider options",
            )));
        }
        self.runtime
            .execute_json(
                Method::GET,
                target,
                RequestBody::Empty,
                ReplaySafety::SemanticallyIdempotent,
                options,
            )
            .await
            .map_err(|error| match error.kind() {
                ErrorKind::Protocol => contextualize(
                    Error::protocol_violation("OpenAI returned an invalid Models response")
                        .with_context(error.context().clone())
                        .with_source(error),
                ),
                _ => contextualize(error),
            })
    }
}

#[async_trait]
impl RemoteModelCatalog for OpenAiProvider {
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
        if request.cursor.is_some() {
            return Err(with_provider(Error::unsupported(
                "OpenAI model listing does not support cursor pagination",
            )));
        }
        let list = self
            .models()
            .list_envelope(options)
            .await
            .map_err(with_provider)?;
        let mut models = list.data;
        let limit = request.limit.map_or(models.len(), |limit| limit as usize);
        let has_more = list.has_more || models.len() > limit;
        models.truncate(limit);
        let models = models
            .into_iter()
            .map(OpenAiModelObject::into_remote)
            .collect::<Result<_, _>>()
            .map_err(with_provider)?;
        Ok(ModelListPage::new(models).with_has_more(has_more))
    }
}
