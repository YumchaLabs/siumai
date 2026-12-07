use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use siumai_core::{
    Error, LanguageRequest, ModelFamily, ModelId, ProviderOptionError, ReasoningEffort,
    TypedProviderOptions,
};
use siumai_protocol_openai::chat_completions::{API_MODE_ID, ChatCompletionsDialect};
use siumai_transport::RequestHeaders;

use crate::extension::v1::{ChatCodecPolicy, PreparedChatCall};

use super::super::chat::{
    apply_raw_chat_options, decode_options, encode_options, invalid_option, valid_option_text,
};
use super::tool_suppression_error;

const MAX_MODELS: usize = 3;
const MAX_MODEL_BYTES: usize = 2048;
const MAX_USER_BYTES: usize = 256;
const MAX_PROVIDER_SLUG_BYTES: usize = 256;
const MAX_PROVIDER_LIST_ENTRIES: usize = 128;
const MAX_QUANTIZATIONS: usize = 12;
const MAX_ROUTING_BYTES: usize = 16 * 1024;

/// Per-call OpenRouter options. Bind these to a model with `CallOptions::with_provider_options_for`.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OpenRouterOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<OpenRouterProviderPreferences>,
    /// Use `middle-out` to request the context compression plugin.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub transforms: Vec<String>,
    /// Ordered model IDs for server-side fallback, including the selected model in the three-model limit.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    /// Legacy `fallback` or `sort` alias for the provider sort partition.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub route: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<OpenRouterReasoningConfig>,
    /// Request usage accounting through OpenRouter's `usage.include` field.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

impl fmt::Debug for OpenRouterOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenRouterOptions")
            .finish_non_exhaustive()
    }
}

/// Caller-selected endpoint filters and sorting for OpenRouter routing.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OpenRouterProviderPreferences {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_fallbacks: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub require_parameters: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_collection: Option<OpenRouterDataCollection>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub only: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub ignore: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub quantizations: Vec<OpenRouterQuantization>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sort: Option<OpenRouterProviderSort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_price: Option<OpenRouterMaxPrice>,
}

impl fmt::Debug for OpenRouterProviderPreferences {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenRouterProviderPreferences")
            .finish_non_exhaustive()
    }
}

/// Policy for routing to providers that collect data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenRouterDataCollection {
    Allow,
    Deny,
}

/// Quantization filters from the OpenRouter provider routing schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenRouterQuantization {
    Int4,
    Int8,
    Fp4,
    Mxfp4,
    Nvfp4,
    Fp6,
    Fp8,
    Mxfp8,
    Fp16,
    Bf16,
    Fp32,
    Unknown,
}

/// OpenRouter endpoint sort metric.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenRouterSortBy {
    Price,
    Throughput,
    Latency,
    Exacto,
}

/// How OpenRouter groups endpoints before sorting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenRouterSortPartition {
    Model,
    None,
}

/// Sort within each model or choose how to sort across fallbacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum OpenRouterProviderSort {
    By(OpenRouterSortBy),
    Partitioned {
        by: OpenRouterSortBy,
        #[serde(skip_serializing_if = "Option::is_none")]
        partition: Option<OpenRouterSortPartition>,
    },
}

/// Maximum acceptable USD prices, encoded as decimal strings for the Chat API.
/// Token prices are per million tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OpenRouterMaxPrice {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<f64>,
}

/// Native reasoning controls for OpenRouter's chat endpoint.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OpenRouterReasoningConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exclude: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
}

impl TypedProviderOptions for OpenRouterOptions {
    const NAMESPACE: &'static str = "openrouter";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self
            .transforms
            .iter()
            .any(|transform| transform != "middle-out")
            || self.transforms.len() > 1
        {
            return Err(invalid_option(
                "transforms",
                "expected a single middle-out transform",
            ));
        }
        self.validate_routing(None)?;
        let partition = match self.route.as_deref() {
            None => None,
            Some("fallback") => Some(OpenRouterSortPartition::Model),
            Some("sort") => Some(OpenRouterSortPartition::None),
            Some(_) => return Err(invalid_option("route", "expected fallback or sort")),
        };
        if let Some(provider) = &self.provider {
            provider.validate(partition)?;
        }
        if let Some(reasoning) = &self.reasoning
            && (reasoning.max_tokens == Some(0)
                || (reasoning.effort.is_some() && reasoning.max_tokens.is_some()))
        {
            return Err(invalid_option(
                "reasoning",
                "choose effort or a positive token budget",
            ));
        }
        Ok(())
    }
}

impl OpenRouterOptions {
    fn validate_routing(&self, primary: Option<&str>) -> Result<(), ProviderOptionError> {
        let mut budget = RoutingBudget(MAX_ROUTING_BYTES);
        let prepend =
            primary.filter(|primary| self.models.first().is_some_and(|first| first != primary));
        let fallbacks = self
            .models
            .iter()
            .map(String::as_str)
            .filter(|id| Some(*id) != prepend);
        budget.list(
            "models",
            MAX_MODELS,
            MAX_MODEL_BYTES,
            prepend.into_iter().chain(fallbacks).map(Some),
        )?;
        if let Some(user) = &self.user {
            budget.text("user", MAX_USER_BYTES, Some(user))?;
        }
        if let Some(provider) = &self.provider {
            for (path, slugs) in [
                ("provider.order", &provider.order),
                ("provider.only", &provider.only),
                ("provider.ignore", &provider.ignore),
            ] {
                budget.list(
                    path,
                    MAX_PROVIDER_LIST_ENTRIES,
                    MAX_PROVIDER_SLUG_BYTES,
                    slugs.iter().map(|value| Some(value.as_str())),
                )?;
            }
            if provider.quantizations.len() > MAX_QUANTIZATIONS {
                return Err(invalid_option(
                    "provider.quantizations",
                    "too many quantizations",
                ));
            }
            // The longest quantization name is seven bytes.
            budget.charge("provider.quantizations", provider.quantizations.len() * 7)?;
        }
        if let Some(route) = &self.route {
            budget.text("route", 8, Some(route))?;
        }
        budget.list(
            "transforms",
            1,
            10,
            self.transforms.iter().map(|value| Some(value.as_str())),
        )?;
        Ok(())
    }
}

struct RoutingBudget(usize);

impl RoutingBudget {
    fn charge(&mut self, path: &'static str, bytes: usize) -> Result<(), ProviderOptionError> {
        self.0 = self
            .0
            .checked_sub(bytes)
            .ok_or_else(|| invalid_option(path, "routing options exceed the total byte limit"))?;
        Ok(())
    }

    fn text(
        &mut self,
        path: &'static str,
        max_bytes: usize,
        value: Option<&str>,
    ) -> Result<(), ProviderOptionError> {
        let value = value
            .filter(|value| value.len() <= max_bytes && valid_option_text(value))
            .ok_or_else(|| {
                invalid_option(
                    path,
                    "expected a bounded, nonempty identifier without control characters",
                )
            })?;
        self.charge(path, value.len())
    }

    fn list<'a>(
        &mut self,
        path: &'static str,
        max_count: usize,
        max_bytes: usize,
        values: impl IntoIterator<Item = Option<&'a str>>,
    ) -> Result<(), ProviderOptionError> {
        for (index, value) in values.into_iter().enumerate() {
            if index >= max_count {
                return Err(invalid_option(path, "routing list exceeds its entry limit"));
            }
            self.text(path, max_bytes, value)?;
        }
        Ok(())
    }

    fn json_list(
        &mut self,
        path: &'static str,
        max_count: usize,
        max_bytes: usize,
        value: Option<&Value>,
    ) -> Result<(), ProviderOptionError> {
        if let Some(value) = value.filter(|value| !value.is_null()) {
            let list = value
                .as_array()
                .ok_or_else(|| invalid_option(path, "expected an array"))?;
            self.list(path, max_count, max_bytes, list.iter().map(Value::as_str))?;
        }
        Ok(())
    }
}

fn validate_raw_routing(body: &Value, raw: &Map<String, Value>) -> Result<(), ProviderOptionError> {
    let effective = |field| raw.get(field).or_else(|| body.get(field));
    let mut budget = RoutingBudget(MAX_ROUTING_BYTES);
    budget.json_list("models", MAX_MODELS, MAX_MODEL_BYTES, effective("models"))?;
    if let Some(user) = effective("user").filter(|value| !value.is_null()) {
        budget.text("user", MAX_USER_BYTES, user.as_str())?;
    }
    if let Some(provider) = effective("provider") {
        for (path, field) in [
            ("provider.order", "order"),
            ("provider.only", "only"),
            ("provider.ignore", "ignore"),
        ] {
            budget.json_list(
                path,
                MAX_PROVIDER_LIST_ENTRIES,
                MAX_PROVIDER_SLUG_BYTES,
                provider.get(field),
            )?;
        }
        budget.json_list(
            "provider.quantizations",
            MAX_QUANTIZATIONS,
            7,
            provider.get("quantizations"),
        )?;
    }
    if let Some(route) = effective("route").filter(|value| !value.is_null()) {
        budget.text("route", 8, route.as_str())?;
    }
    budget.json_list("transforms", 1, 10, effective("transforms"))?;
    Ok(())
}

impl OpenRouterProviderPreferences {
    fn validate(&self, route: Option<OpenRouterSortPartition>) -> Result<(), ProviderOptionError> {
        if let Some(OpenRouterProviderSort::Partitioned {
            partition: Some(partition),
            ..
        }) = self.sort
            && route.is_some_and(|route| route != partition)
        {
            return Err(invalid_option(
                "route",
                "route conflicts with provider.sort.partition",
            ));
        }
        if let Some(price) = self.max_price
            && [
                price.prompt,
                price.completion,
                price.request,
                price.image,
                price.audio,
            ]
            .into_iter()
            .flatten()
            .any(|value| !value.is_finite() || value < 0.0)
        {
            return Err(invalid_option(
                "provider.max_price",
                "prices must be finite and nonnegative",
            ));
        }
        Ok(())
    }
}

pub(super) struct OpenRouterChatCodec(pub(super) RequestHeaders);

// The compatibility engine removes this field before encoding when tools are disabled.
// The overlay consumes the marker locally before it adds any caller-supplied raw fields.
const TOOL_MARKER: &str = "web_search_options";

impl ChatCodecPolicy for OpenRouterChatCodec {
    fn name(&self) -> &'static str {
        "openrouter"
    }

    fn prepare(
        &self,
        model: &ModelId,
        mut request: LanguageRequest,
        dialect: ChatCompletionsDialect,
        extra: BTreeMap<String, Value>,
    ) -> Result<PreparedChatCall, Error> {
        let mut options = decode_options::<OpenRouterOptions>(extra)?;
        options
            .validate_routing(Some(model.as_str()))
            .map_err(|source| {
                Error::invalid_input("OpenRouter routing options are invalid").with_source(source)
            })?;
        if !options.models.is_empty() && options.models[0] != model.as_str() {
            options.models.retain(|id| id != model.as_str());
            options.models.insert(0, model.as_str().to_owned());
        }
        let mut extra = encode_options(&options)?;
        if let Some(prices) = extra
            .get_mut("provider")
            .and_then(|provider| provider.get_mut("max_price"))
            .and_then(Value::as_object_mut)
        {
            for price in prices.values_mut() {
                *price = Value::String(price.to_string());
            }
        }
        if extra.remove("transforms").is_some() {
            extra.insert("plugins".to_owned(), json!([{"id": "context-compression"}]));
        }
        if let Some(include) = extra.remove("include_usage") {
            extra.insert("usage".to_owned(), json!({"include": include}));
        }
        if let Some(reasoning) = &options.reasoning
            && (reasoning.effort.is_some()
                || reasoning.max_tokens.is_some()
                || reasoning.enabled == Some(false))
        {
            request.generation.reasoning = None;
        }
        let dialect = if let Some(include_usage) = options.include_usage {
            dialect.with_stream_usage(include_usage)
        } else {
            dialect
        };
        extra.insert(TOOL_MARKER.to_owned(), Value::Null);
        Ok(PreparedChatCall {
            request,
            dialect,
            extra,
            headers: self.0.clone(),
            prompt_cache_resolver: None,
            warnings: Vec::new(),
        })
    }

    fn apply_raw_body_overlay(
        &self,
        body: &mut Value,
        raw: Option<&Map<String, Value>>,
    ) -> Result<(), ProviderOptionError> {
        let tools_disabled = body
            .as_object_mut()
            .and_then(|body| body.shift_remove(TOOL_MARKER))
            .is_none();
        if let Some(models) = raw.and_then(|raw| raw.get("models"))
            && !models.is_null()
            && models.get(0) != body.get("model")
        {
            return Err(invalid_option(
                "models",
                "raw fallbacks must begin with the selected model ID",
            ));
        }
        if let Some(raw) = raw {
            validate_raw_routing(body, raw)?;
        }
        apply_raw_chat_options(body, raw)?;
        if tools_disabled {
            if body
                .get("models")
                .and_then(Value::as_array)
                .is_some_and(|models| {
                    models
                        .iter()
                        .filter_map(Value::as_str)
                        .any(|model| tool_suppression_error(model).is_some())
                })
            {
                return Err(invalid_option(
                    "models",
                    "a fallback model can enable server-side tools",
                ));
            }
            if body.get("preset").is_some_and(|preset| !preset.is_null())
                || body
                    .pointer("/provider/options")
                    .is_some_and(|options| !options.is_null())
            {
                return Err(invalid_option(
                    "$",
                    "the routing configuration can enable server-side tools",
                ));
            }
        }
        Ok(())
    }
}
