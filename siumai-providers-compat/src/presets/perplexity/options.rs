use std::fmt;

use jiff::civil::Date;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{ModelFamily, ProviderOptionError, ReasoningEffort, TypedProviderOptions};
use siumai_protocol_openai::chat_completions::API_MODE_ID;
use url::Url;

use super::super::chat::{invalid_option, valid_option_text};
use super::agent::AGENT_API_MODE_ID;

/// Per-call Sonar options. Bind these to a model with `CallOptions::with_provider_options_for`.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PerplexityOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_mode: Option<PerplexitySearchMode>,
    /// Allowlist of domains or URLs, or a denylist with each entry prefixed by `-`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub search_domain_filter: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_recency_filter: Option<PerplexitySearchRecency>,
    /// Earliest publication date in `MM/DD/YYYY` format.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_after_date_filter: Option<String>,
    /// Latest publication date in `MM/DD/YYYY` format.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_before_date_filter: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub return_images: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub return_related_questions: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub web_search_options: Option<PerplexityWebSearchOptions>,
    /// Models that support reasoning accept `Minimal`, `Low`, `Medium`, or `High`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Disable Sonar web search for this call. General tool suppression is unavailable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disable_search: Option<bool>,
}

impl fmt::Debug for PerplexityOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PerplexityOptions")
            .finish_non_exhaustive()
    }
}

/// Set the corpus used by Sonar to search for sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PerplexitySearchMode {
    Web,
    Academic,
    Sec,
}

/// Filter search results by how recently they were published.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PerplexitySearchRecency {
    Hour,
    Day,
    Week,
    Month,
    Year,
}

/// Select how much retrieved context Sonar supplies to the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PerplexitySearchContextSize {
    Low,
    Medium,
    High,
}

/// Search context and localization for Sonar web search.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PerplexityWebSearchOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_context_size: Option<PerplexitySearchContextSize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_location: Option<PerplexityUserLocation>,
}

/// Location supplied to Sonar to prioritize geographically relevant results.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PerplexityUserLocation {
    /// Two-letter ISO 3166 country code, required when using coordinates.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub country: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub city: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latitude: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub longitude: Option<f64>,
}

impl fmt::Debug for PerplexityUserLocation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PerplexityUserLocation")
            .finish_non_exhaustive()
    }
}

impl TypedProviderOptions for PerplexityOptions {
    const NAMESPACE: &'static str = "perplexity";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        let domains = &self.search_domain_filter;
        if domains.len() > 20 {
            return Err(invalid_option(
                "search_domain_filter",
                "at most 20 domains or URLs are supported",
            ));
        }
        if let Some(first) = domains.first() {
            let denylist = first.starts_with('-');
            if domains
                .iter()
                .any(|value| value.starts_with('-') != denylist || !valid_domain_filter(value))
            {
                return Err(invalid_option(
                    "search_domain_filter",
                    "use one list of valid domains or URLs in allowlist or denylist form",
                ));
            }
        }
        let after = search_date(
            self.search_after_date_filter.as_deref(),
            "search_after_date_filter",
        )?;
        let before = search_date(
            self.search_before_date_filter.as_deref(),
            "search_before_date_filter",
        )?;
        if self.search_recency_filter.is_some() && (after.is_some() || before.is_some()) {
            return Err(invalid_option(
                "search_recency_filter",
                "choose recency or publication dates",
            ));
        }
        if let (Some(after), Some(before)) = (after, before)
            && after > before
        {
            return Err(invalid_option(
                "search_before_date_filter",
                "the end date must follow or equal the start date",
            ));
        }
        if let Some(location) = self
            .web_search_options
            .as_ref()
            .and_then(|search| search.user_location.as_ref())
        {
            location.validate()?;
        }
        validate_effort(self.reasoning_effort)
    }
}

impl PerplexityUserLocation {
    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self.country.as_deref().is_some_and(|country| {
            country.len() != 2 || !country.bytes().all(|byte| byte.is_ascii_alphabetic())
        }) {
            return Err(invalid_option(
                "web_search_options.user_location.country",
                "expected a two-letter country code",
            ));
        }
        if [&self.region, &self.city]
            .into_iter()
            .flatten()
            .any(|value| !valid_option_text(value))
        {
            return Err(invalid_option(
                "web_search_options.user_location",
                "city and region must contain nonempty text",
            ));
        }
        match (self.latitude, self.longitude) {
            (None, None) => Ok(()),
            (Some(latitude), Some(longitude))
                if (-90.0..=90.0).contains(&latitude)
                    && (-180.0..=180.0).contains(&longitude)
                    && self.country.is_some() =>
            {
                Ok(())
            }
            _ => Err(invalid_option(
                "web_search_options.user_location",
                "provide a valid coordinate pair and country code",
            )),
        }
    }
}

pub(super) fn validate_effort(effort: Option<ReasoningEffort>) -> Result<(), ProviderOptionError> {
    if effort.is_some_and(|effort| {
        !matches!(
            effort,
            ReasoningEffort::Minimal
                | ReasoningEffort::Low
                | ReasoningEffort::Medium
                | ReasoningEffort::High
        )
    }) {
        return Err(invalid_option(
            "reasoning_effort",
            "expected minimal, low, medium, or high",
        ));
    }
    Ok(())
}

fn search_date(
    value: Option<&str>,
    field: &'static str,
) -> Result<Option<Date>, ProviderOptionError> {
    value
        .map(|value| {
            let parts = value.split('/').collect::<Vec<_>>();
            if let [month, day, year] = parts.as_slice()
                && (1..=2).contains(&month.len())
                && (1..=2).contains(&day.len())
                && year.len() == 4
                && value
                    .bytes()
                    .all(|byte| byte == b'/' || byte.is_ascii_digit())
                && *year != "0000"
                && let Ok(date) = Date::strptime("%m/%d/%Y", value)
            {
                return Ok(date);
            }
            Err(invalid_option(
                field,
                "expected a valid date in MM/DD/YYYY format",
            ))
        })
        .transpose()
}

fn valid_domain_filter(value: &str) -> bool {
    let address = value.strip_prefix('-').unwrap_or(value);
    if address.is_empty()
        || address.starts_with(['-', '/'])
        || address.chars().any(char::is_whitespace)
        || address.chars().any(char::is_control)
        || address.contains('\\')
    {
        return false;
    }
    let url = if address.contains("://") {
        Url::parse(address)
    } else {
        Url::parse(&format!("https://{address}"))
    };
    url.is_ok_and(|url| {
        matches!(url.scheme(), "http" | "https")
            && url.host_str().is_some()
            && url.username().is_empty()
            && url.password().is_none()
    })
}

const MAX_AGENT_TOOLS: usize = 32;
const MAX_AGENT_MODELS: usize = 16;
const MAX_AGENT_SKILLS: usize = 16;
const MAX_AGENT_TOOLS_BYTES: usize = 32 * 1024;
const MAX_AGENT_SKILLS_BYTES: usize = 32 * 1024;

/// Reasoning configuration for Perplexity Agent API (`/v1/agent`).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PerplexityAgentReasoning {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffort>,
}

/// Per-call options for the Perplexity Agent API (`POST /v1/agent`).
///
/// Bind these to a model handle with `CallOptions::with_provider_options_for`.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PerplexityAgentOptions {
    /// Top-level Agent API instructions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Native Agent API tools (for example `{"type":"web_search"}` or `{"type":"fetch_url"}`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Value>,
    /// Fallback model list for Agent API routing.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    /// Maximum number of agentic steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u32>,
    /// Maximum number of native tool calls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tool_calls: Option<u32>,
    /// Continue a conversation from an earlier Agent API response ID.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    /// Allow later retrieval of the response.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    /// Preferred response language as an ISO 639-1 language code.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language_preference: Option<String>,
    /// Agent API reasoning configuration.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<PerplexityAgentReasoning>,
    /// Agent API skill descriptors (`builtin` or `inline`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub skills: Vec<Value>,
}

impl fmt::Debug for PerplexityAgentOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PerplexityAgentOptions")
            .field("has_instructions", &self.instructions.is_some())
            .field("native_tools", &self.tools.len())
            .field("models", &self.models.len())
            .field("max_steps", &self.max_steps)
            .field("max_tool_calls", &self.max_tool_calls)
            .field("store", &self.store)
            .field("reasoning", &self.reasoning)
            .field("skills", &self.skills.len())
            .finish_non_exhaustive()
    }
}

impl TypedProviderOptions for PerplexityAgentOptions {
    const NAMESPACE: &'static str = "perplexity";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(AGENT_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self.max_steps == Some(0) {
            return Err(invalid_option("max_steps", "max_steps must be at least 1"));
        }
        if self.models.len() > MAX_AGENT_MODELS {
            return Err(invalid_option(
                "models",
                "at most 16 fallback models are supported",
            ));
        }
        if self
            .models
            .iter()
            .any(|model| model.len() > 256 || !valid_option_text(model))
        {
            return Err(invalid_option(
                "models",
                "model identifiers must be bounded nonempty strings without control characters",
            ));
        }
        if self
            .previous_response_id
            .as_deref()
            .is_some_and(|id| id.len() > 256 || !valid_option_text(id))
        {
            return Err(invalid_option(
                "previous_response_id",
                "expected a bounded nonempty response identifier",
            ));
        }
        if self.language_preference.as_deref().is_some_and(|lang| {
            lang.is_empty()
                || lang.len() > 32
                || !lang
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        }) {
            return Err(invalid_option(
                "language_preference",
                "expected a bounded ASCII language tag",
            ));
        }
        if let Some(reasoning) = self.reasoning {
            validate_agent_effort(reasoning.effort)?;
        }
        validate_json_object_list(&self.tools, "tools", MAX_AGENT_TOOLS, MAX_AGENT_TOOLS_BYTES)?;
        validate_json_object_list(
            &self.skills,
            "skills",
            MAX_AGENT_SKILLS,
            MAX_AGENT_SKILLS_BYTES,
        )?;
        Ok(())
    }
}

pub(super) fn validate_agent_effort(
    effort: Option<ReasoningEffort>,
) -> Result<(), ProviderOptionError> {
    if effort.is_some_and(|effort| {
        !matches!(
            effort,
            ReasoningEffort::Minimal
                | ReasoningEffort::Low
                | ReasoningEffort::Medium
                | ReasoningEffort::High
                | ReasoningEffort::XHigh
        )
    }) {
        return Err(invalid_option(
            "reasoning.effort",
            "expected minimal, low, medium, high, or xhigh",
        ));
    }
    Ok(())
}

fn validate_json_object_list(
    items: &[Value],
    path: &'static str,
    max_items: usize,
    max_bytes: usize,
) -> Result<(), ProviderOptionError> {
    if items.len() > max_items {
        return Err(invalid_option(path, "list exceeds its maximum entry limit"));
    }
    let mut total_bytes = 0usize;
    for item in items {
        let Some(object) = item.as_object() else {
            return Err(invalid_option(path, "each entry must be a JSON object"));
        };
        let has_type = object
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(valid_option_text);
        if !has_type {
            return Err(invalid_option(
                path,
                "each entry must declare a nonempty string `type`",
            ));
        }
        let encoded = serde_json::to_vec(item)
            .map_err(|_| invalid_option(path, "entry could not be serialized"))?;
        total_bytes = total_bytes.saturating_add(encoded.len());
        if total_bytes > max_bytes {
            return Err(invalid_option(path, "entries exceed the total byte limit"));
        }
    }
    Ok(())
}
