use std::fmt;

use chrono::NaiveDate;
use serde::{Deserialize, Serialize};
use siumai_core::{ModelFamily, ProviderOptionError, ReasoningEffort, TypedProviderOptions};
use siumai_protocol_openai::chat_completions::API_MODE_ID;
use url::Url;

use super::super::chat::{invalid_option, valid_option_text};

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
) -> Result<Option<NaiveDate>, ProviderOptionError> {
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
                && let Ok(date) = NaiveDate::parse_from_str(value, "%m/%d/%Y")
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
