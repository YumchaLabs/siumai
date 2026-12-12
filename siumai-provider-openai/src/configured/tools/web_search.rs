use std::fmt;

use serde::{Deserialize, Serialize};
use siumai_core::ProviderOptionError;

use super::validation::{rejected, validate_domains, validate_text};

/// Web-search hosted tool controls.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OpenAiWebSearchTool {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub external_web_access: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filters: Option<OpenAiWebSearchFilters>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_context_size: Option<OpenAiWebSearchContextSize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub return_token_budget: Option<OpenAiWebSearchReturnTokenBudget>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub search_content_types: Vec<OpenAiWebSearchContentType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_settings: Option<OpenAiWebSearchImageSettings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_location: Option<OpenAiApproximateLocation>,
}

impl OpenAiWebSearchTool {
    pub fn with_search_context_size(mut self, value: OpenAiWebSearchContextSize) -> Self {
        self.search_context_size = Some(value);
        self
    }

    pub fn with_return_token_budget(mut self, value: OpenAiWebSearchReturnTokenBudget) -> Self {
        self.return_token_budget = Some(value);
        self
    }

    pub(super) fn validate(&self) -> Result<(), ProviderOptionError> {
        if let Some(filters) = &self.filters {
            filters.validate()?;
        }
        if let Some(location) = &self.user_location {
            location.validate()?;
        }
        let mut seen = std::collections::BTreeSet::new();
        for content_type in &self.search_content_types {
            if !seen.insert(*content_type) {
                return Err(rejected(
                    "tools.search_content_types",
                    "search content types must be unique",
                ));
            }
        }
        if let Some(settings) = &self.image_settings
            && settings.max_results == Some(0)
        {
            return Err(rejected(
                "tools.image_settings.max_results",
                "image search max_results must be greater than zero",
            ));
        }
        Ok(())
    }
}

/// Wire version selected for the preview web-search tool.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OpenAiWebSearchPreviewVersion {
    #[default]
    Unversioned,
    V20250311,
}

impl OpenAiWebSearchPreviewVersion {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Unversioned => "web_search_preview",
            Self::V20250311 => "web_search_preview_2025_03_11",
        }
    }
}

/// Preview web-search hosted tool controls.
///
/// Serialize and deserialize the enclosing [`OpenAiResponsesTool`](super::OpenAiResponsesTool)
/// to preserve the versioned `type` discriminator.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OpenAiWebSearchPreviewTool {
    #[serde(skip)]
    version: OpenAiWebSearchPreviewVersion,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub search_content_types: Vec<OpenAiWebSearchContentType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_context_size: Option<OpenAiWebSearchContextSize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_location: Option<OpenAiApproximateLocation>,
}

#[derive(Deserialize)]
pub(super) struct OpenAiWebSearchPreviewToolWire {
    #[serde(default)]
    search_content_types: Vec<OpenAiWebSearchContentType>,
    #[serde(default)]
    search_context_size: Option<OpenAiWebSearchContextSize>,
    #[serde(default)]
    user_location: Option<OpenAiApproximateLocation>,
}

impl OpenAiWebSearchPreviewToolWire {
    pub(super) fn into_tool(
        self,
        version: OpenAiWebSearchPreviewVersion,
    ) -> OpenAiWebSearchPreviewTool {
        OpenAiWebSearchPreviewTool {
            version,
            search_content_types: self.search_content_types,
            search_context_size: self.search_context_size,
            user_location: self.user_location,
        }
    }
}

impl Default for OpenAiWebSearchPreviewTool {
    fn default() -> Self {
        Self {
            version: OpenAiWebSearchPreviewVersion::Unversioned,
            search_content_types: Vec::new(),
            search_context_size: None,
            user_location: None,
        }
    }
}

impl OpenAiWebSearchPreviewTool {
    pub fn versioned_2025_03_11() -> Self {
        Self {
            version: OpenAiWebSearchPreviewVersion::V20250311,
            ..Self::default()
        }
    }

    pub const fn version(&self) -> OpenAiWebSearchPreviewVersion {
        self.version
    }

    pub fn with_search_context_size(mut self, value: OpenAiWebSearchContextSize) -> Self {
        self.search_context_size = Some(value);
        self
    }

    pub fn with_user_location(mut self, value: OpenAiApproximateLocation) -> Self {
        self.user_location = Some(value);
        self
    }

    pub(super) fn validate(&self) -> Result<(), ProviderOptionError> {
        if let Some(location) = &self.user_location {
            location.validate()?;
        }
        Ok(())
    }
}

/// Content kinds returned by web search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiWebSearchContentType {
    Text,
    Image,
}

/// Image-result controls for web search.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiWebSearchImageSettings {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_results: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caption: Option<bool>,
}

/// Web-search context size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiWebSearchContextSize {
    Low,
    Medium,
    High,
}

/// Web-search returned-token budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiWebSearchReturnTokenBudget {
    Default,
    Unlimited,
}

/// Domain filters for web search.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OpenAiWebSearchFilters {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_domains: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked_domains: Vec<String>,
}

impl OpenAiWebSearchFilters {
    fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_domains("tools.filters.allowed_domains", &self.allowed_domains)?;
        validate_domains("tools.filters.blocked_domains", &self.blocked_domains)
    }
}

/// Approximate user location used for geographically relevant web search.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenAiApproximateLocation {
    #[serde(default = "approximate_location_type")]
    r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub country: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub city: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timezone: Option<String>,
}

impl fmt::Debug for OpenAiApproximateLocation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiApproximateLocation")
            .finish_non_exhaustive()
    }
}

impl Default for OpenAiApproximateLocation {
    fn default() -> Self {
        Self {
            r#type: approximate_location_type(),
            country: None,
            city: None,
            region: None,
            timezone: None,
        }
    }
}

impl OpenAiApproximateLocation {
    pub fn new() -> Self {
        Self {
            r#type: "approximate".to_string(),
            ..Self::default()
        }
    }

    fn validate(&self) -> Result<(), ProviderOptionError> {
        self.validate_at("tools.user_location")
    }

    pub(crate) fn validate_at(&self, path: &str) -> Result<(), ProviderOptionError> {
        if self.r#type != "approximate" {
            return Err(rejected(
                format!("{path}.type"),
                "OpenAI web-search location type must be approximate",
            ));
        }
        if let Some(country) = self.country.as_deref()
            && !is_iso_3166_1_alpha_2(country)
        {
            return Err(rejected(
                format!("{path}.country"),
                "country must be an uppercase ISO 3166-1 alpha-2 code",
            ));
        }
        for (key, value) in [
            ("city", self.city.as_deref()),
            ("region", self.region.as_deref()),
            ("timezone", self.timezone.as_deref()),
        ] {
            if let Some(value) = value {
                validate_text(format!("{path}.{key}"), value, 256)?;
            }
        }
        Ok(())
    }
}

// Officially assigned alpha-2 codes from https://www.iso.org/obp/ui/#iso:pub:PUB500001:en.
fn is_iso_3166_1_alpha_2(country: &str) -> bool {
    const CODES: &str = "AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR BS BT BV BW BY BZ \
        CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ DE DJ DK DM DO DZ EC EE EG EH ER ES ET FI FJ FK FM FO FR \
        GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY HK HM HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP \
        KE KG KH KI KM KN KP KR KW KY KZ LA LB LC LI LK LR LS LT LU LV LY MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS MT MU MV MW MX MY MZ \
        NA NC NE NF NG NI NL NO NP NR NU NZ OM PA PE PF PG PH PK PL PM PN PR PS PT PW PY QA RE RO RS RU RW SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ \
        TC TD TF TG TH TJ TK TL TM TN TO TR TT TV TW TZ UA UG UM US UY UZ VA VC VE VG VI VN VU WF WS YE YT ZA ZM ZW";
    country.len() == 2 && CODES.split_ascii_whitespace().any(|code| code == country)
}

fn approximate_location_type() -> String {
    "approximate".to_string()
}
