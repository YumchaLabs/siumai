use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use siumai_core::{ContentAnnotationTarget, Error, TypedProviderAnnotation};

/// Provider-hosted tools in the Generate Content `tools` array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
#[non_exhaustive]
pub enum GenerateContentHostedTool {
    GoogleSearch(GenerateContentGoogleSearchConfig),
    CodeExecution {},
    UrlContext {},
    GoogleMaps {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        enable_widget: Option<bool>,
    },
}

impl GenerateContentHostedTool {
    /// Enable Google Search with the API's default settings.
    pub const fn google_search() -> Self {
        Self::GoogleSearch(GenerateContentGoogleSearchConfig::Default {})
    }
}

/// Google Search configuration for Generate Content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged, rename_all_fields = "camelCase", deny_unknown_fields)]
#[non_exhaustive]
pub enum GenerateContentGoogleSearchConfig {
    /// Select Google Search types supported by the target Gemini model.
    SearchTypes {
        search_types: GenerateContentSearchTypes,
    },
    /// Filter risky links by confidence on Vertex Gemini.
    BlockingConfidence {
        blocking_confidence: GenerateContentPhishBlockThreshold,
    },
    Default {},
}

/// Google Search result types supported by the Gemini Developer API and Vertex v1.
/// See the [Vertex REST example](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/grounding/grounding-with-google-search), verified on 2026-12-06.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(into = "SearchTypesWire", try_from = "SearchTypesWire")]
#[non_exhaustive]
pub enum GenerateContentSearchTypes {
    Web,
    Image,
    WebAndImage,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SearchTypesWire {
    #[serde(skip_serializing_if = "Option::is_none")]
    web_search: Option<EmptySearchType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    image_search: Option<EmptySearchType>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptySearchType {}

impl From<GenerateContentSearchTypes> for SearchTypesWire {
    fn from(types: GenerateContentSearchTypes) -> Self {
        use GenerateContentSearchTypes::{Image, Web, WebAndImage};
        Self {
            web_search: matches!(types, Web | WebAndImage).then_some(EmptySearchType {}),
            image_search: matches!(types, Image | WebAndImage).then_some(EmptySearchType {}),
        }
    }
}

impl TryFrom<SearchTypesWire> for GenerateContentSearchTypes {
    type Error = &'static str;

    fn try_from(wire: SearchTypesWire) -> Result<Self, Self::Error> {
        match (wire.web_search.is_some(), wire.image_search.is_some()) {
            (true, false) => Ok(Self::Web),
            (false, true) => Ok(Self::Image),
            (true, true) => Ok(Self::WebAndImage),
            (false, false) => Err("Google Search requires at least one search type"),
        }
    }
}

/// Minimum confidence at which Vertex Google Search blocks a risky link.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[non_exhaustive]
pub enum GenerateContentPhishBlockThreshold {
    BlockLowAndAbove,
    BlockMediumAndAbove,
    BlockHighAndAbove,
    BlockHigherAndAbove,
    BlockVeryHighAndAbove,
    BlockOnlyExtremelyHigh,
}

/// Gemini content categories with configurable safety thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum GenerateContentHarmCategory {
    #[serde(rename = "HARM_CATEGORY_HATE_SPEECH")]
    HateSpeech,
    #[serde(rename = "HARM_CATEGORY_HARASSMENT")]
    Harassment,
    #[serde(rename = "HARM_CATEGORY_SEXUALLY_EXPLICIT")]
    SexuallyExplicit,
    #[serde(rename = "HARM_CATEGORY_DANGEROUS_CONTENT")]
    DangerousContent,
    #[serde(rename = "HARM_CATEGORY_CIVIC_INTEGRITY")]
    CivicIntegrity,
    #[serde(rename = "HARM_CATEGORY_JAILBREAK")]
    Jailbreak,
}

/// Gemini blocking thresholds for one harm category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[non_exhaustive]
pub enum GenerateContentHarmBlockThreshold {
    BlockNone,
    BlockOnlyHigh,
    BlockMediumAndAbove,
    BlockLowAndAbove,
    Off,
}

/// How Vertex scores content against a harm-blocking threshold.
/// See [Vertex v1 SafetySetting](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rest/v1/SafetySetting), verified on 2026-12-06.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[non_exhaustive]
pub enum GenerateContentHarmBlockMethod {
    Probability,
    Severity,
}

/// One Generate Content `safetySettings` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerateContentSafetySetting {
    pub category: GenerateContentHarmCategory,
    pub threshold: GenerateContentHarmBlockThreshold,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<GenerateContentHarmBlockMethod>,
}

impl GenerateContentSafetySetting {
    pub const fn new(
        category: GenerateContentHarmCategory,
        threshold: GenerateContentHarmBlockThreshold,
    ) -> Self {
        Self {
            category,
            threshold,
            method: None,
        }
    }

    /// Select a Vertex safety scoring method.
    pub const fn with_method(mut self, method: GenerateContentHarmBlockMethod) -> Self {
        self.method = Some(method);
        self
    }
}

/// Request-wide media tokenization resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum GenerateContentMediaResolution {
    #[serde(rename = "MEDIA_RESOLUTION_LOW")]
    Low,
    #[serde(rename = "MEDIA_RESOLUTION_MEDIUM")]
    Medium,
    #[serde(rename = "MEDIA_RESOLUTION_HIGH")]
    High,
}

/// Request-level context caching mode for Generate Content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum GenerateContentCacheControlMode {
    #[serde(rename = "OFF")]
    Off,
}

/// Request-level context caching control for Generate Content (`cacheControl`).
///
/// Verified on 2026-12-21 against the Gemini API and Vertex AI Generate Content
/// request contracts. Setting [`Self::off`] opts the request out of implicit
/// context cache writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[non_exhaustive]
pub struct GenerateContentCacheControl {
    pub mode: GenerateContentCacheControlMode,
}

impl GenerateContentCacheControl {
    /// Disable implicit context cache writes for this request (`{"mode": "OFF"}`).
    pub const fn off() -> Self {
        Self {
            mode: GenerateContentCacheControlMode::Off,
        }
    }
}

/// Video processing strategy for Generate Content file parts (`mediaProcessing`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[non_exhaustive]
pub enum GenerateContentMediaProcessingMode {
    /// Let the server choose between static and agentic processing based on the video.
    Auto,
    /// Dynamically navigate the video timeline on demand.
    Agentic,
    /// Sample video frames at a fixed rate.
    Static,
}

/// Content-part annotation selecting video `mediaProcessing` for Generate Content.
///
/// Attach this annotation to a video [`siumai_core::MessagePart`] with
/// `MessagePart::with_provider_annotation`. Verified on 2026-12-21.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[non_exhaustive]
pub struct GenerateContentMediaProcessing {
    pub media_processing: GenerateContentMediaProcessingMode,
}

impl GenerateContentMediaProcessing {
    pub const fn new(media_processing: GenerateContentMediaProcessingMode) -> Self {
        Self { media_processing }
    }

    pub const fn auto() -> Self {
        Self::new(GenerateContentMediaProcessingMode::Auto)
    }

    pub const fn agentic() -> Self {
        Self::new(GenerateContentMediaProcessingMode::Agentic)
    }

    pub const fn fixed_rate() -> Self {
        Self::new(GenerateContentMediaProcessingMode::Static)
    }
}

impl TypedProviderAnnotation for GenerateContentMediaProcessing {
    type Target = ContentAnnotationTarget;

    const NAMESPACE: &'static str = "google";
    const API_MODE: Option<&'static str> = Some("generate-content");
}

/// Check that each hosted tool is configured at most once per request.
pub fn validate_hosted_tools(tools: &[GenerateContentHostedTool]) -> Result<(), Error> {
    let mut kinds = HashSet::new();
    if tools
        .iter()
        .any(|tool| !kinds.insert(std::mem::discriminant(tool)))
    {
        return Err(Error::invalid_input(
            "Gemini hosted tools must have distinct kinds",
        ));
    }
    Ok(())
}

/// Check that each harm category is configured at most once per request.
pub fn validate_safety_settings(settings: &[GenerateContentSafetySetting]) -> Result<(), Error> {
    let mut categories = HashSet::new();
    if settings
        .iter()
        .any(|setting| !categories.insert(setting.category))
    {
        return Err(Error::invalid_input(
            "Gemini safety settings must have distinct categories",
        ));
    }
    Ok(())
}

/// Check a Gemini Developer API cache reference.
pub fn valid_developer_cached_content_name(name: &str) -> bool {
    name.strip_prefix("cachedContents/")
        .is_some_and(valid_cache_id)
}

/// Check a Vertex cache reference with a Cloud project ID or project number.
pub fn valid_vertex_cached_content_name(name: &str) -> bool {
    let mut segments = name.split('/');
    matches!(
        (segments.next(), segments.next(), segments.next(), segments.next(), segments.next(), segments.next(), segments.next()),
        (Some("projects"), Some(project), Some("locations"), Some(location), Some("cachedContents"), Some(id), None)
            if valid_project(project) && valid_location(location) && valid_cache_id(id)
    )
}

fn valid_cache_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 256
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn valid_project(project: &str) -> bool {
    let bytes = project.as_bytes();
    if (1..=20).contains(&bytes.len()) && bytes[0] != b'0' && bytes.iter().all(u8::is_ascii_digit) {
        return true;
    }
    (6..=30).contains(&bytes.len()) && valid_location(project)
}

fn valid_location(location: &str) -> bool {
    let bytes = location.as_bytes();
    bytes.len() <= 52
        && bytes.first().is_some_and(u8::is_ascii_lowercase)
        && bytes.last().is_some_and(u8::is_ascii_alphanumeric)
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'-')
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn google_search_encodes_platform_specific_configuration() {
        use GenerateContentGoogleSearchConfig::{BlockingConfidence, SearchTypes};
        use GenerateContentHostedTool::GoogleSearch;
        use GenerateContentSearchTypes::{Image, Web, WebAndImage};

        for (tool, wire) in [
            (
                GenerateContentHostedTool::google_search(),
                json!({"googleSearch": {}}),
            ),
            (
                GoogleSearch(SearchTypes { search_types: Web }),
                json!({"googleSearch": {"searchTypes": {"webSearch": {}}}}),
            ),
            (
                GoogleSearch(SearchTypes {
                    search_types: Image,
                }),
                json!({"googleSearch": {"searchTypes": {"imageSearch": {}}}}),
            ),
            (
                GoogleSearch(SearchTypes {
                    search_types: WebAndImage,
                }),
                json!({"googleSearch": {"searchTypes": {"webSearch": {}, "imageSearch": {}}}}),
            ),
            (
                GoogleSearch(BlockingConfidence {
                    blocking_confidence: GenerateContentPhishBlockThreshold::BlockHighAndAbove,
                }),
                json!({"googleSearch": {"blockingConfidence": "BLOCK_HIGH_AND_ABOVE"}}),
            ),
        ] {
            assert_eq!(json!(tool), wire);
            assert_eq!(
                serde_json::from_value::<GenerateContentHostedTool>(wire).unwrap(),
                tool
            );
        }
        for invalid in [
            json!({"googleSearch": {"searchTypes": {}}}),
            json!({"googleSearch": {"searchTypes": {"webSearch": true}}}),
            json!({"googleSearch": {"searchTypes": {"imageSearch": {}}, "blockingConfidence": "BLOCK_HIGH_AND_ABOVE"}}),
            json!({"googleSearch": {"dynamicRetrievalConfig": {}}}),
        ] {
            assert!(serde_json::from_value::<GenerateContentHostedTool>(invalid).is_err());
        }
    }
}
