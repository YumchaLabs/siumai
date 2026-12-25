use serde::{Deserialize, Serialize};
use siumai_core::{
    ModelFamily, ProviderOptionError, ProviderOptionSelection, TypedProviderOptions,
};
use siumai_protocol_gemini::interactions::validate_hosted_tools;

pub use siumai_protocol_gemini::interactions::{
    InteractionHostedTool as GeminiInteractionsHostedTool,
    InteractionMcpServerTool as GeminiInteractionsMcpServerTool,
    InteractionSearchType as GeminiInteractionsSearchType,
    InteractionServiceTier as GeminiInteractionsServiceTier,
    InteractionVideoProcessing as GeminiInteractionsVideoProcessing,
    InteractionVideoProcessingMode as GeminiInteractionsVideoProcessingMode,
};

pub(crate) fn has_raw_language_options(
    selection: &ProviderOptionSelection<'_>,
    tools_disabled: bool,
) -> bool {
    selection.raw_override().is_some_and(|options| {
        !tools_disabled || options.value().keys().any(|field| !is_tool_option(field))
    })
}

fn is_tool_option(field: &str) -> bool {
    let name: String = field
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|character| character.to_ascii_lowercase())
        .collect();
    matches!(
        name.as_str(),
        "tools"
            | "toolchoice"
            | "toolconfig"
            | "functiondeclarations"
            | "functioncallingconfig"
            | "googlesearch"
            | "googlesearchretrieval"
            | "googlemaps"
            | "codeexecution"
            | "urlcontext"
            | "filesearch"
    )
}

/// Whether one Gemini Interactions call may be stored by the provider.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GeminiInteractionStorage {
    /// Send `store: false`; this is Siumai's privacy-preserving default.
    #[default]
    Disabled,
    /// Send `store: true` to retain the interaction for retrieval and continuation.
    Enabled,
}

/// Thinking depth accepted by stable Gemini Interactions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GeminiThinkingLevel {
    Minimal,
    Low,
    Medium,
    High,
    #[serde(rename = "xhigh")]
    XHigh,
}

impl GeminiThinkingLevel {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }
}

/// Whether Gemini should include provider thought summaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GeminiThinkingSummaries {
    Auto,
    None,
}

/// Provider-owned options for stable Gemini Interactions language calls.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GeminiInteractionsOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage: Option<GeminiInteractionStorage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_interaction_id: Option<String>,
    /// Run on the server. When storage is unset, background calls enable it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_level: Option<GeminiThinkingLevel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_summaries: Option<GeminiThinkingSummaries>,
}

impl GeminiInteractionsOptions {
    pub const fn new() -> Self {
        Self {
            storage: None,
            previous_interaction_id: None,
            background: None,
            thinking_level: None,
            thinking_summaries: None,
        }
    }

    pub const fn with_storage(mut self, storage: GeminiInteractionStorage) -> Self {
        self.storage = Some(storage);
        self
    }

    pub fn with_previous_interaction_id(mut self, interaction_id: impl Into<String>) -> Self {
        self.previous_interaction_id = Some(interaction_id.into());
        self
    }

    pub const fn with_background(mut self, background: bool) -> Self {
        self.background = Some(background);
        self
    }

    pub const fn with_thinking_level(mut self, level: GeminiThinkingLevel) -> Self {
        self.thinking_level = Some(level);
        self
    }

    pub const fn with_thinking_summaries(mut self, summaries: GeminiThinkingSummaries) -> Self {
        self.thinking_summaries = Some(summaries);
        self
    }
}

impl TypedProviderOptions for GeminiInteractionsOptions {
    const NAMESPACE: &'static str = "google";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some("interactions");

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self
            .previous_interaction_id
            .as_deref()
            .is_some_and(|value| !siumai_protocol_gemini::interactions::valid_interaction_id(value))
        {
            return Err(ProviderOptionError::Rejected {
                path: "previousInteractionId".to_string(),
                reason: "must be a non-empty, bounded interaction ID".to_string(),
            });
        }
        if self.background == Some(true) && self.storage == Some(GeminiInteractionStorage::Disabled)
        {
            return Err(ProviderOptionError::Rejected {
                path: "background".to_string(),
                reason: "requires storage to be enabled".to_string(),
            });
        }
        Ok(())
    }
}

/// Service tier and hosted tools for stable Gemini Interactions language calls.
/// Bind these controls through [`siumai_core::CallOptions::with_provider_options_for`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[non_exhaustive]
pub struct GeminiInteractionsControls {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<GeminiInteractionsServiceTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hosted_tools: Option<Vec<GeminiInteractionsHostedTool>>,
}

impl GeminiInteractionsControls {
    pub const fn new() -> Self {
        Self {
            service_tier: None,
            hosted_tools: None,
        }
    }

    pub const fn with_service_tier(mut self, tier: GeminiInteractionsServiceTier) -> Self {
        self.service_tier = Some(tier);
        self
    }

    pub fn with_hosted_tools(mut self, tools: Vec<GeminiInteractionsHostedTool>) -> Self {
        self.hosted_tools = Some(tools);
        self
    }
}

impl TypedProviderOptions for GeminiInteractionsControls {
    const NAMESPACE: &'static str = "google";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some("interactions");

    fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_interactions_tools(self.hosted_tools.as_deref().unwrap_or_default())
    }
}

pub(crate) fn validate_interactions_tools(
    tools: &[GeminiInteractionsHostedTool],
) -> Result<(), ProviderOptionError> {
    validate_hosted_tools(tools).map_err(|error| ProviderOptionError::Rejected {
        path: "hostedTools".into(),
        reason: error.to_string(),
    })
}

/// Exact aspect-ratio values accepted by the Gemini Interactions image wire schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum GeminiImageAspectRatio {
    #[serde(rename = "1:1")]
    Square,
    #[serde(rename = "1:4")]
    PortraitOneFour,
    #[serde(rename = "1:8")]
    PortraitOneEight,
    #[serde(rename = "2:3")]
    PortraitTwoThree,
    #[serde(rename = "3:2")]
    LandscapeThreeTwo,
    #[serde(rename = "3:4")]
    PortraitThreeFour,
    #[serde(rename = "4:1")]
    LandscapeFourOne,
    #[serde(rename = "4:3")]
    LandscapeFourThree,
    #[serde(rename = "4:5")]
    PortraitFourFive,
    #[serde(rename = "5:4")]
    LandscapeFiveFour,
    #[serde(rename = "8:1")]
    LandscapeEightOne,
    #[serde(rename = "9:16")]
    PortraitNineSixteen,
    #[serde(rename = "16:9")]
    LandscapeSixteenNine,
    #[serde(rename = "21:9")]
    Ultrawide,
}

impl GeminiImageAspectRatio {
    #[cfg(feature = "vertex")]
    pub(crate) const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Square => "1:1",
            Self::PortraitOneFour => "1:4",
            Self::PortraitOneEight => "1:8",
            Self::PortraitTwoThree => "2:3",
            Self::LandscapeThreeTwo => "3:2",
            Self::PortraitThreeFour => "3:4",
            Self::LandscapeFourOne => "4:1",
            Self::LandscapeFourThree => "4:3",
            Self::PortraitFourFive => "4:5",
            Self::LandscapeFiveFour => "5:4",
            Self::LandscapeEightOne => "8:1",
            Self::PortraitNineSixteen => "9:16",
            Self::LandscapeSixteenNine => "16:9",
            Self::Ultrawide => "21:9",
        }
    }
}

/// Exact output-resolution tiers accepted by the Gemini Interactions image wire schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum GeminiImageSize {
    #[serde(rename = "512")]
    Pixels512,
    #[serde(rename = "1K")]
    OneK,
    #[serde(rename = "2K")]
    TwoK,
    #[serde(rename = "4K")]
    FourK,
    #[serde(rename = "8K")]
    EightK,
}

impl GeminiImageSize {
    #[cfg(feature = "vertex")]
    pub(crate) const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Pixels512 => "512px",
            Self::OneK => "1K",
            Self::TwoK => "2K",
            Self::FourK => "4K",
            Self::EightK => "8K",
        }
    }
}

/// Provider-owned options for Gemini image generation through Interactions.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GeminiImageOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<GeminiImageAspectRatio>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_size: Option<GeminiImageSize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<siumai_protocol_gemini::interactions::ImageBackground>,
}

impl GeminiImageOptions {
    pub const fn new() -> Self {
        Self {
            aspect_ratio: None,
            image_size: None,
            background: None,
        }
    }

    pub const fn with_aspect_ratio(mut self, aspect_ratio: GeminiImageAspectRatio) -> Self {
        self.aspect_ratio = Some(aspect_ratio);
        self
    }

    pub const fn with_image_size(mut self, image_size: GeminiImageSize) -> Self {
        self.image_size = Some(image_size);
        self
    }

    pub const fn with_background(
        mut self,
        background: siumai_protocol_gemini::interactions::ImageBackground,
    ) -> Self {
        self.background = Some(background);
        self
    }
}

impl TypedProviderOptions for GeminiImageOptions {
    const NAMESPACE: &'static str = "google";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Image;
    const API_MODE: Option<&'static str> = Some("interactions");
}
