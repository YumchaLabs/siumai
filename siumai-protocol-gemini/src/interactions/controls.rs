use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use siumai_core::{ContentAnnotationTarget, Error, TypedProviderAnnotation};

/// Video processing strategy for Gemini Interactions video content parts (`processing`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum InteractionVideoProcessingMode {
    /// Let the server pick static or agentic processing automatically.
    Auto,
    /// Dynamically navigate the video timeline on demand.
    Agentic,
    /// Sample video frames at a fixed rate.
    Static,
}

/// Content-part annotation selecting video `processing` for Gemini Interactions.
///
/// Attach this annotation to a video [`siumai_core::MessagePart`] with
/// `MessagePart::with_provider_annotation`. Verified on 2026-12-21.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub struct InteractionVideoProcessing {
    pub processing: InteractionVideoProcessingMode,
}

impl InteractionVideoProcessing {
    pub const fn new(processing: InteractionVideoProcessingMode) -> Self {
        Self { processing }
    }

    pub const fn auto() -> Self {
        Self::new(InteractionVideoProcessingMode::Auto)
    }

    pub const fn agentic() -> Self {
        Self::new(InteractionVideoProcessingMode::Agentic)
    }

    pub const fn fixed_rate() -> Self {
        Self::new(InteractionVideoProcessingMode::Static)
    }
}

impl TypedProviderAnnotation for InteractionVideoProcessing {
    type Target = ContentAnnotationTarget;

    const NAMESPACE: &'static str = "google";
    const API_MODE: Option<&'static str> = Some("interactions");
}

/// Service tier for the stable v1 Interactions create request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum InteractionServiceTier {
    Flex,
    Standard,
    Priority,
}

/// Search grounding type for the Interactions Google Search tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum InteractionSearchType {
    WebSearch,
    ImageSearch,
}

/// Provider-executed tools for stable v1 Interactions.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub enum InteractionHostedTool {
    GoogleSearch {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        search_types: Vec<InteractionSearchType>,
    },
    GoogleMaps {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        latitude: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        longitude: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        enable_widget: Option<bool>,
    },
    CodeExecution {},
    UrlContext {},
    FileSearch {
        file_search_store_names: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        top_k: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        metadata_filter: Option<String>,
    },
}

impl InteractionHostedTool {
    pub const fn google_search() -> Self {
        Self::GoogleSearch {
            search_types: Vec::new(),
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::GoogleSearch { .. } => "google_search",
            Self::GoogleMaps { .. } => "google_maps",
            Self::CodeExecution {} => "code_execution",
            Self::UrlContext {} => "url_context",
            Self::FileSearch { .. } => "file_search",
        }
    }
}

impl fmt::Debug for InteractionHostedTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("InteractionHostedTool")
            .field(&self.kind())
            .finish()
    }
}

/// Validate hosted-tool settings before serializing a request or retaining defaults.
pub fn validate_hosted_tools(tools: &[InteractionHostedTool]) -> Result<(), Error> {
    let mut kinds = BTreeSet::new();
    for tool in tools {
        if !kinds.insert(tool.kind()) {
            return Err(Error::invalid_input(
                "duplicate Gemini Interactions hosted tool",
            ));
        }
        match tool {
            InteractionHostedTool::GoogleSearch { search_types } => {
                let distinct = search_types.iter().take(3).collect::<BTreeSet<_>>();
                if distinct.len() != search_types.len() {
                    return Err(Error::invalid_input(
                        "duplicate Gemini Interactions Google Search type",
                    ));
                }
            }
            InteractionHostedTool::GoogleMaps {
                latitude,
                longitude,
                ..
            } => match (latitude, longitude) {
                (None, None) => {}
                (Some(lat), Some(lon))
                    if (-90.0..=90.0).contains(lat) && (-180.0..=180.0).contains(lon) => {}
                _ => {
                    return Err(Error::invalid_input(
                        "Gemini Interactions Google Maps requires a valid latitude and longitude pair",
                    ));
                }
            },
            InteractionHostedTool::FileSearch {
                file_search_store_names,
                top_k,
                metadata_filter,
            } => {
                let valid_name = |name: &String| {
                    name.len() <= 256
                        && name
                            .strip_prefix("fileSearchStores/")
                            .is_some_and(|suffix| {
                                !suffix.is_empty()
                                    && suffix.bytes().all(|byte| {
                                        byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_')
                                    })
                            })
                };
                if file_search_store_names.is_empty()
                    || file_search_store_names.len() > 32
                    || !file_search_store_names.iter().all(valid_name)
                {
                    return Err(Error::invalid_input(
                        "Gemini Interactions File Search requires bounded file search store names",
                    ));
                }
                if top_k.is_some_and(|count| count == 0 || count > i32::MAX as u32) {
                    return Err(Error::invalid_input(
                        "Gemini Interactions File Search requires a positive top_k in the signed 32-bit range",
                    ));
                }
                if metadata_filter
                    .as_ref()
                    .is_some_and(|filter| filter.len() > 4 * 1024)
                {
                    return Err(Error::invalid_input(
                        "Gemini Interactions File Search metadata filter is too large",
                    ));
                }
            }
            InteractionHostedTool::CodeExecution {} | InteractionHostedTool::UrlContext {} => {}
        }
    }
    if kinds.contains("file_search")
        && (kinds.contains("google_search") || kinds.contains("url_context"))
    {
        return Err(Error::invalid_input(
            "Gemini Interactions File Search cannot be combined with Google Search or URL Context",
        ));
    }
    Ok(())
}
