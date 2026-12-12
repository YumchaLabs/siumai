//! Typed provider-native tools for the OpenAI Responses API.
//!
//! The shared language contract intentionally models caller-executed function tools only.
//! This module owns OpenAI-hosted tools and keeps an explicit bounded escape hatch for new
//! provider fields that have not yet earned a stable Rust type.

use std::fmt;

use serde::de::Error as DeError;
use serde::ser::Error as SerError;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use siumai_core::ProviderOptionError;

mod application;
mod containers;
mod file_search;
mod image_generation;
mod mcp;
mod media;
mod programmatic;
#[cfg(test)]
mod tests;
mod validation;
mod web_search;

pub use application::{
    OpenAiApplyPatchTool, OpenAiComputerEnvironment, OpenAiComputerUsePreviewTool,
    OpenAiInlineSkillSource, OpenAiLocalShellSkill, OpenAiShellEnvironment, OpenAiShellSkill,
    OpenAiShellTool,
};
pub use containers::{
    OpenAiCodeInterpreterAutoContainer, OpenAiCodeInterpreterContainer, OpenAiCodeInterpreterTool,
    OpenAiContainerMemoryLimit, OpenAiContainerNetworkPolicy, OpenAiDomainSecret,
};
pub use file_search::{
    OpenAiFileSearchFilter, OpenAiFileSearchFilterList, OpenAiFileSearchFilterScalar,
    OpenAiFileSearchHybridSearch, OpenAiFileSearchRankingOptions, OpenAiFileSearchTool,
};
pub use image_generation::{
    OpenAiImageAction, OpenAiImageBackground, OpenAiImageComplexity, OpenAiImageGenerationTool,
    OpenAiImageInputFidelity, OpenAiImageInputMask, OpenAiImageModeration, OpenAiImageOutputFormat,
    OpenAiImageQuality, OpenAiImageSize, OpenAiImageSvgOptions, OpenAiImageSvgReasoning,
};
pub(crate) use image_generation::{
    validate_hosted_image_format, validate_image_background, validate_image_gif_controls,
};
pub use mcp::{
    OpenAiMcpAllowedTools, OpenAiMcpApproval, OpenAiMcpApprovalFilter, OpenAiMcpEndpoint,
    OpenAiMcpTool,
};
pub use media::{OpenAiVideoReadExecution, OpenAiVideoReadTool};
pub(crate) use media::{enabled_multi_agent, has_video_input, tool_type, validate_video_request};
pub use programmatic::{
    OpenAiCustomTool, OpenAiCustomToolFormat, OpenAiGrammarSyntax, OpenAiToolCaller,
    OpenAiToolNamespace, OpenAiToolSearchExecution, OpenAiToolSearchTool,
};
pub use web_search::{
    OpenAiApproximateLocation, OpenAiWebSearchContentType, OpenAiWebSearchContextSize,
    OpenAiWebSearchFilters, OpenAiWebSearchImageSettings, OpenAiWebSearchPreviewTool,
    OpenAiWebSearchPreviewVersion, OpenAiWebSearchReturnTokenBudget, OpenAiWebSearchTool,
};

use validation::{rejected, validate_text};
use web_search::OpenAiWebSearchPreviewToolWire;

pub(crate) const MAX_RAW_TOOL_BYTES: usize = 1024 * 1024;
pub(crate) const CLOCK_TYPE: &str = "clock";

/// A provider-native OpenAI Responses tool.
///
/// The enum is deliberately non-exhaustive. New OpenAI tool kinds can be used immediately
/// through [`OpenAiRawTool`] and can later become typed variants without changing the shared
/// `LanguageModel` contract.
#[non_exhaustive]
#[derive(Clone, PartialEq)]
pub enum OpenAiResponsesTool {
    WebSearch(OpenAiWebSearchTool),
    WebSearch20250826(OpenAiWebSearchTool),
    WebSearchPreview(OpenAiWebSearchPreviewTool),
    FileSearch(OpenAiFileSearchTool),
    CodeInterpreter(OpenAiCodeInterpreterTool),
    Computer,
    ComputerUsePreview(OpenAiComputerUsePreviewTool),
    Mcp(OpenAiMcpTool),
    ImageGeneration(OpenAiImageGenerationTool),
    LocalShell,
    Shell(OpenAiShellTool),
    ApplyPatch(OpenAiApplyPatchTool),
    VideoRead(OpenAiVideoReadTool),
    /// Hosted UTC time lookup for Responses.
    Clock,
    ToolSearch(OpenAiToolSearchTool),
    ProgrammaticToolCalling,
    Custom(OpenAiCustomTool),
    /// An unknown or intentionally provider-specific tool object.
    Raw(OpenAiRawTool),
}

impl fmt::Debug for OpenAiResponsesTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WebSearch(value) => formatter.debug_tuple("WebSearch").field(value).finish(),
            Self::WebSearch20250826(value) => formatter
                .debug_tuple("WebSearch20250826")
                .field(value)
                .finish(),
            Self::WebSearchPreview(value) => formatter
                .debug_tuple("WebSearchPreview")
                .field(value)
                .finish(),
            Self::FileSearch(value) => formatter.debug_tuple("FileSearch").field(value).finish(),
            Self::CodeInterpreter(value) => formatter
                .debug_tuple("CodeInterpreter")
                .field(value)
                .finish(),
            Self::Computer => formatter.write_str("Computer"),
            Self::ComputerUsePreview(value) => formatter
                .debug_tuple("ComputerUsePreview")
                .field(value)
                .finish(),
            Self::Mcp(value) => formatter.debug_tuple("Mcp").field(value).finish(),
            Self::ImageGeneration(value) => formatter
                .debug_tuple("ImageGeneration")
                .field(value)
                .finish(),
            Self::LocalShell => formatter.write_str("LocalShell"),
            Self::Shell(value) => formatter.debug_tuple("Shell").field(value).finish(),
            Self::ApplyPatch(value) => formatter.debug_tuple("ApplyPatch").field(value).finish(),
            Self::VideoRead(value) => formatter.debug_tuple("VideoRead").field(value).finish(),
            Self::Clock => formatter.write_str("Clock"),
            Self::ToolSearch(value) => formatter.debug_tuple("ToolSearch").field(value).finish(),
            Self::ProgrammaticToolCalling => formatter.write_str("ProgrammaticToolCalling"),
            Self::Custom(value) => formatter.debug_tuple("Custom").field(value).finish(),
            Self::Raw(value) => formatter.debug_tuple("Raw").field(value).finish(),
        }
    }
}

impl OpenAiResponsesTool {
    /// Construct the default web-search tool.
    pub fn web_search() -> Self {
        Self::WebSearch(OpenAiWebSearchTool::default())
    }

    /// Construct the `web_search_2025_08_26` hosted tool.
    pub fn web_search_2025_08_26() -> Self {
        Self::WebSearch20250826(OpenAiWebSearchTool::default())
    }

    /// Construct the unversioned preview web-search tool.
    pub fn web_search_preview() -> Self {
        Self::WebSearchPreview(OpenAiWebSearchPreviewTool::default())
    }

    /// Construct the `web_search_preview_2025_03_11` tool.
    pub fn web_search_preview_2025_03_11() -> Self {
        Self::WebSearchPreview(OpenAiWebSearchPreviewTool::versioned_2025_03_11())
    }

    /// Construct the default file-search tool.
    pub fn file_search(vector_store_ids: Vec<String>) -> Self {
        Self::FileSearch(OpenAiFileSearchTool::new(vector_store_ids))
    }

    /// Construct the default code-interpreter tool.
    pub fn code_interpreter() -> Self {
        Self::CodeInterpreter(OpenAiCodeInterpreterTool::default())
    }

    /// Construct the preview computer-use tool with an explicit display configuration.
    pub fn computer_use_preview(
        display_width: u32,
        display_height: u32,
        environment: OpenAiComputerEnvironment,
    ) -> Self {
        Self::ComputerUsePreview(OpenAiComputerUsePreviewTool::new(
            display_width,
            display_height,
            environment,
        ))
    }

    /// Construct the default apply-patch tool.
    pub fn apply_patch() -> Self {
        Self::ApplyPatch(OpenAiApplyPatchTool::default())
    }

    /// Configure video understanding with OpenAI-hosted or caller-executed reads.
    pub const fn video_read(execution: OpenAiVideoReadExecution) -> Self {
        Self::VideoRead(OpenAiVideoReadTool::new(execution))
    }

    /// Construct the hosted clock tool.
    pub const fn clock() -> Self {
        Self::Clock
    }

    /// Construct an MCP tool from a validated builder shape.
    pub fn mcp(tool: OpenAiMcpTool) -> Self {
        Self::Mcp(tool)
    }

    /// Construct the default image-generation tool.
    pub fn image_generation() -> Self {
        Self::ImageGeneration(OpenAiImageGenerationTool::default())
    }

    /// Construct the provider-native local-shell tool.
    pub const fn local_shell() -> Self {
        Self::LocalShell
    }

    /// Construct the default tool-search tool.
    pub fn tool_search() -> Self {
        Self::ToolSearch(OpenAiToolSearchTool::default())
    }

    /// Construct the Responses programmatic tool-calling tool.
    pub const fn programmatic_tool_calling() -> Self {
        Self::ProgrammaticToolCalling
    }

    /// Construct an OpenAI custom tool.
    pub fn custom(name: impl Into<String>) -> Self {
        Self::Custom(OpenAiCustomTool::new(name))
    }

    /// Construct a current or future tool from its complete JSON object.
    ///
    /// This escape hatch also preserves newly added fields on a known tool kind
    /// before the typed variant adopts them.
    pub fn raw(value: Value) -> Result<Self, ProviderOptionError> {
        Ok(Self::Raw(OpenAiRawTool::new(value)?))
    }

    pub(crate) fn validate(&self) -> Result<(), ProviderOptionError> {
        match self {
            Self::WebSearch(value) | Self::WebSearch20250826(value) => value.validate(),
            Self::WebSearchPreview(value) => value.validate(),
            Self::FileSearch(value) => value.validate(),
            Self::CodeInterpreter(value) => value.validate(),
            Self::Computer
            | Self::LocalShell
            | Self::ProgrammaticToolCalling
            | Self::Clock
            | Self::VideoRead(_) => Ok(()),
            Self::ComputerUsePreview(_) => Ok(()),
            Self::ApplyPatch(value) => value.validate(),
            Self::Mcp(value) => value.validate(),
            Self::ImageGeneration(value) => value.validate(),
            Self::Shell(value) => value.validate(),
            Self::ToolSearch(value) => value.validate(),
            Self::Custom(value) => value.validate(),
            Self::Raw(value) => value.validate(),
        }
    }

    pub(crate) fn into_value(self) -> Result<Value, ProviderOptionError> {
        self.validate()?;
        let value = serde_json::to_value(self)
            .map_err(|error| ProviderOptionError::Serialization(error.to_string()))?;
        let encoded_bytes = serde_json::to_vec(&value)
            .map_err(|error| ProviderOptionError::Serialization(error.to_string()))?
            .len();
        if encoded_bytes > MAX_RAW_TOOL_BYTES {
            return Err(rejected(
                "tools",
                "OpenAI Responses tools must not exceed 1 MiB when encoded",
            ));
        }
        Ok(value)
    }
}

impl From<OpenAiWebSearchTool> for OpenAiResponsesTool {
    fn from(value: OpenAiWebSearchTool) -> Self {
        Self::WebSearch(value)
    }
}

impl From<OpenAiWebSearchPreviewTool> for OpenAiResponsesTool {
    fn from(value: OpenAiWebSearchPreviewTool) -> Self {
        Self::WebSearchPreview(value)
    }
}

impl From<OpenAiFileSearchTool> for OpenAiResponsesTool {
    fn from(value: OpenAiFileSearchTool) -> Self {
        Self::FileSearch(value)
    }
}

impl From<OpenAiCodeInterpreterTool> for OpenAiResponsesTool {
    fn from(value: OpenAiCodeInterpreterTool) -> Self {
        Self::CodeInterpreter(value)
    }
}

impl From<OpenAiComputerUsePreviewTool> for OpenAiResponsesTool {
    fn from(value: OpenAiComputerUsePreviewTool) -> Self {
        Self::ComputerUsePreview(value)
    }
}

impl From<OpenAiMcpTool> for OpenAiResponsesTool {
    fn from(value: OpenAiMcpTool) -> Self {
        Self::Mcp(value)
    }
}

impl From<OpenAiImageGenerationTool> for OpenAiResponsesTool {
    fn from(value: OpenAiImageGenerationTool) -> Self {
        Self::ImageGeneration(value)
    }
}

impl From<OpenAiApplyPatchTool> for OpenAiResponsesTool {
    fn from(value: OpenAiApplyPatchTool) -> Self {
        Self::ApplyPatch(value)
    }
}

impl From<OpenAiVideoReadTool> for OpenAiResponsesTool {
    fn from(value: OpenAiVideoReadTool) -> Self {
        Self::VideoRead(value)
    }
}

impl From<OpenAiShellTool> for OpenAiResponsesTool {
    fn from(value: OpenAiShellTool) -> Self {
        Self::Shell(value)
    }
}

impl From<OpenAiToolSearchTool> for OpenAiResponsesTool {
    fn from(value: OpenAiToolSearchTool) -> Self {
        Self::ToolSearch(value)
    }
}

impl From<OpenAiCustomTool> for OpenAiResponsesTool {
    fn from(value: OpenAiCustomTool) -> Self {
        Self::Custom(value)
    }
}

impl Serialize for OpenAiResponsesTool {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let value = match self {
            Self::WebSearch(tool) => tagged("web_search", tool),
            Self::WebSearch20250826(tool) => tagged("web_search_2025_08_26", tool),
            Self::WebSearchPreview(tool) => tagged(tool.version().as_str(), tool),
            Self::FileSearch(tool) => tagged("file_search", tool),
            Self::CodeInterpreter(tool) => tagged("code_interpreter", tool),
            Self::Computer => Ok(unit_tagged("computer")),
            Self::ComputerUsePreview(tool) => tagged("computer_use_preview", tool),
            Self::Mcp(tool) => tagged("mcp", tool),
            Self::ImageGeneration(tool) => tagged("image_generation", tool),
            Self::LocalShell => Ok(unit_tagged("local_shell")),
            Self::Shell(tool) => tagged("shell", tool),
            Self::ApplyPatch(tool) => tagged("apply_patch", tool),
            Self::VideoRead(tool) => tagged("video_read", tool),
            Self::Clock => Ok(unit_tagged(CLOCK_TYPE)),
            Self::ToolSearch(tool) => tagged("tool_search", tool),
            Self::ProgrammaticToolCalling => Ok(unit_tagged("programmatic_tool_calling")),
            Self::Custom(tool) => tagged("custom", tool),
            Self::Raw(tool) => Ok(tool.value.clone()),
        }
        .map_err(S::Error::custom)?;
        value.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for OpenAiResponsesTool {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| D::Error::custom("OpenAI Responses tool requires a string type"))?;
        let decoded = match kind {
            "web_search" => {
                decode_known_or_raw(value, |value| Ok(Self::WebSearch(decode_tagged(value)?)))?
            }
            "web_search_2025_08_26" => decode_known_or_raw(value, |value| {
                Ok(Self::WebSearch20250826(decode_tagged(value)?))
            })?,
            "web_search_preview" => decode_known_or_raw(value, |value| {
                Ok(Self::WebSearchPreview(
                    decode_tagged::<OpenAiWebSearchPreviewToolWire, D::Error>(value)?
                        .into_tool(OpenAiWebSearchPreviewVersion::Unversioned),
                ))
            })?,
            "web_search_preview_2025_03_11" => decode_known_or_raw(value, |value| {
                Ok(Self::WebSearchPreview(
                    decode_tagged::<OpenAiWebSearchPreviewToolWire, D::Error>(value)?
                        .into_tool(OpenAiWebSearchPreviewVersion::V20250311),
                ))
            })?,
            "file_search" => {
                decode_known_or_raw(value, |value| Ok(Self::FileSearch(decode_tagged(value)?)))?
            }
            "code_interpreter" => decode_known_or_raw(value, |value| {
                Ok(Self::CodeInterpreter(decode_tagged(value)?))
            })?,
            "computer" => decode_known_or_raw(value, |value| {
                decode_unit::<D::Error>(&value)?;
                Ok(Self::Computer)
            })?,
            "computer_use_preview" => decode_known_or_raw(value, |value| {
                Ok(Self::ComputerUsePreview(decode_tagged(value)?))
            })?,
            "mcp" => decode_known_or_raw(value, |value| Ok(Self::Mcp(decode_tagged(value)?)))?,
            "image_generation" => decode_known_or_raw(value, |value| {
                Ok(Self::ImageGeneration(decode_tagged(value)?))
            })?,
            "local_shell" => decode_known_or_raw(value, |value| {
                decode_unit::<D::Error>(&value)?;
                Ok(Self::LocalShell)
            })?,
            "shell" => decode_known_or_raw(value, |value| Ok(Self::Shell(decode_tagged(value)?)))?,
            "apply_patch" => {
                decode_known_or_raw(value, |value| Ok(Self::ApplyPatch(decode_tagged(value)?)))?
            }
            "video_read" => {
                decode_known_or_raw(value, |value| Ok(Self::VideoRead(decode_tagged(value)?)))?
            }
            CLOCK_TYPE => decode_known_or_raw(value, |_| Ok(Self::Clock))?,
            "tool_search" => {
                decode_known_or_raw(value, |value| Ok(Self::ToolSearch(decode_tagged(value)?)))?
            }
            "programmatic_tool_calling" => decode_known_or_raw(value, |value| {
                decode_unit::<D::Error>(&value)?;
                Ok(Self::ProgrammaticToolCalling)
            })?,
            "custom" => {
                decode_known_or_raw(value, |value| Ok(Self::Custom(decode_tagged(value)?)))?
            }
            _ => Self::Raw(OpenAiRawTool::from_value(value).map_err(D::Error::custom)?),
        };
        decoded.validate().map_err(D::Error::custom)?;
        Ok(decoded)
    }
}

/// A bounded raw OpenAI tool escape hatch.
#[derive(Clone, PartialEq)]
pub struct OpenAiRawTool {
    value: Value,
    encoded_bytes: usize,
}

impl fmt::Debug for OpenAiRawTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiRawTool")
            .field("type", &self.value.get("type").and_then(Value::as_str))
            .field("encoded_bytes", &self.encoded_bytes)
            .field("value", &"<redacted>")
            .finish()
    }
}

impl Serialize for OpenAiRawTool {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.value.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for OpenAiRawTool {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::from_value(Value::deserialize(deserializer)?).map_err(D::Error::custom)
    }
}

impl OpenAiRawTool {
    pub fn new(value: Value) -> Result<Self, ProviderOptionError> {
        Self::from_value(value)
    }

    pub fn as_value(&self) -> &Value {
        &self.value
    }

    pub fn encoded_bytes(&self) -> usize {
        self.encoded_bytes
    }

    fn from_value(value: Value) -> Result<Self, ProviderOptionError> {
        let Some(object) = value.as_object() else {
            return Err(rejected(
                "tools",
                "OpenAI Responses tools must be JSON objects",
            ));
        };
        let Some(kind) = object.get("type").and_then(Value::as_str) else {
            return Err(rejected(
                "tools.type",
                "OpenAI Responses tools require a string type",
            ));
        };
        validate_text("tools.type", kind, 128)?;
        let encoded_bytes = serde_json::to_vec(&value)
            .map_err(|error| ProviderOptionError::Serialization(error.to_string()))?
            .len();
        if encoded_bytes > MAX_RAW_TOOL_BYTES {
            return Err(rejected(
                "tools",
                "raw OpenAI Responses tools must not exceed 1 MiB when encoded",
            ));
        }
        Ok(Self {
            value,
            encoded_bytes,
        })
    }

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self.encoded_bytes > MAX_RAW_TOOL_BYTES {
            return Err(rejected("tools", "raw OpenAI Responses tool exceeds 1 MiB"));
        }
        Ok(())
    }
}

fn tagged<T: Serialize>(kind: &str, value: &T) -> Result<Value, serde_json::Error> {
    let mut object = match serde_json::to_value(value)? {
        Value::Object(object) => object,
        _ => {
            return Err(serde_json::Error::io(std::io::Error::other(
                "OpenAI tool options must serialize as objects",
            )));
        }
    };
    object.insert("type".to_string(), Value::String(kind.to_string()));
    Ok(Value::Object(object))
}

fn unit_tagged(kind: &str) -> Value {
    let mut object = Map::new();
    object.insert("type".to_string(), Value::String(kind.to_string()));
    Value::Object(object)
}

fn decode_tagged<T: for<'de> Deserialize<'de>, D: DeError>(mut value: Value) -> Result<T, D> {
    let object = value
        .as_object_mut()
        .ok_or_else(|| D::custom("OpenAI tool must be a JSON object"))?;
    object.remove("type");
    serde_json::from_value(value).map_err(D::custom)
}

fn decode_known_or_raw<E: DeError>(
    value: Value,
    decode: impl Fn(Value) -> Result<OpenAiResponsesTool, E>,
) -> Result<OpenAiResponsesTool, E> {
    let known = decode(value.clone())?;
    known.validate().map_err(E::custom)?;
    let known_wire = serde_json::to_value(&known).map_err(E::custom)?;
    if known_wire == value {
        Ok(known)
    } else {
        OpenAiResponsesTool::raw(value).map_err(E::custom)
    }
}

fn decode_unit<E: DeError>(value: &Value) -> Result<(), E> {
    if value.as_object().is_some() {
        Ok(())
    } else {
        Err(E::custom("unit OpenAI tool must be a JSON object"))
    }
}
