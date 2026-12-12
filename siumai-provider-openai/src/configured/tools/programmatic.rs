use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::ProviderOptionError;

use super::validation::{
    MAX_ID_CHARS, MAX_TEXT_CHARS, rejected, validate_callers, validate_control_free, validate_text,
};

/// OpenAI execution paths allowed to invoke a caller-owned tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiToolCaller {
    Direct,
    Programmatic,
}

/// OpenAI namespace metadata attached to an existing caller-owned function tool.
///
/// The Responses request encoder groups functions with identical namespace metadata into one
/// provider-native `namespace` object. Function definitions remain owned by the shared `ToolSpec`
/// contract instead of being duplicated here.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiToolNamespace {
    pub name: String,
    pub description: String,
}

impl fmt::Debug for OpenAiToolNamespace {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiToolNamespace")
            .field("name_bytes", &self.name.len())
            .field("description_bytes", &self.description.len())
            .field("data", &"<redacted>")
            .finish()
    }
}

impl OpenAiToolNamespace {
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
        }
    }

    pub(crate) fn validate(&self) -> Result<(), ProviderOptionError> {
        if self.name.is_empty() {
            return Err(rejected(
                "function_tool_options.namespace.name",
                "namespace name must be non-empty",
            ));
        }
        validate_control_free(
            "function_tool_options.namespace.name",
            &self.name,
            MAX_ID_CHARS,
        )?;
        validate_control_free(
            "function_tool_options.namespace.description",
            &self.description,
            MAX_TEXT_CHARS,
        )
    }
}

/// Tool-search controls.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OpenAiToolSearchTool {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution: Option<OpenAiToolSearchExecution>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
}

/// Tool-search execution owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiToolSearchExecution {
    Server,
    Client,
}

impl OpenAiToolSearchTool {
    pub fn server() -> Self {
        Self {
            execution: Some(OpenAiToolSearchExecution::Server),
            description: None,
            parameters: None,
        }
    }

    pub fn client(description: impl Into<String>, parameters: Value) -> Self {
        Self {
            execution: Some(OpenAiToolSearchExecution::Client),
            description: Some(description.into()),
            parameters: Some(parameters),
        }
    }

    pub(super) fn validate(&self) -> Result<(), ProviderOptionError> {
        if let Some(description) = &self.description {
            validate_text("tools.description", description, MAX_TEXT_CHARS)?;
        }
        match self.execution {
            Some(OpenAiToolSearchExecution::Client) => {
                if self.description.is_none() || self.parameters.is_none() {
                    return Err(rejected(
                        "tools.tool_search",
                        "client tool search requires description and parameters",
                    ));
                }
            }
            Some(OpenAiToolSearchExecution::Server) | None => {
                if self.description.is_some() || self.parameters.is_some() {
                    return Err(rejected(
                        "tools.tool_search",
                        "description and parameters are only valid for client tool search",
                    ));
                }
            }
        }
        if let Some(parameters) = &self.parameters
            && !parameters.is_object()
        {
            return Err(rejected(
                "tools.parameters",
                "tool-search parameters must be a JSON Schema object",
            ));
        }
        Ok(())
    }
}

/// Custom caller-executed Responses tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenAiCustomTool {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<OpenAiCustomToolFormat>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_callers: Vec<OpenAiToolCaller>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defer_loading: Option<bool>,
}

impl OpenAiCustomTool {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: None,
            format: None,
            allowed_callers: Vec::new(),
            defer_loading: None,
        }
    }

    pub(super) fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_text("tools.name", &self.name, 128)?;
        if let Some(description) = &self.description {
            validate_text("tools.description", description, MAX_TEXT_CHARS)?;
        }
        if let Some(OpenAiCustomToolFormat::Grammar { definition, .. }) = &self.format {
            validate_text("tools.format.definition", definition, MAX_TEXT_CHARS)?;
        }
        validate_callers(&self.allowed_callers)?;
        Ok(())
    }
}

/// Output format for a custom tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum OpenAiCustomToolFormat {
    Text,
    Grammar {
        syntax: OpenAiGrammarSyntax,
        definition: String,
    },
}

/// Grammar syntax accepted by a custom tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiGrammarSyntax {
    Regex,
    Lark,
}
