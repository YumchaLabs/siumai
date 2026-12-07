//! Typed xAI hosted tools for the Responses API.
//!
//! Hosted tools are provider-owned request semantics. They deliberately do not reuse the
//! provider-neutral function-tool contract and do not expose a raw JSON escape hatch.

use std::{collections::BTreeMap, fmt};

use http::header::{HeaderName, HeaderValue};

use serde::{Deserialize, Serialize};

/// Approximate location for localized xAI web-search results.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct XaiWebSearchLocation {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub country: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub city: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timezone: Option<String>,
}

impl fmt::Debug for XaiWebSearchLocation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("XaiWebSearchLocation(<redacted>)")
    }
}

/// xAI web-search configuration.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct XaiWebSearchTool {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_domains: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded_domains: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_image_search: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_location: Option<XaiWebSearchLocation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_image_understanding: Option<bool>,
}

impl XaiWebSearchTool {
    pub const fn new() -> Self {
        Self {
            allowed_domains: Vec::new(),
            excluded_domains: Vec::new(),
            enable_image_search: None,
            user_location: None,
            enable_image_understanding: None,
        }
    }

    pub fn with_allowed_domains<I, S>(mut self, domains: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_domains = domains.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_excluded_domains<I, S>(mut self, domains: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.excluded_domains = domains.into_iter().map(Into::into).collect();
        self
    }

    pub const fn with_image_understanding(mut self, enabled: bool) -> Self {
        self.enable_image_understanding = Some(enabled);
        self
    }

    pub fn with_user_location(mut self, location: XaiWebSearchLocation) -> Self {
        self.user_location = Some(location);
        self
    }

    pub const fn with_image_search(mut self, enabled: bool) -> Self {
        self.enable_image_search = Some(enabled);
        self
    }
}

/// xAI X-search configuration.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct XaiXSearchTool {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_x_handles: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded_x_handles: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_date: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to_date: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_image_understanding: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_video_understanding: Option<bool>,
}

impl XaiXSearchTool {
    pub const fn new() -> Self {
        Self {
            allowed_x_handles: Vec::new(),
            excluded_x_handles: Vec::new(),
            from_date: None,
            to_date: None,
            enable_image_understanding: None,
            enable_video_understanding: None,
        }
    }

    pub fn with_allowed_x_handles<I, S>(mut self, handles: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_x_handles = handles.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_excluded_x_handles<I, S>(mut self, handles: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.excluded_x_handles = handles.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_date_range(
        mut self,
        from_date: impl Into<String>,
        to_date: impl Into<String>,
    ) -> Self {
        self.from_date = Some(from_date.into());
        self.to_date = Some(to_date.into());
        self
    }

    pub const fn with_image_understanding(mut self, enabled: bool) -> Self {
        self.enable_image_understanding = Some(enabled);
        self
    }

    pub const fn with_video_understanding(mut self, enabled: bool) -> Self {
        self.enable_video_understanding = Some(enabled);
        self
    }
}

/// xAI Collections Search configuration, sent as a Responses `file_search` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct XaiFileSearchTool {
    pub vector_store_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_num_results: Option<u32>,
}

impl XaiFileSearchTool {
    pub fn new<I, S>(vector_store_ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            vector_store_ids: vector_store_ids.into_iter().map(Into::into).collect(),
            max_num_results: None,
        }
    }

    pub const fn with_max_num_results(mut self, maximum: u32) -> Self {
        self.max_num_results = Some(maximum);
        self
    }
}

/// Sensitive xAI MCP text that is redacted in diagnostics.
///
/// Serde preserves the original value for typed provider options and wire encoding.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct XaiMcpSecret(String);

impl XaiMcpSecret {
    pub fn expose_secret(&self) -> &str {
        &self.0
    }
}

impl From<String> for XaiMcpSecret {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for XaiMcpSecret {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl fmt::Debug for XaiMcpSecret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("[REDACTED]")
    }
}

/// xAI remote-MCP configuration.
///
/// `Debug` redacts MCP configuration. As with OpenAI MCP tools, Serde produces
/// an options payload containing the server URL, authorization, and headers for
/// typed provider options, so treat the serialized JSON as sensitive.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct XaiMcpTool {
    pub server_url: XaiMcpSecret,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_description: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tools: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    authorization: Option<XaiMcpSecret>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    headers: BTreeMap<String, XaiMcpSecret>,
}

impl XaiMcpTool {
    /// Configure a server. The default wire label is `mcp`.
    ///
    /// Use distinct labels when configuring multiple servers in one call.
    pub fn new(server_url: impl Into<String>) -> Self {
        Self {
            server_url: XaiMcpSecret(server_url.into()),
            server_label: None,
            server_description: None,
            allowed_tools: Vec::new(),
            authorization: None,
            headers: BTreeMap::new(),
        }
    }

    pub fn with_server_label(mut self, label: impl Into<String>) -> Self {
        self.server_label = Some(label.into());
        self
    }

    pub fn with_server_description(mut self, description: impl Into<String>) -> Self {
        self.server_description = Some(description.into());
        self
    }

    /// Set the authorization token xAI forwards to this MCP server.
    pub fn with_authorization(mut self, token: impl Into<String>) -> Self {
        self.authorization = Some(XaiMcpSecret(token.into()));
        self
    }

    /// Add a header xAI forwards to this MCP server. Header names are case-insensitive.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers
            .insert(name.into().to_ascii_lowercase(), XaiMcpSecret(value.into()));
        self
    }

    pub fn with_allowed_tools<I, S>(mut self, tools: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_tools = tools.into_iter().map(Into::into).collect();
        self
    }

    pub(crate) fn effective_server_label(&self) -> &str {
        self.server_label.as_deref().unwrap_or("mcp")
    }
}

impl fmt::Debug for XaiMcpTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("XaiMcpTool")
            .field("server_url", &"[REDACTED]")
            .field("server_label_bytes", &self.effective_server_label().len())
            .field("has_server_description", &self.server_description.is_some())
            .field("allowed_tool_count", &self.allowed_tools.len())
            .field("has_authorization", &self.authorization.is_some())
            .field("header_count", &self.headers.len())
            .finish()
    }
}

/// Restrict the action of xAI's hosted image-generation tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum XaiImageGenerationAction {
    Auto,
    Generate,
    Edit,
}

/// Provider-owned xAI hosted tool accepted by the Responses API.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub enum XaiResponsesTool {
    WebSearch {
        options: XaiWebSearchTool,
    },
    XSearch {
        options: XaiXSearchTool,
    },
    CodeExecution,
    ImageGeneration {
        #[serde(skip_serializing_if = "Option::is_none")]
        action: Option<XaiImageGenerationAction>,
    },
    ViewImage,
    ViewXVideo,
    FileSearch {
        options: XaiFileSearchTool,
    },
    Mcp {
        options: XaiMcpTool,
    },
}

impl XaiResponsesTool {
    pub const fn web_search() -> Self {
        Self::WebSearch {
            options: XaiWebSearchTool::new(),
        }
    }

    pub const fn web_search_with(options: XaiWebSearchTool) -> Self {
        Self::WebSearch { options }
    }

    pub const fn x_search() -> Self {
        Self::XSearch {
            options: XaiXSearchTool::new(),
        }
    }

    pub const fn x_search_with(options: XaiXSearchTool) -> Self {
        Self::XSearch { options }
    }

    pub const fn code_execution() -> Self {
        Self::CodeExecution
    }

    pub const fn image_generation() -> Self {
        Self::ImageGeneration { action: None }
    }

    pub const fn image_generation_with(action: XaiImageGenerationAction) -> Self {
        Self::ImageGeneration {
            action: Some(action),
        }
    }

    pub const fn view_image() -> Self {
        Self::ViewImage
    }

    pub const fn view_x_video() -> Self {
        Self::ViewXVideo
    }

    pub fn file_search<I, S>(vector_store_ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::FileSearch {
            options: XaiFileSearchTool::new(vector_store_ids),
        }
    }

    pub const fn file_search_with(options: XaiFileSearchTool) -> Self {
        Self::FileSearch { options }
    }

    pub fn mcp(server_url: impl Into<String>) -> Self {
        Self::Mcp {
            options: XaiMcpTool::new(server_url),
        }
    }

    pub const fn mcp_with(options: XaiMcpTool) -> Self {
        Self::Mcp { options }
    }

    pub(crate) fn validate(&self, index: usize) -> Result<(), String> {
        match self {
            Self::WebSearch { options } => {
                if !options.allowed_domains.is_empty() && !options.excluded_domains.is_empty() {
                    return Err(format!(
                        "native_tools[{index}] cannot combine allowed_domains and excluded_domains"
                    ));
                }
                if options.allowed_domains.len() > 5 || options.excluded_domains.len() > 5 {
                    return Err(format!(
                        "native_tools[{index}] web-search domain filters accept at most five entries"
                    ));
                }
                if options
                    .user_location
                    .as_ref()
                    .and_then(|location| location.country.as_deref())
                    .is_some_and(|code| {
                        code.len() != 2 || !code.bytes().all(|byte| byte.is_ascii_alphabetic())
                    })
                {
                    return Err(format!(
                        "native_tools[{index}].user_location.country must be a two-letter code"
                    ));
                }
            }
            Self::XSearch { options } => {
                if !options.allowed_x_handles.is_empty() && !options.excluded_x_handles.is_empty() {
                    return Err(format!(
                        "native_tools[{index}] cannot combine allowed_x_handles and excluded_x_handles"
                    ));
                }
                if options.allowed_x_handles.len() > 10 || options.excluded_x_handles.len() > 10 {
                    return Err(format!(
                        "native_tools[{index}] X-search handle filters accept at most ten entries"
                    ));
                }
                let from = parse_tool_date(options.from_date.as_deref(), index, "from_date")?;
                let to = parse_tool_date(options.to_date.as_deref(), index, "to_date")?;
                if from.zip(to).is_some_and(|(from, to)| from > to) {
                    return Err(format!(
                        "native_tools[{index}].from_date must not be later than to_date"
                    ));
                }
            }
            Self::FileSearch { options } => {
                if options.vector_store_ids.is_empty() {
                    return Err(format!(
                        "native_tools[{index}].vector_store_ids must not be empty"
                    ));
                }
                if options.max_num_results == Some(0) {
                    return Err(format!(
                        "native_tools[{index}].max_num_results must be greater than zero"
                    ));
                }
            }
            Self::Mcp { options } => {
                let server_url =
                    url::Url::parse(options.server_url.expose_secret()).map_err(|_| {
                        format!("native_tools[{index}].server_url must be an absolute HTTPS URL")
                    })?;
                if server_url.scheme() != "https"
                    || server_url.host_str().is_none()
                    || !server_url.username().is_empty()
                    || server_url.password().is_some()
                {
                    return Err(format!(
                        "native_tools[{index}].server_url must be an HTTPS URL without embedded credentials"
                    ));
                }
                if options.server_label.as_deref().is_some_and(|label| {
                    label.trim().is_empty() || label.chars().any(char::is_control)
                }) {
                    return Err(format!(
                        "native_tools[{index}].server_label must be non-empty and control-free"
                    ));
                }
                if options.authorization.as_ref().is_some_and(|secret| {
                    let value = secret.expose_secret();
                    value.trim().is_empty() || HeaderValue::from_str(value).is_err()
                }) {
                    return Err(format!(
                        "native_tools[{index}].authorization must be a non-empty HTTP header value"
                    ));
                }
                for (name, value) in &options.headers {
                    if HeaderName::from_bytes(name.as_bytes()).is_err()
                        || HeaderValue::from_str(value.expose_secret()).is_err()
                    {
                        return Err(format!(
                            "native_tools[{index}].headers contains an invalid header"
                        ));
                    }
                    if options.authorization.is_some() && name.eq_ignore_ascii_case("authorization")
                    {
                        return Err(format!(
                            "native_tools[{index}] specifies MCP authorization twice"
                        ));
                    }
                }
            }
            Self::CodeExecution
            | Self::ImageGeneration { .. }
            | Self::ViewImage
            | Self::ViewXVideo => {}
        }
        Ok(())
    }

    /// Encode the provider-native flat object expected by the xAI Responses API.
    ///
    /// The typed Rust representation keeps each tool's options nested so Serde can reject
    /// unknown fields reliably. Flattening happens only at the wire-codec boundary.
    pub(crate) fn as_value(&self) -> Result<serde_json::Value, serde_json::Error> {
        let (tool_type, options) = match self {
            Self::WebSearch { options } => ("web_search", serde_json::to_value(options)?),
            Self::XSearch { options } => ("x_search", serde_json::to_value(options)?),
            Self::CodeExecution => ("code_interpreter", serde_json::Value::Null),
            Self::ImageGeneration { action } => (
                "image_generation",
                match action {
                    Some(action) => serde_json::json!({"action": action}),
                    None => serde_json::Value::Null,
                },
            ),
            Self::ViewImage => ("view_image", serde_json::Value::Null),
            Self::ViewXVideo => ("view_x_video", serde_json::Value::Null),
            Self::FileSearch { options } => ("file_search", serde_json::to_value(options)?),
            Self::Mcp { options } => ("mcp", serde_json::to_value(options)?),
        };

        let mut object = match options {
            serde_json::Value::Null => serde_json::Map::new(),
            serde_json::Value::Object(object) => object,
            _ => {
                return Err(<serde_json::Error as serde::ser::Error>::custom(
                    "xAI hosted-tool options must serialize as an object",
                ));
            }
        };
        if let Self::Mcp { options } = self {
            object.entry("server_label".to_owned()).or_insert_with(|| {
                serde_json::Value::String(options.effective_server_label().to_owned())
            });
        }
        if let Some(location) = object
            .get_mut("user_location")
            .and_then(serde_json::Value::as_object_mut)
        {
            location.insert(
                "type".to_owned(),
                serde_json::Value::String("approximate".to_owned()),
            );
        }
        object.insert(
            "type".to_string(),
            serde_json::Value::String(tool_type.to_string()),
        );
        Ok(serde_json::Value::Object(object))
    }
}

fn parse_tool_date(
    value: Option<&str>,
    index: usize,
    field: &str,
) -> Result<Option<chrono::NaiveDate>, String> {
    value
        .map(|value| {
            chrono::NaiveDate::parse_from_str(value, "%Y-%m-%d")
                .map_err(|_| format!("native_tools[{index}].{field} must use YYYY-MM-DD format"))
        })
        .transpose()
}

pub fn web_search() -> XaiResponsesTool {
    XaiResponsesTool::web_search()
}

pub fn web_search_with(options: XaiWebSearchTool) -> XaiResponsesTool {
    XaiResponsesTool::web_search_with(options)
}

pub fn x_search() -> XaiResponsesTool {
    XaiResponsesTool::x_search()
}

pub fn x_search_with(options: XaiXSearchTool) -> XaiResponsesTool {
    XaiResponsesTool::x_search_with(options)
}

pub fn code_execution() -> XaiResponsesTool {
    XaiResponsesTool::code_execution()
}

pub fn image_generation() -> XaiResponsesTool {
    XaiResponsesTool::image_generation()
}

pub fn view_image() -> XaiResponsesTool {
    XaiResponsesTool::view_image()
}

pub fn view_x_video() -> XaiResponsesTool {
    XaiResponsesTool::view_x_video()
}

pub fn file_search<I, S>(vector_store_ids: I) -> XaiResponsesTool
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    XaiResponsesTool::file_search(vector_store_ids)
}

pub fn mcp(server_url: impl Into<String>) -> XaiResponsesTool {
    XaiResponsesTool::mcp(server_url)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosted_tools_encode_native_snake_case_shapes() {
        let tool = XaiResponsesTool::web_search_with(
            XaiWebSearchTool::new().with_allowed_domains(["example.com"]),
        );
        assert_eq!(
            tool.as_value().expect("serialize hosted tool"),
            serde_json::json!({
                "type": "web_search",
                "allowed_domains": ["example.com"]
            })
        );
    }

    #[test]
    fn code_execution_uses_xai_wire_type() {
        assert_eq!(
            XaiResponsesTool::code_execution()
                .as_value()
                .expect("serialize code execution tool"),
            serde_json::json!({"type": "code_interpreter"})
        );
    }

    #[test]
    fn mcp_debug_redacts_server_url() {
        let tool = XaiResponsesTool::mcp_with(
            XaiMcpTool::new("https://mcp.example.test/path?token=secret")
                .with_authorization("private-mcp-token")
                .with_header("X-Private-Key", "private-header-key"),
        );
        let debug = format!("{tool:?}");
        assert!(!debug.contains("token=secret"));
        assert!(!debug.contains("private-mcp-token"));
        assert!(!debug.contains("private-header-key"));
        assert!(debug.contains("[REDACTED]"));
        assert_eq!(tool.as_value().unwrap()["server_label"], "mcp");
    }
}
