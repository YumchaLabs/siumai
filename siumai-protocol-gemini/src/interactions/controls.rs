use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use secrecy::{ExposeSecret, SecretString};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use siumai_core::{ContentAnnotationTarget, Error, TypedProviderAnnotation};
use url::Url;

const MAX_MCP_SERVERS: usize = 20;
const MAX_MCP_NAME_BYTES: usize = 128;
const MAX_MCP_URL_BYTES: usize = 2048;
const MAX_MCP_HEADERS: usize = 32;
const MAX_MCP_HEADER_NAME_BYTES: usize = 128;
const MAX_MCP_HEADER_VALUE_BYTES: usize = 8 * 1024;
const MAX_MCP_ALLOWED_TOOLS: usize = 256;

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

/// Remote MCP server tool configuration for Gemini Interactions (`type = "mcp_server"`).
#[derive(Clone)]
pub struct InteractionMcpServerTool {
    name: String,
    url: String,
    headers: BTreeMap<String, SecretString>,
    allowed_tools: Vec<String>,
}

impl InteractionMcpServerTool {
    pub fn new(name: impl Into<String>, url: impl Into<String>) -> Result<Self, Error> {
        let value = Self {
            name: name.into(),
            url: url.into(),
            headers: BTreeMap::new(),
            allowed_tools: Vec::new(),
        };
        value.validate()?;
        Ok(value)
    }

    pub fn with_header(
        mut self,
        name: impl Into<String>,
        value: impl Into<SecretString>,
    ) -> Result<Self, Error> {
        self.headers.insert(name.into(), value.into());
        self.validate()?;
        Ok(self)
    }

    pub fn with_headers(
        mut self,
        headers: impl IntoIterator<Item = (impl Into<String>, impl Into<SecretString>)>,
    ) -> Result<Self, Error> {
        for (name, value) in headers {
            self.headers.insert(name.into(), value.into());
        }
        self.validate()?;
        Ok(self)
    }

    pub fn with_allowed_tools(
        mut self,
        tools: impl IntoIterator<Item = impl Into<String>>,
    ) -> Result<Self, Error> {
        self.allowed_tools = tools.into_iter().map(Into::into).collect();
        self.validate()?;
        Ok(self)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn allowed_tools(&self) -> &[String] {
        &self.allowed_tools
    }

    pub fn header_names(&self) -> impl Iterator<Item = &str> {
        self.headers.keys().map(String::as_str)
    }

    pub fn header_count(&self) -> usize {
        self.headers.len()
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.name.trim().is_empty()
            || self.name.len() > MAX_MCP_NAME_BYTES
            || self.name.chars().any(char::is_control)
        {
            return Err(Error::invalid_input(
                "Gemini Interactions MCP server name must be 1..=128 printable bytes",
            ));
        }
        if self.url.trim().is_empty()
            || self.url.len() > MAX_MCP_URL_BYTES
            || self.url.chars().any(char::is_control)
        {
            return Err(Error::invalid_input(
                "Gemini Interactions MCP server URL must be a bounded HTTPS URL",
            ));
        }
        let parsed = Url::parse(&self.url).map_err(|_| {
            Error::invalid_input("Gemini Interactions MCP server URL must be a valid HTTPS URL")
        })?;
        if parsed.scheme() != "https"
            || parsed.host_str().is_none()
            || !parsed.username().is_empty()
            || parsed.password().is_some()
            || parsed.fragment().is_some()
        {
            return Err(Error::invalid_input(
                "Gemini Interactions MCP server URL must be an absolute HTTPS URL without credentials or fragments",
            ));
        }
        if self.headers.len() > MAX_MCP_HEADERS {
            return Err(Error::invalid_input(
                "Gemini Interactions MCP server headers exceed the maximum count of 32",
            ));
        }
        let mut seen_headers = BTreeSet::new();
        for (name, value) in &self.headers {
            if name.is_empty()
                || name.len() > MAX_MCP_HEADER_NAME_BYTES
                || !name.bytes().all(is_header_name_byte)
            {
                return Err(Error::invalid_input(
                    "Gemini Interactions MCP server header name is invalid",
                ));
            }
            if !seen_headers.insert(name.to_ascii_lowercase()) {
                return Err(Error::invalid_input(
                    "Gemini Interactions MCP server headers contain duplicate names",
                ));
            }
            let secret = value.expose_secret();
            if secret.is_empty()
                || secret.len() > MAX_MCP_HEADER_VALUE_BYTES
                || secret.chars().any(char::is_control)
            {
                return Err(Error::invalid_input(
                    "Gemini Interactions MCP server header value is invalid",
                ));
            }
        }
        if self.allowed_tools.len() > MAX_MCP_ALLOWED_TOOLS {
            return Err(Error::invalid_input(
                "Gemini Interactions MCP server allowed_tools exceeds 256 entries",
            ));
        }
        let mut seen = BTreeSet::new();
        for tool in &self.allowed_tools {
            if tool.trim().is_empty()
                || tool.len() > MAX_MCP_NAME_BYTES
                || tool.chars().any(char::is_control)
            {
                return Err(Error::invalid_input(
                    "Gemini Interactions MCP server allowed tool name is invalid",
                ));
            }
            if !seen.insert(tool.as_str()) {
                return Err(Error::invalid_input(
                    "Gemini Interactions MCP server allowed_tools contains duplicate entries",
                ));
            }
        }
        Ok(())
    }
}

impl PartialEq for InteractionMcpServerTool {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.url == other.url
            && self.allowed_tools == other.allowed_tools
            && self.headers.len() == other.headers.len()
            && self.headers.iter().zip(other.headers.iter()).all(
                |((left_k, left_v), (right_k, right_v))| {
                    left_k == right_k && left_v.expose_secret() == right_v.expose_secret()
                },
            )
    }
}

impl Eq for InteractionMcpServerTool {}

impl fmt::Debug for InteractionMcpServerTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let header_names: Vec<&str> = self.headers.keys().map(String::as_str).collect();
        formatter
            .debug_struct("InteractionMcpServerTool")
            .field("name", &self.name)
            .field(
                "url_host",
                &Url::parse(&self.url)
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_owned)),
            )
            .field("headers", &header_names)
            .field("allowed_tools_count", &self.allowed_tools.len())
            .finish()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct InteractionMcpServerToolWire {
    name: String,
    url: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    headers: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    allowed_tools: Vec<String>,
}

impl Serialize for InteractionMcpServerTool {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let headers = self
            .headers
            .iter()
            .map(|(k, v)| (k.clone(), v.expose_secret().to_string()))
            .collect();
        InteractionMcpServerToolWire {
            name: self.name.clone(),
            url: self.url.clone(),
            headers,
            allowed_tools: self.allowed_tools.clone(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for InteractionMcpServerTool {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = InteractionMcpServerToolWire::deserialize(deserializer)?;
        let value = Self {
            name: wire.name,
            url: wire.url,
            headers: wire
                .headers
                .into_iter()
                .map(|(k, v)| (k, SecretString::from(v)))
                .collect(),
            allowed_tools: wire.allowed_tools,
        };
        value.validate().map_err(D::Error::custom)?;
        Ok(value)
    }
}

fn is_header_name_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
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
    McpServer(InteractionMcpServerTool),
}

impl InteractionHostedTool {
    pub const fn google_search() -> Self {
        Self::GoogleSearch {
            search_types: Vec::new(),
        }
    }

    pub const fn mcp_server(server: InteractionMcpServerTool) -> Self {
        Self::McpServer(server)
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::GoogleSearch { .. } => "google_search",
            Self::GoogleMaps { .. } => "google_maps",
            Self::CodeExecution {} => "code_execution",
            Self::UrlContext {} => "url_context",
            Self::FileSearch { .. } => "file_search",
            Self::McpServer(_) => "mcp_server",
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
    let mut mcp_names = BTreeSet::new();
    for tool in tools {
        if let InteractionHostedTool::McpServer(server) = tool {
            server.validate()?;
            if mcp_names.len() >= MAX_MCP_SERVERS {
                return Err(Error::invalid_input(
                    "Gemini Interactions accepts at most 20 MCP server tools",
                ));
            }
            if !mcp_names.insert(server.name()) {
                return Err(Error::invalid_input(
                    "duplicate Gemini Interactions MCP server name",
                ));
            }
            continue;
        }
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
            InteractionHostedTool::CodeExecution {}
            | InteractionHostedTool::UrlContext {}
            | InteractionHostedTool::McpServer(_) => {}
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

#[cfg(test)]
mod tests {
    use serde_json::json;
    use siumai_core::{LanguageRequest, Message, ModelId};

    use super::*;
    use crate::interactions::{InteractionLanguageConfig, encode_language_request_with_tools};

    #[test]
    fn mcp_server_tool_validates_https_redacts_headers_and_encodes_on_wire() {
        let server = InteractionMcpServerTool::new("docs", "https://mcp.example.test/sse")
            .unwrap()
            .with_header("Authorization", "Bearer top-secret-canary-token")
            .unwrap()
            .with_allowed_tools(["search_docs", "get_page"])
            .unwrap();
        let debug = format!("{server:?}");
        assert!(debug.contains("docs"));
        assert!(debug.contains("Authorization"));
        assert!(!debug.contains("top-secret-canary-token"));

        let second =
            InteractionMcpServerTool::new("tickets", "https://tickets.example.test/mcp").unwrap();
        let tools = vec![
            InteractionHostedTool::mcp_server(server.clone()),
            InteractionHostedTool::mcp_server(second),
        ];
        validate_hosted_tools(&tools).unwrap();

        // Duplicate MCP server names rejected.
        let dup = vec![
            InteractionHostedTool::mcp_server(server.clone()),
            InteractionHostedTool::mcp_server(
                InteractionMcpServerTool::new("docs", "https://other.example.test/mcp").unwrap(),
            ),
        ];
        assert!(validate_hosted_tools(&dup).is_err());

        // Non-HTTPS, userinfo, and fragment URLs rejected.
        for bad_url in [
            "http://mcp.example.test/sse",
            "https://user:pass@mcp.example.test/sse",
            "https://mcp.example.test/sse#frag",
            "not-a-url",
        ] {
            assert!(InteractionMcpServerTool::new("bad", bad_url).is_err());
        }

        // Encodes cleanly into Interactions request tools array and round-trips via serde.
        let req = LanguageRequest::new(vec![Message::user("search docs")]);
        let scope =
            siumai_core::ProviderScope::new(siumai_core::ProviderId::new("google").unwrap());
        let body = encode_language_request_with_tools(
            &req,
            &ModelId::new("gemini-helium").unwrap(),
            &scope,
            &InteractionLanguageConfig::new(),
            &tools,
            false,
        )
        .unwrap();
        assert_eq!(
            body["tools"][0],
            json!({
                "type": "mcp_server",
                "name": "docs",
                "url": "https://mcp.example.test/sse",
                "headers": {"Authorization": "Bearer top-secret-canary-token"},
                "allowed_tools": ["search_docs", "get_page"]
            })
        );
        let round_trip: InteractionHostedTool =
            serde_json::from_value(body["tools"][0].clone()).unwrap();
        assert_eq!(round_trip, InteractionHostedTool::McpServer(server));
    }
}
