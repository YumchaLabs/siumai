use std::collections::BTreeMap;
use std::fmt;

use serde::de::Error as DeError;
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use siumai_core::ProviderOptionError;

use super::OpenAiToolCaller;
use super::validation::{
    MAX_ID_CHARS, MAX_TEXT_CHARS, rejected, validate_callers, validate_control_free, validate_text,
};

/// MCP endpoint selected for one hosted MCP tool.
#[derive(Clone, PartialEq)]
pub enum OpenAiMcpEndpoint {
    ServerUrl { server_url: String },
    Connector { connector_id: String },
    Tunnel { tunnel_id: String },
}

impl fmt::Debug for OpenAiMcpEndpoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ServerUrl { .. } => formatter.write_str("ServerUrl(<redacted>)"),
            Self::Connector { .. } => formatter.write_str("Connector(<redacted>)"),
            Self::Tunnel { .. } => formatter.write_str("Tunnel(<redacted>)"),
        }
    }
}

/// MCP server tool controls.
#[derive(Clone, PartialEq)]
pub struct OpenAiMcpTool {
    pub server_label: String,
    pub endpoint: OpenAiMcpEndpoint,
    pub allowed_tools: Option<OpenAiMcpAllowedTools>,
    pub allowed_callers: Vec<OpenAiToolCaller>,
    pub authorization: Option<String>,
    pub headers: BTreeMap<String, String>,
    pub require_approval: Option<OpenAiMcpApproval>,
    pub server_description: Option<String>,
    pub defer_loading: Option<bool>,
}

impl Serialize for OpenAiMcpTool {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("server_label", &self.server_label)?;
        match &self.endpoint {
            OpenAiMcpEndpoint::ServerUrl { server_url } => {
                map.serialize_entry("server_url", server_url)?;
            }
            OpenAiMcpEndpoint::Connector { connector_id } => {
                map.serialize_entry("connector_id", connector_id)?;
            }
            OpenAiMcpEndpoint::Tunnel { tunnel_id } => {
                map.serialize_entry("tunnel_id", tunnel_id)?;
            }
        }
        if let Some(value) = &self.allowed_tools {
            map.serialize_entry("allowed_tools", value)?;
        }
        if !self.allowed_callers.is_empty() {
            map.serialize_entry("allowed_callers", &self.allowed_callers)?;
        }
        if let Some(value) = &self.authorization {
            map.serialize_entry("authorization", value)?;
        }
        if !self.headers.is_empty() {
            map.serialize_entry("headers", &self.headers)?;
        }
        if let Some(value) = &self.require_approval {
            map.serialize_entry("require_approval", value)?;
        }
        if let Some(value) = &self.server_description {
            map.serialize_entry("server_description", value)?;
        }
        if let Some(value) = self.defer_loading {
            map.serialize_entry("defer_loading", &value)?;
        }
        map.end()
    }
}

#[derive(Deserialize)]
struct OpenAiMcpToolWire {
    server_label: String,
    allowed_tools: Option<OpenAiMcpAllowedTools>,
    #[serde(default)]
    allowed_callers: Vec<OpenAiToolCaller>,
    authorization: Option<String>,
    connector_id: Option<String>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    require_approval: Option<OpenAiMcpApproval>,
    server_description: Option<String>,
    server_url: Option<String>,
    tunnel_id: Option<String>,
    defer_loading: Option<bool>,
}

impl<'de> Deserialize<'de> for OpenAiMcpTool {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = OpenAiMcpToolWire::deserialize(deserializer)?;
        let endpoint = match (wire.server_url, wire.connector_id, wire.tunnel_id) {
            (Some(server_url), None, None) => OpenAiMcpEndpoint::ServerUrl { server_url },
            (None, Some(connector_id), None) => OpenAiMcpEndpoint::Connector { connector_id },
            (None, None, Some(tunnel_id)) => OpenAiMcpEndpoint::Tunnel { tunnel_id },
            _ => {
                return Err(D::Error::custom(
                    "MCP tools require exactly one server_url, connector_id, or tunnel_id",
                ));
            }
        };
        let value = Self {
            server_label: wire.server_label,
            endpoint,
            allowed_tools: wire.allowed_tools,
            allowed_callers: wire.allowed_callers,
            authorization: wire.authorization,
            headers: wire.headers,
            require_approval: wire.require_approval,
            server_description: wire.server_description,
            defer_loading: wire.defer_loading,
        };
        value.validate().map_err(D::Error::custom)?;
        Ok(value)
    }
}

impl fmt::Debug for OpenAiMcpTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let endpoint_kind = match self.endpoint {
            OpenAiMcpEndpoint::ServerUrl { .. } => "server_url",
            OpenAiMcpEndpoint::Connector { .. } => "connector",
            OpenAiMcpEndpoint::Tunnel { .. } => "tunnel",
        };
        let (allowed_tools_kind, allowed_tool_count) = match &self.allowed_tools {
            None => (None, 0),
            Some(OpenAiMcpAllowedTools::Names(names)) => (Some("names"), names.len()),
            Some(OpenAiMcpAllowedTools::Filter { tool_names, .. }) => {
                (Some("filter"), tool_names.as_ref().map_or(0, Vec::len))
            }
        };
        formatter
            .debug_struct("OpenAiMcpTool")
            .field("server_label_bytes", &self.server_label.len())
            .field("endpoint_kind", &endpoint_kind)
            .field("allowed_tools_kind", &allowed_tools_kind)
            .field("allowed_tool_count", &allowed_tool_count)
            .field("allowed_caller_count", &self.allowed_callers.len())
            .field("authorization_present", &self.authorization.is_some())
            .field("header_count", &self.headers.len())
            .field("approval_present", &self.require_approval.is_some())
            .field(
                "server_description_present",
                &self.server_description.is_some(),
            )
            .field("defer_loading", &self.defer_loading)
            .field("data", &"<redacted>")
            .finish()
    }
}

impl OpenAiMcpTool {
    pub fn new(server_label: impl Into<String>, endpoint: OpenAiMcpEndpoint) -> Self {
        Self {
            server_label: server_label.into(),
            endpoint,
            allowed_tools: None,
            allowed_callers: Vec::new(),
            authorization: None,
            headers: BTreeMap::new(),
            require_approval: None,
            server_description: None,
            defer_loading: None,
        }
    }

    pub fn server(server_label: impl Into<String>, server_url: impl Into<String>) -> Self {
        Self::new(
            server_label,
            OpenAiMcpEndpoint::ServerUrl {
                server_url: server_url.into(),
            },
        )
    }

    pub fn connector(server_label: impl Into<String>, connector_id: impl Into<String>) -> Self {
        Self::new(
            server_label,
            OpenAiMcpEndpoint::Connector {
                connector_id: connector_id.into(),
            },
        )
    }

    pub fn tunnel(server_label: impl Into<String>, tunnel_id: impl Into<String>) -> Self {
        Self::new(
            server_label,
            OpenAiMcpEndpoint::Tunnel {
                tunnel_id: tunnel_id.into(),
            },
        )
    }

    pub fn with_authorization(mut self, authorization: impl Into<String>) -> Self {
        self.authorization = Some(authorization.into());
        self
    }

    pub fn with_approval(mut self, approval: OpenAiMcpApproval) -> Self {
        self.require_approval = Some(approval);
        self
    }

    pub(super) fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_text("tools.server_label", &self.server_label, 256)?;
        match &self.endpoint {
            OpenAiMcpEndpoint::ServerUrl { server_url } => {
                validate_text("tools.server_url", server_url, 2048)?;
            }
            OpenAiMcpEndpoint::Connector { connector_id } => {
                validate_text("tools.connector_id", connector_id, MAX_ID_CHARS)?;
            }
            OpenAiMcpEndpoint::Tunnel { tunnel_id } => {
                validate_text("tools.tunnel_id", tunnel_id, MAX_ID_CHARS)?;
            }
        }
        validate_callers(&self.allowed_callers)?;
        if let Some(description) = &self.server_description {
            validate_text("tools.server_description", description, MAX_TEXT_CHARS)?;
        }
        if let Some(authorization) = &self.authorization {
            validate_text("tools.authorization", authorization, 16 * 1024)?;
        }
        if let Some(allowed) = &self.allowed_tools {
            allowed.validate()?;
        }
        if self.headers.len() > 64 {
            return Err(rejected(
                "tools.headers",
                "MCP headers must not exceed 64 entries",
            ));
        }
        for (name, value) in &self.headers {
            validate_text("tools.headers.name", name, 256)?;
            validate_control_free("tools.headers.value", value, 8192)?;
        }
        if let Some(approval) = &self.require_approval {
            approval.validate()?;
        }
        Ok(())
    }
}

/// MCP allowed-tool selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OpenAiMcpAllowedTools {
    Names(Vec<String>),
    Filter {
        #[serde(skip_serializing_if = "Option::is_none")]
        read_only: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_names: Option<Vec<String>>,
    },
}

impl OpenAiMcpAllowedTools {
    fn validate(&self) -> Result<(), ProviderOptionError> {
        match self {
            Self::Names(names) => validate_tool_names(names),
            Self::Filter { tool_names, .. } => {
                if let Some(names) = tool_names {
                    validate_tool_names(names)?;
                }
                Ok(())
            }
        }
    }
}

/// MCP approval policy.
#[derive(Debug, Clone, PartialEq)]
pub enum OpenAiMcpApproval {
    Always,
    Never,
    Filter {
        always: Option<OpenAiMcpApprovalFilter>,
        never: Option<OpenAiMcpApprovalFilter>,
    },
}

impl Serialize for OpenAiMcpApproval {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            Self::Always => serializer.serialize_str("always"),
            Self::Never => serializer.serialize_str("never"),
            Self::Filter { always, never } => {
                let mut object = Map::new();
                if let Some(always) = always {
                    object.insert(
                        "always".to_string(),
                        serde_json::to_value(always).map_err(serde::ser::Error::custom)?,
                    );
                }
                if let Some(never) = never {
                    object.insert(
                        "never".to_string(),
                        serde_json::to_value(never).map_err(serde::ser::Error::custom)?,
                    );
                }
                Value::Object(object).serialize(serializer)
            }
        }
    }
}

impl<'de> Deserialize<'de> for OpenAiMcpApproval {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        match value {
            Value::String(value) if value == "always" => Ok(Self::Always),
            Value::String(value) if value == "never" => Ok(Self::Never),
            Value::Object(mut object)
                if object.contains_key("always") || object.contains_key("never") =>
            {
                let always = object
                    .remove("always")
                    .map(serde_json::from_value)
                    .transpose()
                    .map_err(D::Error::custom)?;
                let never = object
                    .remove("never")
                    .map(serde_json::from_value)
                    .transpose()
                    .map_err(D::Error::custom)?;
                Ok(Self::Filter { always, never })
            }
            _ => Err(D::Error::custom(
                "MCP approval must be always, never, or an always/never filter object",
            )),
        }
    }
}

/// Tool filter for an MCP approval policy branch.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OpenAiMcpApprovalFilter {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_only: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_names: Vec<String>,
}

impl OpenAiMcpApproval {
    fn validate(&self) -> Result<(), ProviderOptionError> {
        if let Self::Filter { always, never } = self {
            if always.is_none() && never.is_none() {
                return Err(rejected(
                    "tools.require_approval",
                    "MCP approval filter requires always or never",
                ));
            }
            for filter in [always.as_ref(), never.as_ref()].into_iter().flatten() {
                validate_tool_names(&filter.tool_names)?;
            }
        }
        Ok(())
    }
}

const MAX_TOOL_NAMES: usize = 256;

fn validate_tool_names(names: &[String]) -> Result<(), ProviderOptionError> {
    if names.len() > MAX_TOOL_NAMES {
        return Err(rejected(
            "tools.allowed_tools",
            "tool name filters are too large",
        ));
    }
    for name in names {
        validate_text("tools.allowed_tools", name, 256)?;
    }
    Ok(())
}
