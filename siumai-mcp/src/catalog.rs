use std::sync::Arc;

use rmcp::model::Tool as McpTool;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::Digest;
use siumai_runtime::Tool;
use siumai_runtime::tool::{ToolBinding, ToolSet};

use crate::{McpError, McpSession};

/// Fingerprint of one complete, sorted MCP tool catalog.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct McpCatalogFingerprint(Arc<str>);

impl McpCatalogFingerprint {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for McpCatalogFingerprint {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One discovered MCP tool and its lossless bounded native definition.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolDefinition {
    remote_name: String,
    exposed_name: String,
    description: Option<String>,
    input_schema: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    output_schema: Option<Value>,
    native_definition: Value,
    revision: Arc<str>,
}

impl std::fmt::Debug for McpToolDefinition {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("McpToolDefinition")
            .field("remote_name_bytes", &self.remote_name.len())
            .field("exposed_name_bytes", &self.exposed_name.len())
            .field(
                "description_bytes",
                &self.description.as_ref().map(String::len),
            )
            .field(
                "input_schema_bytes",
                &serde_json::to_vec(&self.input_schema)
                    .ok()
                    .map(|bytes| bytes.len()),
            )
            .field(
                "output_schema_bytes",
                &self
                    .output_schema
                    .as_ref()
                    .and_then(|schema| serde_json::to_vec(schema).ok())
                    .map(|bytes| bytes.len()),
            )
            .field(
                "native_definition_bytes",
                &serde_json::to_vec(&self.native_definition)
                    .ok()
                    .map(|bytes| bytes.len()),
            )
            .field("revision_bytes", &self.revision.len())
            .finish()
    }
}

impl McpToolDefinition {
    pub fn remote_name(&self) -> &str {
        &self.remote_name
    }

    pub fn exposed_name(&self) -> &str {
        &self.exposed_name
    }

    pub fn description(&self) -> Option<&str> {
        self.description.as_deref()
    }

    pub fn input_schema(&self) -> &Value {
        &self.input_schema
    }

    /// Inspect the optional JSON Schema describing the tool's structured output.
    pub fn output_schema(&self) -> Option<&Value> {
        self.output_schema.as_ref()
    }

    /// Inspect the original MCP declaration without treating its annotations as policy.
    pub fn native_definition(&self) -> &Value {
        &self.native_definition
    }

    pub fn revision(&self) -> &str {
        &self.revision
    }
}

/// A discovered tool catalog and its ready-to-register runtime bindings.
#[derive(Debug, Clone)]
pub struct McpToolCatalog {
    definitions: Arc<[McpToolDefinition]>,
    bindings: ToolSet,
    fingerprint: McpCatalogFingerprint,
}

impl McpToolCatalog {
    pub fn definitions(&self) -> &[McpToolDefinition] {
        &self.definitions
    }

    /// Return the immutable bindings to register with `ToolSet` or a runtime run.
    pub fn into_tool_set(self) -> ToolSet {
        self.bindings
    }

    pub fn fingerprint(&self) -> &McpCatalogFingerprint {
        &self.fingerprint
    }

    pub fn len(&self) -> usize {
        self.definitions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.definitions.is_empty()
    }

    pub(crate) fn from_remote(
        session: &McpSession,
        mut tools: Vec<McpTool>,
        check: impl Fn() -> Result<(), McpError>,
    ) -> Result<Self, McpError> {
        tools.sort_by(|left, right| left.name.as_ref().cmp(right.name.as_ref()));

        let mut definitions = Vec::with_capacity(tools.len());
        for tool in tools {
            check()?;
            let remote_name = tool.name.to_string();
            let native_definition = serde_json::to_value(&tool)
                .map_err(|_| McpError::Encoding("MCP tool definition"))?;
            if !crate::limits::fits_json(
                &native_definition,
                session.config().limits.max_schema_bytes(),
            ) {
                return Err(McpError::SchemaLimitExceeded {
                    tool: remote_name,
                    maximum: session.config().limits.max_schema_bytes(),
                });
            }
            let exposed_name = match &session.config().namespace {
                Some(namespace) => format!("{namespace}__{remote_name}"),
                None => remote_name.clone(),
            };
            let input_schema = Value::Object((*tool.input_schema).clone());
            let output_schema = tool
                .output_schema
                .map(|schema| Value::Object((*schema).clone()));
            let revision = format!(
                "mcp-definition-v2:{}",
                siumai_runtime::tool::canonical_arguments_digest(&native_definition)
            );
            definitions.push(McpToolDefinition {
                remote_name,
                exposed_name,
                description: tool.description.map(|value| value.to_string()),
                input_schema,
                output_schema,
                native_definition,
                revision: revision.into(),
            });
        }

        let fingerprint = catalog_fingerprint(&definitions);
        let bindings = definitions
            .iter()
            .map(|definition| {
                check()?;
                build_binding(session, definition, &fingerprint)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bindings =
            ToolSet::from_bindings(bindings).map_err(|error| McpError::ToolNameConflict {
                name: error.to_string(),
            })?;
        Ok(Self {
            definitions: definitions.into(),
            bindings,
            fingerprint,
        })
    }
}

fn build_binding(
    session: &McpSession,
    definition: &McpToolDefinition,
    fingerprint: &McpCatalogFingerprint,
) -> Result<ToolBinding, McpError> {
    let policy = session.config().tool_policy(&definition.remote_name);
    let session = session.clone();
    let remote_name = definition.remote_name.clone();
    let validator = crate::schema::compile(&definition.input_schema).map_err(|message| {
        McpError::InvalidToolDefinition {
            tool: remote_name.clone(),
            message: message.to_owned(),
        }
    })?;
    let maximum = session.config().limits.max_message_bytes();
    let expected_catalog = fingerprint.clone();
    let effect = policy.effect();
    let tool = Tool::dynamic_with_validator(
        definition.exposed_name.clone(),
        definition.description.clone().unwrap_or_default(),
        definition.input_schema.clone(),
        move |arguments| crate::schema::validate(&validator, arguments, maximum),
        move |arguments, context| {
            let session = session.clone();
            let remote_name = remote_name.clone();
            let expected_catalog = expected_catalog.clone();
            async move {
                session
                    .execute_bound_tool(&remote_name, arguments, &expected_catalog, effect, context)
                    .await
            }
        },
    )
    .with_revision(definition.revision.to_string());
    // Apply the exact host concurrency policy after conversion. The runtime's dynamic
    // constructor supplies the context-aware executor used by the binding.
    tool.try_into_binding()
        .map(|binding| {
            binding
                .with_effect(policy.effect())
                .with_concurrency(policy.concurrency())
                .with_approval_policy(policy.approval())
                .with_recovery_policy(policy.recovery())
        })
        .map_err(|_| McpError::InvalidToolDefinition {
            tool: definition.remote_name.clone(),
            message: "tool binding configuration is invalid".to_string(),
        })
}

pub(crate) fn catalog_fingerprint(definitions: &[McpToolDefinition]) -> McpCatalogFingerprint {
    let mut digest = sha2::Sha256::new();
    digest.update(b"siumai.mcp.catalog.v2");
    for definition in definitions {
        digest.update(definition.remote_name.as_bytes());
        digest.update([0]);
        digest.update(definition.exposed_name.as_bytes());
        digest.update([0]);
        digest.update(definition.revision.as_bytes());
        digest.update([0]);
    }
    let bytes = digest.finalize();
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        encoded.push_str(&format!("{byte:02x}"));
    }
    McpCatalogFingerprint(encoded.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn tool_definition_debug_exposes_only_structural_metadata() {
        let definition = McpToolDefinition {
            remote_name: "remote-name-canary".to_string(),
            exposed_name: "exposed-name-canary".to_string(),
            description: Some("description-canary".to_string()),
            input_schema: json!({"secret": "schema-canary"}),
            output_schema: Some(json!({"secret": "output-schema-canary"})),
            native_definition: json!({"authorization": "native-canary"}),
            revision: Arc::from("revision-canary"),
        };

        let debug = format!("{definition:?}");
        assert!(debug.contains("remote_name_bytes"));
        assert!(debug.contains("output_schema_bytes"));
        assert!(debug.contains("native_definition_bytes"));
        for canary in [
            "remote-name-canary",
            "exposed-name-canary",
            "description-canary",
            "schema-canary",
            "output-schema-canary",
            "native-canary",
            "revision-canary",
        ] {
            assert!(!debug.contains(canary));
        }
    }
}
