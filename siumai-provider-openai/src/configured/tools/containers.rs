use std::fmt;

use serde::{Deserialize, Serialize};
use siumai_core::ProviderOptionError;

use super::OpenAiToolCaller;
use super::validation::{
    MAX_ID_CHARS, rejected, validate_callers, validate_domains, validate_text,
};

/// Code-interpreter container selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OpenAiCodeInterpreterContainer {
    Id(String),
    Auto(OpenAiCodeInterpreterAutoContainer),
}

/// Automatic code-interpreter container settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenAiCodeInterpreterAutoContainer {
    #[serde(rename = "type", default = "auto_container_type")]
    r#type: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub file_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_limit: Option<OpenAiContainerMemoryLimit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub network_policy: Option<OpenAiContainerNetworkPolicy>,
}

impl Default for OpenAiCodeInterpreterAutoContainer {
    fn default() -> Self {
        Self {
            r#type: auto_container_type(),
            file_ids: Vec::new(),
            memory_limit: None,
            network_policy: None,
        }
    }
}

/// Container memory limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiContainerMemoryLimit {
    #[serde(rename = "1g")]
    OneGb,
    #[serde(rename = "4g")]
    FourGb,
    #[serde(rename = "16g")]
    SixteenGb,
    #[serde(rename = "64g")]
    SixtyFourGb,
}

/// Container network policy.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAiContainerNetworkPolicy {
    Disabled,
    Allowlist {
        allowed_domains: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        domain_secrets: Vec<OpenAiDomainSecret>,
    },
}

impl fmt::Debug for OpenAiContainerNetworkPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disabled => formatter.write_str("Disabled"),
            Self::Allowlist {
                allowed_domains,
                domain_secrets,
            } => formatter
                .debug_struct("Allowlist")
                .field("allowed_domains", allowed_domains)
                .field(
                    "domain_secrets",
                    &format_args!("<{} redacted>", domain_secrets.len()),
                )
                .finish(),
        }
    }
}

/// A secret injected for one shell/network domain.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenAiDomainSecret {
    pub domain: String,
    pub name: String,
    pub value: String,
}

impl fmt::Debug for OpenAiDomainSecret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiDomainSecret")
            .field("domain", &self.domain)
            .field("name", &self.name)
            .field("value", &"<redacted>")
            .finish()
    }
}

/// Code-interpreter hosted tool controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenAiCodeInterpreterTool {
    pub container: OpenAiCodeInterpreterContainer,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_callers: Vec<OpenAiToolCaller>,
}

impl Default for OpenAiCodeInterpreterTool {
    fn default() -> Self {
        Self {
            container: OpenAiCodeInterpreterContainer::Auto(
                OpenAiCodeInterpreterAutoContainer::default(),
            ),
            allowed_callers: Vec::new(),
        }
    }
}

impl OpenAiCodeInterpreterTool {
    pub(super) fn validate(&self) -> Result<(), ProviderOptionError> {
        match &self.container {
            OpenAiCodeInterpreterContainer::Id(id) => {
                validate_text("tools.container", id, MAX_ID_CHARS)?;
            }
            OpenAiCodeInterpreterContainer::Auto(container) => {
                if container.r#type != "auto" {
                    return Err(rejected(
                        "tools.container.type",
                        "code-interpreter automatic containers must use type=auto",
                    ));
                }
                for id in &container.file_ids {
                    validate_text("tools.container.file_ids", id, MAX_ID_CHARS)?;
                }
                if let Some(policy) = &container.network_policy {
                    policy.validate()?;
                }
            }
        }
        validate_callers(&self.allowed_callers)?;
        Ok(())
    }
}

impl OpenAiContainerNetworkPolicy {
    pub(super) fn validate(&self) -> Result<(), ProviderOptionError> {
        if let Self::Allowlist {
            allowed_domains,
            domain_secrets,
        } = self
        {
            validate_domains("tools.network_policy.allowed_domains", allowed_domains)?;
            for secret in domain_secrets {
                validate_text("tools.network_policy.secret.domain", &secret.domain, 253)?;
                validate_text("tools.network_policy.secret.name", &secret.name, 256)?;
                validate_text(
                    "tools.network_policy.secret.value",
                    &secret.value,
                    16 * 1024,
                )?;
            }
        }
        Ok(())
    }
}

fn auto_container_type() -> String {
    "auto".to_string()
}
