use std::fmt;

use serde::{Deserialize, Serialize};
use siumai_core::ProviderOptionError;

use super::validation::{MAX_ID_CHARS, MAX_TEXT_CHARS, rejected, validate_callers, validate_text};
use super::{
    MAX_RAW_TOOL_BYTES, OpenAiContainerMemoryLimit, OpenAiContainerNetworkPolicy, OpenAiToolCaller,
};

/// Preview computer-use display and environment controls.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiComputerUsePreviewTool {
    pub display_height: u32,
    pub display_width: u32,
    pub environment: OpenAiComputerEnvironment,
}

impl OpenAiComputerUsePreviewTool {
    pub const fn new(
        display_width: u32,
        display_height: u32,
        environment: OpenAiComputerEnvironment,
    ) -> Self {
        Self {
            display_height,
            display_width,
            environment,
        }
    }
}

/// Computer environment understood by the preview computer-use tool.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiComputerEnvironment {
    Windows,
    Mac,
    Linux,
    Ubuntu,
    Browser,
}

/// Hosted shell tool controls.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OpenAiShellTool {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub environment: Option<OpenAiShellEnvironment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_callers: Vec<OpenAiToolCaller>,
}

impl fmt::Debug for OpenAiShellTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiShellTool")
            .field("environment", &self.environment)
            .field("allowed_callers", &self.allowed_callers)
            .finish()
    }
}

/// Shell execution environment.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAiShellEnvironment {
    ContainerAuto {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        file_ids: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        memory_limit: Option<OpenAiContainerMemoryLimit>,
        #[serde(skip_serializing_if = "Option::is_none")]
        network_policy: Option<OpenAiContainerNetworkPolicy>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        skills: Vec<OpenAiShellSkill>,
    },
    ContainerReference {
        container_id: String,
    },
    Local {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        skills: Vec<OpenAiLocalShellSkill>,
    },
}

impl fmt::Debug for OpenAiShellEnvironment {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ContainerAuto {
                file_ids,
                memory_limit,
                network_policy,
                skills,
            } => formatter
                .debug_struct("ContainerAuto")
                .field("file_ids", &format_args!("<{} entries>", file_ids.len()))
                .field("memory_limit", memory_limit)
                .field("network_policy", network_policy)
                .field("skills", &format_args!("<{} entries>", skills.len()))
                .finish(),
            Self::ContainerReference { .. } => formatter
                .debug_struct("ContainerReference")
                .field("container_id", &"<redacted>")
                .finish(),
            Self::Local { skills } => formatter
                .debug_struct("Local")
                .field("skills", &format_args!("<{} entries>", skills.len()))
                .finish(),
        }
    }
}

/// A shell skill reference or inline skill package.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAiShellSkill {
    SkillReference {
        skill_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        version: Option<String>,
    },
    Inline {
        name: String,
        description: String,
        source: OpenAiInlineSkillSource,
    },
}

/// A host-local shell skill mounted from a caller-controlled path.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenAiLocalShellSkill {
    pub name: String,
    pub description: String,
    pub path: String,
}

impl fmt::Debug for OpenAiLocalShellSkill {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiLocalShellSkill")
            .field("name", &self.name)
            .field("description", &self.description)
            .field("path", &"<redacted>")
            .finish()
    }
}

impl fmt::Debug for OpenAiShellSkill {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SkillReference { skill_id, version } => formatter
                .debug_struct("SkillReference")
                .field("skill_id", skill_id)
                .field("version", version)
                .finish(),
            Self::Inline {
                name,
                description,
                source,
            } => formatter
                .debug_struct("Inline")
                .field("name", name)
                .field("description", description)
                .field("source", source)
                .finish(),
        }
    }
}

/// Inline shell skill source.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenAiInlineSkillSource {
    #[serde(rename = "type")]
    r#type: String,
    media_type: String,
    data: String,
}

impl OpenAiInlineSkillSource {
    pub fn zip_base64(data: impl Into<String>) -> Self {
        Self {
            r#type: "base64".to_string(),
            media_type: "application/zip".to_string(),
            data: data.into(),
        }
    }

    pub fn data(&self) -> &str {
        &self.data
    }
}

impl fmt::Debug for OpenAiInlineSkillSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiInlineSkillSource")
            .field("type", &self.r#type)
            .field("media_type", &self.media_type)
            .field(
                "data",
                &format_args!("<{} bytes redacted>", self.data.len()),
            )
            .finish()
    }
}

impl OpenAiShellTool {
    pub(super) fn validate(&self) -> Result<(), ProviderOptionError> {
        if let Some(environment) = &self.environment {
            validate_shell_environment(environment)?;
        }
        validate_callers(&self.allowed_callers)?;
        Ok(())
    }
}

/// Apply-patch hosted tool controls.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OpenAiApplyPatchTool {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_callers: Vec<OpenAiToolCaller>,
}

impl OpenAiApplyPatchTool {
    pub(super) fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_callers(&self.allowed_callers)
    }
}

fn validate_shell_environment(
    environment: &OpenAiShellEnvironment,
) -> Result<(), ProviderOptionError> {
    match environment {
        OpenAiShellEnvironment::ContainerAuto {
            file_ids,
            network_policy,
            skills,
            ..
        } => {
            for id in file_ids {
                validate_text("tools.environment.file_ids", id, MAX_ID_CHARS)?;
            }
            if let Some(policy) = network_policy {
                policy.validate()?;
            }
            for skill in skills {
                validate_skill(skill)?;
            }
        }
        OpenAiShellEnvironment::ContainerReference { container_id } => {
            validate_text("tools.environment.container_id", container_id, MAX_ID_CHARS)?;
        }
        OpenAiShellEnvironment::Local { skills } => {
            for skill in skills {
                validate_text("tools.skills.name", &skill.name, 256)?;
                validate_text(
                    "tools.skills.description",
                    &skill.description,
                    MAX_TEXT_CHARS,
                )?;
                validate_text("tools.skills.path", &skill.path, 4096)?;
            }
        }
    }
    Ok(())
}

fn validate_skill(skill: &OpenAiShellSkill) -> Result<(), ProviderOptionError> {
    match skill {
        OpenAiShellSkill::SkillReference { skill_id, version } => {
            validate_text("tools.skills.skill_id", skill_id, MAX_ID_CHARS)?;
            if let Some(version) = version {
                validate_text("tools.skills.version", version, 128)?;
            }
        }
        OpenAiShellSkill::Inline {
            name,
            description,
            source,
        } => {
            validate_text("tools.skills.name", name, 256)?;
            validate_text("tools.skills.description", description, MAX_TEXT_CHARS)?;
            validate_text("tools.skills.source.type", &source.r#type, 32)?;
            validate_text("tools.skills.source.media_type", &source.media_type, 128)?;
            if source.r#type != "base64" || source.media_type != "application/zip" {
                return Err(rejected(
                    "tools.skills.source",
                    "inline shell skills must use base64 application/zip data",
                ));
            }
            validate_text("tools.skills.source.data", &source.data, MAX_RAW_TOOL_BYTES)?;
        }
    }
    Ok(())
}
