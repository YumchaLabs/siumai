use std::collections::BTreeSet;
use std::sync::Arc;

use siumai_compat_core::anthropic_compatible::{
    MessagesCallOptions, MessagesRequestPolicy, MessagesRequestRequirements,
};
use siumai_core::{
    ContentPart, Error, ErrorKind, LanguageRequest, MessageRole, ModelId, ToolChoice,
};
use siumai_protocol_anthropic::messages::{
    AnthropicTool, ContextManagementEdit, InferenceSpeed, MessagesAnnotationResolver,
    OPAQUE_CONTENT_BLOCK_KIND, OutputEffort, PROTOCOL_ID, ServerFallbacks, ThinkingBlockBinding,
    ThinkingConfig, ThinkingDisplay, ToolCaller, resolve_effective_reasoning,
};

use crate::annotations::{
    AnthropicAnnotationResolver, AnthropicContentOptions, AnthropicToolOptions,
};
use crate::models::*;

const SERVER_FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";
const FAST_MODE_BETA: &str = "fast-mode-2026-02-01";
pub(crate) const TASK_BUDGET_BETA: &str = "task-budgets-2026-03-13";
pub(crate) const CONTEXT_MANAGEMENT_BETA: &str = "context-management-2025-06-27";
pub(crate) const COMPACTION_BETA: &str = "compact-2026-01-12";
const SKILLS_BETA: &str = "skills-2025-10-02";
const ADVISOR_TOOL_BETA: &str = "advisor-tool-2026-03-01";
pub(crate) const MCP_CLIENT_BETA: &str = "mcp-client-2025-11-20";
pub(crate) const MCP_CLIENT_BETA_PREFIX: &str = "mcp-client-";
pub(crate) const ADVANCED_TOOL_USE_BETA: &str = "advanced-tool-use-2025-11-20";
pub(crate) const COMPUTER_USE_BETA: &str = "computer-use-2025-11-24";
const MID_CONVERSATION_TOOL_CHANGES_BETA: &str = "mid-conversation-tool-changes-2026-07-01";
const FILES_BETA: &str = "files-api-2025-04-14";
pub(crate) const ON_DEMAND_COMPACTION_BETA: &str = "compact-2026-09-04";
pub(crate) const COMPUTER_USE_20250124_BETA: &str = "computer-use-2025-01-24";
pub(crate) const THINKING_TITLES_BETA: &str = "thinking-display-titles-2026-12-01";
pub(crate) const THINKING_UPDATES_BETA: &str = "thinking-display-updates-2026-08-18";
pub(crate) const THINKING_BINDING_CONTROLS_BETA: &str = "thinking-binding-controls-2026-08-01";
pub(crate) const FINE_GRAINED_TOOL_STREAMING_BETA: &str = "fine-grained-tool-streaming-2025-05-14";

/// Anthropic-owned feature-driven beta contracts.
#[derive(Debug, Clone, Default)]
pub(crate) struct AnthropicRequestPolicy {
    explicit_betas: Arc<[String]>,
}

impl AnthropicRequestPolicy {
    pub(crate) fn with_explicit_betas(explicit_betas: &[String]) -> Self {
        Self {
            explicit_betas: explicit_betas.to_vec().into(),
        }
    }
}

pub(crate) fn resolve_explicit_mcp_client_beta<'a>(
    betas: impl IntoIterator<Item = &'a str>,
) -> Result<Option<&'a str>, Error> {
    let mut mcp_betas = BTreeSet::new();
    for beta in betas {
        let beta = beta.trim();
        if beta.starts_with(MCP_CLIENT_BETA_PREFIX) {
            mcp_betas.insert(beta);
        }
    }
    if mcp_betas.len() > 1 {
        return Err(Error::invalid_input(
            "multiple explicit mcp-client-* beta features are mutually exclusive",
        ));
    }
    Ok(mcp_betas.into_iter().next())
}

impl MessagesRequestPolicy for AnthropicRequestPolicy {
    fn prepare(
        &self,
        model: &ModelId,
        request: &LanguageRequest,
        options: &mut MessagesCallOptions,
    ) -> Result<MessagesRequestRequirements, Error> {
        let explicit_mcp_beta =
            resolve_explicit_mcp_client_beta(self.explicit_betas.iter().map(String::as_str))?;
        prepare_claude_reasoning(model, request, options)?;
        let mut requirements = context_requirements(request, options)?;
        let mut needs_mcp_beta = false;
        if has_mid_conversation_tool_changes(request)? {
            requirements = requirements.with_beta_feature(MID_CONVERSATION_TOOL_CHANGES_BETA)?;
        }
        if has_file_references(request)? {
            requirements = requirements.with_beta_feature(FILES_BETA)?;
        }
        if let Some(fallbacks) = options.fallbacks() {
            requirements = requirements.with_beta_feature(SERVER_FALLBACK_BETA)?;
            if let ServerFallbacks::Explicit(fallbacks) = fallbacks {
                for fallback in fallbacks {
                    if needs_fast_mode_beta(fallback.model_name(), fallback.speed()) {
                        requirements = requirements.with_beta_feature(FAST_MODE_BETA)?;
                    }
                    if let Some(beta) = thinking_beta(fallback.thinking()) {
                        requirements = requirements.with_beta_feature(beta)?;
                    }
                    if fallback.thinking_block_binding().is_some() {
                        requirements =
                            requirements.with_beta_feature(THINKING_BINDING_CONTROLS_BETA)?;
                    }
                }
            }
        }

        if needs_fast_mode_beta(model.as_str(), options.speed()) {
            requirements = requirements.with_beta_feature(FAST_MODE_BETA)?;
        }

        let container_uses_skills = options
            .container()
            .is_some_and(|container| container.has_skills());
        if container_uses_skills {
            requirements = requirements.with_beta_feature(SKILLS_BETA)?;
        }

        for tool in &request.tools {
            for caller in tool.allowed_callers() {
                if ToolCaller::from_wire_str(caller).is_none() {
                    return Err(Error::invalid_input(
                        "tool allowed_callers contains an unsupported Anthropic caller",
                    ));
                }
            }
            let annotation = tool
                .annotations()
                .decode::<AnthropicToolOptions>()
                .map_err(annotation_error)?;
            if !tool.input_examples().is_empty()
                || !tool.allowed_callers().is_empty()
                || annotation
                    .as_ref()
                    .is_some_and(|options| !options.allowed_callers().is_empty())
            {
                requirements = requirements.with_beta_feature(ADVANCED_TOOL_USE_BETA)?;
            }
            if let Some(anthropic_tool) = annotation
                .as_ref()
                .and_then(AnthropicToolOptions::anthropic_tool)
            {
                match anthropic_tool {
                    AnthropicTool::Advisor20260301(_) => {
                        requirements = requirements.with_beta_feature(ADVISOR_TOOL_BETA)?;
                    }
                    AnthropicTool::McpToolset(_) => {
                        needs_mcp_beta = true;
                    }
                    AnthropicTool::Computer20250124(_) => {
                        requirements =
                            requirements.with_beta_feature(COMPUTER_USE_20250124_BETA)?;
                    }
                    AnthropicTool::Computer20251124(_) => {
                        requirements = requirements.with_beta_feature(COMPUTER_USE_BETA)?;
                    }
                    _ => {}
                }
            }
        }

        if options.mcp_servers().is_some() {
            needs_mcp_beta = true;
        }

        for message in &request.messages {
            for part in message.content() {
                let ContentPart::ProviderOpaque(item) = part.content() else {
                    continue;
                };
                if item.kind() != OPAQUE_CONTENT_BLOCK_KIND
                    || item.provenance().protocol().as_str() != PROTOCOL_ID
                {
                    continue;
                }
                match item.data().get("type").and_then(serde_json::Value::as_str) {
                    Some("mcp_tool_use" | "mcp_tool_result" | "mcp_tool_listing") => {
                        needs_mcp_beta = true;
                    }
                    Some("advisor_tool_result") => {
                        requirements = requirements.with_beta_feature(ADVISOR_TOOL_BETA)?;
                    }
                    Some("server_tool_use")
                        if item.data().get("name").and_then(serde_json::Value::as_str)
                            == Some("advisor") =>
                    {
                        requirements = requirements.with_beta_feature(ADVISOR_TOOL_BETA)?;
                    }
                    _ => {}
                }
            }
        }

        if needs_mcp_beta && explicit_mcp_beta.is_none() {
            requirements = requirements.with_beta_feature(MCP_CLIENT_BETA)?;
        }

        Ok(requirements)
    }
}

fn needs_fast_mode_beta(model: &str, speed: Option<InferenceSpeed>) -> bool {
    speed == Some(InferenceSpeed::Fast) && matches!(model, CLAUDE_OPUS_5 | CLAUDE_OPUS_4_6)
}

fn thinking_beta(thinking: Option<ThinkingConfig>) -> Option<&'static str> {
    match thinking?.display()? {
        ThinkingDisplay::Updates => Some(THINKING_UPDATES_BETA),
        ThinkingDisplay::Titles => Some(THINKING_TITLES_BETA),
        _ => None,
    }
}

pub(crate) fn context_requirements(
    request: &LanguageRequest,
    options: &MessagesCallOptions,
) -> Result<MessagesRequestRequirements, Error> {
    let mut requirements = MessagesRequestRequirements::new();
    if options.task_budget().is_some() {
        requirements = requirements.with_beta_feature(TASK_BUDGET_BETA)?;
    }
    if let Some(context) = options.context_management() {
        for edit in context.edits() {
            requirements = match edit {
                ContextManagementEdit::Compact(_) => {
                    requirements.with_beta_feature(COMPACTION_BETA)?
                }
                ContextManagementEdit::ClearToolUses(_)
                | ContextManagementEdit::ClearThinking(_) => {
                    requirements.with_beta_feature(CONTEXT_MANAGEMENT_BETA)?
                }
                _ => requirements,
            };
        }
    }
    if let Some(beta) = thinking_beta(options.thinking()) {
        requirements = requirements.with_beta_feature(beta)?;
    }
    if options
        .extra()
        .get("thinking_block_binding")
        .is_some_and(|value| !value.is_null())
    {
        requirements = requirements.with_beta_feature(THINKING_BINDING_CONTROLS_BETA)?;
    }
    if options
        .extra()
        .get("compaction")
        .is_some_and(|value| !value.is_null())
    {
        requirements = requirements.with_beta_feature(ON_DEMAND_COMPACTION_BETA)?;
    }
    for part in request
        .messages
        .iter()
        .flat_map(|message| message.content())
    {
        let ContentPart::ProviderOpaque(item) = part.content() else {
            continue;
        };
        if item.kind() == OPAQUE_CONTENT_BLOCK_KIND
            && item.provenance().protocol().as_str() == PROTOCOL_ID
            && item.data()["type"] == "compaction"
        {
            let beta = if item.data()["signature"].is_string() {
                ON_DEMAND_COMPACTION_BETA
            } else {
                COMPACTION_BETA
            };
            requirements = requirements.with_beta_feature(beta)?;
        }
    }
    Ok(requirements)
}

/// Fill in each missing reasoning control without replacing explicit Claude options.
pub(crate) fn prepare_claude_reasoning(
    model: &ModelId,
    request: &LanguageRequest,
    options: &mut MessagesCallOptions,
) -> Result<(), Error> {
    let (mut thinking, effort) = resolve_effective_reasoning(
        request.generation.reasoning,
        options.thinking(),
        options.output_effort(),
    )?;
    let reasoning_model = claude_reasoning_model(model.as_str());
    let is_claude_5_6 = matches!(reasoning_model, CLAUDE_OPUS_5_6 | CLAUDE_SONNET_5_6);
    if is_claude_5_6 && request.generation.max_output_tokens != Some(0) {
        if thinking.is_none() {
            thinking = Some(ThinkingConfig::adaptive());
        }
        if matches!(
            thinking,
            Some(ThinkingConfig::Enabled { .. } | ThinkingConfig::Adaptive { .. })
        ) && !options
            .extra()
            .get("thinking_block_binding")
            .is_some_and(|value| !value.is_null())
        {
            let mut extra = options.extra().clone();
            extra.insert(
                "thinking_block_binding".to_string(),
                serde_json::json!(ThinkingBlockBinding::drop_block()),
            );
            *options = std::mem::take(options).with_extra(extra);
        }
    }
    if let Some(thinking) = thinking {
        *options = std::mem::take(options).with_thinking(thinking);
    }
    if let Some(effort) = effort {
        *options = std::mem::take(options).with_output_effort(effort);
    }
    let forced_tool = matches!(
        request.tool_choice,
        Some(ToolChoice::Required | ToolChoice::Named { .. })
    );
    validate_claude_reasoning(reasoning_model, forced_tool, thinking, effort)?;
    if let Some(ServerFallbacks::Explicit(fallbacks)) = options.fallbacks() {
        for fallback in fallbacks {
            validate_claude_reasoning(
                fallback.model_name(),
                forced_tool,
                fallback.thinking(),
                fallback.output_config().and_then(|config| config.effort()),
            )?;
        }
    }

    if options
        .task_budget()
        .is_some_and(|budget| budget.total() < 20_000)
        && matches!(
            reasoning_model,
            CLAUDE_OPUS_5_6
                | CLAUDE_SONNET_5_6
                | CLAUDE_FABLE_5_2
                | CLAUDE_FABLE_5_1
                | CLAUDE_FABLE_5
                | CLAUDE_MYTHOS_5_2
                | CLAUDE_MYTHOS_5_1
                | CLAUDE_MYTHOS_5
                | CLAUDE_MYTHOS_PREVIEW
                | CLAUDE_OPUS_5_5
                | CLAUDE_OPUS_5
                | CLAUDE_OPUS_4_8
                | CLAUDE_OPUS_4_7
                | CLAUDE_SONNET_5_5
                | CLAUDE_HAIKU_5_5
        )
    {
        return Err(Error::invalid_input(
            "Claude task budgets require at least 20000 tokens on this model",
        ));
    }
    Ok(())
}

#[cfg(feature = "vertex")]
pub(crate) fn claude_reasoning_model(model: &str) -> &str {
    match model {
        crate::vertex::CLAUDE_HAIKU_4_5_20251001 => CLAUDE_HAIKU_4_5_20251001,
        _ => model,
    }
}

#[cfg(not(feature = "vertex"))]
fn claude_reasoning_model(model: &str) -> &str {
    model
}

pub(crate) fn validate_claude_reasoning(
    model: &str,
    forced_tool: bool,
    thinking: Option<ThinkingConfig>,
    effort: Option<OutputEffort>,
) -> Result<(), Error> {
    resolve_effective_reasoning(None, thinking, effort)?;
    let always_adaptive = matches!(
        model,
        CLAUDE_OPUS_5_6
            | CLAUDE_SONNET_5_6
            | CLAUDE_OPUS_5_5
            | CLAUDE_FABLE_5_2
            | CLAUDE_FABLE_5_1
            | CLAUDE_FABLE_5
            | CLAUDE_MYTHOS_5_2
            | CLAUDE_MYTHOS_5_1
            | CLAUDE_MYTHOS_5
    );
    if always_adaptive
        && matches!(
            thinking,
            Some(
                ThinkingConfig::Disabled
                    | ThinkingConfig::Enabled { .. }
                    | ThinkingConfig::BetweenTools
            )
        )
    {
        return Err(Error::invalid_input(
            "this Claude model requires adaptive thinking",
        ));
    }
    // The legacy thinking guide excludes manual budgets from Claude 4.7 onward.
    // https://platform.claude.com/docs/en/build-with-claude/extended-thinking (2026-12-07)
    if matches!(
        model,
        CLAUDE_OPUS_5
            | CLAUDE_SONNET_5
            | CLAUDE_OPUS_4_8
            | CLAUDE_OPUS_4_7
            | CLAUDE_SONNET_5_5
            | CLAUDE_HAIKU_5_5
    ) && matches!(thinking, Some(ThinkingConfig::Enabled { .. }))
    {
        return Err(Error::invalid_input(
            "this Claude model does not support a manual thinking budget",
        ));
    }
    if thinking == Some(ThinkingConfig::Disabled) {
        if model == CLAUDE_SONNET_5_5 {
            return Err(Error::invalid_input(
                "Claude Sonnet 5.5 uses between_tools for its lowest thinking mode",
            ));
        }
        if matches!(model, CLAUDE_HAIKU_5_5 | CLAUDE_OPUS_5)
            && matches!(effort, Some(OutputEffort::XHigh | OutputEffort::Max))
        {
            return Err(Error::invalid_input(
                "this Claude model cannot disable thinking at xhigh or max effort",
            ));
        }
    }
    if thinking == Some(ThinkingConfig::BetweenTools)
        && matches!(
            model,
            CLAUDE_HAIKU_5_5
                | CLAUDE_OPUS_5
                | CLAUDE_SONNET_5
                | CLAUDE_OPUS_4_8
                | CLAUDE_OPUS_4_7
                | CLAUDE_OPUS_4_6
                | CLAUDE_SONNET_4_6
                | CLAUDE_HAIKU_4_5
                | CLAUDE_HAIKU_4_5_20251001
                | CLAUDE_MYTHOS_PREVIEW
        )
    {
        return Err(Error::invalid_input(
            "between_tools is unsupported for this Claude model or effort",
        ));
    }
    if forced_tool
        && (matches!(thinking, Some(ThinkingConfig::Enabled { .. }))
            || matches!(
                model,
                CLAUDE_OPUS_5_6
                    | CLAUDE_SONNET_5_6
                    | CLAUDE_OPUS_5_5
                    | CLAUDE_SONNET_5_5
                    | CLAUDE_FABLE_5_2
                    | CLAUDE_MYTHOS_5_2
                    | CLAUDE_FABLE_5_1
                    | CLAUDE_MYTHOS_5_1
            ))
    {
        return Err(Error::invalid_input(
            "forced tool choice is incompatible with this Claude model or thinking mode",
        ));
    }
    Ok(())
}

/// Suppress new tool declarations and tool changes, preserving historical calls and results.
pub(crate) fn suppress_request_tools(request: &mut LanguageRequest) -> Result<(), Error> {
    request.tools.clear();
    request.tool_choice = None;
    let mut messages = Vec::with_capacity(request.messages.len());
    for mut message in request.messages.drain(..) {
        if message.role() == MessageRole::System && !message.content().is_empty() {
            let content = message.content_mut();
            for part in std::mem::take(content) {
                if matches!(part.content(), ContentPart::Text { text } if text.is_empty())
                    && AnthropicAnnotationResolver
                        .resolve_content(part.annotations())?
                        .tool_change()
                        .is_some()
                {
                    continue;
                }
                content.push(part);
            }
            if content.is_empty() {
                continue;
            }
        }
        messages.push(message);
    }
    request.messages = messages;
    Ok(())
}

fn has_file_references(request: &LanguageRequest) -> Result<bool, Error> {
    for message in &request.messages {
        for part in message.content() {
            let annotation = part
                .annotations()
                .decode::<AnthropicContentOptions>()
                .map_err(annotation_error)?;
            if annotation
                .as_ref()
                .and_then(AnthropicContentOptions::file)
                .is_some()
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn has_mid_conversation_tool_changes(request: &LanguageRequest) -> Result<bool, Error> {
    let mut conversation_started = false;
    let mut has_tool_changes = false;
    for message in &request.messages {
        match message.role() {
            MessageRole::System if conversation_started => {
                for part in message.content() {
                    let annotation = part
                        .annotations()
                        .decode::<AnthropicContentOptions>()
                        .map_err(annotation_error)?;
                    has_tool_changes |= annotation
                        .as_ref()
                        .and_then(AnthropicContentOptions::tool_change)
                        .is_some();
                }
            }
            MessageRole::User | MessageRole::Assistant | MessageRole::Tool => {
                conversation_started = true;
            }
            _ => {}
        }
    }
    Ok(has_tool_changes)
}

fn annotation_error(source: siumai_core::ProviderAnnotationError) -> Error {
    Error::new(ErrorKind::InvalidInput, "invalid Anthropic annotation").with_source(source)
}

#[cfg(test)]
mod tests {
    use siumai_core::{
        ApiModeId, ContentPart, LanguageRequest, Message, MessageRole, ModelId, OpaqueProviderItem,
        PlatformId, ProtocolId, ProviderId, ProviderProvenance, ProviderScope, ReplayDomain,
        ReplayDomainId,
    };
    use siumai_protocol_anthropic::messages::{
        AdvisorToolOptions, AnthropicTool, AnthropicToolReference, CompactionEdit,
        ComputerToolOptions, ContainerSkill, ContextManagement, InferenceGeo, InferenceSpeed,
        McpServer, McpToolsetOptions, MessagesContainer, MidConversationToolChange, OutputEffort,
        ServerFallback, ServerFallbacks, ThinkingConfig, TokenTaskBudget,
    };

    use super::*;

    fn replay_item(data: serde_json::Value) -> OpaqueProviderItem {
        let scope = ProviderScope::new(ProviderId::new("anthropic").expect("provider"))
            .with_platform(PlatformId::new("anthropic-api").expect("platform"))
            .with_protocol(ProtocolId::new(PROTOCOL_ID).expect("protocol"))
            .with_api_mode(ApiModeId::new("messages").expect("API mode"))
            .with_replay_domain(
                ReplayDomain::official(
                    ReplayDomainId::new("anthropic-api").expect("replay domain"),
                )
                .with_caller_scope(ReplayDomainId::new("workspace-a").expect("caller scope")),
            );
        let provenance =
            ProviderProvenance::from_scope(&scope, ModelId::new("future-model").expect("model"))
                .expect("provenance");
        OpaqueProviderItem::builder(provenance, OPAQUE_CONTENT_BLOCK_KIND, data)
            .build()
            .expect("opaque item")
    }

    #[test]
    fn preparation_collects_fallback_and_anthropic_tool_beta_contracts() {
        let fallback = ServerFallback::new(CLAUDE_OPUS_5)
            .expect("fallback")
            .with_speed(InferenceSpeed::Fast);
        let mut options = MessagesCallOptions::new()
            .with_fallbacks(ServerFallbacks::explicit(vec![fallback]).expect("fallback chain"))
            .with_mcp_servers(vec![
                McpServer::new("company-tools", "https://mcp.example.test/events")
                    .expect("MCP server"),
            ]);
        let mut request = LanguageRequest::new(vec![Message::text(MessageRole::User, "tools")]);
        request.tools = vec![
            AnthropicToolOptions::for_tool(AnthropicTool::advisor_20260301(
                AdvisorToolOptions::new("advisor-model").expect("advisor"),
            ))
            .into_tool_spec()
            .expect("advisor tool"),
            AnthropicToolOptions::for_tool(AnthropicTool::mcp_toolset(
                McpToolsetOptions::new("company-tools").expect("MCP toolset"),
            ))
            .into_tool_spec()
            .expect("MCP tool"),
            AnthropicToolOptions::for_tool(AnthropicTool::computer_20251124(
                ComputerToolOptions::new(1_024, 768),
            ))
            .into_tool_spec()
            .expect("computer tool"),
        ];

        let requirements = AnthropicRequestPolicy::default()
            .prepare(
                &ModelId::new("future-model").expect("model"),
                &request,
                &mut options,
            )
            .expect("requirements");
        assert_eq!(
            requirements.beta_features().collect::<Vec<_>>(),
            vec![
                ADVISOR_TOOL_BETA,
                COMPUTER_USE_BETA,
                FAST_MODE_BETA,
                MCP_CLIENT_BETA,
                SERVER_FALLBACK_BETA,
            ]
        );
    }

    #[test]
    fn replayed_mcp_and_advisor_blocks_derive_each_beta_contract_once() {
        let request = LanguageRequest::new(vec![Message::new(
            MessageRole::Assistant,
            [
                ContentPart::ProviderOpaque(replay_item(serde_json::json!({
                    "type": "mcp_tool_use",
                    "id": "mcp_use",
                    "name": "lookup",
                    "server_name": "knowledge",
                    "input": {}
                }))),
                ContentPart::ProviderOpaque(replay_item(serde_json::json!({
                    "type": "mcp_tool_result",
                    "tool_use_id": "mcp_use",
                    "content": "ok"
                }))),
                ContentPart::ProviderOpaque(replay_item(serde_json::json!({
                    "type": "server_tool_use",
                    "id": "advisor_use",
                    "name": "advisor",
                    "input": {}
                }))),
                ContentPart::ProviderOpaque(replay_item(serde_json::json!({
                    "type": "advisor_tool_result",
                    "tool_use_id": "advisor_use",
                    "content": {"type": "advisor_result", "answer": "ok"}
                }))),
            ],
        )]);

        let requirements = AnthropicRequestPolicy::default()
            .prepare(
                &ModelId::new("future-model").expect("model"),
                &request,
                &mut MessagesCallOptions::new(),
            )
            .expect("history-derived beta requirements");

        assert_eq!(
            requirements.beta_features().collect::<Vec<_>>(),
            vec![ADVISOR_TOOL_BETA, MCP_CLIENT_BETA]
        );
    }

    #[test]
    fn preparation_collects_current_option_betas_once_for_a_future_model() {
        let mut options = MessagesCallOptions::new()
            .with_speed(InferenceSpeed::Fast)
            .with_task_budget(TokenTaskBudget::new(1_024).expect("task budget"))
            .with_context_management(
                siumai_protocol_anthropic::messages::ContextManagement::new()
                    .with_edit(CompactionEdit::new()),
            )
            .with_container(
                MessagesContainer::configured()
                    .with_skill(ContainerSkill::custom("skill_1").expect("skill"))
                    .expect("container"),
            )
            .with_mcp_servers(vec![
                McpServer::new("company-tools", "https://mcp.example.test/events")
                    .expect("MCP server"),
            ]);
        let mut request = LanguageRequest::new(vec![Message::user("tools")]);
        request.tools = vec![
            AnthropicToolOptions::for_tool(AnthropicTool::CodeExecution20260521)
                .into_tool_spec()
                .expect("code execution"),
            AnthropicToolOptions::for_tool(AnthropicTool::mcp_toolset(
                McpToolsetOptions::new("company-tools").expect("MCP toolset"),
            ))
            .into_tool_spec()
            .expect("MCP tool"),
        ];

        let requirements = AnthropicRequestPolicy::default()
            .prepare(
                &ModelId::new("future-claude").expect("model"),
                &request,
                &mut options,
            )
            .expect("requirements");
        assert_eq!(
            requirements.beta_features().collect::<Vec<_>>(),
            vec![
                COMPACTION_BETA,
                MCP_CLIENT_BETA,
                SKILLS_BETA,
                TASK_BUDGET_BETA,
            ]
        );
    }

    #[test]
    fn explicit_options_are_not_rejected_from_model_name_predictions() {
        let mut request = LanguageRequest::new(vec![Message::user("caller intent")]);
        request.generation.max_output_tokens = Some(200_000);
        request.generation.temperature = Some(0.4);
        request.generation.top_p = Some(0.5);
        let mut options = MessagesCallOptions::new()
            .with_thinking(ThinkingConfig::enabled(2_048))
            .with_output_effort(OutputEffort::Max)
            .with_task_budget(TokenTaskBudget::new(20_000).expect("task budget"))
            .with_top_k(32)
            .with_speed(InferenceSpeed::Fast)
            .with_inference_geo(InferenceGeo::Us)
            .with_context_management(ContextManagement::new().with_edit(CompactionEdit::new()));

        let requirements = AnthropicRequestPolicy::default()
            .prepare(
                &ModelId::new("claude-haiku-4-5-future").expect("model"),
                &request,
                &mut options,
            )
            .expect("request policy must preserve explicit caller intent");

        assert!(
            !requirements
                .beta_features()
                .any(|feature| feature == FAST_MODE_BETA)
        );
        assert!(
            requirements
                .beta_features()
                .any(|feature| feature == COMPACTION_BETA)
        );
    }

    #[test]
    fn mid_conversation_system_message_needs_no_beta() {
        let request = LanguageRequest::new(vec![
            Message::text(MessageRole::User, "start"),
            Message::text(MessageRole::System, "updated policy"),
        ]);
        let requirements = AnthropicRequestPolicy::default()
            .prepare(
                &ModelId::new("future-claude").expect("model"),
                &request,
                &mut MessagesCallOptions::new(),
            )
            .expect("native mid-conversation system message");

        assert!(requirements.beta_features().next().is_none());
    }

    #[test]
    fn future_model_tool_changes_keep_only_their_feature_beta() {
        let anchor = AnthropicContentOptions::tool_change_part(MidConversationToolChange::remove(
            AnthropicToolReference::tool("lookup").expect("tool reference"),
        ))
        .expect("tool-change anchor");
        let mut request = LanguageRequest::new(vec![Message::text(MessageRole::User, "start")]);
        request
            .messages
            .push(Message::new(MessageRole::System, [anchor]));
        request.tools.push(
            siumai_core::ToolSpec::new("lookup", None, serde_json::json!({"type": "object"}))
                .expect("tool"),
        );
        let requirements = AnthropicRequestPolicy::default()
            .prepare(
                &ModelId::new("future-claude").expect("model"),
                &request,
                &mut MessagesCallOptions::new(),
            )
            .expect("supported tool changes");
        assert_eq!(
            requirements.beta_features().collect::<Vec<_>>(),
            vec![MID_CONVERSATION_TOOL_CHANGES_BETA]
        );
    }
}
