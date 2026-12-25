use siumai_compat_core::anthropic_compatible::{
    MessagesCallOptions, MessagesRequestPolicy, MessagesRequestRequirements,
};
use siumai_core::{
    ContentPart, Error, ErrorKind, LanguageRequest, MediaData, MessageRole, ModelId,
};
use siumai_protocol_anthropic::messages::{InferenceSpeed, OutputEffort, ThinkingConfig};

use super::annotations::{GoogleVertexAnthropicTool, GoogleVertexAnthropicToolOptions};
use super::models::*;
use crate::request_policy::{
    ADVANCED_TOOL_USE_BETA, COMPUTER_USE_20250124_BETA, COMPUTER_USE_BETA, context_requirements,
    prepare_claude_reasoning,
};

const MAX_OUTPUT_TOKENS_128K: u64 = 128_000;
const MAX_OUTPUT_TOKENS_64K: u64 = 64_000;

/// Structural and exact-model request restrictions for Claude models served through Vertex AI.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GoogleVertexAnthropicRequestPolicy;

impl MessagesRequestPolicy for GoogleVertexAnthropicRequestPolicy {
    fn prepare(
        &self,
        model: &ModelId,
        request: &LanguageRequest,
        options: &mut MessagesCallOptions,
    ) -> Result<MessagesRequestRequirements, Error> {
        prepare_claude_reasoning(model, request, options)?;
        validate_speed(
            model.as_str(),
            options.speed() == Some(InferenceSpeed::Fast),
        )?;
        validate_model_request(model, request, options)?;
        reject_mid_conversation_system_messages(request)?;
        reject_url_media(request)?;
        reject_unverified_options(options)?;

        if request
            .structured_output
            .as_ref()
            .is_some_and(|output| !output.strict)
        {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Claude on Vertex AI requires strict structured output",
            ));
        }
        let mut requirements = context_requirements(request, options)?;
        for tool in &request.tools {
            for caller in tool.allowed_callers() {
                if siumai_protocol_anthropic::messages::ToolCaller::from_wire_str(caller).is_none()
                {
                    return Err(invalid(
                        "tool allowed_callers contains an unsupported Anthropic caller",
                    ));
                }
            }
            if !tool.input_examples().is_empty() || !tool.allowed_callers().is_empty() {
                requirements = requirements.with_beta_feature(ADVANCED_TOOL_USE_BETA)?;
            }
            let annotation = tool
                .annotations()
                .decode::<GoogleVertexAnthropicToolOptions>()
                .map_err(|source| {
                    invalid("invalid Vertex Claude tool annotation").with_source(source)
                })?;
            let beta = match annotation
                .as_ref()
                .and_then(GoogleVertexAnthropicToolOptions::anthropic_tool)
            {
                Some(GoogleVertexAnthropicTool::Computer20250124(_)) => COMPUTER_USE_20250124_BETA,
                Some(GoogleVertexAnthropicTool::Computer20251124(_)) => COMPUTER_USE_BETA,
                _ => continue,
            };
            requirements = requirements.with_beta_feature(beta)?;
        }
        Ok(requirements)
    }
}

fn validate_model_request(
    model: &ModelId,
    request: &LanguageRequest,
    options: &MessagesCallOptions,
) -> Result<(), Error> {
    if uses_strict_sampling(model.as_str()) {
        if options.top_k().is_some() || request.generation.top_k.is_some() {
            return Err(invalid("Claude 4.7 and later do not accept top_k sampling"));
        }
        if request
            .generation
            .temperature
            .is_some_and(|temperature| temperature != 1.0)
        {
            return Err(invalid(
                "Claude 4.7 and later accept only the default temperature value of 1",
            ));
        }
        if request.generation.top_p.is_some_and(|top_p| top_p < 0.99) {
            return Err(invalid(
                "Claude 4.7 and later accept only the default top_p range of 0.99 to 1",
            ));
        }
    }

    validate_model_options(model.as_str(), options.thinking(), options.output_effort())?;
    validate_output_limit(model.as_str(), request.generation.max_output_tokens)
}

pub(super) fn validate_speed(model: &str, fast: bool) -> Result<(), Error> {
    // Google-managed availability, verified 2026-12-07.
    // https://platform.claude.com/docs/en/build-with-claude/fast-mode#feature-availability
    if fast && !matches!(model, CLAUDE_FABLE_5_2 | CLAUDE_MYTHOS_5_2) {
        return Err(Error::unsupported(
            "fast mode is not verified for this Vertex Claude model",
        ));
    }
    Ok(())
}

pub(super) fn validate_model_options(
    model: &str,
    thinking: Option<ThinkingConfig>,
    effort: Option<OutputEffort>,
) -> Result<(), Error> {
    match model {
        CLAUDE_HAIKU_4_5_20251001
        | CLAUDE_SONNET_4_5_20250929
        | CLAUDE_OPUS_4_1_20250805
        | CLAUDE_OPUS_4_20250514
        | CLAUDE_SONNET_4_20250514 => {
            if matches!(thinking, Some(ThinkingConfig::Adaptive { .. })) {
                return Err(invalid(
                    "adaptive thinking is not verified for this Vertex Claude model",
                ));
            }
            if effort.is_some() {
                return Err(invalid(
                    "output effort is not supported by this Vertex Claude model",
                ));
            }
        }
        CLAUDE_OPUS_4_5_20251101 => {
            if matches!(thinking, Some(ThinkingConfig::Adaptive { .. })) {
                return Err(invalid(
                    "adaptive thinking is not verified for Claude Opus 4.5 on Vertex AI",
                ));
            }
            if matches!(effort, Some(OutputEffort::XHigh | OutputEffort::Max)) {
                return Err(invalid(
                    "Claude Opus 4.5 supports low, medium, or high effort",
                ));
            }
        }
        CLAUDE_OPUS_4_6 | CLAUDE_SONNET_4_6 => {
            reject_xhigh_effort(effort)?;
        }
        _ => {}
    }
    Ok(())
}

fn validate_output_limit(model: &str, requested: Option<u64>) -> Result<(), Error> {
    let maximum = match model {
        CLAUDE_OPUS_5_6 | CLAUDE_SONNET_5_6 | CLAUDE_FABLE_5_2 | CLAUDE_FABLE_5_1
        | CLAUDE_FABLE_5 | CLAUDE_MYTHOS_5_2 | CLAUDE_MYTHOS_5_1 | CLAUDE_MYTHOS_5
        | CLAUDE_OPUS_5_5 | CLAUDE_OPUS_5 | CLAUDE_SONNET_5_5 | CLAUDE_SONNET_5
        | CLAUDE_HAIKU_5_5 | CLAUDE_OPUS_4_8 | CLAUDE_OPUS_4_7 | CLAUDE_OPUS_4_6
        | CLAUDE_SONNET_4_6 => Some(MAX_OUTPUT_TOKENS_128K),
        CLAUDE_HAIKU_4_5_20251001 => Some(MAX_OUTPUT_TOKENS_64K),
        _ => None,
    };
    if requested
        .zip(maximum)
        .is_some_and(|(value, max)| value > max)
    {
        return Err(invalid(
            "max_output_tokens exceeds the verified Vertex Claude model limit",
        ));
    }
    Ok(())
}

fn reject_mid_conversation_system_messages(request: &LanguageRequest) -> Result<(), Error> {
    let mut conversation_started = false;
    for message in &request.messages {
        match message.role() {
            MessageRole::System if conversation_started => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "mid-conversation system messages are not verified for Claude on Vertex AI",
                ));
            }
            MessageRole::User | MessageRole::Assistant | MessageRole::Tool => {
                conversation_started = true;
            }
            _ => {}
        }
    }
    Ok(())
}

fn reject_url_media(request: &LanguageRequest) -> Result<(), Error> {
    if request.messages.iter().any(|message| {
        message.content().iter().any(|part| match part.content() {
            ContentPart::Media(media) => matches!(&media.data, MediaData::Url(_)),
            ContentPart::ToolResult(result) => match &result.outcome {
                siumai_core::ToolOutcome::Parts { parts } => parts.iter().any(|item| {
                    matches!(
                        item,
                        siumai_core::ToolResultPart::Media(media)
                            if matches!(&media.data, MediaData::Url(_))
                    )
                }),
                _ => false,
            },
            _ => false,
        })
    }) {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "Claude on Vertex AI does not accept URL media sources",
        ));
    }
    Ok(())
}

fn reject_unverified_options(options: &MessagesCallOptions) -> Result<(), Error> {
    if options.fallbacks().is_some() {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "Anthropic server-side fallbacks are not supported by Vertex AI",
        ));
    }
    Ok(())
}

fn reject_xhigh_effort(effort: Option<OutputEffort>) -> Result<(), Error> {
    if effort == Some(OutputEffort::XHigh) {
        return Err(invalid(
            "Claude 4.6 supports low, medium, high, or max effort, not xhigh",
        ));
    }
    Ok(())
}

fn invalid(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}
