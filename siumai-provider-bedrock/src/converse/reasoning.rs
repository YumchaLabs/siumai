use serde_json::{Map, Value, json};
use siumai_core::{Error, GenerationConfig, LanguageRequest, ReasoningEffort, ToolChoice};

use crate::models::{
    AMAZON_NOVA_2_LITE, AMAZON_NOVA_LITE, AMAZON_NOVA_MICRO, AMAZON_NOVA_PRO, CLAUDE_FABLE_5_2,
    CLAUDE_HAIKU_4_5, CLAUDE_HAIKU_5_5, CLAUDE_MYTHOS_5_2, CLAUDE_OPUS_4_6, CLAUDE_OPUS_4_7,
    CLAUDE_OPUS_4_8, CLAUDE_OPUS_5, CLAUDE_OPUS_5_5, CLAUDE_SONNET_4_6, CLAUDE_SONNET_5,
    CLAUDE_SONNET_5_5,
};
use crate::options::normalized_key;
use crate::{BedrockReasoningConfig, BedrockReasoningEffort};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClaudeThinking {
    Manual,
    ManualOrAdaptive,
    AdaptiveOrDisabled,
    AdaptiveRequired,
}

fn claude_thinking(model: &str) -> Option<ClaudeThinking> {
    use ClaudeThinking::*;

    Some(match model {
        CLAUDE_FABLE_5_2 | CLAUDE_MYTHOS_5_2 | CLAUDE_SONNET_5_5 | CLAUDE_OPUS_5_5 => {
            AdaptiveRequired
        }
        CLAUDE_OPUS_4_7 | CLAUDE_OPUS_4_8 | CLAUDE_OPUS_5 | CLAUDE_SONNET_5 | CLAUDE_HAIKU_5_5 => {
            AdaptiveOrDisabled
        }
        CLAUDE_SONNET_4_6 | CLAUDE_OPUS_4_6 => ManualOrAdaptive,
        CLAUDE_HAIKU_4_5
        | "anthropic.claude-sonnet-4-5-20250929-v1:0"
        | "anthropic.claude-sonnet-4-20250514-v1:0"
        | "anthropic.claude-opus-4-5-20251101-v1:0"
        | "anthropic.claude-opus-4-1-20250805-v1:0"
        | "anthropic.claude-opus-4-20250514-v1:0" => Manual,
        _ => return None,
    })
}

pub(super) fn encode(
    model: &str,
    generation: &GenerationConfig,
    explicit: Option<BedrockReasoningConfig>,
    additional: &mut Map<String, Value>,
) -> Result<(), Error> {
    use BedrockReasoningConfig as Native;
    use BedrockReasoningEffort as Effort;

    let claude = claude_thinking(model);
    let requested = generation.reasoning;
    let effort = match requested {
        Some(ReasoningEffort::Low) => Some(Effort::Low),
        Some(ReasoningEffort::Medium) => Some(Effort::Medium),
        Some(ReasoningEffort::High) => Some(Effort::High),
        Some(ReasoningEffort::XHigh) => Some(Effort::XHigh),
        Some(ReasoningEffort::Max) => Some(Effort::Max),
        Some(ReasoningEffort::Minimal) => {
            return Err(Error::unsupported(
                "Bedrock has no verified minimal reasoning effort mapping",
            ));
        }
        _ => None,
    };
    let setting = if let Some(explicit) = explicit {
        let agrees = match (requested, explicit) {
            (None, _) | (Some(ReasoningEffort::None), Native::Disabled | Native::NovaDisabled) => {
                true
            }
            (_, Native::Effort(native) | Native::NovaEffort(native)) => effort == Some(native),
            _ => false,
        };
        if !agrees {
            return Err(Error::invalid_input(
                "portable reasoning conflicts with the selected Bedrock reasoning option",
            ));
        }
        explicit
    } else if requested.is_some() {
        match model {
            _ if claude.is_some_and(|mode| mode != ClaudeThinking::Manual) => {
                effort.map_or(Native::Disabled, Native::Effort)
            }
            AMAZON_NOVA_2_LITE => effort.map_or(Native::NovaDisabled, Native::NovaEffort),
            _ => {
                return Err(Error::unsupported(
                    "this model requires an explicit Bedrock reasoning option",
                ));
            }
        }
    } else {
        return Ok(());
    };
    if additional.keys().any(|key| {
        matches!(
            normalized_key(key).as_str(),
            "thinking" | "reasoning" | "reasoningconfig" | "reasoningeffort"
        )
    }) {
        return Err(Error::invalid_input(
            "Bedrock reasoning conflicts with additional model request fields",
        ));
    }
    if let Some(output) = additional.get("output_config")
        && (!output.is_object() || output.get("effort").is_some())
    {
        return Err(Error::invalid_input(
            "Bedrock reasoning conflicts with additional output_config",
        ));
    }
    match setting {
        Native::Disabled => {
            if claude == Some(ClaudeThinking::AdaptiveRequired) {
                return Err(Error::unsupported(
                    "this Bedrock Claude model cannot disable thinking",
                ));
            }
            additional.insert("thinking".into(), json!({"type": "disabled"}));
        }
        Native::BudgetTokens(budget) => {
            if matches!(
                claude,
                Some(ClaudeThinking::AdaptiveOrDisabled | ClaudeThinking::AdaptiveRequired)
            ) {
                return Err(Error::unsupported(
                    "this Bedrock Claude model requires adaptive thinking instead of a manual budget",
                ));
            }
            additional.insert(
                "thinking".into(),
                json!({"type": "enabled", "budget_tokens": budget}),
            );
        }
        Native::Adaptive | Native::Effort(_) => {
            if claude == Some(ClaudeThinking::Manual) {
                return Err(Error::unsupported(
                    "this Bedrock Claude model does not support adaptive thinking",
                ));
            }
            additional.insert("thinking".into(), json!({"type": "adaptive"}));
            if let Native::Effort(effort) = setting {
                let output = additional
                    .entry("output_config")
                    .or_insert_with(|| json!({}));
                output["effort"] = json!(effort);
            }
        }
        Native::NovaDisabled => {
            additional.insert("reasoningConfig".into(), json!({"type": "disabled"}));
        }
        Native::NovaEffort(effort) => {
            if matches!(effort, Effort::XHigh | Effort::Max) {
                return Err(Error::invalid_input(
                    "Nova extended thinking accepts low, medium, or high effort",
                ));
            }
            additional.insert(
                "reasoningConfig".into(),
                json!({"type": "enabled", "maxReasoningEffort": effort}),
            );
        }
    }
    Ok(())
}

pub(super) fn validate_combinations(
    model: &str,
    request: &LanguageRequest,
    fields: &Map<String, Value>,
) -> Result<(), Error> {
    let generation = &request.generation;
    let has_native = |parameter| fields.keys().any(|key| normalized_key(key) == parameter);
    let temperature = generation.temperature.is_some() || has_native("temperature");
    let top_p = generation.top_p.is_some() || has_native("topp");
    if model == CLAUDE_HAIKU_4_5 && temperature && top_p {
        return Err(Error::invalid_input(
            "Bedrock Claude Haiku 4.5 accepts temperature or topP, but not both",
        ));
    }
    if model == CLAUDE_SONNET_5_5
        && matches!(
            request.tool_choice,
            Some(ToolChoice::Named { .. } | ToolChoice::Required)
        )
    {
        return Err(Error::unsupported(
            "Bedrock Claude Sonnet 5.5 thinking does not support forced tool choice",
        ));
    }
    if let Some(config) = fields.get("reasoningConfig")
        && config.get("type").and_then(Value::as_str) == Some("enabled")
        && config.get("maxReasoningEffort").and_then(Value::as_str) == Some("high")
        && (temperature
            || top_p
            || has_native("topk")
            || (model == AMAZON_NOVA_2_LITE
                && (generation.max_output_tokens.is_some() || has_native("maxtokens"))))
    {
        return Err(Error::invalid_input(
            "Bedrock Nova high reasoning is incompatible with the supplied inference parameters",
        ));
    }
    if let Some(thinking) = fields.get("thinking")
        && thinking.get("type").and_then(Value::as_str) == Some("enabled")
        && let Some(budget) = thinking.get("budget_tokens").and_then(Value::as_u64)
        && generation
            .max_output_tokens
            .is_some_and(|maximum| maximum <= budget)
        && !interleaved(model, request, fields)
    {
        return Err(Error::invalid_input(
            "Bedrock thinking budget must be lower than maxTokens outside interleaved thinking",
        ));
    }
    Ok(())
}

fn interleaved(model: &str, request: &LanguageRequest, fields: &Map<String, Value>) -> bool {
    matches!(
        model,
        CLAUDE_HAIKU_4_5
            | CLAUDE_SONNET_4_6
            | CLAUDE_OPUS_4_6
            | "anthropic.claude-sonnet-4-5-20250929-v1:0"
            | "anthropic.claude-sonnet-4-20250514-v1:0"
            | "anthropic.claude-opus-4-5-20251101-v1:0"
            | "anthropic.claude-opus-4-1-20250805-v1:0"
            | "anthropic.claude-opus-4-20250514-v1:0"
    ) && !request.tools.is_empty()
        && fields
            .get("anthropic_beta")
            .and_then(Value::as_array)
            .is_some_and(|betas| {
                betas
                    .iter()
                    .any(|beta| beta.as_str() == Some("interleaved-thinking-2025-05-14"))
            })
}

pub(super) fn nova_top_k(
    model: &str,
    value: u8,
    fields: &mut Map<String, Value>,
) -> Result<(), Error> {
    if !matches!(
        model,
        AMAZON_NOVA_LITE | AMAZON_NOVA_MICRO | AMAZON_NOVA_PRO | "amazon.nova-premier-v1:0"
    ) {
        return Err(Error::unsupported(
            "nova_top_k requires a Bedrock Nova v1 understanding model",
        ));
    }
    if fields.keys().any(|key| normalized_key(key) == "topk") {
        return Err(Error::invalid_input(
            "nova_top_k conflicts with an additional topK field",
        ));
    }
    fields.insert("inferenceConfig".into(), json!({"topK": value}));
    Ok(())
}
