use serde_json::{Map, Value, json};
use siumai_core::{Error, GenerationConfig, LanguageRequest, ReasoningEffort, ToolChoice};

use crate::models::{
    AMAZON_NOVA_2_LITE, CLAUDE_FABLE_5_2, CLAUDE_HAIKU_4_5, CLAUDE_HAIKU_5_5, CLAUDE_MYTHOS_5_2,
    CLAUDE_OPUS_4_6, CLAUDE_OPUS_4_7, CLAUDE_OPUS_4_8, CLAUDE_OPUS_5, CLAUDE_OPUS_5_5,
    CLAUDE_OPUS_5_6, CLAUDE_SONNET_4_6, CLAUDE_SONNET_5, CLAUDE_SONNET_5_5, CLAUDE_SONNET_5_6,
    is_claude_model, is_nova_v1_understanding, matches_model_prefix,
};
use crate::options::normalized_key;
use crate::{
    BedrockModelFamily, BedrockReasoningConfig, BedrockReasoningEffort, BedrockThinkingDisplay,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClaudeThinking {
    Manual,
    ManualOrAdaptive,
    AdaptiveOrDisabled,
    AdaptiveRequired,
}

fn claude_thinking(model: &str) -> Option<ClaudeThinking> {
    use ClaudeThinking::*;

    if [
        CLAUDE_FABLE_5_2,
        CLAUDE_MYTHOS_5_2,
        CLAUDE_SONNET_5_5,
        CLAUDE_OPUS_5_5,
        CLAUDE_SONNET_5_6,
        CLAUDE_OPUS_5_6,
    ]
    .into_iter()
    .any(|known| matches_model_prefix(model, known))
    {
        return Some(AdaptiveRequired);
    }
    if [
        CLAUDE_OPUS_4_7,
        CLAUDE_OPUS_4_8,
        CLAUDE_OPUS_5,
        CLAUDE_SONNET_5,
        CLAUDE_HAIKU_5_5,
    ]
    .into_iter()
    .any(|known| matches_model_prefix(model, known))
    {
        return Some(AdaptiveOrDisabled);
    }
    if [CLAUDE_SONNET_4_6, CLAUDE_OPUS_4_6]
        .into_iter()
        .any(|known| matches_model_prefix(model, known))
    {
        return Some(ManualOrAdaptive);
    }
    Some(match model {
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
    family: Option<BedrockModelFamily>,
    generation: &GenerationConfig,
    explicit: Option<BedrockReasoningConfig>,
    display: Option<BedrockThinkingDisplay>,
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
            (None, _)
            | (
                Some(ReasoningEffort::None),
                Native::Disabled | Native::NovaDisabled | Native::BetweenTools,
            ) => true,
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
        if claude.is_some_and(|mode| mode != ClaudeThinking::Manual)
            || (claude.is_none() && family == Some(BedrockModelFamily::Anthropic))
        {
            effort.map_or(Native::Disabled, Native::Effort)
        } else if model == AMAZON_NOVA_2_LITE || family == Some(BedrockModelFamily::AmazonNova) {
            effort.map_or(Native::NovaDisabled, Native::NovaEffort)
        } else {
            return Err(Error::unsupported(
                "this model requires an explicit Bedrock reasoning option",
            ));
        }
    } else {
        if display.is_some() {
            return Err(Error::invalid_input(
                "Bedrock thinking_display requires enabled or adaptive Claude thinking",
            ));
        }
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
    if display.is_some()
        && !matches!(
            setting,
            Native::BudgetTokens(_) | Native::Adaptive | Native::Effort(_)
        )
    {
        return Err(Error::invalid_input(
            "Bedrock thinking_display requires enabled or adaptive Claude thinking",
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
        Native::BetweenTools => {
            if claude == Some(ClaudeThinking::Manual)
                || family == Some(BedrockModelFamily::AmazonNova)
            {
                return Err(Error::unsupported(
                    "this Bedrock model does not support between_tools thinking",
                ));
            }
            additional.insert("thinking".into(), json!({"type": "between_tools"}));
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
            let mut thinking = json!({"type": "enabled", "budget_tokens": budget});
            if let Some(display) = display {
                thinking["display"] = json!(display);
            }
            additional.insert("thinking".into(), thinking);
        }
        Native::Adaptive | Native::Effort(_) => {
            if claude == Some(ClaudeThinking::Manual) {
                return Err(Error::unsupported(
                    "this Bedrock Claude model does not support adaptive thinking",
                ));
            }
            let mut thinking = json!({"type": "adaptive"});
            if let Some(display) = display {
                thinking["display"] = json!(display);
            }
            additional.insert("thinking".into(), thinking);
            if let Native::Effort(effort) = setting {
                let output = additional
                    .entry("output_config")
                    .or_insert_with(|| json!({}));
                output["effort"] = json!(effort);
            }
        }
        Native::NovaDisabled => {
            if is_claude_model(model, family) {
                return Err(Error::unsupported(
                    "Nova reasoning options require an Amazon Nova model on Bedrock",
                ));
            }
            additional.insert("reasoningConfig".into(), json!({"type": "disabled"}));
        }
        Native::NovaEffort(effort) => {
            if is_claude_model(model, family) {
                return Err(Error::unsupported(
                    "Nova reasoning options require an Amazon Nova model on Bedrock",
                ));
            }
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
    if [CLAUDE_SONNET_5_5, CLAUDE_SONNET_5_6, CLAUDE_OPUS_5_6]
        .into_iter()
        .any(|known| matches_model_prefix(model, known))
        && matches!(
            request.tool_choice,
            Some(ToolChoice::Named { .. } | ToolChoice::Required)
        )
    {
        return Err(Error::unsupported(
            "this Bedrock Claude model does not support forced tool choice with thinking",
        ));
    }
    if let Some(config) = fields.get("reasoningConfig")
        && config.get("type").and_then(Value::as_str) == Some("enabled")
        && config.get("maxReasoningEffort").and_then(Value::as_str) == Some("high")
        && (temperature
            || top_p
            || generation.top_k.is_some()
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

fn insert_nova_top_k(fields: &mut Map<String, Value>, top_k: u32) -> Result<(), Error> {
    if fields.keys().any(|key| normalized_key(key) == "topk") {
        return Err(Error::invalid_input(
            "top_k conflicts with an additional topK field",
        ));
    }
    if let Some(existing) = fields.get_mut("inferenceConfig") {
        let Some(object) = existing.as_object_mut() else {
            return Err(Error::invalid_input(
                "Bedrock additional inferenceConfig must be a JSON object",
            ));
        };
        if object.keys().any(|key| normalized_key(key) == "topk") {
            return Err(Error::invalid_input(
                "top_k conflicts with an additional inferenceConfig.topK field",
            ));
        }
        object.insert("topK".into(), json!(top_k));
    } else {
        fields.insert("inferenceConfig".into(), json!({"topK": top_k}));
    }
    Ok(())
}

pub(super) fn encode_top_k(
    model: &str,
    family: Option<BedrockModelFamily>,
    portable_top_k: Option<u32>,
    nova_top_k_opt: Option<u8>,
    fields: &mut Map<String, Value>,
) -> Result<(), Error> {
    if portable_top_k == Some(0) {
        return Err(Error::invalid_input("Bedrock top_k must be at least 1"));
    }
    if let Some(value) = nova_top_k_opt {
        if !(is_nova_v1_understanding(model) || family == Some(BedrockModelFamily::AmazonNova)) {
            return Err(Error::unsupported(
                "nova_top_k requires a Bedrock Nova v1 understanding model",
            ));
        }
        if value == 0 || value > 128 {
            return Err(Error::invalid_input(
                "Bedrock Nova top_k must be between 1 and 128",
            ));
        }
        if let Some(portable) = portable_top_k
            && portable != u32::from(value)
        {
            return Err(Error::invalid_input(
                "portable top_k conflicts with nova_top_k",
            ));
        }
        return insert_nova_top_k(fields, u32::from(value));
    }
    let Some(top_k) = portable_top_k else {
        return Ok(());
    };
    if is_claude_model(model, family) {
        if fields.keys().any(|key| normalized_key(key) == "topk") {
            return Err(Error::invalid_input(
                "portable top_k conflicts with an additional top_k field",
            ));
        }
        fields.insert("top_k".into(), json!(top_k));
        return Ok(());
    }
    if is_nova_v1_understanding(model) || family == Some(BedrockModelFamily::AmazonNova) {
        if top_k > 128 {
            return Err(Error::invalid_input(
                "Bedrock Nova top_k must be between 1 and 128",
            ));
        }
        return insert_nova_top_k(fields, top_k);
    }
    Err(Error::unsupported(
        "Bedrock Converse portable top_k requires an Anthropic Claude or Amazon Nova model",
    ))
}
