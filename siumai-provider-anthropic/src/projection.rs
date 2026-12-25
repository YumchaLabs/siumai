use http::header::HeaderValue;
use serde_json::Value;
use siumai_compat_core::anthropic_compatible::{
    MessagesRequestProjection, MessagesRequestProjectionContext, NativeMessagesRequestProjection,
    ProjectedMessagesRequest,
};
use siumai_core::{CallOptions, Error, Model};
use siumai_protocol_anthropic::messages::{
    OutputEffort, ThinkingConfig, validate_compaction_request,
};

use crate::request_policy::{
    FINE_GRAINED_TOOL_STREAMING_BETA, ON_DEMAND_COMPACTION_BETA, THINKING_BINDING_CONTROLS_BETA,
    THINKING_TITLES_BETA, THINKING_UPDATES_BETA, resolve_explicit_mcp_client_beta,
    validate_claude_reasoning,
};
const ANTHROPIC_BETA_HEADER: http::header::HeaderName =
    http::header::HeaderName::from_static("anthropic-beta");

pub(crate) struct AnthropicRequestProjection;

impl MessagesRequestProjection for AnthropicRequestProjection {
    fn project(
        &self,
        context: &MessagesRequestProjectionContext<'_>,
        body: Value,
    ) -> Result<ProjectedMessagesRequest, Error> {
        let betas = context
            .beta_header()
            .into_iter()
            .flat_map(|value| value.split(','));
        resolve_explicit_mcp_client_beta(betas.clone())?;
        validate_projected_compaction(&body, betas.clone())?;
        validate_toolset_betas(&body, betas)?;
        let (thinking, effort) = projected_reasoning(&body)?;
        let forced_tool = has_forced_tool(&body);
        validate_claude_reasoning(context.model().as_str(), forced_tool, thinking, effort)?;
        if let Some(fallbacks) = body["fallbacks"].as_array() {
            for fallback in fallbacks {
                if let Some(model) = fallback["model"].as_str() {
                    let (thinking, effort) = projected_reasoning(fallback)?;
                    validate_claude_reasoning(model, forced_tool, thinking, effort)?;
                }
            }
        }
        let beta_header = projected_reasoning_beta(&body, context.beta_header());
        let projected = NativeMessagesRequestProjection.project(context, body)?;
        if let Some(beta_header) = beta_header {
            let (target, body, headers) = projected.into_parts();
            let headers = headers
                .try_insert(ANTHROPIC_BETA_HEADER, reasoning_beta_value(&beta_header)?)
                .map_err(|source| {
                    Error::invalid_input("invalid Anthropic beta headers").with_source(source)
                })?;
            ProjectedMessagesRequest::new(target, body, headers)
        } else {
            Ok(projected)
        }
    }
}

pub(crate) fn projected_reasoning(
    body: &Value,
) -> Result<(Option<ThinkingConfig>, Option<OutputEffort>), Error> {
    let wire = &body["thinking"];
    let thinking = match wire["type"].as_str() {
        Some("disabled") => Some(ThinkingConfig::Disabled),
        Some("between_tools") => Some(ThinkingConfig::BetweenTools),
        Some("adaptive") => Some(ThinkingConfig::adaptive()),
        Some("enabled") => {
            let budget = wire["budget_tokens"].as_u64()
                .filter(|budget| *budget >= 1024)
                .filter(|budget| body["max_tokens"].as_u64().is_none_or(|max| *budget < max))
                .ok_or_else(|| Error::invalid_input("enabled thinking requires a budget of at least 1024 and less than max_tokens"))?;
            Some(ThinkingConfig::enabled(budget))
        }
        _ => None,
    };
    if matches!(
        thinking,
        Some(ThinkingConfig::Disabled | ThinkingConfig::BetweenTools)
    ) && !wire["display"].is_null()
    {
        return Err(Error::invalid_input(
            "this thinking mode does not accept a display setting",
        ));
    }
    if matches!(
        thinking,
        Some(
            ThinkingConfig::Adaptive { .. }
                | ThinkingConfig::Disabled
                | ThinkingConfig::BetweenTools
        )
    ) && !wire["budget_tokens"].is_null()
    {
        return Err(Error::invalid_input(
            "this thinking mode does not accept a manual budget",
        ));
    }
    if body["max_tokens"] == 0 && thinking.is_some_and(|mode| mode != ThinkingConfig::Disabled) {
        return Err(Error::invalid_input(
            "active thinking requires positive max_tokens",
        ));
    }
    let effort = body["output_config"]["effort"]
        .as_str()
        .and_then(|effort| match effort {
            "low" => Some(OutputEffort::Low),
            "medium" => Some(OutputEffort::Medium),
            "high" => Some(OutputEffort::High),
            "xhigh" => Some(OutputEffort::XHigh),
            "max" => Some(OutputEffort::Max),
            _ => None,
        });
    Ok((thinking, effort))
}

pub(crate) fn has_forced_tool(body: &Value) -> bool {
    matches!(body["tool_choice"]["type"].as_str(), Some("any" | "tool"))
}

/// Add thinking display or block-binding betas if the final body introduces them after option merging.
pub(crate) fn projected_reasoning_beta(body: &Value, current: Option<&str>) -> Option<String> {
    let mut betas: std::collections::BTreeSet<_> = current
        .into_iter()
        .flat_map(|value| value.split(','))
        .collect();
    let initial = betas.len();
    for item in std::iter::once(body).chain(body["fallbacks"].as_array().into_iter().flatten()) {
        if !item["thinking"]["block_binding"].is_null() {
            betas.insert(THINKING_BINDING_CONTROLS_BETA);
        }
        match item["thinking"]["display"].as_str() {
            Some("updates") => {
                betas.insert(THINKING_UPDATES_BETA);
            }
            Some("titles") => {
                betas.insert(THINKING_TITLES_BETA);
            }
            _ => {}
        }
    }
    (betas.len() != initial).then(|| betas.into_iter().collect::<Vec<_>>().join(","))
}

fn reasoning_beta_value(value: &str) -> Result<HeaderValue, Error> {
    HeaderValue::from_str(value)
        .map_err(|source| Error::invalid_input("invalid Anthropic beta header").with_source(source))
}

pub(crate) fn validate_compaction_call_options(
    model: &impl Model,
    options: &CallOptions,
) -> Result<(), Error> {
    // The compatible engine reports selection errors and applies its raw overlay later.
    if let Ok(selection) = options.provider_options_for(model)
        && selection
            .raw_override()
            .is_some_and(|options| options.value().contains_key("compaction"))
    {
        return Err(Error::invalid_input(
            "use typed compaction options for Claude Messages",
        ));
    }
    Ok(())
}

pub(crate) fn validate_projected_compaction<'a>(
    body: &Value,
    mut betas: impl Iterator<Item = &'a str>,
) -> Result<(), Error> {
    validate_compaction_request(body).map_err(Error::from)?;
    if !body["compaction"].is_null() && !betas.any(|beta| beta == ON_DEMAND_COMPACTION_BETA) {
        return Err(Error::invalid_input(
            "on-demand compaction requires the compact-2026-09-04 beta; use typed compaction options",
        ));
    }
    Ok(())
}

pub(crate) fn validate_toolset_betas<'a>(
    body: &Value,
    mut betas: impl Iterator<Item = &'a str>,
) -> Result<(), Error> {
    if betas.any(|beta| beta == FINE_GRAINED_TOOL_STREAMING_BETA)
        && body["tools"].as_array().is_some_and(|tools| {
            tools.iter().any(|tool| {
                matches!(
                    tool["type"].as_str(),
                    Some("computer_toolset_20260801" | "browser_toolset_20260801")
                )
            })
        })
    {
        return Err(Error::invalid_input(
            "client toolsets cannot be combined with the fine-grained tool streaming beta; use eager_input_streaming on custom tools",
        ));
    }
    Ok(())
}
