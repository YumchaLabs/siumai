use serde_json::Value;
use siumai_core::{CallOptions, Error, Model};
use siumai_protocol_anthropic::messages::validate_compaction_request;
use siumai_providers_compat::anthropic_compatible::{
    MessagesRequestProjection, MessagesRequestProjectionContext, NativeMessagesRequestProjection,
    ProjectedMessagesRequest,
};

use crate::request_policy::{FINE_GRAINED_TOOL_STREAMING_BETA, ON_DEMAND_COMPACTION_BETA};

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
        validate_projected_compaction(&body, betas.clone())?;
        validate_toolset_betas(&body, betas)?;
        NativeMessagesRequestProjection.project(context, body)
    }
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
