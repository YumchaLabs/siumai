use http::header::{HeaderName, HeaderValue};
use serde_json::Value;
use siumai_compat_core::anthropic_compatible::{
    MessagesRequestProjection, MessagesRequestProjectionContext, ProjectedMessagesRequest,
};
use siumai_core::{Error, ErrorKind};
use siumai_transport::RequestHeaders;

use super::options::validate_vertex_label_entries;
use super::request_policy::{validate_model_options, validate_speed};
use crate::projection::{
    has_forced_tool, projected_reasoning, projected_reasoning_beta, validate_projected_compaction,
};
use crate::request_policy::{
    COMPACTION_BETA, COMPUTER_USE_20250124_BETA, COMPUTER_USE_BETA, CONTEXT_MANAGEMENT_BETA,
    ON_DEMAND_COMPACTION_BETA, TASK_BUDGET_BETA, THINKING_BINDING_CONTROLS_BETA,
    THINKING_TITLES_BETA, THINKING_UPDATES_BETA, claude_reasoning_model, validate_claude_reasoning,
};

/// Vertex AI envelope projection for one canonical Anthropic Messages body.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GoogleVertexAnthropicProjection;

impl MessagesRequestProjection for GoogleVertexAnthropicProjection {
    fn project(
        &self,
        context: &MessagesRequestProjectionContext<'_>,
        mut body: Value,
    ) -> Result<ProjectedMessagesRequest, Error> {
        let model = context.model().as_str();
        let (thinking, effort) = projected_reasoning(&body)?;
        validate_claude_reasoning(
            claude_reasoning_model(model),
            has_forced_tool(&body),
            thinking,
            effort,
        )?;
        validate_model_options(model, thinking, effort)?;
        validate_speed(model, body["speed"] == "fast")?;
        let beta_header = projected_reasoning_beta(&body, context.beta_header());
        let beta_header = beta_header.as_deref().or(context.beta_header());
        let mut headers = RequestHeaders::new();
        if let Some(beta_header) = beta_header {
            if !beta_header.split(',').all(is_supported_beta) {
                return Err(Error::unsupported(
                    "this Anthropic beta is not supported by Claude on Vertex AI",
                ));
            }
            let value = HeaderValue::from_str(beta_header).map_err(|source| {
                Error::new(
                    ErrorKind::Configuration,
                    "invalid Vertex Claude beta header",
                )
                .with_source(source)
            })?;
            headers = headers
                .try_insert(HeaderName::from_static("anthropic-beta"), value)
                .map_err(|source| {
                    Error::invalid_input("invalid Vertex Claude request headers")
                        .with_source(source)
                })?;
        }
        validate_projected_compaction(
            &body,
            beta_header.into_iter().flat_map(|value| value.split(',')),
        )?;
        validate_vertex_controls(&body)?;
        validate_model_segment(model)?;
        let object = body.as_object_mut().ok_or_else(|| {
            Error::new(
                ErrorKind::Internal,
                "canonical Anthropic Messages request body was not an object",
            )
        })?;
        if object.remove("model").is_none() {
            return Err(Error::new(
                ErrorKind::Internal,
                "canonical Anthropic Messages request omitted its model",
            ));
        }
        object.insert(
            "anthropic_version".to_string(),
            Value::String(context.api_version().to_string()),
        );
        let operation = if context.is_streaming() {
            "streamRawPredict"
        } else {
            "rawPredict"
        };
        ProjectedMessagesRequest::try_new(format!("models/{model}:{operation}"), body, headers)
    }
}

fn is_supported_beta(beta: &str) -> bool {
    matches!(
        beta,
        COMPACTION_BETA
            | COMPUTER_USE_20250124_BETA
            | COMPUTER_USE_BETA
            | CONTEXT_MANAGEMENT_BETA
            | ON_DEMAND_COMPACTION_BETA
            | TASK_BUDGET_BETA
            | THINKING_BINDING_CONTROLS_BETA
            | THINKING_TITLES_BETA
            | THINKING_UPDATES_BETA
    )
}

fn validate_vertex_controls(body: &Value) -> Result<(), Error> {
    if let Some(labels) = body.get("labels").filter(|value| !value.is_null()) {
        let Some(object) = labels.as_object() else {
            return Err(Error::invalid_input("Vertex labels must be a JSON object"));
        };
        let mut pairs = Vec::with_capacity(object.len());
        for (key, value) in object {
            let Some(text) = value.as_str() else {
                return Err(Error::invalid_input("Vertex label values must be strings"));
            };
            pairs.push((key.as_str(), text));
        }
        validate_vertex_label_entries(pairs).map_err(Error::invalid_input)?;
    }
    if [
        "fallbacks",
        "inference_geo",
        "service_tier",
        "container",
        "mcp_servers",
    ]
    .into_iter()
    .any(|field| !body[field].is_null())
    {
        return Err(Error::unsupported(
            "Anthropic-only Messages options are not supported by Claude on Vertex AI",
        ));
    }
    if body["tools"].as_array().is_some_and(|tools| {
        tools.iter().any(|tool| {
            matches!(
                tool["type"].as_str(),
                Some("web_search_20260209" | "web_search_20260318")
            )
        })
    }) {
        return Err(Error::unsupported(
            "Claude on Vertex AI supports basic web_search_20250305 only",
        ));
    }
    Ok(())
}

pub(crate) fn validate_model_segment(model: &str) -> Result<(), Error> {
    if model.is_empty()
        || model.len() > 256
        || !model
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'@'))
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Vertex model ID is not a safe request-path segment",
        ));
    }
    Ok(())
}
