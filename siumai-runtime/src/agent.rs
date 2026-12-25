//! A reusable model, instructions, tool catalog, and run policy.

use std::fmt;
use std::sync::Arc;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use siumai_core::{
    ContentPart, Error, ExecutionOwner, LanguageCompletionReason, LanguageInput, LanguageModel,
    LanguageTermination, ToolOutcome,
};

use crate::sdk::{RunConfig, run_config_methods};
use crate::tool::{EffectCertainty, ToolArgumentError, ToolExecutionError};
use crate::{
    GenerateTextCall, IndeterminateEffect, ModelSource, Output, RunOutcome, RunResult, StepRecord,
    StreamTextCall, Tool, ToolContext, ToolOutput, schema_for,
};

/// A reusable agent. Each invocation starts an independent run.
pub struct Agent<T = String> {
    model: Arc<dyn LanguageModel>,
    config: RunConfig,
    output: Output<T>,
}

impl<T> Clone for Agent<T> {
    fn clone(&self) -> Self {
        Self {
            model: self.model.clone(),
            config: self.config.clone(),
            output: self.output.clone(),
        }
    }
}

impl<T> fmt::Debug for Agent<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Agent")
            .field("descriptor", self.model.descriptor())
            .field("output", &self.output)
            .finish_non_exhaustive()
    }
}

/// Assemble an agent and configure defaults shared by generation and streaming.
pub struct AgentBuilder<T = String> {
    resolve: Box<dyn FnOnce() -> Result<Arc<dyn LanguageModel>, Error> + Send>,
    config: RunConfig,
    output: Output<T>,
}

impl Agent<String> {
    pub fn builder(model: impl ModelSource) -> AgentBuilder {
        AgentBuilder {
            resolve: Box::new(move || model.resolve_model()),
            config: RunConfig::default(),
            output: Output::text(),
        }
    }

    pub fn new(model: impl LanguageModel + 'static) -> Self {
        Self::from_shared_model(Arc::new(model))
    }

    pub fn from_shared_model(model: Arc<dyn LanguageModel>) -> Self {
        Self {
            model,
            config: RunConfig::default(),
            output: Output::text(),
        }
    }
}

impl<T> AgentBuilder<T> {
    run_config_methods!();

    pub fn output<U>(self, output: Output<U>) -> AgentBuilder<U> {
        AgentBuilder {
            resolve: self.resolve,
            config: self.config,
            output,
        }
    }

    pub fn build(self) -> Result<Agent<T>, Error> {
        self.config.validate()?;
        self.output.validate()?;
        self.config.catalog(&[])?;
        Ok(Agent {
            model: (self.resolve)()?,
            config: self.config,
            output: self.output,
        })
    }
}

impl<T> Agent<T> {
    /// Start a non-streaming run. The returned builder can override settings for this call.
    pub fn generate(&self, input: impl Into<LanguageInput>) -> GenerateTextCall<T> {
        GenerateTextCall::new(self.model.clone(), self.config.clone(), self.output.clone())
            .input(input)
    }

    /// Establish a streaming run with the same defaults and policy as `generate`.
    pub fn stream(&self, input: impl Into<LanguageInput>) -> StreamTextCall<T> {
        StreamTextCall::new(self.model.clone(), self.config.clone(), self.output.clone())
            .input(input)
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct AgentToolInput {
    /// The task or question for the delegated agent.
    prompt: String,
}

impl<T: Send + 'static> Agent<T> {
    /// Delegate a prompt to this agent as a local tool. A completed run returns its final text or
    /// canonical JSON. Delegation shares the parent step allowance, deadline, and cancellation.
    pub fn as_tool(&self, name: impl Into<String>, description: impl Into<String>) -> Tool {
        let agent = self.clone();
        Tool::dynamic_with_validator(
            name,
            description,
            schema_for::<AgentToolInput>(),
            |arguments| decode_agent_tool_input(arguments).map(|_| ()),
            move |arguments, context| {
                let agent = agent.clone();
                async move { agent.delegate(arguments, context).await }
            },
        )
    }

    async fn delegate(
        &self,
        arguments: Value,
        context: ToolContext,
    ) -> Result<ToolOutput, ToolExecutionError> {
        let input = decode_agent_tool_input(&arguments).map_err(|error| {
            ToolExecutionError::executor_failed(
                context.tool_name(),
                error.message(),
                false,
                EffectCertainty::NotDispatched,
            )
        })?;
        let Some(delegation) = context.child_delegation(self.config.budget.max_steps()) else {
            return Ok(ToolOutput::recoverable_error(
                "agent delegation depth limit reached",
            ));
        };
        match self
            .generate(input.prompt)
            .cancellation(context.cancellation().child())
            .with_delegation(delegation)
            .await
        {
            Ok(RunOutcome::Completed(result)) if delegation_completed(&result) => {
                Ok(ToolOutput::text(result.text))
            }
            Ok(RunOutcome::Stopped(stopped))
                if matches!(stopped.reason, crate::RunStopReason::Budget(_)) =>
            {
                Ok(ToolOutput::recoverable_error(
                    "delegated agent exceeded its run budget",
                ))
            }
            Ok(_) => Ok(ToolOutput::recoverable_error(
                "delegated agent did not complete cleanly",
            )),
            Err(error) => {
                if let Some(effect) = IndeterminateEffect::from_dispatch_error(&error) {
                    return Err(ToolExecutionError::indeterminate_delegation(
                        effect.clone(),
                        error,
                    ));
                }
                Ok(ToolOutput::recoverable_error("tool execution failed"))
            }
        }
    }
}

fn decode_agent_tool_input(arguments: &Value) -> Result<AgentToolInput, ToolArgumentError> {
    let invalid =
        || ToolArgumentError::new("agent tool arguments must be an object with a string prompt");
    if !arguments.is_object() {
        return Err(invalid());
    }
    AgentToolInput::deserialize(arguments).map_err(|_| invalid())
}

fn delegation_completed<T>(result: &RunResult<T>) -> bool {
    matches!(
        result.finish_reason(),
        LanguageTermination::Completed(LanguageCompletionReason::Stop)
    ) && result.steps().iter().all(|step| {
        crate::output::permits_local_tools(step.response())
            && step.tool_results().iter().all(|result| {
                matches!(
                    result.outcome,
                    ToolOutcome::Success { .. } | ToolOutcome::Parts { .. }
                )
            })
            && step.response().content().iter().all(|part| match part {
                ContentPart::ToolResult(result) => {
                    matches!(
                        result.outcome,
                        ToolOutcome::Success { .. } | ToolOutcome::Parts { .. }
                    )
                }
                ContentPart::ToolCall(call) => {
                    delegated_tool_completed(step, call.owner(), call.id(), call.name())
                }
                ContentPart::ProviderOpaque(item) => {
                    crate::history::classify_opaque_loss(item).1
                        != crate::ProjectionSeverity::Blocking
                }
                _ => true,
            })
    })
}

fn delegated_tool_completed(
    step: &StepRecord,
    owner: &ExecutionOwner,
    id: &str,
    name: &str,
) -> bool {
    let matches_call = |result: &siumai_core::ToolResult| {
        result.call_id == id
            && result.name == name
            && matches!(
                result.outcome,
                ToolOutcome::Success { .. } | ToolOutcome::Parts { .. }
            )
    };
    match owner {
        ExecutionOwner::Local => step.tool_results().iter().any(matches_call),
        ExecutionOwner::Provider { .. } => step
            .response()
            .content()
            .iter()
            .any(|part| matches!(part, ContentPart::ToolResult(result) if matches_call(result))),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use siumai_core::{LanguageResponse, ProviderId, ToolResult, Usage};

    use super::*;

    #[test]
    fn delegation_matches_provider_results_in_the_response_not_local_results() {
        let step = StepRecord::new(
            1,
            LanguageResponse::completed(
                vec![ContentPart::ToolResult(ToolResult {
                    call_id: "remote-id".into(),
                    name: "search".into(),
                    outcome: ToolOutcome::Success { value: json!(42) },
                })],
                LanguageCompletionReason::Stop,
                Usage::default(),
            )
            .unwrap(),
            vec![ToolResult {
                call_id: "local-id".into(),
                name: "lookup".into(),
                outcome: ToolOutcome::Success { value: json!(42) },
            }],
            Usage::default(),
            false,
        );
        let provider = ExecutionOwner::Provider {
            provider: ProviderId::new("test").unwrap(),
        };
        assert!(delegated_tool_completed(
            &step,
            &provider,
            "remote-id",
            "search"
        ));
        assert!(!delegated_tool_completed(
            &step,
            &provider,
            "remote-id",
            "lookup"
        ));
        assert!(!delegated_tool_completed(
            &step, &provider, "local-id", "lookup"
        ));
        assert!(delegated_tool_completed(
            &step,
            &ExecutionOwner::Local,
            "local-id",
            "lookup"
        ));
        assert!(!delegated_tool_completed(
            &step,
            &ExecutionOwner::Local,
            "remote-id",
            "search"
        ));
    }
}
