//! Reusable, clone-cheap facade over the shared tool-loop runtime.

use std::sync::Arc;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use siumai_core::{
    CallOptions, ContentPart, Error, ErrorKind, GenerationConfig, LanguageCompletionReason,
    LanguageInput, LanguageModel, LanguageRequest, LanguageTermination,
    MAX_PROVIDER_OPTION_ENTRIES, Message, MessageRole, ProviderOptionError, ReasoningEffort,
    ToolChoice, ToolOutcome, TypedProviderOptions,
};
use thiserror::Error;

use crate::options::{PendingProviderOption, invalid_provider_option};
use crate::schema_dialect::schema_for;
use crate::sdk::{
    DEFAULT_MAX_STEPS, FinishEvent, GenerateTextCall, GenerateTextResult, ModelSource, OnFinishFn,
    OnStepFinishFn, PrepareStepContext, PrepareStepFn, PrepareStepResult, StopWhen, StreamTextCall,
    generate_text, merge_generation, stream_text,
};
use crate::tool::{
    ApprovalDecider, DeferredTool, EffectCertainty, ToolArgumentError, ToolBinding,
    ToolExecutionError, ToolSearchConfig, ToolSearchOptions, ToolSet, ToolSetBuildError,
    ToolSetBuilder,
};
use crate::typed_tool::{IntoTool, Tool, ToolContext, ToolOutput};
use crate::{
    IndeterminateEffect, ProjectionPolicy, RunBudget, RunStream, RunTerminal, Runtime,
    StepModelSelector, StepRecord, ToolLoop,
};

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct AgentToolInput {
    prompt: String,
}

/// Stateless facade for repeatedly running one configured agent.
///
/// Agent generation defaults fill fields that the request leaves unset.
/// Use [`Self::generate`] or [`Self::stream_text`] for deferred tools,
/// `prepare_step` hooks, and stop predicates. Use [`Self::run`] or [`Self::stream`]
/// for model selection and non-strict history projection.
#[derive(Clone)]
pub struct Agent {
    tool_loop: ToolLoop,
    instructions: Arc<[Message]>,
    generation: GenerationConfig,
    tool_choice: Option<ToolChoice>,
    call_options: Arc<CallOptions>,
    stop_when: StopWhen,
    tool_search: ToolSearchConfig,
    prepare_step: Option<PrepareStepFn>,
    on_step_finish: Option<OnStepFinishFn>,
    on_finish: Option<OnFinishFn>,
}

impl std::fmt::Debug for Agent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Agent")
            .field("tool_loop", &self.tool_loop)
            .field("instructions", &self.instructions.len())
            .field("stop_when", &self.stop_when)
            .finish_non_exhaustive()
    }
}

/// Fluent builder for constructing a reusable [`Agent`].
pub struct AgentBuilder {
    model_resolver: Box<dyn FnOnce() -> Result<Arc<dyn LanguageModel>, Error> + Send>,
    instructions: Vec<Message>,
    tools: Vec<Result<ToolBinding, Error>>,
    tool_set: Option<ToolSet>,
    tool_search: ToolSearchConfig,
    generation: GenerationConfig,
    tool_choice: Option<ToolChoice>,
    provider_options: Result<Vec<PendingProviderOption>, Error>,
    stop_when: StopWhen,
    approval_decider: Option<Arc<dyn ApprovalDecider>>,
    prepare_step: Option<PrepareStepFn>,
    on_step_finish: Option<OnStepFinishFn>,
    on_finish: Option<OnFinishFn>,
}

impl AgentBuilder {
    /// Prepend a system instruction to every run of this agent.
    pub fn instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions
            .push(Message::text(MessageRole::System, instructions.into()));
        self
    }

    /// Register one executable local tool.
    pub fn tool<T: IntoTool>(mut self, tool: T) -> Self {
        self.tools.push(tool.into_tool());
        self
    }

    /// Register multiple executable local tools.
    pub fn tools<I, T>(mut self, tools: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: IntoTool,
    {
        self.tools
            .extend(tools.into_iter().map(IntoTool::into_tool));
        self
    }

    /// Install a pre-built [`ToolSet`].
    pub fn tool_set(mut self, tool_set: ToolSet) -> Self {
        self.tool_set = Some(tool_set);
        self
    }

    /// Register one discoverable tool for [`Agent::generate`] and [`Agent::stream_text`].
    pub fn deferred_tool(self, tool: impl Into<DeferredTool>) -> Self {
        self.deferred_tools([tool])
    }

    /// Register tools eligible for use after discovery in each independent run.
    pub fn deferred_tools<I, T>(mut self, tools: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: Into<DeferredTool>,
    {
        self.tool_search.tools.extend(tools);
        self
    }

    /// Defer a tool with additional lexical search keywords.
    pub fn deferred_tool_with_keywords<I, S>(self, tool: impl IntoTool, keywords: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.deferred_tool(DeferredTool::new(tool).with_keywords(keywords))
    }

    /// Configure the built-in search tool used for deferred tools.
    pub fn tool_search_options(mut self, options: ToolSearchOptions) -> Self {
        self.tool_search.options = Some(options);
        self
    }

    /// Set the default tool selection for requests that leave it unset.
    pub fn tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = Some(choice);
        self
    }

    /// Install the trusted host approval policy for tools that require approval.
    pub fn approval_decider(mut self, decider: Arc<dyn ApprovalDecider>) -> Self {
        self.approval_decider = Some(decider);
        self
    }

    /// Set a typed provider option for [`Agent::generate`] and [`Agent::stream_text`].
    ///
    /// Options are validated here and bound to the configured model by [`Self::build`],
    /// which returns the first configuration error.
    pub fn with_provider_option<T: TypedProviderOptions>(mut self, option: &T) -> Self {
        self.provider_options = self.provider_options.and_then(|mut options| {
            if options.len() >= MAX_PROVIDER_OPTION_ENTRIES {
                return Err(invalid_provider_option(
                    ProviderOptionError::TooManyEntries {
                        maximum: MAX_PROVIDER_OPTION_ENTRIES,
                    },
                ));
            }
            options.push(PendingProviderOption::new(option)?);
            Ok(options)
        });
        self
    }

    /// Set default sampling temperature.
    pub fn temperature(mut self, temperature: f64) -> Self {
        self.generation.temperature = Some(temperature);
        self
    }

    /// Set default max output tokens per step.
    pub fn max_tokens(mut self, max_tokens: u64) -> Self {
        self.generation.max_output_tokens = Some(max_tokens);
        self
    }

    /// Set default reasoning effort.
    pub fn reasoning(mut self, effort: ReasoningEffort) -> Self {
        self.generation.reasoning = Some(effort);
        self
    }

    /// Override maximum steps (defaults to 20).
    pub fn max_steps(mut self, max_steps: u32) -> Self {
        self.stop_when = StopWhen::step_count(max_steps);
        self
    }

    /// Override the declarative stop condition (defaults to `StopWhen::step_count(20)`).
    /// [`Agent::run`] and [`Agent::stream`] require [`StopWhen::StepCount`].
    pub fn stop_when(mut self, stop_when: StopWhen) -> Self {
        self.stop_when = stop_when;
        self
    }

    /// Install a dynamic step hook for [`Agent::generate`] and [`Agent::stream_text`].
    pub fn prepare_step<F>(mut self, hook: F) -> Self
    where
        F: Fn(&PrepareStepContext<'_>) -> PrepareStepResult + Send + Sync + 'static,
    {
        self.prepare_step = Some(Arc::new(hook));
        self
    }

    /// Observe each completed step in [`Agent::generate`] and [`Agent::stream_text`].
    pub fn on_step_finish<F>(mut self, hook: F) -> Self
    where
        F: Fn(&StepRecord) + Send + Sync + 'static,
    {
        self.on_step_finish = Some(Arc::new(hook));
        self
    }

    /// Observe successful finalization of [`Agent::generate`] and [`Agent::stream_text`].
    pub fn on_finish<F>(mut self, hook: F) -> Self
    where
        F: Fn(&FinishEvent<'_>) + Send + Sync + 'static,
    {
        self.on_finish = Some(Arc::new(hook));
        self
    }

    /// Build the reusable [`Agent`].
    pub fn build(self) -> Result<Agent, Error> {
        let pending_options = self.provider_options?;
        let mut builder = ToolSetBuilder::default();
        if let Some(existing) = self.tool_set {
            for binding in existing.bindings() {
                builder.insert(binding.clone()).map_err(|err| {
                    Error::invalid_input("duplicate tool name in agent tool set").with_source(err)
                })?;
            }
        }
        for item in self.tools {
            builder.insert(item?).map_err(|err| {
                Error::invalid_input("duplicate tool name in agent tool set").with_source(err)
            })?;
        }
        self.tool_search.prepare(builder.names())?;
        let model = (self.model_resolver)()?;
        let call_options = pending_options
            .into_iter()
            .try_fold(CallOptions::default(), |call_options, option| {
                option.bind(model.as_ref(), call_options)
            })?;
        let mut tool_loop = build_tool_loop(model, builder.build(), &self.stop_when);
        if let Some(decider) = self.approval_decider {
            tool_loop = tool_loop.with_approval_decider(decider);
        }
        Ok(Agent {
            tool_loop,
            instructions: Arc::from(self.instructions),
            generation: self.generation,
            tool_choice: self.tool_choice,
            call_options: Arc::new(call_options),
            stop_when: self.stop_when,
            tool_search: self.tool_search,
            prepare_step: self.prepare_step,
            on_step_finish: self.on_step_finish,
            on_finish: self.on_finish,
        })
    }
}

impl Agent {
    /// Start building an [`Agent`] with fluent tools, instructions, `stop_when`, and `prepare_step`.
    pub fn builder<M: ModelSource>(model: M) -> AgentBuilder {
        AgentBuilder {
            model_resolver: Box::new(move || model.resolve_model()),
            instructions: Vec::new(),
            tools: Vec::new(),
            tool_set: None,
            tool_search: ToolSearchConfig::default(),
            generation: GenerationConfig::default(),
            tool_choice: None,
            provider_options: Ok(Vec::new()),
            stop_when: StopWhen::step_count(DEFAULT_MAX_STEPS),
            approval_decider: None,
            prepare_step: None,
            on_step_finish: None,
            on_finish: None,
        }
    }

    /// Construct an agent from one concrete language model and no local tools.
    pub fn new<M>(model: M) -> Self
    where
        M: LanguageModel + 'static,
    {
        Self::from_shared_model(Arc::new(model))
    }

    /// Construct an agent from an already erased or Registry-resolved model.
    pub fn from_shared_model(model: Arc<dyn LanguageModel>) -> Self {
        Self::from_tool_loop(build_tool_loop(
            model,
            ToolSet::default(),
            &StopWhen::step_count(DEFAULT_MAX_STEPS),
        ))
    }

    /// Use a configured [`ToolLoop`] and its model-step budget.
    pub fn from_tool_loop(tool_loop: ToolLoop) -> Self {
        let stop_when = StopWhen::step_count(tool_loop.runtime().run_budget().max_model_steps());
        Self {
            tool_loop,
            instructions: Arc::from([]),
            generation: GenerationConfig::default(),
            tool_choice: None,
            call_options: Arc::default(),
            stop_when,
            tool_search: ToolSearchConfig::default(),
            prepare_step: None,
            on_step_finish: None,
            on_finish: None,
        }
    }

    /// Prepend one reusable system instruction to every independent run.
    pub fn with_instructions(self, instructions: impl Into<String>) -> Self {
        Self {
            instructions: Arc::from([Message::text(MessageRole::System, instructions.into())]),
            ..self
        }
    }

    /// Install reusable system/developer messages for every independent run.
    pub fn with_instruction_messages<I>(self, instructions: I) -> Result<Self, AgentConfigError>
    where
        I: IntoIterator<Item = Message>,
    {
        let instructions = instructions.into_iter().collect::<Vec<_>>();
        if let Some((index, message)) = instructions.iter().enumerate().find(|(_, message)| {
            !matches!(message.role(), MessageRole::System | MessageRole::Developer)
        }) {
            return Err(AgentConfigError::InvalidInstructionRole {
                index,
                role: message.role(),
            });
        }
        Ok(Self {
            instructions: Arc::from(instructions),
            ..self
        })
    }

    /// Replace the trusted local tool set used by this agent.
    pub fn with_tool_set(self, tools: ToolSet) -> Self {
        Self {
            tool_loop: self.tool_loop.with_tools(tools),
            ..self
        }
    }

    /// Build and install a trusted local tool set.
    pub fn with_tools<I>(self, bindings: I) -> Result<Self, ToolSetBuildError>
    where
        I: IntoIterator<Item = ToolBinding>,
    {
        Ok(self.with_tool_set(ToolSet::from_bindings(bindings)?))
    }

    /// Install a model selector for [`Self::run`] and [`Self::stream`].
    pub fn with_model_selector<S>(self, selector: S) -> Self
    where
        S: StepModelSelector,
    {
        Self {
            tool_loop: self.tool_loop.with_model_selector(selector),
            ..self
        }
    }

    /// Set the history projection policy for [`Self::run`] and [`Self::stream`].
    pub fn with_projection_policy(self, policy: ProjectionPolicy) -> Self {
        Self {
            tool_loop: self.tool_loop.with_projection_policy(policy),
            ..self
        }
    }

    /// Run one ergonomic high-level generation call configured with this agent's model,
    /// instructions, tools, stop conditions, and per-step hooks.
    pub fn generate<I: Into<LanguageInput>>(&self, input: I) -> GenerateTextCall<String> {
        generate_text(Arc::clone(self.tool_loop.model()))
            .with_agent_loop(self.tool_loop.clone())
            .input(self.prepare_request(input.into()))
            .tool_set(self.tool_loop.tools().clone())
            .with_tool_search_config(self.tool_search.clone())
            .stop_when(self.stop_when.clone())
            .call_options(self.call_options.as_ref().clone())
            .with_agent_hooks(
                self.prepare_step.clone(),
                self.on_step_finish.clone(),
                self.on_finish.clone(),
            )
    }

    /// Start one ergonomic streaming call configured with this agent's model, instructions,
    /// tools, stop conditions, and per-step hooks.
    pub fn stream_text<I: Into<LanguageInput>>(&self, input: I) -> StreamTextCall<String> {
        stream_text(Arc::clone(self.tool_loop.model()))
            .with_agent_loop(self.tool_loop.clone())
            .input(self.prepare_request(input.into()))
            .tool_set(self.tool_loop.tools().clone())
            .with_tool_search_config(self.tool_search.clone())
            .stop_when(self.stop_when.clone())
            .call_options(self.call_options.as_ref().clone())
            .with_agent_hooks(
                self.prepare_step.clone(),
                self.on_step_finish.clone(),
                self.on_finish.clone(),
            )
    }

    /// Expose this agent as a local tool that accepts a `prompt` and returns the agent's text.
    ///
    /// Each invocation inherits cancellation and shares model-step limits with its ancestors.
    /// A run permits at most eight levels of delegation. A delegate returns text only after a
    /// clean stop with all local tool calls settled successfully.
    ///
    /// Registration rejects agents that use a model selector or non-strict history projection.
    /// Set [`Tool::with_revision`] when replacing the delegated agent to invalidate frozen calls
    /// and approvals for the previous target.
    ///
    /// Use [`Tool::needs_approval`] to require host approval for delegation. Agents whose tools
    /// are all read-only can opt in to parallel dispatch with [`Tool::read_only`].
    pub fn as_tool(&self, name: impl Into<String>, description: impl Into<String>) -> Tool {
        if let Err(error) = self.tool_loop.validate_sdk_policy() {
            return Tool::unsupported("agent is incompatible with tool delegation", error);
        }
        let agent = self.clone();
        Tool::dynamic_with_validator(
            name,
            description,
            schema_for::<AgentToolInput>(),
            |arguments| decode_agent_tool_input(arguments).map(|_| ()),
            move |arguments, ctx| {
                let agent = agent.clone();
                async move { agent.delegate(arguments, ctx).await }
            },
        )
    }

    async fn delegate(
        &self,
        arguments: Value,
        ctx: ToolContext,
    ) -> Result<ToolOutput, ToolExecutionError> {
        let input = decode_agent_tool_input(&arguments).map_err(|error| {
            ToolExecutionError::executor_failed(
                ctx.tool_name(),
                error.message(),
                false,
                EffectCertainty::NotDispatched,
            )
        })?;
        let cap = self
            .stop_when
            .hard_step_cap()
            .min(self.tool_loop.runtime().run_budget().max_model_steps());
        let Some(delegation) = ctx.child_delegation(cap) else {
            return Ok(ToolOutput::recoverable_error(
                "agent delegation depth limit reached",
            ));
        };
        match self
            .generate(input.prompt)
            .cancellation(ctx.cancellation().child())
            .with_delegation(delegation)
            .await
        {
            Ok(result) if delegation_completed(&result) => Ok(ToolOutput::text(result.text)),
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
                let message = if error.kind() == ErrorKind::LimitExceeded {
                    "delegated agent exceeded its run budget"
                } else {
                    "tool execution failed"
                };
                Ok(ToolOutput::recoverable_error(message))
            }
        }
    }

    /// Stream one independent run with default call options and a step-count limit.
    pub async fn stream<I>(&self, input: I) -> Result<RunStream, Error>
    where
        I: Into<LanguageInput>,
    {
        self.stream_with(input, CallOptions::default()).await
    }

    /// Stream one independent run with explicit call options and a step-count limit.
    pub async fn stream_with<I>(&self, input: I, options: CallOptions) -> Result<RunStream, Error>
    where
        I: Into<LanguageInput>,
    {
        self.tool_loop
            .stream(self.prepare_run_request(input.into())?, options)
            .await
    }

    /// Collect one independent run through the same streaming execution path.
    pub async fn run<I>(&self, input: I) -> Result<RunTerminal, Error>
    where
        I: Into<LanguageInput>,
    {
        self.run_with(input, CallOptions::default()).await
    }

    /// Collect one independent run with explicit call options and a step-count limit.
    pub async fn run_with<I>(&self, input: I, options: CallOptions) -> Result<RunTerminal, Error>
    where
        I: Into<LanguageInput>,
    {
        self.tool_loop
            .run(self.prepare_run_request(input.into())?, options)
            .await
    }

    fn prepare_run_request(&self, input: LanguageInput) -> Result<LanguageRequest, Error> {
        if !self.tool_search.tools.is_empty() {
            return Err(Error::unsupported(
                "Agent deferred tools require Agent::generate or Agent::stream_text",
            ));
        }
        if self.prepare_step.is_some() {
            return Err(Error::unsupported(
                "Agent prepare_step requires Agent::generate or Agent::stream_text",
            ));
        }
        if !matches!(self.stop_when, StopWhen::StepCount(_)) {
            return Err(Error::unsupported(
                "Agent::run and Agent::stream require a StepCount stop condition",
            ));
        }

        Ok(self.prepare_request(input))
    }

    pub(crate) fn instruction_count(&self) -> usize {
        self.instructions.len()
    }

    fn prepare_request(&self, input: LanguageInput) -> LanguageRequest {
        let mut request = input.into_request();
        if !self.instructions.is_empty() {
            let mut messages = Vec::with_capacity(self.instructions.len() + request.messages.len());
            messages.extend(self.instructions.iter().cloned());
            messages.append(&mut request.messages);
            request.messages = messages;
        }
        let request_generation =
            std::mem::replace(&mut request.generation, self.generation.clone());
        merge_generation(&mut request.generation, request_generation);
        if request.tool_choice.is_none() {
            request.tool_choice = self.tool_choice.clone();
        }
        request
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

fn delegation_completed(result: &GenerateTextResult) -> bool {
    matches!(
        result.finish_reason(),
        LanguageTermination::Completed(LanguageCompletionReason::Stop)
    ) && result.steps().iter().all(|step| {
        crate::output::permits_local_tools(step.response())
            && step
                .tool_results()
                .iter()
                .all(|result| matches!(result.outcome, ToolOutcome::Success { .. }))
            && step.response().content().iter().all(|part| match part {
                ContentPart::ToolResult(result) => {
                    matches!(result.outcome, ToolOutcome::Success { .. })
                }
                ContentPart::ToolCall(call) => step
                    .tool_results()
                    .iter()
                    .any(|result| result.call_id == call.id()),
                ContentPart::ProviderOpaque(item) => {
                    crate::history::classify_opaque_loss(item).1
                        != crate::ProjectionSeverity::Blocking
                }
                _ => true,
            })
    })
}

fn build_tool_loop(
    model: Arc<dyn LanguageModel>,
    tools: ToolSet,
    stop_when: &StopWhen,
) -> ToolLoop {
    let budget = RunBudget::builder()
        .max_model_steps(stop_when.hard_step_cap())
        .build()
        .expect("the default budget with a positive model-step limit is valid");
    Runtime::builder()
        .with_run_budget(budget)
        .build()
        .tool_loop(model, tools)
}

/// Invalid reusable Agent configuration.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum AgentConfigError {
    #[error("agent instruction {index} uses unsupported role {role:?}")]
    InvalidInstructionRole { index: usize, role: MessageRole },
}
