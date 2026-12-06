//! Reusable, clone-cheap facade over the shared tool-loop runtime.

use std::sync::Arc;

use siumai_core::{
    CallOptions, Error, GenerationConfig, LanguageInput, LanguageModel, LanguageRequest, Message,
    MessageRole, ReasoningEffort,
};
use thiserror::Error;

use crate::sdk::{
    GenerateTextCall, ModelSource, PrepareStepContext, PrepareStepFn, PrepareStepResult, StopWhen,
    StreamTextCall, generate_text, merge_generation, stream_text,
};
use crate::tool::{ToolBinding, ToolSet, ToolSetBuildError, ToolSetBuilder};
use crate::typed_tool::IntoTool;
use crate::{
    ProjectionPolicy, RunBudget, RunStream, RunTerminal, Runtime, StepModelSelector, ToolLoop,
};

const DEFAULT_MAX_STEPS: u32 = 20;

/// Stateless facade for repeatedly running one configured agent.
///
/// Agent generation defaults fill fields that the request leaves unset.
/// Use [`Self::generate`] or [`Self::stream_text`] for `prepare_step` hooks and
/// stop predicates. Use [`Self::run`] or [`Self::stream`] for model selection
/// and non-strict history projection.
#[derive(Clone)]
pub struct Agent {
    tool_loop: ToolLoop,
    instructions: Arc<[Message]>,
    generation: GenerationConfig,
    stop_when: StopWhen,
    prepare_step: Option<PrepareStepFn>,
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
    generation: GenerationConfig,
    stop_when: StopWhen,
    prepare_step: Option<PrepareStepFn>,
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

    /// Build the reusable [`Agent`].
    pub fn build(self) -> Result<Agent, Error> {
        let model = (self.model_resolver)()?;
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
        let tool_loop = build_tool_loop(model, builder.build(), &self.stop_when);
        Ok(Agent {
            tool_loop,
            instructions: Arc::from(self.instructions),
            generation: self.generation,
            stop_when: self.stop_when,
            prepare_step: self.prepare_step,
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
            generation: GenerationConfig::default(),
            stop_when: StopWhen::step_count(DEFAULT_MAX_STEPS),
            prepare_step: None,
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
            stop_when,
            prepare_step: None,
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
        let mut call = generate_text(Arc::clone(self.tool_loop.model()))
            .with_agent_loop(self.tool_loop.clone())
            .input(self.prepare_request(input.into()))
            .tool_set(self.tool_loop.tools().clone())
            .stop_when(self.stop_when.clone());
        if let Some(hook) = &self.prepare_step {
            call = call.prepare_step_shared(Arc::clone(hook));
        }
        call
    }

    /// Start one ergonomic streaming call configured with this agent's model, instructions,
    /// tools, stop conditions, and per-step hooks.
    pub fn stream_text<I: Into<LanguageInput>>(&self, input: I) -> StreamTextCall<String> {
        let mut call = stream_text(Arc::clone(self.tool_loop.model()))
            .with_agent_loop(self.tool_loop.clone())
            .input(self.prepare_request(input.into()))
            .tool_set(self.tool_loop.tools().clone())
            .stop_when(self.stop_when.clone());
        if let Some(hook) = &self.prepare_step {
            call = call.prepare_step_shared(Arc::clone(hook));
        }
        call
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
        request
    }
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
