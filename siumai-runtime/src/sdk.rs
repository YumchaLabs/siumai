//! Ergonomic builders for the provider-neutral run engine.

use std::fmt;
use std::future::IntoFuture;
use std::sync::Arc;

use futures::future::BoxFuture;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use siumai_core::{
    CallOptions, Cancellation, Error, GenerationConfig, LanguageInput, LanguageModel,
    LanguageRequest, LanguageTermination, Message, ModelDescriptor, RouteId, ToolCall, ToolChoice,
    ToolResult, ToolSpec, Usage,
};

use crate::engine::{RunEngine, RunMode};
use crate::step_options::PendingProviderOption;
use crate::tool::Delegation;
use crate::tool::{
    ApprovalDecider, ExternalApprovalDecider, ToolSearchConfig, ToolSet, ToolSetBuilder,
    ToolVisibility, validate_visible_tool_catalog,
};
use crate::{
    Output, ProjectionPolicy, RunBudget, RunOutcome, RunReport, RunStatus, RunStopReason,
    RunStream, StepOptions, StepRecord, ToolOutcomePolicy,
};

/// A source that resolves a configured model when a call is started or an agent is built.
pub trait ModelSource: Send + 'static {
    fn resolve_model(self) -> Result<Arc<dyn LanguageModel>, Error>;
}

impl<M: LanguageModel + 'static> ModelSource for M {
    fn resolve_model(self) -> Result<Arc<dyn LanguageModel>, Error> {
        Ok(Arc::new(self))
    }
}

type ModelResolver = Box<dyn FnOnce() -> Result<Arc<dyn LanguageModel>, Error> + Send>;

/// Resolve a model on demand, for example from a Registry lookup.
pub struct LazyModel(ModelResolver);

impl fmt::Debug for LazyModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("LazyModel").finish_non_exhaustive()
    }
}

impl LazyModel {
    pub fn new(
        resolve: impl FnOnce() -> Result<Arc<dyn LanguageModel>, Error> + Send + 'static,
    ) -> Self {
        Self(Box::new(resolve))
    }
}

impl ModelSource for LazyModel {
    fn resolve_model(self) -> Result<Arc<dyn LanguageModel>, Error> {
        self.0()
    }
}

/// Information available to a semantic stop predicate after the step is settled.
#[derive(Debug, Clone)]
pub struct StepSummary {
    pub step_index: u32,
    pub steps_completed: u32,
    pub tool_calls: Vec<String>,
    pub has_tool_calls: bool,
    pub finish_reason: LanguageTermination,
}

type StopPredicate = Arc<dyn Fn(&StepSummary) -> bool + Send + Sync>;

/// Semantic termination evaluated after each completed step. Hard limits live in [`RunBudget`].
#[derive(Clone, Default)]
#[non_exhaustive]
pub enum StopWhen {
    #[default]
    None,
    HasToolCall(String),
    Custom(StopPredicate),
    Any(Vec<StopWhen>),
    All(Vec<StopWhen>),
}

impl fmt::Debug for StopWhen {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => formatter.write_str("None"),
            Self::HasToolCall(name) => formatter.debug_tuple("HasToolCall").field(name).finish(),
            Self::Custom(_) => formatter.write_str("Custom(..)"),
            Self::Any(conditions) => formatter.debug_tuple("Any").field(conditions).finish(),
            Self::All(conditions) => formatter.debug_tuple("All").field(conditions).finish(),
        }
    }
}

impl StopWhen {
    pub fn none() -> Self {
        Self::None
    }
    pub fn has_tool_call(name: impl Into<String>) -> Self {
        Self::HasToolCall(name.into())
    }
    pub fn custom(predicate: impl Fn(&StepSummary) -> bool + Send + Sync + 'static) -> Self {
        Self::Custom(Arc::new(predicate))
    }
    pub fn any(conditions: impl IntoIterator<Item = Self>) -> Self {
        Self::Any(conditions.into_iter().collect())
    }
    /// Match when every condition matches the same step. An empty list always matches.
    pub fn all(conditions: impl IntoIterator<Item = Self>) -> Self {
        Self::All(conditions.into_iter().collect())
    }
    pub(crate) fn matches(&self, summary: &StepSummary) -> bool {
        match self {
            Self::None => false,
            Self::HasToolCall(name) => summary.tool_calls.iter().any(|called| called == name),
            Self::Custom(predicate) => predicate(summary),
            Self::Any(conditions) => conditions.iter().any(|cond| cond.matches(summary)),
            Self::All(conditions) => conditions.iter().all(|cond| cond.matches(summary)),
        }
    }
}

/// Owned, read-only snapshot passed to the asynchronous step preparation hook.
///
/// `messages` is the current transcript. `instructions` contains the separate Agent-level
/// instruction prefix. Overrides apply to the current step. A successful non-repair step
/// commits replacements of `messages` to the transcript. When `is_repair` is true,
/// [`PrepareStepResult::with_messages`] affects only the repair request and never
/// replaces committed conversation history.
pub struct PrepareStepContext {
    pub step_index: u32,
    pub messages: Vec<Message>,
    pub instructions: Vec<Message>,
    pub steps: Vec<StepRecord>,
    pub model_descriptor: ModelDescriptor,
    pub route: Option<RouteId>,
    pub is_repair: bool,
    pub cancellation: Cancellation,
}

/// Overrides applied before projecting history and lowering the executing candidate's schema.
#[derive(Default)]
pub struct PrepareStepResult {
    pub model: Option<Arc<dyn LanguageModel>>,
    pub instructions: Option<Vec<Message>>,
    pub active_tools: Option<Vec<String>>,
    pub tool_choice: Option<ToolChoice>,
    pub messages: Option<Vec<Message>>,
    pub provider_options: Option<StepOptions>,
    pub generation: Option<GenerationConfig>,
}

impl PrepareStepResult {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_model(self, model: impl LanguageModel + 'static) -> Self {
        self.with_shared_model(Arc::new(model))
    }
    pub fn with_shared_model(mut self, model: Arc<dyn LanguageModel>) -> Self {
        self.model = Some(model);
        self
    }
    pub fn with_instructions(mut self, instructions: impl IntoIterator<Item = Message>) -> Self {
        self.instructions = Some(instructions.into_iter().collect());
        self
    }
    pub fn with_system(self, system: impl Into<String>) -> Self {
        self.with_instructions([Message::system(system)])
    }
    pub fn with_active_tools(mut self, names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.active_tools = Some(names.into_iter().map(Into::into).collect());
        self
    }
    pub fn with_tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = Some(choice);
        self
    }
    pub fn with_messages(mut self, messages: Vec<Message>) -> Self {
        self.messages = Some(messages);
        self
    }
    /// Replace configured provider defaults for this step. Caller `CallOptions` keep their scope.
    pub fn with_provider_options(mut self, options: StepOptions) -> Self {
        self.provider_options = Some(options);
        self
    }
    /// Override the supplied generation fields for this step.
    pub fn with_generation(mut self, generation: GenerationConfig) -> Self {
        self.generation = Some(generation);
        self
    }
}

/// Classification of a local tool call failure eligible for [`RepairToolCallFn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolCallRepairFailureKind {
    /// The model emitted a tool name that is not bound in the active local tool catalog.
    UnknownTool,
    /// The model emitted arguments that failed schema or typed validation for a known tool.
    InvalidArguments,
}

/// Owned context passed to an asynchronous [`RepairToolCallFn`] hook before falling back
/// to a recoverable error outcome or fatal failure.
///
/// Ordinary `Debug` redacts message and argument payloads.
pub struct ToolCallRepairContext {
    pub step_index: u32,
    pub call: ToolCall,
    pub failure_kind: ToolCallRepairFailureKind,
    pub error_message: String,
    pub available_tools: Vec<ToolSpec>,
    pub messages: Vec<Message>,
    pub cancellation: Cancellation,
}

impl fmt::Debug for ToolCallRepairContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ToolCallRepairContext")
            .field("step_index", &self.step_index)
            .field("call", &self.call)
            .field("failure_kind", &self.failure_kind)
            .field("available_tool_count", &self.available_tools.len())
            .field("message_count", &self.messages.len())
            .finish_non_exhaustive()
    }
}

/// Optional async hook invoked when a local tool call names an unknown tool or fails
/// argument validation, before falling back to a recoverable error outcome.
pub type RepairToolCallFn =
    Arc<dyn Fn(ToolCallRepairContext) -> BoxFuture<'static, Option<ToolCall>> + Send + Sync>;

pub type PrepareStepFn = Arc<
    dyn Fn(PrepareStepContext) -> BoxFuture<'static, Result<PrepareStepResult, Error>>
        + Send
        + Sync,
>;

/// Model and route selected at the start of a run or prepared step.
#[derive(Debug, Clone)]
pub struct RunStartEvent {
    pub descriptor: ModelDescriptor,
    pub route: Option<RouteId>,
}

/// Prepared model step. Fallback attempts are reported separately as model transitions.
#[derive(Debug, Clone)]
pub struct StepStartEvent {
    pub index: u32,
    pub descriptor: ModelDescriptor,
    pub route: Option<RouteId>,
    pub is_repair: bool,
}

/// The execution of one authorized tool call is about to start.
#[derive(Debug)]
pub struct ToolStartEvent<'a> {
    pub step: u32,
    pub ordinal: usize,
    pub call: &'a ToolCall,
}

/// Settlement of one dispatched tool call.
#[derive(Debug)]
pub struct ToolEndEvent<'a> {
    pub step: u32,
    pub ordinal: usize,
    pub call: &'a ToolCall,
    pub result: Option<&'a ToolResult>,
    pub error_kind: Option<siumai_core::ErrorKind>,
}

/// Run segment settlement. Approval resumption settles again when it reaches a new outcome.
pub struct FinishEvent<'a> {
    pub status: RunStatus,
    pub text: &'a str,
    pub steps: &'a [StepRecord],
    pub total_usage: &'a Usage,
    pub finish_reason: Option<&'a LanguageTermination>,
    pub was_repaired: bool,
    pub report: &'a RunReport,
    pub stop_reason: Option<&'a RunStopReason>,
    pub error: Option<&'a Error>,
}

impl fmt::Debug for FinishEvent<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FinishEvent")
            .field("status", &self.status)
            .field("report", &self.report)
            .finish_non_exhaustive()
    }
}

pub type OnStartFn = Arc<dyn Fn(&RunStartEvent) + Send + Sync>;
pub type OnStepStartFn = Arc<dyn Fn(&StepStartEvent) + Send + Sync>;
pub type OnToolStartFn = Arc<dyn Fn(&ToolStartEvent<'_>) + Send + Sync>;
pub type OnToolEndFn = Arc<dyn Fn(&ToolEndEvent<'_>) + Send + Sync>;
pub type OnStepFinishFn = Arc<dyn Fn(&StepRecord) + Send + Sync>;
pub type OnFinishFn = Arc<dyn Fn(&FinishEvent<'_>) + Send + Sync>;

#[derive(Clone, Default)]
pub(crate) struct Callbacks {
    pub(crate) start: Option<OnStartFn>,
    pub(crate) step_start: Option<OnStepStartFn>,
    pub(crate) tool_start: Option<OnToolStartFn>,
    pub(crate) tool_end: Option<OnToolEndFn>,
    pub(crate) step_finish: Option<OnStepFinishFn>,
    pub(crate) finish: Option<OnFinishFn>,
}

#[derive(Clone)]
pub(crate) struct RunConfig {
    pub(crate) instructions: Vec<Message>,
    pub(crate) generation: GenerationConfig,
    pub(crate) replace_stop_sequences: bool,
    pub(crate) tool_choice: Option<ToolChoice>,
    pub(crate) tools: Vec<crate::tool::ToolBinding>,
    pub(crate) tool_set: ToolSet,
    pub(crate) tool_search: ToolSearchConfig,
    pub(crate) approval_decider: Arc<dyn ApprovalDecider>,
    pub(crate) allowed_route: Option<RouteId>,
    pub(crate) provider_options: Vec<PendingProviderOption>,
    pub(crate) raw_provider_options: Vec<serde_json::Value>,
    pub(crate) step_options: StepOptions,
    pub(crate) call_options: CallOptions,
    pub(crate) budget: RunBudget,
    pub(crate) stop_when: StopWhen,
    pub(crate) projection_policy: ProjectionPolicy,
    pub(crate) tool_outcome_policy: ToolOutcomePolicy,
    pub(crate) prepare_step: Option<PrepareStepFn>,
    pub(crate) repair_tool_call: Option<RepairToolCallFn>,
    pub(crate) callbacks: Callbacks,
    config_error: Option<Arc<Error>>,
    call_options_error: Option<Arc<Error>>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            instructions: Vec::new(),
            generation: GenerationConfig::default(),
            replace_stop_sequences: false,
            tool_choice: None,
            tools: Vec::new(),
            tool_set: ToolSet::default(),
            tool_search: ToolSearchConfig::default(),
            approval_decider: Arc::new(ExternalApprovalDecider::default()),
            allowed_route: None,
            provider_options: Vec::new(),
            raw_provider_options: Vec::new(),
            step_options: StepOptions::default(),
            call_options: CallOptions::default(),
            budget: RunBudget::default(),
            stop_when: StopWhen::none(),
            projection_policy: ProjectionPolicy::Strict,
            tool_outcome_policy: ToolOutcomePolicy::default(),
            prepare_step: None,
            repair_tool_call: None,
            callbacks: Callbacks::default(),
            config_error: None,
            call_options_error: None,
        }
    }
}

impl RunConfig {
    pub(crate) fn validate(&self) -> Result<(), Error> {
        if let Some(error) = self
            .config_error
            .as_ref()
            .or(self.call_options_error.as_ref())
        {
            return Err(crate::run::snapshot_error(error.clone()));
        }
        if self.budget.max_steps() == 0 {
            return Err(Error::invalid_input(
                "run max_steps must be greater than zero",
            ));
        }
        validate_instructions(&self.instructions)?;
        self.generation.validate()?;
        Ok(())
    }

    pub(crate) fn catalog(
        &self,
        specs: &[ToolSpec],
    ) -> Result<(ToolSet, Option<ToolVisibility>), Error> {
        let mut builder = ToolSetBuilder::default();
        for binding in self.tool_set.bindings().chain(&self.tools) {
            builder.insert(binding.clone()).map_err(catalog_error)?;
        }
        let visibility = self
            .tool_search
            .prepare(builder.names().chain(specs.iter().map(ToolSpec::name)))?
            .map(|search| search.install(&mut builder))
            .transpose()?;
        let tools = builder.build();
        validate_visible_tool_catalog(specs, &tools).map_err(catalog_error)?;
        Ok((tools, visibility))
    }

    pub(crate) fn record<T>(&mut self, value: Result<T, Error>) -> Option<T> {
        match value {
            Ok(value) => Some(value),
            Err(error) => {
                self.config_error.get_or_insert_with(|| Arc::new(error));
                None
            }
        }
    }

    pub(crate) fn replace_call_options(&mut self, options: CallOptions) {
        self.call_options = options;
        self.call_options_error = None;
    }

    pub(crate) fn set_timeout(&mut self, timeout: std::time::Duration) {
        match self.call_options.clone().with_timeout(timeout) {
            Ok(options) => self.call_options = options,
            Err(error) => {
                self.call_options_error
                    .get_or_insert_with(|| Arc::new(Error::from(error)));
            }
        }
    }
}

fn catalog_error(error: impl std::error::Error + Send + Sync + 'static) -> Error {
    Error::invalid_input("conflicting model tool definitions").with_source(error)
}

pub(crate) fn validate_instructions(messages: &[Message]) -> Result<(), Error> {
    for message in messages {
        if !matches!(
            message.role(),
            siumai_core::MessageRole::System | siumai_core::MessageRole::Developer
        ) {
            return Err(Error::invalid_input(
                "instructions must be system or developer messages",
            ));
        }
        message.validate()?;
    }
    Ok(())
}

pub(crate) fn merge_generation(base: &mut GenerationConfig, overrides: GenerationConfig) {
    base.max_output_tokens = overrides.max_output_tokens.or(base.max_output_tokens);
    base.temperature = overrides.temperature.or(base.temperature);
    base.top_p = overrides.top_p.or(base.top_p);
    base.top_k = overrides.top_k.or(base.top_k);
    base.presence_penalty = overrides.presence_penalty.or(base.presence_penalty);
    base.frequency_penalty = overrides.frequency_penalty.or(base.frequency_penalty);
    base.seed = overrides.seed.or(base.seed);
    base.reasoning = overrides.reasoning.or(base.reasoning.take());
    if !overrides.stop_sequences.is_empty() {
        base.stop_sequences = overrides.stop_sequences;
    }
}

macro_rules! run_config_methods {
    () => {
        pub fn instructions(mut self, instructions: impl Into<String>) -> Self {
            self.config.instructions = vec![siumai_core::Message::system(instructions)];
            self
        }
        pub fn instruction_messages(
            mut self,
            messages: impl IntoIterator<Item = siumai_core::Message>,
        ) -> Self {
            self.config.instructions = messages.into_iter().collect();
            self
        }
        pub fn system(self, system: impl Into<String>) -> Self {
            self.instructions(system)
        }
        pub fn tool(mut self, tool: impl crate::IntoTool) -> Self {
            if let Some(binding) = self.config.record(tool.into_tool()) {
                self.config.tools.push(binding);
            }
            self
        }
        pub fn tools(mut self, tools: impl IntoIterator<Item = impl crate::IntoTool>) -> Self {
            for tool in tools {
                self = self.tool(tool);
            }
            self
        }
        pub fn tool_set(mut self, tools: crate::tool::ToolSet) -> Self {
            self.config.tool_set = tools;
            self
        }
        pub fn deferred_tool(self, tool: impl Into<crate::DeferredTool>) -> Self {
            self.deferred_tools([tool.into()])
        }
        pub fn deferred_tools(
            mut self,
            tools: impl IntoIterator<Item = impl Into<crate::DeferredTool>>,
        ) -> Self {
            self.config
                .tool_search
                .tools
                .extend(tools.into_iter().map(Into::into));
            self
        }
        pub fn deferred_tool_with_keywords(
            self,
            tool: impl crate::IntoTool,
            keywords: impl IntoIterator<Item = impl Into<String>>,
        ) -> Self {
            self.deferred_tool(crate::DeferredTool::new(tool).with_keywords(keywords))
        }
        pub fn tool_search_options(mut self, options: crate::ToolSearchOptions) -> Self {
            self.config.tool_search.options = Some(options);
            self
        }
        pub fn tool_choice(mut self, choice: siumai_core::ToolChoice) -> Self {
            self.config.tool_choice = Some(choice);
            self
        }
        pub fn approval_decider(
            mut self,
            decider: std::sync::Arc<dyn crate::tool::ApprovalDecider>,
        ) -> Self {
            self.config.approval_decider = decider;
            self
        }
        /// Restrict model invocation and local tool authorization to one Registry route.
        ///
        /// Direct unrouted models (`route_id() == None`) remain permitted; any candidate
        /// or completed response carrying a different Registry route is rejected before
        /// model submission or local tool authorization.
        pub fn allowed_route(mut self, route: siumai_core::RouteId) -> Self {
            self.config.allowed_route = Some(route);
            self
        }
        /// Bind a typed provider option to the model selected before fallback. A step hook
        /// can replace these defaults for a different provider using `with_provider_options`.
        pub fn with_provider_option<TOpt: siumai_core::TypedProviderOptions>(
            mut self,
            option: &TOpt,
        ) -> Self {
            if let Some(option) = self
                .config
                .record(crate::step_options::PendingProviderOption::new(option))
            {
                self.config.provider_options.push(option);
            }
            self
        }
        /// Bind raw JSON provider options to the model selected before fallback.
        ///
        /// The value must be a JSON object and is validated against `CallOptions` bounds and
        /// the selected provider's protected-field rules before submission.
        pub fn with_raw_provider_option(mut self, option: serde_json::Value) -> Self {
            self.config.raw_provider_options.push(option);
            self
        }
        pub fn step_options(mut self, options: crate::StepOptions) -> Self {
            self.config.step_options = options;
            self
        }
        pub fn generation(mut self, generation: siumai_core::GenerationConfig) -> Self {
            self.config.generation = generation;
            self.config.replace_stop_sequences = true;
            self
        }
        pub fn temperature(mut self, temperature: f64) -> Self {
            self.config.generation.temperature = Some(temperature);
            self
        }
        /// Request a per-call output token limit from the model.
        /// Use [`crate::RunBudgetBuilder::max_known_total_tokens`] for a run-wide limit.
        pub fn max_tokens(mut self, max_tokens: u64) -> Self {
            self.config.generation.max_output_tokens = Some(max_tokens);
            self
        }
        /// Alias for [`Self::max_tokens`] specifying the output token limit per model call.
        pub fn max_output_tokens(self, max_tokens: u64) -> Self {
            self.max_tokens(max_tokens)
        }
        pub fn top_p(mut self, top_p: f64) -> Self {
            self.config.generation.top_p = Some(top_p);
            self
        }
        pub fn seed(mut self, seed: u64) -> Self {
            self.config.generation.seed = Some(seed);
            self
        }
        pub fn reasoning(mut self, effort: siumai_core::ReasoningEffort) -> Self {
            self.config.generation.reasoning = Some(effort);
            self
        }
        pub fn stop_sequences(
            mut self,
            sequences: impl IntoIterator<Item = impl Into<String>>,
        ) -> Self {
            self.config.generation.stop_sequences = sequences.into_iter().map(Into::into).collect();
            self.config.replace_stop_sequences = true;
            self
        }
        pub fn max_steps(mut self, maximum: u32) -> Self {
            self.config.budget.set_max_steps(maximum);
            self
        }
        pub fn budget(mut self, budget: crate::RunBudget) -> Self {
            self.config.budget = budget;
            self
        }
        pub fn stop_when(mut self, condition: crate::StopWhen) -> Self {
            self.config.stop_when = condition;
            self
        }
        pub fn projection_policy(mut self, policy: crate::ProjectionPolicy) -> Self {
            self.config.projection_policy = policy;
            self
        }
        pub fn tool_outcome_policy(mut self, policy: crate::ToolOutcomePolicy) -> Self {
            self.config.tool_outcome_policy = policy;
            self
        }
        pub fn call_options(mut self, options: siumai_core::CallOptions) -> Self {
            self.config.replace_call_options(options);
            self
        }
        pub fn timeout(mut self, timeout: std::time::Duration) -> Self {
            self.config.set_timeout(timeout);
            self
        }
        pub fn cancellation(mut self, cancellation: siumai_core::Cancellation) -> Self {
            self.config.call_options = self.config.call_options.with_cancellation(cancellation);
            self
        }
        pub fn prepare_step<F, Fut>(mut self, hook: F) -> Self
        where
            F: Fn(crate::PrepareStepContext) -> Fut + Send + Sync + 'static,
            Fut: std::future::Future<Output = Result<crate::PrepareStepResult, siumai_core::Error>>
                + Send
                + 'static,
        {
            self.config.prepare_step =
                Some(std::sync::Arc::new(move |context| Box::pin(hook(context))));
            self
        }
        /// Attempt to repair an unknown tool name or invalid tool arguments before falling
        /// back to a recoverable error outcome or fatal failure.
        pub fn repair_tool_call<F, Fut>(mut self, hook: F) -> Self
        where
            F: Fn(crate::ToolCallRepairContext) -> Fut + Send + Sync + 'static,
            Fut: std::future::Future<Output = Option<siumai_core::ToolCall>> + Send + 'static,
        {
            self.config.repair_tool_call =
                Some(std::sync::Arc::new(move |context| Box::pin(hook(context))));
            self
        }
        pub fn on_start(
            mut self,
            hook: impl Fn(&crate::RunStartEvent) + Send + Sync + 'static,
        ) -> Self {
            self.config.callbacks.start = Some(std::sync::Arc::new(hook));
            self
        }
        pub fn on_step_start(
            mut self,
            hook: impl Fn(&crate::StepStartEvent) + Send + Sync + 'static,
        ) -> Self {
            self.config.callbacks.step_start = Some(std::sync::Arc::new(hook));
            self
        }
        pub fn on_tool_start(
            mut self,
            hook: impl Fn(&crate::ToolStartEvent<'_>) + Send + Sync + 'static,
        ) -> Self {
            self.config.callbacks.tool_start = Some(std::sync::Arc::new(hook));
            self
        }
        pub fn on_tool_end(
            mut self,
            hook: impl Fn(&crate::ToolEndEvent<'_>) + Send + Sync + 'static,
        ) -> Self {
            self.config.callbacks.tool_end = Some(std::sync::Arc::new(hook));
            self
        }
        pub fn on_step_finish(
            mut self,
            hook: impl Fn(&crate::StepRecord) + Send + Sync + 'static,
        ) -> Self {
            self.config.callbacks.step_finish = Some(std::sync::Arc::new(hook));
            self
        }
        pub fn on_finish(
            mut self,
            hook: impl Fn(&crate::FinishEvent<'_>) + Send + Sync + 'static,
        ) -> Self {
            self.config.callbacks.finish = Some(std::sync::Arc::new(hook));
            self
        }
    };
}

pub(crate) use run_config_methods;

/// A fluent run builder. Awaiting it generates an outcome or establishes a stream according to
/// its entry point. Every setting is shared with [`crate::AgentBuilder`].
#[must_use]
pub struct RunCall<T = String, const STREAM: bool = false> {
    resolve: ModelResolver,
    config: RunConfig,
    output: Output<T>,
    request: LanguageRequest,
    history: HistorySource,
    delegation: Option<Delegation>,
}

enum HistorySource {
    SelectedModel,
    Conversation(Option<ModelDescriptor>),
}

pub type GenerateTextCall<T = String> = RunCall<T, false>;
pub type StreamTextCall<T = String> = RunCall<T, true>;

/// Generate assistant text or provide a typed contract with `.output(...)`.
pub fn generate_text(model: impl ModelSource) -> GenerateTextCall {
    RunCall::new(model, RunConfig::default(), Output::text())
}

/// Stream assistant text or provide a typed contract with `.output(...)`.
///
/// A fallback configured to probe pre-output stream failures selects the first
/// committed candidate before returning the run stream. Model events from
/// failed probes are not emitted, but candidate transitions are recorded.
pub fn stream_text(model: impl ModelSource) -> StreamTextCall {
    RunCall::new(model, RunConfig::default(), Output::text())
}

pub fn generate_object<M, T>(model: M) -> GenerateTextCall<T>
where
    M: ModelSource,
    T: DeserializeOwned + JsonSchema + 'static,
{
    generate_text(model).output(Output::object::<T>())
}

pub fn stream_object<M, T>(model: M) -> StreamTextCall<T>
where
    M: ModelSource,
    T: DeserializeOwned + JsonSchema + 'static,
{
    stream_text(model).output(Output::object::<T>())
}

impl<T, const STREAM: bool> RunCall<T, STREAM> {
    pub(crate) fn new(model: impl ModelSource, mut config: RunConfig, output: Output<T>) -> Self {
        let mut request = LanguageRequest::new(Vec::new())
            .with_generation(std::mem::take(&mut config.generation));
        request.tool_choice = config.tool_choice.take();
        config.replace_stop_sequences = false;
        Self {
            resolve: Box::new(move || model.resolve_model()),
            config,
            output,
            request,
            history: HistorySource::SelectedModel,
            delegation: None,
        }
    }

    pub fn prompt(self, prompt: impl Into<String>) -> Self {
        self.message(Message::user(prompt))
    }
    pub fn message(mut self, message: Message) -> Self {
        self.request.messages.push(message);
        self
    }
    pub fn messages(mut self, messages: impl IntoIterator<Item = Message>) -> Self {
        self.request.messages.extend(messages);
        self
    }
    pub fn input(mut self, input: impl Into<LanguageInput>) -> Self {
        let request = input.into().into_request();
        self.request.messages.extend(request.messages);
        merge_generation(&mut self.request.generation, request.generation);
        self.request.tools.extend(request.tools);
        self.request.tool_choice = request.tool_choice.or(self.request.tool_choice.take());
        if let Some(spec) = request.structured_output
            && self.request.structured_output.replace(spec).is_some()
        {
            self.config.record::<()>(Err(Error::invalid_input(
                "multiple requests supplied structured output schemas",
            )));
        }
        self
    }
    pub fn output<U>(self, output: Output<U>) -> RunCall<U, STREAM> {
        RunCall {
            resolve: self.resolve,
            config: self.config,
            output,
            request: self.request,
            history: self.history,
            delegation: self.delegation,
        }
    }

    pub(crate) fn with_conversation_history(mut self, source: Option<ModelDescriptor>) -> Self {
        self.history = HistorySource::Conversation(source);
        self
    }
    pub(crate) fn with_delegation(mut self, delegation: Delegation) -> Self {
        self.delegation = Some(delegation);
        self
    }

    run_config_methods!();

    fn assemble(mut self, mode: RunMode) -> Result<RunEngine<T>, Error> {
        self.config.validate()?;
        self.output.validate()?;
        let model = (self.resolve)()?;
        let source = match self.history {
            HistorySource::SelectedModel => Some(model.descriptor().clone()),
            HistorySource::Conversation(source) => source,
        };
        if self.config.replace_stop_sequences {
            self.request.generation.stop_sequences.clear();
        }
        merge_generation(
            &mut self.request.generation,
            std::mem::take(&mut self.config.generation),
        );
        self.request.tool_choice = self.config.tool_choice.take().or(self.request.tool_choice);
        RunEngine::new(
            self.config,
            self.output,
            self.request,
            model,
            mode,
            source,
            self.delegation,
        )
    }
}

impl<T: Send + 'static> GenerateTextCall<T> {
    pub fn send(self) -> BoxFuture<'static, Result<RunOutcome<T>, Error>> {
        Box::pin(async move { self.assemble(RunMode::Generate)?.generate().await })
    }
}

impl<T: Send + 'static> StreamTextCall<T> {
    pub fn send(self) -> BoxFuture<'static, Result<RunStream<T>, Error>> {
        Box::pin(async move { self.assemble(RunMode::Stream)?.stream().await })
    }
}

impl<T: Send + 'static> IntoFuture for GenerateTextCall<T> {
    type Output = Result<RunOutcome<T>, Error>;
    type IntoFuture = BoxFuture<'static, Self::Output>;
    fn into_future(self) -> Self::IntoFuture {
        self.send()
    }
}

impl<T: Send + 'static> IntoFuture for StreamTextCall<T> {
    type Output = Result<RunStream<T>, Error>;
    type IntoFuture = BoxFuture<'static, Self::Output>;
    fn into_future(self) -> Self::IntoFuture {
        self.send()
    }
}
