//! Ergonomic high-level SDK: `generate_text`, `stream_text`, `generate_object`,
//! `stream_object`, unified `Output<T>`, `StopWhen`, `PrepareStep`, and single-reader `StreamText`.

use std::collections::BTreeSet;
use std::fmt;
use std::future::IntoFuture;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use async_stream::stream;
use futures::future::BoxFuture;
use futures::{Stream, StreamExt};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use siumai_core::{
    CallOptions, Cancellation, Citation, ContentPart, Error, ErrorKind, ExecutionOwner,
    GenerationConfig, LanguageInput, LanguageModel, LanguageRequest, LanguageResponse,
    LanguageStream, LanguageStreamEvent, LanguageTermination, Message, MessageRole,
    ReasoningEffort, StreamTerminal, StructuredOutputSpec, ToolCall, ToolChoice, ToolOutcome,
    ToolResult, TypedProviderOptions, Usage, UsageUpdate, UsageValue,
};
use tracing::Instrument;

use crate::partial_json::{ArrayElementExtractor, repair_partial_json};
use crate::schema_dialect::{PreparedWireSchema, SchemaDialect, schema_for};
use crate::tool::{
    ApprovalDecider, ApprovalDecision, ApprovalPolicy, ApprovalRequest, ExternalApprovalDecider,
    ToolBinding, ToolConcurrency, ToolExecutionError, ToolSet, ToolSetBuilder,
};
use crate::typed_tool::IntoTool;
use crate::{ModelTarget, OutputSchemaValidator, RepairPolicy, StepRecord};

#[cfg(feature = "json-schema")]
use crate::JsonSchemaValidator;

const REPAIR_INSTRUCTION: &str = "The previous structured-output response was invalid. Return one replacement JSON value that matches the requested schema. Do not call tools and do not wrap the JSON in Markdown or prose.";

/// Source that yields a ready [`LanguageModel`] when a high-level call begins executing.
///
/// Implemented automatically for every concrete `LanguageModel + 'static` (including
/// `Arc<dyn LanguageModel>`), for [`LazyModel`], and for facade selectors such as
/// `siumai::openai("gpt-5")`.
pub trait ModelSource: Send + 'static {
    fn resolve_model(self) -> Result<Arc<dyn LanguageModel>, Error>;
}

impl<M> ModelSource for M
where
    M: LanguageModel + 'static,
{
    fn resolve_model(self) -> Result<Arc<dyn LanguageModel>, Error> {
        Ok(Arc::new(self))
    }
}

/// Deferred model resolver that constructs or looks up a model only when executed.
pub struct LazyModel {
    resolver: Box<dyn FnOnce() -> Result<Arc<dyn LanguageModel>, Error> + Send>,
}

impl fmt::Debug for LazyModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("LazyModel").finish_non_exhaustive()
    }
}

impl LazyModel {
    pub fn new<F>(resolver: F) -> Self
    where
        F: FnOnce() -> Result<Arc<dyn LanguageModel>, Error> + Send + 'static,
    {
        Self {
            resolver: Box::new(resolver),
        }
    }
}

impl ModelSource for LazyModel {
    fn resolve_model(self) -> Result<Arc<dyn LanguageModel>, Error> {
        (self.resolver)()
    }
}

/// Namespace of constructors for [`OutputMode<O>`].
pub struct Output;

impl Output {
    /// Ordinary plain-text generation (the default for `generate_text` / `stream_text`).
    pub fn text() -> OutputMode<String> {
        OutputMode {
            spec: OutputModeSpec::Text,
            decoder: Arc::new(|value| match value {
                Value::String(text) => Ok(text),
                other => Ok(other.to_string()),
            }),
            validator: None,
            config_error: None,
        }
    }

    /// Untyped JSON object output mode.
    pub fn json() -> OutputMode<Value> {
        let raw_schema = json!({ "type": "object" });
        OutputMode {
            spec: OutputModeSpec::Structured {
                name: "json_output".to_string(),
                description: None,
                raw_schema,
                wrapper_key: None,
                repair: RepairPolicy::Disabled,
                strict_object_schema: false,
            },
            decoder: Arc::new(Ok),
            validator: None,
            config_error: None,
        }
    }

    /// Strongly-typed JSON object output backed by `schemars::JsonSchema` + local validation.
    pub fn object<T>() -> OutputMode<T>
    where
        T: DeserializeOwned + JsonSchema + Send + 'static,
    {
        let raw_schema = schema_for::<T>();
        let name = sanitize_schema_name(T::schema_name().as_ref());
        Self::structured_from_schema(name, raw_schema, Some("result"))
    }

    /// Strongly-typed array output (`Vec<T>`) supporting both strict final decoding and
    /// real-time `StreamText::element_stream()`.
    pub fn array<T>() -> OutputMode<Vec<T>>
    where
        T: DeserializeOwned + JsonSchema + Send + 'static,
    {
        let raw_schema = schema_for::<Vec<T>>();
        let item_name = sanitize_schema_name(T::schema_name().as_ref());
        let name = sanitize_schema_name(&format!("{item_name}_list"));
        Self::structured_from_schema(name, raw_schema, Some("elements"))
    }

    /// Enumerated string choice constrained to a finite set of allowed options.
    pub fn choice<I, S>(choices: I) -> OutputMode<String>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let values: Vec<String> = choices.into_iter().map(Into::into).collect();
        if values.is_empty() {
            return OutputMode {
                spec: OutputModeSpec::Text,
                decoder: Arc::new(|_| {
                    Err(Error::invalid_input(
                        "Output::choice requires at least one allowed option",
                    ))
                }),
                validator: None,
                config_error: Some((
                    "Output::choice requires at least one allowed option",
                    Arc::from("empty choice option list"),
                )),
            };
        }
        let enum_values: Vec<Value> = values.iter().cloned().map(Value::String).collect();
        let raw_schema = json!({
            "type": "string",
            "enum": enum_values,
        });
        let allowed: BTreeSet<String> = values.into_iter().collect();
        let mut mode = Self::structured_from_schema::<String>(
            "choice".to_string(),
            raw_schema,
            Some("result"),
        );
        mode.decoder = Arc::new(move |value| {
            let chosen: String = serde_json::from_value(value).map_err(|err| {
                Error::structured_output("structured choice decode failed").with_source(err)
            })?;
            if !allowed.contains(&chosen) {
                return Err(Error::structured_output(
                    "structured choice response was not in the allowed option set",
                ));
            }
            Ok(chosen)
        });
        mode
    }

    fn structured_from_schema<T>(
        name: String,
        raw_schema: Value,
        wrapper_key: Option<&'static str>,
    ) -> OutputMode<T>
    where
        T: DeserializeOwned + Send + 'static,
    {
        #[cfg(feature = "json-schema")]
        let (validator, config_error) = match JsonSchemaValidator::new(&raw_schema) {
            Ok(v) => (Some(Arc::new(v) as Arc<dyn OutputSchemaValidator>), None),
            Err(err) => (
                None,
                Some((
                    "invalid structured output schema",
                    Arc::from(err.to_string()),
                )),
            ),
        };
        #[cfg(not(feature = "json-schema"))]
        let (validator, config_error) = (None, None);

        OutputMode {
            spec: OutputModeSpec::Structured {
                name,
                description: None,
                raw_schema,
                wrapper_key,
                repair: RepairPolicy::Disabled,
                strict_object_schema: true,
            },
            decoder: Arc::new(|value| {
                serde_json::from_value::<T>(value).map_err(|err| {
                    Error::structured_output("structured output typed decode failed")
                        .with_source(err)
                })
            }),
            validator,
            config_error,
        }
    }
}

#[derive(Clone)]
enum OutputModeSpec {
    Text,
    Structured {
        name: String,
        description: Option<String>,
        raw_schema: Value,
        wrapper_key: Option<&'static str>,
        repair: RepairPolicy,
        strict_object_schema: bool,
    },
}

/// Typed output specification controlling wire structured-output encoding and final decoding.
pub struct OutputMode<O> {
    spec: OutputModeSpec,
    decoder: Arc<dyn Fn(Value) -> Result<O, Error> + Send + Sync>,
    validator: Option<Arc<dyn OutputSchemaValidator>>,
    config_error: Option<(&'static str, Arc<str>)>,
}

impl<O> Clone for OutputMode<O> {
    fn clone(&self) -> Self {
        Self {
            spec: self.spec.clone(),
            decoder: Arc::clone(&self.decoder),
            validator: self.validator.clone(),
            config_error: self.config_error.clone(),
        }
    }
}

impl<O> fmt::Debug for OutputMode<O> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.spec {
            OutputModeSpec::Text => formatter.write_str("OutputMode::Text"),
            OutputModeSpec::Structured {
                name,
                wrapper_key,
                repair,
                ..
            } => formatter
                .debug_struct("OutputMode::Structured")
                .field("name", name)
                .field("wrapper_key", wrapper_key)
                .field("repair", repair)
                .finish_non_exhaustive(),
        }
    }
}

impl<O> OutputMode<O> {
    /// Override the schema name sent to the provider.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        if let OutputModeSpec::Structured {
            name: ref mut existing,
            ..
        } = self.spec
        {
            *existing = sanitize_schema_name(&name.into());
        }
        self
    }

    /// Attach a human-readable schema description sent to the provider.
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        if let OutputModeSpec::Structured {
            description: ref mut existing,
            ..
        } = self.spec
        {
            *existing = Some(description.into());
        }
        self
    }

    /// Set the bounded repair policy (`Disabled` by default; `OneAttempt` allows one
    /// tool-free repair model call if strict JSON parsing or schema validation fails).
    pub fn with_repair(mut self, policy: RepairPolicy) -> Self {
        if let OutputModeSpec::Structured {
            repair: ref mut existing,
            ..
        } = self.spec
        {
            *existing = policy;
        }
        self
    }

    /// Enable one bounded tool-free repair attempt if strict validation fails.
    pub fn repair_once(self) -> Self {
        self.with_repair(RepairPolicy::OneAttempt)
    }

    fn is_structured(&self) -> bool {
        matches!(self.spec, OutputModeSpec::Structured { .. })
    }

    fn repair_policy(&self) -> RepairPolicy {
        match &self.spec {
            OutputModeSpec::Text => RepairPolicy::Disabled,
            OutputModeSpec::Structured { repair, .. } => *repair,
        }
    }

    fn prepare_wire(
        &self,
        dialect: SchemaDialect,
    ) -> Result<Option<(StructuredOutputSpec, PreparedWireSchema)>, Error> {
        if let Some((summary, detail)) = &self.config_error {
            return Err(
                Error::invalid_input(*summary).with_source(std::io::Error::other(detail.as_ref()))
            );
        }
        let OutputModeSpec::Structured {
            name,
            description,
            raw_schema,
            wrapper_key,
            strict_object_schema,
            ..
        } = &self.spec
        else {
            return Ok(None);
        };

        let effective_dialect = if *strict_object_schema {
            dialect
        } else {
            SchemaDialect::Generic
        };

        let prepared = effective_dialect
            .prepare(raw_schema, *wrapper_key)
            .map_err(|err| {
                Error::invalid_input(
                    "structured output schema is incompatible with provider dialect",
                )
                .with_source(err)
            })?;

        let wire_spec = StructuredOutputSpec {
            name: name.clone(),
            description: description.clone(),
            schema: prepared.schema().clone(),
            strict: *strict_object_schema,
        };
        Ok(Some((wire_spec, prepared)))
    }

    fn decode_response(
        &self,
        response: &LanguageResponse,
        prepared: Option<&PreparedWireSchema>,
    ) -> Result<O, DecodeOutcomeError> {
        match &self.spec {
            OutputModeSpec::Text => {
                let text = response.output_text().unwrap_or_default();
                (self.decoder)(Value::String(text)).map_err(DecodeOutcomeError::NonRepairable)
            }
            OutputModeSpec::Structured { raw_schema, .. } => {
                if let LanguageTermination::Incomplete(_) = response.termination() {
                    return Err(DecodeOutcomeError::NonRepairable(Error::structured_output(
                        "structured output response terminated before completion",
                    )));
                }
                let raw_text = response.output_text().ok_or_else(|| {
                    DecodeOutcomeError::Repairable(Error::structured_output(
                        "structured output response contained no text content",
                    ))
                })?;

                let parsed: Value = serde_json::from_str(&raw_text).map_err(|err| {
                    DecodeOutcomeError::Repairable(
                        Error::structured_output("structured output was not valid JSON")
                            .with_source(err),
                    )
                })?;

                let unwrapped = match prepared {
                    Some(wire) => wire.unwrap_value(parsed).map_err(|err| {
                        DecodeOutcomeError::Repairable(
                            Error::structured_output(
                                "structured output wrapper field was missing from response",
                            )
                            .with_source(err),
                        )
                    })?,
                    None => parsed,
                };

                if let Some(validator) = &self.validator {
                    validator.validate(raw_schema, &unwrapped).map_err(|err| {
                        DecodeOutcomeError::Repairable(
                            Error::structured_output(
                                "structured output failed JSON Schema validation",
                            )
                            .with_source(err),
                        )
                    })?;
                }

                (self.decoder)(unwrapped).map_err(DecodeOutcomeError::NonRepairable)
            }
        }
    }
}

enum DecodeOutcomeError {
    Repairable(Error),
    NonRepairable(Error),
}

impl DecodeOutcomeError {
    fn into_error(self) -> Error {
        match self {
            Self::Repairable(e) | Self::NonRepairable(e) => e,
        }
    }

    fn is_repairable(&self) -> bool {
        matches!(self, Self::Repairable(_))
    }
}

/// Summary of one completed step passed to [`StopWhen::custom`] predicates.
#[derive(Debug, Clone)]
pub struct StepSummary {
    /// Zero-based index of the step that just completed.
    pub step_index: u32,
    /// Total number of steps completed so far (1-based).
    pub steps_completed: u32,
    /// Names of local tool calls requested by the model in this step.
    pub tool_calls: Vec<String>,
    /// Whether the model requested any local tool calls in this step.
    pub has_tool_calls: bool,
    /// Canonical model termination for this step.
    pub finish_reason: LanguageTermination,
}

type CustomStopFn = Arc<dyn Fn(&StepSummary) -> bool + Send + Sync>;

/// Declarative loop termination predicate for multi-step tool execution.
#[derive(Clone)]
pub enum StopWhen {
    /// Stop once `max_steps` model calls have completed.
    StepCount(u32),
    /// Stop after a step that invoked a tool with the given name.
    HasToolCall(String),
    /// Stop when a custom host predicate returns `true`.
    Custom(CustomStopFn),
    /// Stop when any child condition returns `true`.
    Any(Vec<StopWhen>),
}

impl fmt::Debug for StopWhen {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StepCount(n) => formatter.debug_tuple("StepCount").field(n).finish(),
            Self::HasToolCall(name) => formatter.debug_tuple("HasToolCall").field(name).finish(),
            Self::Custom(_) => formatter.write_str("Custom(<fn>)"),
            Self::Any(list) => formatter.debug_tuple("Any").field(list).finish(),
        }
    }
}

impl StopWhen {
    /// Stop after at most `max_steps` model steps (clamped to at least 1).
    pub fn step_count(max_steps: u32) -> Self {
        Self::StepCount(max_steps.max(1))
    }

    /// Stop once the model invokes the named tool (after that tool finishes executing).
    pub fn has_tool_call(name: impl Into<String>) -> Self {
        Self::HasToolCall(name.into())
    }

    /// Stop when the supplied closure returns `true`.
    pub fn custom<F>(predicate: F) -> Self
    where
        F: Fn(&StepSummary) -> bool + Send + Sync + 'static,
    {
        Self::Custom(Arc::new(predicate))
    }

    /// Combine multiple stop conditions with logical OR.
    pub fn any(conditions: impl IntoIterator<Item = StopWhen>) -> Self {
        Self::Any(conditions.into_iter().collect())
    }

    fn should_stop(&self, summary: &StepSummary) -> bool {
        match self {
            Self::StepCount(max) => summary.steps_completed >= (*max).max(1),
            Self::HasToolCall(name) => summary.tool_calls.iter().any(|call| call == name),
            Self::Custom(predicate) => predicate(summary),
            Self::Any(conditions) => conditions.iter().any(|cond| cond.should_stop(summary)),
        }
    }

    fn hard_step_cap(&self) -> u32 {
        match self {
            Self::StepCount(max) => (*max).max(1),
            Self::Any(conditions) => conditions
                .iter()
                .map(Self::hard_step_cap)
                .min()
                .unwrap_or(100),
            Self::HasToolCall(_) | Self::Custom(_) => 100,
        }
    }
}

/// Read-only context supplied to [`PrepareStepFn`] before each model step.
pub struct PrepareStepContext<'a> {
    pub step_index: u32,
    pub messages: &'a [Message],
    pub steps: &'a [StepRecord],
    pub model_target: &'a ModelTarget,
}

/// Optional per-step overrides returned by a `prepare_step` hook.
#[derive(Default)]
pub struct PrepareStepResult {
    pub model: Option<Arc<dyn LanguageModel>>,
    pub system: Option<String>,
    pub active_tools: Option<Vec<String>>,
    pub tool_choice: Option<ToolChoice>,
    pub messages: Option<Vec<Message>>,
    pub call_options: Option<CallOptions>,
}

impl PrepareStepResult {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_model<M: LanguageModel + 'static>(mut self, model: M) -> Self {
        self.model = Some(Arc::new(model));
        self
    }

    pub fn with_shared_model(mut self, model: Arc<dyn LanguageModel>) -> Self {
        self.model = Some(model);
        self
    }

    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.system = Some(system.into());
        self
    }

    pub fn with_active_tools<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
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

    pub fn with_call_options(mut self, options: CallOptions) -> Self {
        self.call_options = Some(options);
        self
    }
}

pub type PrepareStepFn = Arc<dyn Fn(&PrepareStepContext<'_>) -> PrepareStepResult + Send + Sync>;
pub type OnStepFinishFn = Arc<dyn Fn(&StepRecord) + Send + Sync>;

/// Terminal result produced by [`generate_text`], [`generate_object`], and [`StreamText::finish`].
#[derive(Debug, Clone)]
pub struct GenerateTextResult<O = String> {
    pub text: String,
    pub output: O,
    pub reasoning: Option<String>,
    pub steps: Vec<StepRecord>,
    pub response: LanguageResponse,
    pub messages: Vec<Message>,
    pub total_usage: Usage,
    pub finish_reason: LanguageTermination,
    pub was_repaired: bool,
}

impl<O> GenerateTextResult<O> {
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn output(&self) -> &O {
        &self.output
    }

    pub fn into_output(self) -> O {
        self.output
    }

    pub fn reasoning(&self) -> Option<&str> {
        self.reasoning.as_deref()
    }

    pub fn steps(&self) -> &[StepRecord] {
        &self.steps
    }

    pub fn response(&self) -> &LanguageResponse {
        &self.response
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    pub fn total_usage(&self) -> &Usage {
        &self.total_usage
    }

    pub fn finish_reason(&self) -> &LanguageTermination {
        &self.finish_reason
    }

    pub fn was_repaired(&self) -> bool {
        self.was_repaired
    }

    /// Borrow all tool calls emitted across all completed steps in execution order.
    pub fn tool_calls(&self) -> Vec<&ToolCall> {
        self.steps
            .iter()
            .flat_map(|step| step.response().content())
            .filter_map(|part| match part {
                ContentPart::ToolCall(call) => Some(call),
                _ => None,
            })
            .collect()
    }

    /// Borrow all local tool execution results produced across all completed steps.
    pub fn tool_results(&self) -> Vec<&ToolResult> {
        self.steps
            .iter()
            .flat_map(|step| step.tool_results())
            .collect()
    }
}

/// Full-fidelity stream item yielded by [`StreamText::full_stream`].
#[derive(Debug)]
#[non_exhaustive]
pub enum StreamPart {
    StepStart {
        step_index: u32,
        target: ModelTarget,
    },
    TextStart {
        id: String,
    },
    TextDelta {
        id: String,
        delta: String,
    },
    TextEnd {
        id: String,
    },
    ReasoningStart {
        id: String,
    },
    ReasoningDelta {
        id: String,
        delta: String,
    },
    ReasoningEnd {
        id: String,
    },
    ToolInputStart {
        id: String,
        name: String,
        owner: ExecutionOwner,
    },
    ToolInputDelta {
        id: String,
        delta: String,
    },
    ToolCall(ToolCall),
    ToolResult(ToolResult),
    Citation(Citation),
    Usage(UsageUpdate),
    StepFinish {
        step_index: u32,
        record: Box<StepRecord>,
    },
    Error(Error),
}

struct SdkCallConfig<O> {
    model_resolver: Box<dyn FnOnce() -> Result<Arc<dyn LanguageModel>, Error> + Send>,
    system: Option<String>,
    messages: Vec<Message>,
    generation: GenerationConfig,
    tools: Vec<Result<ToolBinding, Error>>,
    tool_set: Option<ToolSet>,
    tool_choice: Option<ToolChoice>,
    output: OutputMode<O>,
    schema_dialect: Option<SchemaDialect>,
    stop_when: Option<StopWhen>,
    prepare_step: Option<PrepareStepFn>,
    call_options: CallOptions,
    approval_decider: Option<Arc<dyn ApprovalDecider>>,
    on_step_finish: Option<OnStepFinishFn>,
    config_error: Option<Error>,
}

impl<O> SdkCallConfig<O> {
    fn new<M: ModelSource>(model: M, output: OutputMode<O>) -> Self {
        Self {
            model_resolver: Box::new(move || model.resolve_model()),
            system: None,
            messages: Vec::new(),
            generation: GenerationConfig::default(),
            tools: Vec::new(),
            tool_set: None,
            tool_choice: None,
            output,
            schema_dialect: None,
            stop_when: None,
            prepare_step: None,
            call_options: CallOptions::default(),
            approval_decider: None,
            on_step_finish: None,
            config_error: None,
        }
    }

    fn with_output<U>(self, output: OutputMode<U>) -> SdkCallConfig<U> {
        SdkCallConfig {
            model_resolver: self.model_resolver,
            system: self.system,
            messages: self.messages,
            generation: self.generation,
            tools: self.tools,
            tool_set: self.tool_set,
            tool_choice: self.tool_choice,
            output,
            schema_dialect: self.schema_dialect,
            stop_when: self.stop_when,
            prepare_step: self.prepare_step,
            call_options: self.call_options,
            approval_decider: self.approval_decider,
            on_step_finish: self.on_step_finish,
            config_error: self.config_error,
        }
    }

    fn resolve_execution_state(self) -> Result<ResolvedCall<O>, Error> {
        if let Some(error) = self.config_error {
            return Err(error);
        }
        let model = (self.model_resolver)()?;

        let mut builder = ToolSetBuilder::default();
        if let Some(existing) = self.tool_set {
            for binding in existing.bindings() {
                builder.insert(binding.clone()).map_err(|err| {
                    Error::invalid_input("duplicate tool name in tool set").with_source(err)
                })?;
            }
        }
        for item in self.tools {
            let binding = item?;
            builder.insert(binding).map_err(|err| {
                Error::invalid_input("duplicate tool name in tool set").with_source(err)
            })?;
        }
        let tools = builder.build();

        let mut messages = Vec::new();
        if let Some(system) = &self.system {
            messages.push(Message::text(MessageRole::System, system.clone()));
        }
        messages.extend(self.messages);
        if messages.is_empty() {
            return Err(Error::invalid_input(
                "request requires at least one prompt or message",
            ));
        }

        let stop_when = self.stop_when.unwrap_or_else(|| {
            if tools.is_empty() {
                StopWhen::step_count(1)
            } else {
                StopWhen::step_count(10)
            }
        });

        let call_options = self.call_options.resolve_deadline().map_err(Error::from)?;

        Ok(ResolvedCall {
            model,
            messages,
            generation: self.generation,
            tools,
            tool_choice: self.tool_choice,
            output: self.output,
            schema_dialect: self.schema_dialect,
            stop_when,
            prepare_step: self.prepare_step,
            call_options,
            approval_decider: self
                .approval_decider
                .unwrap_or_else(|| Arc::new(ExternalApprovalDecider::default())),
            on_step_finish: self.on_step_finish,
        })
    }
}

struct ResolvedCall<O> {
    model: Arc<dyn LanguageModel>,
    messages: Vec<Message>,
    generation: GenerationConfig,
    tools: ToolSet,
    tool_choice: Option<ToolChoice>,
    output: OutputMode<O>,
    schema_dialect: Option<SchemaDialect>,
    stop_when: StopWhen,
    prepare_step: Option<PrepareStepFn>,
    call_options: CallOptions,
    approval_decider: Arc<dyn ApprovalDecider>,
    on_step_finish: Option<OnStepFinishFn>,
}

/// Start building a high-level text (or structured output) generation call.
pub fn generate_text<M: ModelSource>(model: M) -> GenerateTextCall<String> {
    GenerateTextCall {
        cfg: SdkCallConfig::new(model, Output::text()),
    }
}

/// Start building a high-level streaming text (or structured output) call.
pub fn stream_text<M: ModelSource>(model: M) -> StreamTextCall<String> {
    StreamTextCall {
        cfg: SdkCallConfig::new(model, Output::text()),
    }
}

/// Start building a strongly-typed structured object generation call.
pub fn generate_object<M, T>(model: M) -> GenerateTextCall<T>
where
    M: ModelSource,
    T: DeserializeOwned + JsonSchema + Send + 'static,
{
    GenerateTextCall {
        cfg: SdkCallConfig::new(model, Output::object::<T>()),
    }
}

/// Start building a strongly-typed streaming structured object call.
pub fn stream_object<M, T>(model: M) -> StreamTextCall<T>
where
    M: ModelSource,
    T: DeserializeOwned + JsonSchema + Send + 'static,
{
    StreamTextCall {
        cfg: SdkCallConfig::new(model, Output::object::<T>()),
    }
}

/// Owned builder for [`generate_text`] / [`generate_object`].
///
/// Implements [`IntoFuture`] (delegating to [`Self::send`]) so callers can `.await` directly
/// or pass `.send()` into `tokio::spawn` / `futures::future::join_all`.
pub struct GenerateTextCall<O = String> {
    cfg: SdkCallConfig<O>,
}

/// Owned builder for [`stream_text`] / [`stream_object`].
///
/// Implements [`IntoFuture`] (delegating to [`Self::send`]) returning a single-reader
/// [`StreamText<O>`].
pub struct StreamTextCall<O = String> {
    cfg: SdkCallConfig<O>,
}

macro_rules! impl_common_call_methods {
    ($ty:ident) => {
        impl<O> $ty<O> {
            /// Set a system instruction prepended ahead of conversation messages.
            pub fn system(mut self, system: impl Into<String>) -> Self {
                self.cfg.system = Some(system.into());
                self
            }

            /// Append a single user text prompt.
            pub fn prompt(mut self, prompt: impl Into<String>) -> Self {
                self.cfg
                    .messages
                    .push(Message::text(MessageRole::User, prompt.into()));
                self
            }

            /// Append a single message to the conversation history.
            pub fn message(mut self, message: Message) -> Self {
                self.cfg.messages.push(message);
                self
            }

            /// Append multiple messages to the conversation history.
            pub fn messages<I>(mut self, messages: I) -> Self
            where
                I: IntoIterator<Item = Message>,
            {
                self.cfg.messages.extend(messages);
                self
            }

            /// Populate messages/config from a canonical [`LanguageInput`].
            pub fn input<I: Into<LanguageInput>>(mut self, input: I) -> Self {
                let request = input.into().into_request();
                self.cfg.messages.extend(request.messages);
                if self.cfg.generation == GenerationConfig::default() {
                    self.cfg.generation = request.generation;
                }
                self
            }

            /// Set sampling temperature.
            pub fn temperature(mut self, temperature: f64) -> Self {
                self.cfg.generation.temperature = Some(temperature);
                self
            }

            /// Set maximum output tokens per model step.
            pub fn max_tokens(mut self, max_tokens: u64) -> Self {
                self.cfg.generation.max_output_tokens = Some(max_tokens);
                self
            }

            /// Set nucleus sampling `top_p`.
            pub fn top_p(mut self, top_p: f64) -> Self {
                self.cfg.generation.top_p = Some(top_p);
                self
            }

            /// Set deterministic seed where supported by the provider.
            pub fn seed(mut self, seed: u64) -> Self {
                self.cfg.generation.seed = Some(seed);
                self
            }

            /// Set stop sequences.
            pub fn stop_sequences<I, S>(mut self, sequences: I) -> Self
            where
                I: IntoIterator<Item = S>,
                S: Into<String>,
            {
                self.cfg.generation.stop_sequences =
                    sequences.into_iter().map(Into::into).collect();
                self
            }

            /// Set portable cross-provider reasoning effort.
            pub fn reasoning(mut self, effort: ReasoningEffort) -> Self {
                self.cfg.generation.reasoning = Some(effort);
                self
            }

            /// Register one executable local tool (accepts [`Tool`], [`ToolBinding`], or `#[tool]` fn).
            pub fn tool<T: IntoTool>(mut self, tool: T) -> Self {
                self.cfg.tools.push(tool.into_tool());
                self
            }

            /// Register multiple executable local tools.
            pub fn tools<I, T>(mut self, tools: I) -> Self
            where
                I: IntoIterator<Item = T>,
                T: IntoTool,
            {
                self.cfg
                    .tools
                    .extend(tools.into_iter().map(IntoTool::into_tool));
                self
            }

            /// Register a pre-built [`ToolSet`].
            pub fn tool_set(mut self, tool_set: ToolSet) -> Self {
                self.cfg.tool_set = Some(tool_set);
                self
            }

            /// Set tool-selection policy (`Auto`, `None`, `Required`, or named tool).
            pub fn tool_choice(mut self, choice: ToolChoice) -> Self {
                self.cfg.tool_choice = Some(choice);
                self
            }

            /// Override the wire JSON Schema dialect for structured outputs.
            pub fn schema_dialect(mut self, dialect: SchemaDialect) -> Self {
                self.cfg.schema_dialect = Some(dialect);
                self
            }

            /// Shorthand for `.stop_when(StopWhen::step_count(max_steps))`.
            pub fn max_steps(mut self, max_steps: u32) -> Self {
                self.cfg.stop_when = Some(StopWhen::step_count(max_steps));
                self
            }

            /// Configure the declarative loop stop condition.
            pub fn stop_when(mut self, stop_when: StopWhen) -> Self {
                self.cfg.stop_when = Some(stop_when);
                self
            }

            /// Install a dynamic per-step hook able to adjust model, system prompt,
            /// active tools, messages, or call options before each step.
            pub fn prepare_step<F>(mut self, hook: F) -> Self
            where
                F: Fn(&PrepareStepContext<'_>) -> PrepareStepResult + Send + Sync + 'static,
            {
                self.cfg.prepare_step = Some(Arc::new(hook));
                self
            }

            /// Install an existing shared `prepare_step` hook.
            pub fn prepare_step_shared(mut self, hook: PrepareStepFn) -> Self {
                self.cfg.prepare_step = Some(hook);
                self
            }

            /// Insert one typed provider option into the call options.
            pub fn with_provider_option<T: TypedProviderOptions>(mut self, option: &T) -> Self {
                if self.cfg.config_error.is_none() {
                    match self.cfg.call_options.clone().with_provider_options(option) {
                        Ok(updated) => self.cfg.call_options = updated,
                        Err(err) => {
                            self.cfg.config_error = Some(
                                Error::invalid_input("invalid provider option").with_source(err),
                            );
                        }
                    }
                }
                self
            }

            /// Replace the underlying [`CallOptions`].
            pub fn call_options(mut self, options: CallOptions) -> Self {
                self.cfg.call_options = options;
                self
            }

            /// Set a relative timeout on the call.
            pub fn timeout(mut self, timeout: Duration) -> Self {
                if self.cfg.config_error.is_none() {
                    match self.cfg.call_options.clone().with_timeout(timeout) {
                        Ok(updated) => self.cfg.call_options = updated,
                        Err(err) => self.cfg.config_error = Some(Error::from(err)),
                    }
                }
                self
            }

            /// Attach a cooperative cancellation token.
            pub fn cancellation(mut self, cancellation: Cancellation) -> Self {
                self.cfg.call_options = self.cfg.call_options.with_cancellation(cancellation);
                self
            }

            /// Install a host approval decider for tools marked `.needs_approval()`.
            pub fn approval_decider(mut self, decider: Arc<dyn ApprovalDecider>) -> Self {
                self.cfg.approval_decider = Some(decider);
                self
            }

            /// Register an observer callback invoked after each completed step.
            pub fn on_step_finish<F>(mut self, hook: F) -> Self
            where
                F: Fn(&StepRecord) + Send + Sync + 'static,
            {
                self.cfg.on_step_finish = Some(Arc::new(hook));
                self
            }
        }
    };
}

impl_common_call_methods!(GenerateTextCall);
impl_common_call_methods!(StreamTextCall);

impl<O> GenerateTextCall<O> {
    /// Switch the typed output mode (e.g. `Output::object::<T>()`, `Output::array::<T>()`,
    /// `Output::choice(["a", "b"])`).
    pub fn output<U>(self, output: OutputMode<U>) -> GenerateTextCall<U> {
        GenerateTextCall {
            cfg: self.cfg.with_output(output),
        }
    }

    /// Execute the call and return a `Send + 'static` future suitable for `tokio::spawn`.
    pub fn send(self) -> BoxFuture<'static, Result<GenerateTextResult<O>, Error>>
    where
        O: Send + 'static,
    {
        Box::pin(async move {
            let resolved = self.cfg.resolve_execution_state()?;
            execute_generate(resolved).await
        })
    }
}

impl<O: Send + 'static> IntoFuture for GenerateTextCall<O> {
    type Output = Result<GenerateTextResult<O>, Error>;
    type IntoFuture = BoxFuture<'static, Self::Output>;

    fn into_future(self) -> Self::IntoFuture {
        self.send()
    }
}

impl<O> StreamTextCall<O> {
    /// Switch the typed output mode (e.g. `Output::object::<T>()`, `Output::array::<T>()`).
    pub fn output<U>(self, output: OutputMode<U>) -> StreamTextCall<U> {
        StreamTextCall {
            cfg: self.cfg.with_output(output),
        }
    }

    /// Establish the first model stream and return a single-reader [`StreamText<O>`].
    pub fn send(self) -> BoxFuture<'static, Result<StreamText<O>, Error>>
    where
        O: Send + 'static,
    {
        Box::pin(async move {
            let resolved = self.cfg.resolve_execution_state()?;
            establish_stream_text(resolved).await
        })
    }
}

impl<O: Send + 'static> IntoFuture for StreamTextCall<O> {
    type Output = Result<StreamText<O>, Error>;
    type IntoFuture = BoxFuture<'static, Self::Output>;

    fn into_future(self) -> Self::IntoFuture {
        self.send()
    }
}

/// Single-reader active text/object stream returned by [`stream_text`] and [`stream_object`].
///
/// All stream views (`text_stream`, `full_stream`, `partial_output_stream`, `element_stream`)
/// borrow `&mut self` over one shared cursor—there is no background fan-out task or `tee()`.
/// Dropping `StreamText<O>` immediately cancels the underlying child cancellation token.
pub struct StreamText<O = String> {
    inner: Pin<Box<dyn Stream<Item = InternalStreamItem> + Send + 'static>>,
    cancellation: Cancellation,
    output: OutputMode<O>,
    last_wire_schema: Option<PreparedWireSchema>,
    steps: Vec<StepRecord>,
    messages: Vec<Message>,
    total_usage: Usage,
    final_response: Option<LanguageResponse>,
    terminal_error: Option<Error>,
    terminal_error_emitted: bool,
    repair_seed: Option<RepairSeed>,
    done: bool,
}

struct RepairSeed {
    model: Arc<dyn LanguageModel>,
    base_request: LanguageRequest,
    call_options: CallOptions,
    dialect: SchemaDialect,
}

enum InternalStreamItem {
    Part(StreamPart),
    StepCompleted {
        record: Box<StepRecord>,
        wire_schema: Option<PreparedWireSchema>,
    },
    Finished {
        messages: Vec<Message>,
        repair_seed: Option<Box<RepairSeed>>,
    },
    Failed(Error),
}

impl<O> Drop for StreamText<O> {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

impl<O> fmt::Debug for StreamText<O> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StreamText")
            .field("done", &self.done)
            .field("steps_completed", &self.steps.len())
            .field("is_cancelled", &self.cancellation.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl<O> StreamText<O> {
    /// Borrow the single cursor as a stream of UTF-8 text deltas.
    pub fn text_stream(&mut self) -> impl Stream<Item = Result<String, Error>> + '_ {
        stream! {
            while let Some(part) = self.next_part().await {
                match part {
                    StreamPart::TextDelta { delta, .. } => yield Ok(delta),
                    StreamPart::Error(err) => {
                        yield Err(err);
                        break;
                    }
                    _ => {}
                }
            }
        }
    }

    /// Borrow the single cursor as a full-fidelity stream of [`StreamPart`] events.
    pub fn full_stream(&mut self) -> impl Stream<Item = StreamPart> + '_ {
        stream! {
            while let Some(part) = self.next_part().await {
                let is_err = matches!(part, StreamPart::Error(_));
                yield part;
                if is_err {
                    break;
                }
            }
        }
    }

    /// Borrow the single cursor as a stream of best-effort repaired partial JSON previews.
    ///
    /// Wire wrappers (`{"elements": [...]}` or `{"result": ...}`) are unwrapped automatically
    /// when present. Final strict validation still runs in [`Self::finish`].
    pub fn partial_output_stream(&mut self) -> impl Stream<Item = Result<Value, Error>> + '_ {
        stream! {
            let mut text_buffer = String::new();
            let mut last_emitted: Option<Value> = None;
            while let Some(part) = self.next_part().await {
                match part {
                    StreamPart::StepStart { .. } => {
                        text_buffer.clear();
                    }
                    StreamPart::TextDelta { delta, .. } => {
                        text_buffer.push_str(&delta);
                        if let Some(parsed) = repair_partial_json(&text_buffer) {
                            let unwrapped = match &self.last_wire_schema {
                                Some(wire) => wire.unwrap_partial(parsed),
                                None => Some(parsed),
                            };
                            if let Some(val) = unwrapped
                                && last_emitted.as_ref() != Some(&val)
                            {
                                last_emitted = Some(val.clone());
                                yield Ok(val);
                            }
                        }
                    }
                    StreamPart::Error(err) => {
                        yield Err(err);
                        break;
                    }
                    _ => {}
                }
            }
        }
    }

    /// Borrow the single cursor as a stream of deserialized partial structs `P`.
    ///
    /// Useful with partial preview structs whose fields are `Option<...>` or `#[serde(default)]`.
    pub fn typed_partial_stream<P>(&mut self) -> impl Stream<Item = Result<P, Error>> + '_
    where
        P: DeserializeOwned + 'static,
    {
        stream! {
            let mut partials = Box::pin(self.partial_output_stream());
            while let Some(item) = partials.next().await {
                match item {
                    Ok(value) => {
                        if let Ok(decoded) = serde_json::from_value::<P>(value) {
                            yield Ok(decoded);
                        }
                    }
                    Err(err) => {
                        yield Err(err);
                        break;
                    }
                }
            }
        }
    }

    /// Drain any remaining unconsumed events and produce the final validated [`GenerateTextResult<O>`].
    pub async fn finish(mut self) -> Result<GenerateTextResult<O>, Error> {
        while let Some(part) = self.next_part().await {
            if let StreamPart::Error(err) = part {
                return Err(err);
            }
        }

        if let Some(error) = self.terminal_error.take() {
            return Err(error);
        }
        if self.terminal_error_emitted {
            return Err(Error::new(
                ErrorKind::Protocol,
                "stream already terminated with an error",
            ));
        }

        let response = self
            .final_response
            .take()
            .ok_or_else(Error::unexpected_eof)?;
        let steps = std::mem::take(&mut self.steps);
        let messages = std::mem::take(&mut self.messages);
        let total_usage = std::mem::take(&mut self.total_usage);
        let repair_seed = self.repair_seed.take();

        finalize_result(
            &self.output,
            response,
            self.last_wire_schema.as_ref(),
            repair_seed,
            steps,
            messages,
            total_usage,
        )
        .await
    }

    async fn next_part(&mut self) -> Option<StreamPart> {
        if self.done {
            return None;
        }
        if let Some(item) = self.inner.next().await {
            match item {
                InternalStreamItem::Part(part) => return Some(part),
                InternalStreamItem::StepCompleted {
                    record,
                    wire_schema,
                } => {
                    accumulate_step_usage(&mut self.total_usage, record.response().usage());
                    self.final_response = Some(record.response().clone());
                    if wire_schema.is_some() {
                        self.last_wire_schema = wire_schema;
                    }
                    let step_index = record.index();
                    self.steps.push(*record.clone());
                    return Some(StreamPart::StepFinish { step_index, record });
                }
                InternalStreamItem::Finished {
                    messages,
                    repair_seed,
                } => {
                    self.messages = messages;
                    self.repair_seed = repair_seed.map(|boxed| *boxed);
                    self.done = true;
                    return None;
                }
                InternalStreamItem::Failed(error) => {
                    self.terminal_error_emitted = true;
                    self.done = true;
                    return Some(StreamPart::Error(error));
                }
            }
        }
        self.done = true;
        None
    }
}

impl<T> StreamText<Vec<T>>
where
    T: DeserializeOwned + 'static,
{
    /// Incrementally stream each completed `T` element of an `Output::array::<T>()` response.
    pub fn element_stream(&mut self) -> impl Stream<Item = Result<T, Error>> + '_ {
        let unwrap_key = self
            .last_wire_schema
            .as_ref()
            .and_then(PreparedWireSchema::unwrap_key);
        stream! {
            let mut extractor = ArrayElementExtractor::new(unwrap_key);
            while let Some(part) = self.next_part().await {
                match part {
                    StreamPart::StepStart { .. } => {
                        let key = self
                            .last_wire_schema
                            .as_ref()
                            .and_then(PreparedWireSchema::unwrap_key);
                        extractor = ArrayElementExtractor::new(key);
                    }
                    StreamPart::TextDelta { delta, .. } => {
                        for raw in extractor.push_delta(&delta) {
                            match serde_json::from_value::<T>(raw) {
                                Ok(item) => yield Ok(item),
                                Err(err) => {
                                    yield Err(
                                        Error::structured_output(
                                            "failed to decode streamed array element",
                                        )
                                        .with_source(err),
                                    );
                                    return;
                                }
                            }
                        }
                    }
                    StreamPart::Error(err) => {
                        yield Err(err);
                        return;
                    }
                    _ => {}
                }
            }
            for raw in extractor.finish() {
                match serde_json::from_value::<T>(raw) {
                    Ok(item) => yield Ok(item),
                    Err(err) => {
                        yield Err(
                            Error::structured_output(
                                "failed to decode final streamed array element",
                            )
                            .with_source(err),
                        );
                        return;
                    }
                }
            }
        }
    }
}

struct PreparedStep {
    model: Arc<dyn LanguageModel>,
    request: LanguageRequest,
    call_options: CallOptions,
    wire_schema: Option<PreparedWireSchema>,
    dialect: SchemaDialect,
    target: ModelTarget,
}

#[allow(clippy::too_many_arguments)]
fn prepare_step_for_execution<O>(
    step_index: u32,
    active_model: &Arc<dyn LanguageModel>,
    messages: &[Message],
    steps: &[StepRecord],
    generation: &GenerationConfig,
    tools: &ToolSet,
    tool_choice: Option<&ToolChoice>,
    base_call_options: &CallOptions,
    output: &OutputMode<O>,
    explicit_dialect: Option<SchemaDialect>,
    prepare_step: Option<&PrepareStepFn>,
) -> Result<PreparedStep, Error> {
    let mut model = Arc::clone(active_model);
    let mut step_messages = messages.to_vec();
    let mut active_tool_filter: Option<BTreeSet<String>> = None;
    let mut step_tool_choice = tool_choice.cloned();
    let mut step_call_options = base_call_options.clone();

    if let Some(hook) = prepare_step {
        let current_target = ModelTarget::from_model(model.as_ref());
        let ctx = PrepareStepContext {
            step_index,
            messages: &step_messages,
            steps,
            model_target: &current_target,
        };
        let overrides = hook(&ctx);
        if let Some(next_model) = overrides.model {
            model = next_model;
        }
        if let Some(replacement_messages) = overrides.messages {
            step_messages = replacement_messages;
        }
        if let Some(system_override) = overrides.system {
            if let Some(first) = step_messages.first_mut() {
                if first.role() == MessageRole::System {
                    *first = Message::text(MessageRole::System, system_override);
                } else {
                    step_messages.insert(0, Message::text(MessageRole::System, system_override));
                }
            } else {
                step_messages.push(Message::text(MessageRole::System, system_override));
            }
        }
        if let Some(active) = overrides.active_tools {
            active_tool_filter = Some(active.into_iter().collect());
        }
        if let Some(choice) = overrides.tool_choice {
            step_tool_choice = Some(choice);
        }
        if let Some(opts) = overrides.call_options {
            step_call_options = opts;
        }
    }

    let dialect = explicit_dialect
        .unwrap_or_else(|| SchemaDialect::for_provider(model.descriptor().provider()));
    let wire = output.prepare_wire(dialect)?;
    let (structured_output, wire_schema) = match wire {
        Some((spec, prepared)) => (Some(spec), Some(prepared)),
        None => (None, None),
    };

    let visible_tools = match &active_tool_filter {
        Some(allowed) => tools
            .specs()
            .iter()
            .filter(|spec| allowed.contains(spec.name()))
            .cloned()
            .collect(),
        None => tools.specs().to_vec(),
    };

    let mut request = LanguageRequest::new(step_messages);
    request.generation = generation.clone();
    request.tools = visible_tools;
    request.tool_choice = step_tool_choice;
    request.structured_output = structured_output;

    let target = ModelTarget::from_model(model.as_ref());

    Ok(PreparedStep {
        model,
        request,
        call_options: step_call_options,
        wire_schema,
        dialect,
        target,
    })
}

async fn execute_generate<O>(resolved: ResolvedCall<O>) -> Result<GenerateTextResult<O>, Error> {
    let ResolvedCall {
        mut model,
        mut messages,
        generation,
        tools,
        tool_choice,
        output,
        schema_dialect,
        stop_when,
        prepare_step,
        call_options,
        approval_decider,
        on_step_finish,
    } = resolved;

    let hard_cap = stop_when.hard_step_cap();
    let mut steps: Vec<StepRecord> = Vec::new();
    let mut total_usage = Usage::default();
    let mut last_wire_schema: Option<PreparedWireSchema> = None;
    let mut last_request: Option<LanguageRequest> = None;
    let mut last_call_options = call_options.clone();
    let mut last_dialect = SchemaDialect::Generic;
    let mut final_response: Option<LanguageResponse> = None;

    for step_index in 0..hard_cap {
        let prepared = prepare_step_for_execution(
            step_index,
            &model,
            &messages,
            &steps,
            &generation,
            &tools,
            tool_choice.as_ref(),
            &call_options,
            &output,
            schema_dialect,
            prepare_step.as_ref(),
        )?;
        model = Arc::clone(&prepared.model);
        last_dialect = prepared.dialect;
        last_wire_schema = prepared.wire_schema;
        last_request = Some(prepared.request.clone());
        last_call_options = prepared.call_options.clone();

        let span = tracing::info_span!(
            "siumai.generate_step",
            step = step_index,
            provider = %prepared.target.provider(),
            model = %prepared.target.model(),
        );
        let response = model
            .generate(prepared.request, prepared.call_options)
            .instrument(span)
            .await
            .map_err(Error::from)?;

        accumulate_step_usage(&mut total_usage, response.usage());

        let local_calls = extract_local_tool_calls(&response);
        let tool_call_names: Vec<String> = local_calls
            .iter()
            .map(|call| call.name().to_string())
            .collect();

        let executed_results = if !local_calls.is_empty() && !tools.is_empty() {
            execute_local_tool_batch(
                step_index,
                &prepared.target,
                &tools,
                &local_calls,
                &approval_decider,
                call_options.cancellation(),
            )
            .await?
        } else {
            Vec::new()
        };

        let record = StepRecord::new(
            step_index,
            prepared.target,
            response.clone(),
            executed_results.clone(),
        );
        if let Some(hook) = &on_step_finish {
            hook(&record);
        }
        steps.push(record);

        if let Some(assistant_msg) = response.project_assistant_history().into_message() {
            messages.push(assistant_msg);
        }
        for result in &executed_results {
            messages.push(Message::tool_result(result.clone()));
        }

        let summary = StepSummary {
            step_index,
            steps_completed: step_index + 1,
            has_tool_calls: !tool_call_names.is_empty(),
            tool_calls: tool_call_names,
            finish_reason: response.termination().clone(),
        };
        final_response = Some(response);

        if executed_results.is_empty() || stop_when.should_stop(&summary) {
            break;
        }
    }

    let response = final_response.ok_or_else(Error::unexpected_eof)?;
    let repair_seed = last_request.map(|base_request| RepairSeed {
        model,
        base_request,
        call_options: last_call_options,
        dialect: last_dialect,
    });

    finalize_result(
        &output,
        response,
        last_wire_schema.as_ref(),
        repair_seed,
        steps,
        messages,
        total_usage,
    )
    .await
}

async fn establish_stream_text<O: Send + 'static>(
    resolved: ResolvedCall<O>,
) -> Result<StreamText<O>, Error> {
    let ResolvedCall {
        mut model,
        mut messages,
        generation,
        tools,
        tool_choice,
        output,
        schema_dialect,
        stop_when,
        prepare_step,
        call_options,
        approval_decider,
        on_step_finish,
    } = resolved;

    let cancellation = call_options.cancellation().child();
    let step_call_options = call_options.with_cancellation(cancellation.clone());

    // Establish step 0 eagerly so auth/config/handshake errors surface as outer Result::Err.
    let step0 = prepare_step_for_execution(
        0,
        &model,
        &messages,
        &[],
        &generation,
        &tools,
        tool_choice.as_ref(),
        &step_call_options,
        &output,
        schema_dialect,
        prepare_step.as_ref(),
    )?;
    model = Arc::clone(&step0.model);
    let initial_wire_schema = step0.wire_schema.clone();
    let first_stream = model
        .stream(step0.request.clone(), step0.call_options.clone())
        .await?;

    let output_for_loop = output.clone();
    let hard_cap = stop_when.hard_step_cap();
    let loop_cancellation = cancellation.clone();

    let inner_stream = stream! {
        let mut steps_history: Vec<StepRecord> = Vec::new();
        let mut current_step_index: u32 = 0;
        let mut current_prepared = step0;
        let mut current_stream: Option<LanguageStream> = Some(first_stream);

        loop {
            let target = current_prepared.target.clone();
            yield InternalStreamItem::Part(StreamPart::StepStart {
                step_index: current_step_index,
                target: target.clone(),
            });

            let mut lang_stream = match current_stream.take() {
                Some(s) => s,
                None => {
                    match current_prepared
                        .model
                        .stream(
                            current_prepared.request.clone(),
                            current_prepared.call_options.clone(),
                        )
                        .await
                    {
                        Ok(s) => s,
                        Err(err) => {
                            yield InternalStreamItem::Failed(err);
                            return;
                        }
                    }
                }
            };

            let mut step_response: Option<LanguageResponse> = None;
            while let Some(event) = lang_stream.next().await {
                match event {
                    LanguageStreamEvent::TextStart { id } => {
                        yield InternalStreamItem::Part(StreamPart::TextStart { id });
                    }
                    LanguageStreamEvent::TextDelta { id, delta } => {
                        yield InternalStreamItem::Part(StreamPart::TextDelta { id, delta });
                    }
                    LanguageStreamEvent::TextEnd { id } => {
                        yield InternalStreamItem::Part(StreamPart::TextEnd { id });
                    }
                    LanguageStreamEvent::ReasoningStart { id } => {
                        yield InternalStreamItem::Part(StreamPart::ReasoningStart { id });
                    }
                    LanguageStreamEvent::ReasoningDelta { id, delta } => {
                        yield InternalStreamItem::Part(StreamPart::ReasoningDelta { id, delta });
                    }
                    LanguageStreamEvent::ReasoningEnd { id } => {
                        yield InternalStreamItem::Part(StreamPart::ReasoningEnd { id });
                    }
                    LanguageStreamEvent::ToolInputStart { id, name, owner } => {
                        yield InternalStreamItem::Part(StreamPart::ToolInputStart { id, name, owner });
                    }
                    LanguageStreamEvent::ToolInputDelta { id, delta } => {
                        yield InternalStreamItem::Part(StreamPart::ToolInputDelta { id, delta });
                    }
                    LanguageStreamEvent::ToolCall(call) => {
                        yield InternalStreamItem::Part(StreamPart::ToolCall(call));
                    }
                    LanguageStreamEvent::ToolResult(result) => {
                        yield InternalStreamItem::Part(StreamPart::ToolResult(result));
                    }
                    LanguageStreamEvent::Citation(citation) => {
                        yield InternalStreamItem::Part(StreamPart::Citation(citation));
                    }
                    LanguageStreamEvent::Usage(usage) => {
                        yield InternalStreamItem::Part(StreamPart::Usage(usage));
                    }
                    LanguageStreamEvent::Terminal(terminal) => {
                        match terminal {
                            StreamTerminal::Completed { response } => {
                                step_response = Some(*response);
                            }
                            StreamTerminal::Failed { error, partial } => {
                                let err = match partial {
                                    Some(p) => error.with_partial(p),
                                    None => error,
                                };
                                yield InternalStreamItem::Failed(err);
                                return;
                            }
                            StreamTerminal::Cancelled { reason, partial } => {
                                let mut err = Error::cancelled("language stream cancelled")
                                    .with_source(std::io::Error::other(reason));
                                if let Some(p) = partial {
                                    err = err.with_partial(p);
                                }
                                yield InternalStreamItem::Failed(err);
                                return;
                            }
                            _ => {
                                yield InternalStreamItem::Failed(Error::unexpected_eof());
                                return;
                            }
                        }
                    }
                    _ => {}
                }
            }

            let Some(response) = step_response else {
                yield InternalStreamItem::Failed(Error::unexpected_eof());
                return;
            };

            let local_calls = extract_local_tool_calls(&response);
            let tool_call_names: Vec<String> = local_calls
                .iter()
                .map(|call| call.name().to_string())
                .collect();

            let executed_results = if !local_calls.is_empty() && !tools.is_empty() {
                match execute_local_tool_batch(
                    current_step_index,
                    &target,
                    &tools,
                    &local_calls,
                    &approval_decider,
                    &loop_cancellation,
                )
                .await
                {
                    Ok(results) => results,
                    Err(err) => {
                        yield InternalStreamItem::Failed(err);
                        return;
                    }
                }
            } else {
                Vec::new()
            };

            for result in &executed_results {
                yield InternalStreamItem::Part(StreamPart::ToolResult(result.clone()));
            }

            let record = StepRecord::new(
                current_step_index,
                target,
                response.clone(),
                executed_results.clone(),
            );
            if let Some(hook) = &on_step_finish {
                hook(&record);
            }
            steps_history.push(record.clone());

            yield InternalStreamItem::StepCompleted {
                record: Box::new(record),
                wire_schema: current_prepared.wire_schema.clone(),
            };

            if let Some(assistant_msg) = response.project_assistant_history().into_message() {
                messages.push(assistant_msg);
            }
            for result in &executed_results {
                messages.push(Message::tool_result(result.clone()));
            }

            let summary = StepSummary {
                step_index: current_step_index,
                steps_completed: current_step_index + 1,
                has_tool_calls: !tool_call_names.is_empty(),
                tool_calls: tool_call_names,
                finish_reason: response.termination().clone(),
            };

            if executed_results.is_empty()
                || stop_when.should_stop(&summary)
                || current_step_index + 1 >= hard_cap
            {
                let repair_seed = Some(Box::new(RepairSeed {
                    model: Arc::clone(&current_prepared.model),
                    base_request: current_prepared.request,
                    call_options: current_prepared.call_options,
                    dialect: current_prepared.dialect,
                }));
                yield InternalStreamItem::Finished {
                    messages,
                    repair_seed,
                };
                return;
            }

            current_step_index += 1;
            let next_model = Arc::clone(&current_prepared.model);
            match prepare_step_for_execution(
                current_step_index,
                &next_model,
                &messages,
                &steps_history,
                &generation,
                &tools,
                tool_choice.as_ref(),
                &step_call_options,
                &output_for_loop,
                schema_dialect,
                prepare_step.as_ref(),
            ) {
                Ok(next) => {
                    current_prepared = next;
                }
                Err(err) => {
                    yield InternalStreamItem::Failed(err);
                    return;
                }
            }
        }
    };

    Ok(StreamText {
        inner: Box::pin(inner_stream),
        cancellation,
        output,
        last_wire_schema: initial_wire_schema,
        steps: Vec::new(),
        messages: Vec::new(),
        total_usage: Usage::default(),
        final_response: None,
        terminal_error: None,
        terminal_error_emitted: false,
        repair_seed: None,
        done: false,
    })
}

async fn finalize_result<O>(
    output: &OutputMode<O>,
    mut response: LanguageResponse,
    wire_schema: Option<&PreparedWireSchema>,
    repair_seed: Option<RepairSeed>,
    mut steps: Vec<StepRecord>,
    mut messages: Vec<Message>,
    mut total_usage: Usage,
) -> Result<GenerateTextResult<O>, Error> {
    let mut was_repaired = false;

    let decoded = match output.decode_response(&response, wire_schema) {
        Ok(value) => value,
        Err(initial_err) => {
            if output.is_structured()
                && output.repair_policy() == RepairPolicy::OneAttempt
                && initial_err.is_repairable()
            {
                if let Some(seed) = repair_seed {
                    // Build a strictly tool-free repair request so write tools NEVER re-execute.
                    let mut repair_messages = messages.clone();
                    repair_messages.push(Message::text(MessageRole::User, REPAIR_INSTRUCTION));

                    let (wire_spec, repair_wire_schema) = match output.prepare_wire(seed.dialect)? {
                        Some((spec, prepared)) => (Some(spec), Some(prepared)),
                        None => (None, None),
                    };

                    let mut repair_request = LanguageRequest::new(repair_messages);
                    repair_request.generation = seed.base_request.generation;
                    repair_request.tools = Vec::new();
                    repair_request.tool_choice = None;
                    repair_request.structured_output = wire_spec;

                    let repair_response = seed
                        .model
                        .generate(repair_request, seed.call_options)
                        .await
                        .map_err(Error::from)?;

                    accumulate_step_usage(&mut total_usage, repair_response.usage());
                    let next_index = steps
                        .last()
                        .map_or(0, |record| record.index().saturating_add(1));
                    let repair_target = ModelTarget::from_model(seed.model.as_ref());
                    steps.push(StepRecord::new(
                        next_index,
                        repair_target,
                        repair_response.clone(),
                        Vec::new(),
                    ));
                    if let Some(assistant_msg) =
                        repair_response.project_assistant_history().into_message()
                    {
                        messages.push(assistant_msg);
                    }
                    response = repair_response;
                    was_repaired = true;

                    output
                        .decode_response(&response, repair_wire_schema.as_ref())
                        .map_err(DecodeOutcomeError::into_error)?
                } else {
                    return Err(initial_err.into_error());
                }
            } else {
                return Err(initial_err.into_error());
            }
        }
    };

    let text = response.output_text().unwrap_or_default();
    let reasoning = extract_reasoning_text(&response);
    let finish_reason = response.termination().clone();

    Ok(GenerateTextResult {
        text,
        output: decoded,
        reasoning,
        steps,
        response,
        messages,
        total_usage,
        finish_reason,
        was_repaired,
    })
}

fn extract_local_tool_calls(response: &LanguageResponse) -> Vec<ToolCall> {
    response
        .content()
        .iter()
        .filter_map(|part| match part {
            ContentPart::ToolCall(call) if matches!(call.owner(), ExecutionOwner::Local) => {
                Some(call.clone())
            }
            _ => None,
        })
        .collect()
}

fn extract_reasoning_text(response: &LanguageResponse) -> Option<String> {
    let mut buffer = String::new();
    let mut found = false;
    for part in response.content() {
        if let ContentPart::Reasoning { text, .. } = part {
            found = true;
            buffer.push_str(text);
        }
    }
    found.then_some(buffer)
}

async fn execute_local_tool_batch(
    step_index: u32,
    target: &ModelTarget,
    tools: &ToolSet,
    calls: &[ToolCall],
    approval_decider: &Arc<dyn ApprovalDecider>,
    cancellation: &Cancellation,
) -> Result<Vec<ToolResult>, Error> {
    if cancellation.is_cancelled() {
        return Err(Error::cancelled("tool batch cancelled before dispatch"));
    }

    let mut ordered_results: Vec<Option<ToolResult>> = vec![None; calls.len()];
    let mut parallel_batch = Vec::new();
    let mut sequential_batch = Vec::new();

    for (ordinal, call) in calls.iter().enumerate() {
        let request = match tools.resolve(call.clone()) {
            Ok(req) => req,
            Err(ToolExecutionError::InvalidArguments { message, .. }) => {
                ordered_results[ordinal] = Some(ToolResult {
                    call_id: call.id().to_string(),
                    name: call.name().to_string(),
                    outcome: ToolOutcome::ExecutionFailed {
                        message,
                        retryable: false,
                        details: None,
                    },
                });
                continue;
            }
            Err(ToolExecutionError::UnknownLocalTool { tool, .. }) => {
                ordered_results[ordinal] = Some(ToolResult {
                    call_id: call.id().to_string(),
                    name: call.name().to_string(),
                    outcome: ToolOutcome::ExecutionFailed {
                        message: format!("unknown tool `{tool}`"),
                        retryable: false,
                        details: None,
                    },
                });
                continue;
            }
            Err(err) => {
                return Err(Error::tool("failed to resolve local tool call").with_source(err));
            }
        };

        if let Err(err) = request.validate() {
            ordered_results[ordinal] = Some(ToolResult {
                call_id: call.id().to_string(),
                name: call.name().to_string(),
                outcome: ToolOutcome::ExecutionFailed {
                    message: err.to_string(),
                    retryable: false,
                    details: None,
                },
            });
            continue;
        }

        let authorized = match request.approval_policy() {
            ApprovalPolicy::NotRequired => request.authorize_not_required().map_err(|err| {
                Error::tool("failed to authorize local tool call").with_source(err)
            })?,
            ApprovalPolicy::Required => {
                let approval_req =
                    ApprovalRequest::from_frozen(step_index, ordinal, target.clone(), &request);
                let decision = approval_decider
                    .decide(&approval_req)
                    .await
                    .map_err(|err| Error::tool("host approval decider failed").with_source(err))?;
                match decision {
                    ApprovalDecision::Approve => request.authorize_host_auto_approved(),
                    ApprovalDecision::Deny(denial) => {
                        ordered_results[ordinal] = Some(ToolResult {
                            call_id: call.id().to_string(),
                            name: call.name().to_string(),
                            outcome: ToolOutcome::Denied {
                                reason: denial.reason().to_string(),
                            },
                        });
                        continue;
                    }
                    ApprovalDecision::AwaitExternal => {
                        return Err(Error::unsupported(
                            "tool requires host approval; install an ApprovalDecider or use ToolLoop",
                        ));
                    }
                }
            }
        };

        if matches!(
            authorized.request().concurrency(),
            ToolConcurrency::SafeParallel { .. }
        ) {
            parallel_batch.push((ordinal, authorized));
        } else {
            sequential_batch.push((ordinal, authorized));
        }
    }

    if !parallel_batch.is_empty() {
        let futs = parallel_batch
            .into_iter()
            .map(|(ordinal, permit)| async move {
                let result = permit.dispatch().await;
                (ordinal, result)
            });
        let batch_out = tokio::select! {
            biased;
            _ = cancellation.cancelled() => {
                return Err(Error::cancelled("parallel tool execution cancelled"));
            }
            results = futures::future::join_all(futs) => results,
        };
        for (ordinal, res) in batch_out {
            let tool_result =
                res.map_err(|err| Error::tool("local tool execution failed").with_source(err))?;
            ordered_results[ordinal] = Some(tool_result);
        }
    }

    for (ordinal, permit) in sequential_batch {
        let res = tokio::select! {
            biased;
            _ = cancellation.cancelled() => {
                return Err(Error::cancelled("sequential tool execution cancelled"));
            }
            res = permit.dispatch() => res,
        };
        let tool_result =
            res.map_err(|err| Error::tool("local tool execution failed").with_source(err))?;
        ordered_results[ordinal] = Some(tool_result);
    }

    Ok(ordered_results.into_iter().flatten().collect())
}

fn accumulate_step_usage(total: &mut Usage, step: &Usage) {
    total.input_tokens = add_usage_value(total.input_tokens, step.input_tokens);
    total.output_tokens = add_usage_value(total.output_tokens, step.output_tokens);
    total.total_tokens = add_usage_value(total.total_tokens, step.total_tokens);
    total.reasoning_tokens = add_usage_value(total.reasoning_tokens, step.reasoning_tokens);
    total.cache_read_tokens = add_usage_value(total.cache_read_tokens, step.cache_read_tokens);
    total.cache_write_tokens = add_usage_value(total.cache_write_tokens, step.cache_write_tokens);
    total.audio_input_tokens = add_usage_value(total.audio_input_tokens, step.audio_input_tokens);
    total.audio_output_tokens =
        add_usage_value(total.audio_output_tokens, step.audio_output_tokens);
    total.orchestration_tokens =
        add_usage_value(total.orchestration_tokens, step.orchestration_tokens);
}

fn add_usage_value(current: UsageValue, delta: UsageValue) -> UsageValue {
    match (current, delta) {
        (UsageValue::Unknown, UsageValue::Unknown) => UsageValue::Unknown,
        (UsageValue::Unknown, UsageValue::Known(v)) => UsageValue::Known(v),
        (UsageValue::Known(v), UsageValue::Unknown) => UsageValue::Known(v),
        (UsageValue::Known(a), UsageValue::Known(b)) => a
            .checked_add(b)
            .map_or(UsageValue::Unknown, UsageValue::Known),
    }
}

fn sanitize_schema_name(raw: &str) -> String {
    let mut out: String = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        out.push_str("output");
    }
    if out.len() > 64 {
        out.truncate(64);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use serde::{Deserialize, Serialize};
    use siumai_core::stream::established_stream;
    use siumai_core::{
        LanguageCallError, LanguageCompletionReason, Model, ModelDescriptor, ModelFamily, ModelId,
        ProviderId,
    };

    use super::*;
    use crate::typed_tool::Tool;

    struct ScriptedStep {
        response: LanguageResponse,
        chunks: Vec<String>,
    }

    struct MockLanguageModel {
        descriptor: ModelDescriptor,
        steps: Mutex<VecDeque<ScriptedStep>>,
        seen_requests: Mutex<Vec<LanguageRequest>>,
    }

    impl MockLanguageModel {
        fn new(provider: &str, steps: Vec<ScriptedStep>) -> Self {
            Self {
                descriptor: ModelDescriptor::new(
                    ProviderId::new(provider).unwrap(),
                    ModelId::new("mock-model").unwrap(),
                    ModelFamily::Language,
                ),
                steps: Mutex::new(steps.into()),
                seen_requests: Mutex::new(Vec::new()),
            }
        }

        fn recorded_requests(&self) -> Vec<LanguageRequest> {
            self.seen_requests.lock().unwrap().clone()
        }
    }

    impl Model for MockLanguageModel {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }
    }

    #[async_trait]
    impl LanguageModel for MockLanguageModel {
        async fn generate(
            &self,
            request: LanguageRequest,
            _options: CallOptions,
        ) -> Result<LanguageResponse, LanguageCallError> {
            self.seen_requests.lock().unwrap().push(request);
            let step = self
                .steps
                .lock()
                .unwrap()
                .pop_front()
                .expect("scripted step available");
            Ok(step.response)
        }

        async fn stream(
            &self,
            request: LanguageRequest,
            options: CallOptions,
        ) -> Result<LanguageStream, Error> {
            self.seen_requests.lock().unwrap().push(request);
            let step = self
                .steps
                .lock()
                .unwrap()
                .pop_front()
                .expect("scripted step available");
            let child = options.cancellation().child();
            Ok(established_stream(child, move |_| {
                stream! {
                    if !step.chunks.is_empty() {
                        yield Ok(LanguageStreamEvent::TextStart { id: "t1".into() });
                        for chunk in step.chunks {
                            yield Ok(LanguageStreamEvent::TextDelta { id: "t1".into(), delta: chunk });
                        }
                        yield Ok(LanguageStreamEvent::TextEnd { id: "t1".into() });
                    }
                    yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                        response: Box::new(step.response),
                    }));
                }
            }))
        }
    }

    fn text_response(text: &str, input: u64, output: u64) -> LanguageResponse {
        LanguageResponse::completed(
            vec![ContentPart::Text {
                text: text.to_string(),
            }],
            LanguageCompletionReason::Stop,
            Usage::default()
                .with_input_tokens(Some(input))
                .with_output_tokens(Some(output))
                .with_total_tokens(Some(input + output)),
        )
        .unwrap()
    }

    fn tool_call_response(calls: Vec<ToolCall>) -> LanguageResponse {
        LanguageResponse::completed(
            calls.into_iter().map(ContentPart::ToolCall).collect(),
            LanguageCompletionReason::ToolCalls,
            Usage::default()
                .with_input_tokens(Some(10))
                .with_output_tokens(Some(5))
                .with_total_tokens(Some(15)),
        )
        .unwrap()
    }

    #[derive(Debug, Deserialize, Serialize, JsonSchema, PartialEq)]
    struct CityArg {
        city: String,
    }

    #[derive(Debug, Deserialize, Serialize, JsonSchema, PartialEq)]
    struct WeatherSummary {
        city: String,
        temp_c: i32,
        #[serde(default)]
        note: Option<String>,
    }

    #[tokio::test]
    async fn generate_text_combines_tools_and_structured_output_with_tool_free_repair() {
        let call_count = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&call_count);

        let weather_tool = Tool::typed(
            "get_weather",
            "Fetch weather for a city",
            move |args: CityArg| {
                let counter = Arc::clone(&counter);
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    Ok::<_, std::convert::Infallible>(json!({
                        "city": args.city,
                        "temp_c": 24
                    }))
                }
            },
        )
        .read_only();

        let model = Arc::new(MockLanguageModel::new(
            "openai",
            vec![
                ScriptedStep {
                    response: tool_call_response(vec![
                        ToolCall::new(
                            "c1",
                            "get_weather",
                            json!({"city": "Tokyo"}),
                            ExecutionOwner::Local,
                        )
                        .unwrap(),
                    ]),
                    chunks: vec![],
                },
                ScriptedStep {
                    response: text_response("not json at all", 12, 4),
                    chunks: vec![],
                },
                ScriptedStep {
                    response: text_response(r#"{"city":"Tokyo","temp_c":24,"note":null}"#, 15, 8),
                    chunks: vec![],
                },
            ],
        ));

        let result = generate_text(Arc::clone(&model))
            .system("You are a weather assistant.")
            .prompt("Summarize weather in Tokyo")
            .tool(weather_tool)
            .output(Output::object::<WeatherSummary>().repair_once())
            .await
            .expect("tool loop + repair succeeds");

        assert!(result.was_repaired());
        assert_eq!(
            result.output,
            WeatherSummary {
                city: "Tokyo".into(),
                temp_c: 24,
                note: None,
            }
        );
        assert_eq!(call_count.load(Ordering::SeqCst), 1);

        let recorded = model.recorded_requests();
        assert_eq!(recorded.len(), 3);
        assert_eq!(recorded[0].tools.len(), 1);
        assert!(
            recorded[2].tools.is_empty(),
            "repair step must clear executable tools"
        );
        assert_eq!(result.total_usage.total_tokens, UsageValue::Known(54));
    }

    #[tokio::test]
    async fn stream_array_yields_incremental_elements_and_finishes_strictly() {
        let model = Arc::new(MockLanguageModel::new(
            "openai",
            vec![ScriptedStep {
                response: text_response(
                    r#"{"elements":[{"city":"Tokyo","temp_c":24,"note":null},{"city":"Osaka","temp_c":26,"note":"sunny"}]}"#,
                    10,
                    20,
                ),
                chunks: vec![
                    r#"{"elements":[{"city":"Tok"#.into(),
                    r#"yo","temp_c":24,"note":null},{"city":"Osa"#.into(),
                    r#"ka","temp_c":26,"note":"sunny"}]}"#.into(),
                ],
            }],
        ));

        let mut stream = stream_text(Arc::clone(&model))
            .prompt("List two cities")
            .output(Output::array::<WeatherSummary>())
            .await
            .expect("stream establishes");

        let mut streamed_items = Vec::new();
        {
            let mut elements = Box::pin(stream.element_stream());
            while let Some(item) = elements.next().await {
                streamed_items.push(item.expect("valid element"));
            }
        }
        assert_eq!(streamed_items.len(), 2);
        assert_eq!(streamed_items[0].city, "Tokyo");
        assert_eq!(streamed_items[1].city, "Osaka");

        let final_res = stream.finish().await.expect("strict finish succeeds");
        assert_eq!(final_res.output, streamed_items);
    }

    #[tokio::test]
    async fn generate_text_is_send_and_spawnable() {
        let model = MockLanguageModel::new(
            "anthropic",
            vec![ScriptedStep {
                response: text_response("hello rust", 3, 2),
                chunks: vec!["hello ".into(), "rust".into()],
            }],
        );
        let handle = tokio::spawn(generate_text(model).prompt("hi").send());
        let res = handle.await.unwrap().unwrap();
        assert_eq!(res.text(), "hello rust");
    }
}
