//! Ergonomic high-level SDK: `generate_text`, `stream_text`, `generate_object`,
//! `stream_object`, unified `Output<T>`, `StopWhen`, `PrepareStep`, and single-reader `StreamText`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::future::{Future, IntoFuture, pending};
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_stream::stream;
use futures::future::BoxFuture;
use futures::stream::FuturesUnordered;
use futures::{Stream, StreamExt};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use siumai_core::stream::established_stream;
use siumai_core::{
    CallOptions, Cancellation, Citation, ContentPart, Error, ErrorKind, ExecutionOwner,
    GenerationConfig, LanguageInput, LanguageModel, LanguageRequest, LanguageResponse,
    LanguageStream, LanguageStreamEvent, LanguageTermination, Message, MessageRole, ModelId,
    OpaqueProviderItem, PublicDiagnosticText, ReasoningEffort, StreamTerminal,
    StructuredOutputSpec, ToolCall, ToolChoice, ToolOutcome, ToolResult, ToolSpec,
    TypedProviderOptions, Usage, UsageUpdate,
};
use tracing::Instrument;

use crate::call::CancelOnDrop;
use crate::history::project_history_from;
use crate::options::invalid_provider_option;
use crate::output::{classify_response, permits_local_tools};
use crate::partial_json::{
    ArrayElementExtractor, DEFAULT_MAX_PARTIAL_JSON_BYTES, repair_partial_json,
};
use crate::schema_dialect::{
    PreparedWireSchema, SchemaDialect, schema_for, validate_schema_budget,
};
use crate::smooth_stream::{TextBuffer, wait_for_chunk};
use crate::tool::{
    ApprovalDecider, ApprovalDecision, ApprovalPolicy, ApprovalRequest, AuthorizedToolCall,
    DeferredTool, Delegation, EffectCertainty, ExternalApprovalDecider, ToolBinding,
    ToolConcurrency, ToolEffect, ToolExecutionError, ToolSearchConfig, ToolSearchOptions, ToolSet,
    ToolSetBuilder, validate_visible_tool_catalog,
};
use crate::typed_tool::IntoTool;
use crate::usage::CallUsageReconciler;
use crate::{
    BudgetError, BudgetLedger, IndeterminateEffect, ModelTarget, OutputSchemaValidator,
    ProjectionPolicy, RepairPolicy, RunBudget, RunTimeouts, SmoothStreamOptions, StepRecord,
    ToolLoop, ToolOutcomeAction, ToolOutcomePolicy,
};

#[cfg(feature = "json-schema")]
use crate::JsonSchemaValidator;

const REPAIR_INSTRUCTION: &str = "The previous structured-output response was invalid. Return one replacement JSON value that matches the requested schema. Do not call tools and do not wrap the JSON in Markdown or prose.";
pub(crate) const DEFAULT_MAX_STEPS: u32 = 20;
const PREDICATE_STEP_CAP: u32 = 100;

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
            decoder: Arc::new(|value| {
                if value.is_object() {
                    Ok(value)
                } else {
                    Err(Error::structured_output(
                        "structured output must be a JSON object",
                    ))
                }
            }),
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
        Self::choice_with_guidance(choices.into_iter().map(Into::into).collect(), None)
    }

    pub(crate) fn choice_with_guidance(
        values: Vec<String>,
        guidance: Option<&str>,
    ) -> OutputMode<String> {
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
        let raw_schema = Self::choice_schema(&values, guidance);
        let mut mode = Self::structured_from_schema::<String>(
            "choice".to_string(),
            raw_schema,
            Some("result"),
        );
        if mode.config_error.is_some() {
            return mode;
        }
        if let Some(guidance) = guidance {
            mode = mode.with_description(guidance);
        }
        let allowed: BTreeSet<String> = values.into_iter().collect();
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

    pub(crate) fn choice_schema(values: &[String], guidance: Option<&str>) -> Value {
        let mut schema = json!({ "type": "string", "enum": values });
        if let Some(guidance) = guidance {
            schema["description"] = Value::String(guidance.to_owned());
        }
        schema
    }

    pub(crate) fn structured_from_schema<T>(
        name: String,
        mut raw_schema: Value,
        wrapper_key: Option<&'static str>,
    ) -> OutputMode<T>
    where
        T: DeserializeOwned + Send + 'static,
    {
        let (validator, config_error) = if let Err(error) = validate_schema_budget(&raw_schema) {
            // Dropping a deeply nested Value recursively can overflow the stack.
            let mut pending = vec![std::mem::take(&mut raw_schema)];
            while let Some(node) = pending.pop() {
                match node {
                    Value::Array(children) => pending.extend(children),
                    Value::Object(children) => pending.extend(children.into_values()),
                    _ => {}
                }
            }
            (
                None,
                Some((
                    "structured output schema exceeds runtime limits",
                    Arc::from(error.to_string()),
                )),
            )
        } else {
            #[cfg(feature = "json-schema")]
            {
                match JsonSchemaValidator::new(&raw_schema) {
                    Ok(validator) => (
                        Some(Arc::new(validator) as Arc<dyn OutputSchemaValidator>),
                        None,
                    ),
                    Err(error) => (
                        None,
                        Some((
                            "invalid structured output schema",
                            Arc::from(error.to_string()),
                        )),
                    ),
                }
            }
            #[cfg(not(feature = "json-schema"))]
            (None, None)
        };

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
    pub(crate) fn try_map<U>(
        self,
        map: impl Fn(O) -> Result<U, Error> + Send + Sync + 'static,
    ) -> OutputMode<U>
    where
        O: 'static,
    {
        let decoder = self.decoder;
        OutputMode {
            spec: self.spec,
            decoder: Arc::new(move |value| decoder(value).and_then(&map)),
            validator: self.validator,
            config_error: self.config_error,
        }
    }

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
    /// The model must support tool suppression for the repair call.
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
                if let Some((_, message)) = classify_response(response) {
                    return Err(DecodeOutcomeError::NonRepairable(Error::structured_output(
                        message,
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

                (self.decoder)(unwrapped).map_err(DecodeOutcomeError::Repairable)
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
    /// Stop when every child condition returns `true` for the same step.
    All(Vec<StopWhen>),
    /// Stop when the known cumulative token count reaches this threshold.
    TokenBudget(u64),
    /// Stop after a step with no local tool calls.
    NoToolCalls,
}

impl fmt::Debug for StopWhen {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StepCount(n) => formatter.debug_tuple("StepCount").field(n).finish(),
            Self::HasToolCall(name) => formatter.debug_tuple("HasToolCall").field(name).finish(),
            Self::Custom(_) => formatter.write_str("Custom(<fn>)"),
            Self::Any(list) => formatter.debug_tuple("Any").field(list).finish(),
            Self::All(list) => formatter.debug_tuple("All").field(list).finish(),
            Self::TokenBudget(tokens) => {
                formatter.debug_tuple("TokenBudget").field(tokens).finish()
            }
            Self::NoToolCalls => formatter.write_str("NoToolCalls"),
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

    /// Combine conditions with logical AND. An empty list matches the first completed step.
    /// Explicit model-step safety caps apply independently of predicate satisfaction.
    pub fn all(conditions: impl IntoIterator<Item = StopWhen>) -> Self {
        Self::All(conditions.into_iter().collect())
    }

    /// Stop the tool loop once completed steps report at least `max_total_tokens` in total.
    ///
    /// Only reported totals count toward the threshold. Missing usage stays unknown in the
    /// result. This condition also has a 20-step cap for runs with sparse usage reporting.
    pub fn token_budget(max_total_tokens: u64) -> Self {
        Self::TokenBudget(max_total_tokens)
    }

    /// Match a step in which the model requested zero local tool calls.
    pub fn no_tool_calls() -> Self {
        Self::NoToolCalls
    }

    fn should_stop(&self, summary: &StepSummary, known_total_tokens: u64) -> bool {
        match self {
            Self::StepCount(max) => summary.steps_completed >= (*max).max(1),
            Self::HasToolCall(name) => summary.tool_calls.iter().any(|call| call == name),
            Self::Custom(predicate) => predicate(summary),
            Self::Any(conditions) => conditions
                .iter()
                .any(|cond| cond.should_stop(summary, known_total_tokens)),
            Self::All(conditions) => conditions
                .iter()
                .all(|cond| cond.should_stop(summary, known_total_tokens)),
            Self::TokenBudget(max) => known_total_tokens >= *max,
            Self::NoToolCalls => !summary.has_tool_calls,
        }
    }

    pub(crate) fn hard_step_cap(&self) -> u32 {
        match self {
            Self::Any(conditions) => conditions
                .iter()
                .map(Self::hard_step_cap)
                .min()
                .unwrap_or(PREDICATE_STEP_CAP),
            _ => self.protective_step_cap().unwrap_or(PREDICATE_STEP_CAP),
        }
    }

    fn protective_step_cap(&self) -> Option<u32> {
        match self {
            Self::StepCount(max) => Some((*max).max(1)),
            Self::TokenBudget(_) => Some(DEFAULT_MAX_STEPS),
            Self::All(conditions) if conditions.is_empty() => Some(1),
            Self::Any(conditions) | Self::All(conditions) => conditions
                .iter()
                .filter_map(Self::protective_step_cap)
                .min(),
            Self::HasToolCall(_) | Self::Custom(_) | Self::NoToolCalls => None,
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
pub type OnFinishFn = Arc<dyn Fn(&FinishEvent<'_>) + Send + Sync>;
type OnChunkFn = Arc<dyn Fn(&StreamPart) + Send + Sync>;

/// Borrowed summary of a successfully finalized generation or stream.
pub struct FinishEvent<'a> {
    pub text: &'a str,
    pub reasoning: Option<&'a str>,
    pub steps: &'a [StepRecord],
    pub total_usage: &'a Usage,
    pub finish_reason: &'a LanguageTermination,
    pub was_repaired: bool,
}

impl fmt::Debug for FinishEvent<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FinishEvent")
            .field("text_bytes", &self.text.len())
            .field("reasoning_bytes", &self.reasoning.map(str::len))
            .field("steps", &self.steps.len())
            .field("was_repaired", &self.was_repaired)
            .finish_non_exhaustive()
    }
}

/// Terminal result produced by [`generate_text`], [`generate_object`], and [`StreamText::finish`].
#[derive(Clone)]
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

impl<O> fmt::Debug for GenerateTextResult<O> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GenerateTextResult")
            .field("text_bytes", &self.text.len())
            .field("reasoning_bytes", &self.reasoning.as_ref().map(String::len))
            .field("steps", &self.steps.len())
            .field("messages", &self.messages.len())
            .field("was_repaired", &self.was_repaired)
            .finish_non_exhaustive()
    }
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
#[non_exhaustive]
pub enum StreamPart {
    StepStart {
        step_index: u32,
        target: ModelTarget,
    },
    Started {
        id: Option<String>,
        model: Option<ModelId>,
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
    Refusal {
        reason: Option<String>,
    },
    ProviderDeferred {
        id: String,
        state: OpaqueProviderItem,
    },
    ProviderOpaque(OpaqueProviderItem),
    Usage(UsageUpdate),
    StepFinish {
        step_index: u32,
        record: Box<StepRecord>,
    },
    Error(Error),
}

impl fmt::Debug for StreamPart {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let variant = match self {
            Self::StepStart { step_index, .. } => {
                return formatter
                    .debug_struct("StepStart")
                    .field("step_index", step_index)
                    .finish_non_exhaustive();
            }
            Self::Started { .. } => "Started",
            Self::TextStart { .. } => "TextStart",
            Self::TextDelta { delta, .. } => {
                return debug_delta(formatter, "TextDelta", delta.len());
            }
            Self::TextEnd { .. } => "TextEnd",
            Self::ReasoningStart { .. } => "ReasoningStart",
            Self::ReasoningDelta { delta, .. } => {
                return debug_delta(formatter, "ReasoningDelta", delta.len());
            }
            Self::ReasoningEnd { .. } => "ReasoningEnd",
            Self::ToolInputStart { .. } => "ToolInputStart",
            Self::ToolInputDelta { delta, .. } => {
                return debug_delta(formatter, "ToolInputDelta", delta.len());
            }
            Self::ToolCall(_) => "ToolCall",
            Self::ToolResult(_) => "ToolResult",
            Self::Citation(_) => "Citation",
            Self::Refusal { .. } => "Refusal",
            Self::ProviderDeferred { .. } => "ProviderDeferred",
            Self::ProviderOpaque(_) => "ProviderOpaque",
            Self::Usage(_) => "Usage",
            Self::StepFinish { step_index, .. } => {
                return formatter
                    .debug_struct("StepFinish")
                    .field("step_index", step_index)
                    .finish_non_exhaustive();
            }
            Self::Error(error) => {
                return formatter
                    .debug_struct("Error")
                    .field("kind", &error.kind())
                    .finish_non_exhaustive();
            }
        };
        formatter.debug_struct(variant).finish_non_exhaustive()
    }
}

fn debug_delta(formatter: &mut fmt::Formatter<'_>, name: &str, bytes: usize) -> fmt::Result {
    formatter
        .debug_struct(name)
        .field("bytes", &bytes)
        .finish_non_exhaustive()
}

struct SdkCallConfig<O> {
    model_resolver: Box<dyn FnOnce() -> Result<Arc<dyn LanguageModel>, Error> + Send>,
    system: Option<String>,
    request: LanguageRequest,
    generation: GenerationConfig,
    stop_sequences: Option<Vec<String>>,
    tools: Vec<Result<ToolBinding, Error>>,
    tool_set: Option<ToolSet>,
    tool_search: ToolSearchConfig,
    tool_choice: Option<ToolChoice>,
    output: OutputMode<O>,
    schema_dialect: Option<SchemaDialect>,
    stop_when: Option<StopWhen>,
    prepare_step: Option<PrepareStepFn>,
    call_options: CallOptions,
    agent_loop: Option<ToolLoop>,
    approval_decider: Option<Arc<dyn ApprovalDecider>>,
    on_step_finish: Option<OnStepFinishFn>,
    on_finish: Option<OnFinishFn>,
    on_chunk: Option<OnChunkFn>,
    config_error: Option<Error>,
    delegation: Option<Delegation>,
    conversation_history: Option<ConversationHistory>,
}

struct ConversationHistory {
    source: Option<ModelTarget>,
}

impl<O> SdkCallConfig<O> {
    fn new<M: ModelSource>(model: M, output: OutputMode<O>) -> Self {
        Self {
            model_resolver: Box::new(move || model.resolve_model()),
            system: None,
            request: LanguageRequest::new(Vec::new()),
            generation: GenerationConfig::default(),
            stop_sequences: None,
            tools: Vec::new(),
            tool_set: None,
            tool_search: ToolSearchConfig::default(),
            tool_choice: None,
            output,
            schema_dialect: None,
            stop_when: None,
            prepare_step: None,
            call_options: CallOptions::default(),
            agent_loop: None,
            approval_decider: None,
            on_step_finish: None,
            on_finish: None,
            on_chunk: None,
            config_error: None,
            delegation: None,
            conversation_history: None,
        }
    }

    fn with_output<U>(self, output: OutputMode<U>) -> SdkCallConfig<U> {
        SdkCallConfig {
            model_resolver: self.model_resolver,
            system: self.system,
            request: self.request,
            generation: self.generation,
            stop_sequences: self.stop_sequences,
            tools: self.tools,
            tool_set: self.tool_set,
            tool_search: self.tool_search,
            tool_choice: self.tool_choice,
            output,
            schema_dialect: self.schema_dialect,
            stop_when: self.stop_when,
            prepare_step: self.prepare_step,
            call_options: self.call_options,
            agent_loop: self.agent_loop,
            approval_decider: self.approval_decider,
            on_step_finish: self.on_step_finish,
            on_finish: self.on_finish,
            on_chunk: self.on_chunk,
            config_error: self.config_error,
            delegation: self.delegation,
            conversation_history: self.conversation_history,
        }
    }

    fn resolve_execution_state(mut self) -> Result<ResolvedCall<O>, Error> {
        if let Some(error) = self.config_error {
            return Err(error);
        }
        if let Some(tool_loop) = &self.agent_loop {
            tool_loop.validate_sdk_policy()?;
        }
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
        if let Some(search) = self.tool_search.prepare(
            builder
                .names()
                .chain(self.request.tools.iter().map(ToolSpec::name)),
        )? {
            self.prepare_step = Some(search.install(&mut builder, self.prepare_step)?);
        }
        let tools = builder.build();

        validate_visible_tool_catalog(&self.request.tools, &tools).map_err(|err| {
            Error::configuration("LanguageRequest tools conflict with the SDK tool catalog")
                .with_source(err)
        })?;
        let model = (self.model_resolver)()?;
        if self.request.structured_output.is_some() && self.output.is_structured() {
            return Err(Error::configuration(
                "LanguageRequest structured output conflicts with the configured Output mode",
            ));
        }
        merge_generation(&mut self.request.generation, self.generation);
        if let Some(sequences) = self.stop_sequences {
            self.request.generation.stop_sequences = sequences;
        }
        self.request.tool_choice = self.tool_choice.or(self.request.tool_choice);
        if let Some(system) = self.system {
            self.request.messages.insert(0, Message::system(system));
        }
        if self.request.messages.is_empty() {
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

        let approval_decider = self
            .approval_decider
            .unwrap_or_else(|| match &self.agent_loop {
                Some(tool_loop) => Arc::clone(tool_loop.approval_decider()),
                None => Arc::new(ExternalApprovalDecider::default()),
            });
        let max_model_steps = self.agent_loop.as_ref().map_or(u32::MAX, |agent| {
            agent.runtime().run_budget().max_model_steps()
        });
        let step_cap = stop_when.hard_step_cap().min(max_model_steps);
        let repair_allowance = u32::from(self.output.repair_policy().max_additional_steps());
        let total_step_cap = step_cap
            .saturating_add(repair_allowance)
            .min(max_model_steps);
        let delegation = self
            .delegation
            .unwrap_or_else(|| Delegation::root(total_step_cap, 0));

        Ok(ResolvedCall {
            model,
            request: self.request,
            tools,
            output: self.output,
            schema_dialect: self.schema_dialect,
            stop_when,
            prepare_step: self.prepare_step,
            call_options: self.call_options,
            agent_loop: self.agent_loop,
            approval_decider,
            on_step_finish: self.on_step_finish,
            on_finish: self.on_finish,
            on_chunk: self.on_chunk,
            step_cap,
            delegation,
            conversation_history: self.conversation_history,
        })
    }
}

struct ResolvedCall<O> {
    model: Arc<dyn LanguageModel>,
    request: LanguageRequest,
    tools: ToolSet,
    output: OutputMode<O>,
    schema_dialect: Option<SchemaDialect>,
    stop_when: StopWhen,
    prepare_step: Option<PrepareStepFn>,
    call_options: CallOptions,
    agent_loop: Option<ToolLoop>,
    approval_decider: Arc<dyn ApprovalDecider>,
    on_step_finish: Option<OnStepFinishFn>,
    on_finish: Option<OnFinishFn>,
    on_chunk: Option<OnChunkFn>,
    step_cap: u32,
    delegation: Delegation,
    conversation_history: Option<ConversationHistory>,
}

/// Apply only the fields supplied by the overriding generation configuration.
pub(crate) fn merge_generation(base: &mut GenerationConfig, overrides: GenerationConfig) {
    base.max_output_tokens = overrides.max_output_tokens.or(base.max_output_tokens);
    base.temperature = overrides.temperature.or(base.temperature);
    base.top_p = overrides.top_p.or(base.top_p);
    base.seed = overrides.seed.or(base.seed);
    base.reasoning = overrides.reasoning.or(base.reasoning);
    if !overrides.stop_sequences.is_empty() {
        base.stop_sequences = overrides.stop_sequences;
    }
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
                    .request.messages
                    .push(Message::text(MessageRole::User, prompt.into()));
                self
            }

            /// Append a single message to the conversation history.
            pub fn message(mut self, message: Message) -> Self {
                self.cfg.request.messages.push(message);
                self
            }

            /// Append multiple messages to the conversation history.
            pub fn messages<I>(mut self, messages: I) -> Self
            where
                I: IntoIterator<Item = Message>,
            {
                self.cfg.request.messages.extend(messages);
                self
            }

            /// Populate messages/config from a canonical [`LanguageInput`].
            pub fn input<I: Into<LanguageInput>>(mut self, input: I) -> Self {
                let request = input.into().into_request();
                let base = &mut self.cfg.request;
                base.messages.extend(request.messages);
                base.tools.extend(request.tools);
                merge_generation(&mut base.generation, request.generation);
                base.tool_choice = request.tool_choice.or(base.tool_choice.take());
                if let Some(spec) = request.structured_output
                    && base.structured_output.replace(spec).is_some()
                    && self.cfg.config_error.is_none()
                {
                    self.cfg.config_error = Some(Error::configuration(
                        "multiple LanguageRequest inputs supplied a structured output specification",
                    ));
                }
                self
            }

            pub(crate) fn with_agent_loop(mut self, tool_loop: ToolLoop) -> Self {
                self.cfg.agent_loop = Some(tool_loop);
                self
            }

            pub(crate) fn with_tool_search_config(mut self, config: ToolSearchConfig) -> Self {
                self.cfg.tool_search = config;
                self
            }

            pub(crate) fn with_agent_hooks(
                mut self,
                prepare_step: Option<PrepareStepFn>,
                on_step_finish: Option<OnStepFinishFn>,
                on_finish: Option<OnFinishFn>,
            ) -> Self {
                self.cfg.prepare_step = prepare_step;
                self.cfg.on_step_finish = on_step_finish;
                self.cfg.on_finish = on_finish;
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

            /// Replace the input's stop sequences. Pass an empty iterator to clear them.
            pub fn stop_sequences<I, S>(mut self, sequences: I) -> Self
            where
                I: IntoIterator<Item = S>,
                S: Into<String>,
            {
                self.cfg.stop_sequences = Some(sequences.into_iter().map(Into::into).collect());
                self
            }

            /// Set portable cross-provider reasoning effort.
            pub fn reasoning(mut self, effort: ReasoningEffort) -> Self {
                self.cfg.generation.reasoning = Some(effort);
                self
            }

            /// Register one executable local tool (accepts [`crate::Tool`], [`ToolBinding`], or `#[tool]` fn).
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

            /// Register a tool that becomes eligible on a later step after discovery.
            pub fn deferred_tool(self, tool: impl Into<DeferredTool>) -> Self {
                self.deferred_tools([tool])
            }

            /// Register tools for discovery. The search tool is available from the first
            /// step, subject to the caller's `prepare_step` restrictions.
            pub fn deferred_tools<I, T>(mut self, tools: I) -> Self
            where
                I: IntoIterator<Item = T>,
                T: Into<DeferredTool>,
            {
                self.cfg.tool_search.tools.extend(tools);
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
                self.cfg.tool_search.options = Some(options);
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
                            self.cfg.config_error = Some(invalid_provider_option(err));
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

            /// Observe the final result after successful output validation and any repair.
            ///
            /// For streaming calls this runs when [`StreamText::finish`] succeeds.
            pub fn on_finish<F>(mut self, hook: F) -> Self
            where
                F: Fn(&FinishEvent<'_>) + Send + Sync + 'static,
            {
                self.cfg.on_finish = Some(Arc::new(hook));
                self
            }
        }
    };
}

impl_common_call_methods!(GenerateTextCall);
impl_common_call_methods!(StreamTextCall);

impl<O> GenerateTextCall<O> {
    pub(crate) fn with_delegation(mut self, delegation: Delegation) -> Self {
        if let Some(deadline) = delegation.deadline() {
            self.cfg.call_options =
                std::mem::take(&mut self.cfg.call_options).with_deadline(deadline);
        }
        self.cfg.delegation = Some(delegation);
        self
    }

    pub(crate) fn with_conversation_history(mut self, source: Option<ModelTarget>) -> Self {
        self.cfg.conversation_history = Some(ConversationHistory { source });
        self
    }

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

    /// Observe each part as any stream view or [`StreamText::finish`] advances the cursor.
    pub fn on_chunk<F>(mut self, hook: F) -> Self
    where
        F: Fn(&StreamPart) + Send + Sync + 'static,
    {
        self.cfg.on_chunk = Some(Arc::new(hook));
        self
    }

    /// Establish the first model stream and return a single-reader [`StreamText<O>`].
    ///
    /// Dropping this future during establishment cancels the call's child token.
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
/// All stream views borrow `&mut self` over one shared cursor.
/// Dropping `StreamText<O>` immediately cancels the underlying child cancellation token.
pub struct StreamText<O = String> {
    cancellation: CancelOnDrop,
    step_cancellation: Option<Cancellation>,
    inner: Pin<Box<dyn Stream<Item = InternalStreamItem> + Send + 'static>>,
    output: OutputMode<O>,
    on_finish: Option<OnFinishFn>,
    on_step_finish: Option<OnStepFinishFn>,
    on_chunk: Option<OnChunkFn>,
    last_wire_schema: Option<PreparedWireSchema>,
    pending_text: TextBuffer,
    steps_completed: usize,
    terminal_error: Option<Arc<Error>>,
    completed: Option<Box<CompletedCall>>,
    budget: Option<RunBudget>,
    done: bool,
}

struct RepairSeed {
    model: Arc<dyn LanguageModel>,
    base_request: LanguageRequest,
    control: StepControl,
    wire_schema: Option<PreparedWireSchema>,
}

enum InternalStreamItem {
    StepStart {
        step_index: u32,
        target: ModelTarget,
        wire_schema: Option<PreparedWireSchema>,
        override_cancellation: Option<Cancellation>,
    },
    Part(StreamPart),
    Finished(Box<CompletedCall>),
    Failed(Error),
}

impl<O> fmt::Debug for StreamText<O> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StreamText")
            .field("done", &self.done)
            .field("steps_completed", &self.steps_completed)
            .field("is_cancelled", &self.cancellation.0.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl<O> StreamText<O> {
    /// Borrow the single cursor as a stream of UTF-8 text deltas.
    pub fn text_stream(&mut self) -> impl Stream<Item = Result<String, Error>> + Send + '_ {
        stream! {
            if let Some(suffix) = self.pending_text.take_remaining() {
                yield Ok(suffix);
            }
            while let Some(delta) = self.next_text_delta().await {
                let failed = delta.is_err();
                yield delta;
                if failed { break; }
            }
        }
    }

    /// Borrow the text cursor and emit paced words, lines, or Unicode scalar values.
    ///
    /// Cancellation ends pacing immediately. Dropping this view leaves unconsumed text for the
    /// next text view, including the chunk that was waiting to be emitted.
    pub fn smooth_text_stream(
        &mut self,
        options: SmoothStreamOptions,
    ) -> impl Stream<Item = Result<String, Error>> + Send + '_ {
        stream! {
            let mut scanned = 0;
            loop {
                if let Some(end) = self.pending_text.chunk_end(options.chunking, &mut scanned, self.done) {
                    let cancelled = async {
                        tokio::select! {
                            () = self.cancellation.0.cancelled() => {},
                            () = wait_for_optional_cancellation(self.step_cancellation.as_ref()) => {},
                        }
                    };
                    if !wait_for_chunk(options.delay, cancelled).await {
                        break;
                    }
                    scanned = 0;
                    yield Ok(self.pending_text.take_prefix(end));
                } else if self.done {
                    break;
                } else {
                    match self.next_text_delta().await {
                        Some(Ok(delta)) => self.pending_text.append(delta),
                        Some(Err(error)) => {
                            self.pending_text = TextBuffer::default();
                            yield Err(error);
                            break;
                        }
                        None => {}
                    }
                }
            }
        }
    }

    async fn next_text_delta(&mut self) -> Option<Result<String, Error>> {
        while let Some(part) = self.next_part().await {
            match part {
                StreamPart::TextDelta { delta, .. } => return Some(Ok(delta)),
                StreamPart::Error(error) => return Some(Err(error)),
                _ => {}
            }
        }
        None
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
            let mut last_preview_bytes = 0;
            let mut limit_exceeded = false;
            while let Some(part) = self.next_part().await {
                match part {
                    StreamPart::StepStart { .. } => {
                        text_buffer.clear();
                        last_emitted = None;
                        last_preview_bytes = 0;
                        limit_exceeded = false;
                        continue;
                    }
                    StreamPart::TextDelta { delta, .. } if !limit_exceeded => {
                        if delta.len() > DEFAULT_MAX_PARTIAL_JSON_BYTES - text_buffer.len() {
                            limit_exceeded = true;
                            text_buffer.clear();
                            continue;
                        }
                        text_buffer.push_str(&delta);
                        // Require proportionate growth before scanning the entire prefix again.
                        let stride = (text_buffer.len() / 32).max(1);
                        if text_buffer.len() - last_preview_bytes < stride {
                            continue;
                        }
                    }
                    StreamPart::StepFinish { .. } if !limit_exceeded && last_preview_bytes < text_buffer.len() => {}
                    StreamPart::Error(err) => {
                        yield Err(err);
                        break;
                    }
                    _ => continue,
                }
                last_preview_bytes = text_buffer.len();
                let Some(parsed) = repair_partial_json(&text_buffer) else {
                    continue;
                };
                let unwrapped = match &self.last_wire_schema {
                    Some(wire) => wire.unwrap_partial(parsed),
                    None => Some(parsed),
                };
                if let Some(value) = unwrapped && last_emitted.as_ref() != Some(&value) {
                    last_emitted = Some(value.clone());
                    yield Ok(value);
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
    ///
    /// When an error is shared with a stream view, its [`Error::sensitive_source`] exposes an
    /// adapter whose `source()` is the original `Error` with its sensitive diagnostics.
    pub async fn finish(mut self) -> Result<GenerateTextResult<O>, Error> {
        while self.next_part().await.is_some() {}
        if let Some(error) = self.terminal_error.take() {
            return Err(Arc::try_unwrap(error).unwrap_or_else(shared_stream_error));
        }
        let completed = self.completed.take().ok_or_else(Error::unexpected_eof)?;
        finalize_result(
            &self.output,
            *completed,
            self.budget.as_ref(),
            self.on_step_finish.as_ref(),
            self.on_finish.as_ref(),
        )
        .await
    }

    async fn next_part(&mut self) -> Option<StreamPart> {
        if self.done {
            return None;
        }
        let part = match self.inner.next().await {
            Some(InternalStreamItem::StepStart {
                step_index,
                target,
                wire_schema,
                override_cancellation,
            }) => {
                self.last_wire_schema = wire_schema;
                self.step_cancellation = override_cancellation;
                Some(StreamPart::StepStart { step_index, target })
            }
            Some(InternalStreamItem::Part(part)) => {
                if matches!(part, StreamPart::StepFinish { .. }) {
                    self.steps_completed += 1;
                    self.step_cancellation = None;
                }
                Some(part)
            }
            Some(InternalStreamItem::Finished(completed)) => {
                self.completed = Some(completed);
                self.clear_inner();
                None
            }
            Some(InternalStreamItem::Failed(error)) => Some(self.fail(error)),
            None => Some(self.fail(Error::unexpected_eof())),
        };
        if let Some(part) = &part
            && let Some(hook) = &self.on_chunk
        {
            hook(part);
        }
        part
    }

    fn clear_inner(&mut self) {
        self.inner = Box::pin(futures::stream::empty());
        self.done = true;
    }

    fn fail(&mut self, error: Error) -> StreamPart {
        self.clear_inner();
        let error = Arc::new(error);
        self.terminal_error = Some(Arc::clone(&error));
        StreamPart::Error(shared_stream_error(error))
    }
}

#[derive(Debug)]
struct SharedStreamError(Arc<Error>);

impl fmt::Display for SharedStreamError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl std::error::Error for SharedStreamError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.0.as_ref())
    }
}

fn shared_stream_error(error: Arc<Error>) -> Error {
    let message = PublicDiagnosticText::new(error.message()).expect("Error messages are validated");
    let mut snapshot = Error::new(error.kind(), message).with_context(error.context().clone());
    if let Some(detail) = error.detail() {
        snapshot = snapshot.with_detail(detail.clone());
    }
    if let Some(diagnostics) = error.diagnostics() {
        snapshot = snapshot.with_diagnostics(diagnostics.clone());
    }
    if let Some(partial) = error.partial() {
        snapshot = snapshot.with_partial(partial.clone());
    }
    if error.sensitive_source().is_some() || error.sensitive_response().is_some() {
        snapshot = snapshot.with_source(SharedStreamError(error));
    }
    snapshot
}

impl<T> StreamText<Vec<T>>
where
    T: DeserializeOwned + 'static,
{
    /// Incrementally stream each completed `T` element of an `Output::array::<T>()` response.
    pub fn element_stream(&mut self) -> impl Stream<Item = Result<T, Error>> + '_ {
        stream! {
            let mut extractor = ArrayElementExtractor::new(self.unwrap_key());
            let mut index = 0;
            while let Some(part) = self.next_part().await {
                match part {
                    StreamPart::StepStart { .. } => {
                        extractor = ArrayElementExtractor::new(self.unwrap_key());
                        index = 0;
                    }
                    StreamPart::TextDelta { delta, .. } => {
                        let elements = extractor.push_delta(&delta);
                        if extractor.is_limit_exceeded() {
                            yield Err(Error::new(ErrorKind::ResponseLimit, "streamed array exceeded the partial JSON byte limit"));
                            return;
                        }
                        for mut raw in elements {
                            if let Some(wire) = &self.last_wire_schema {
                                wire.restore_array_element(index, &mut raw);
                            }
                            index += 1;
                            let result = serde_json::from_value::<T>(raw).map_err(|err| {
                                Error::structured_output("failed to decode streamed array element").with_source(err)
                            });
                            let invalid = result.is_err();
                            yield result;
                            if invalid {
                                return;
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
        }
    }

    fn unwrap_key(&self) -> Option<&'static str> {
        self.last_wire_schema
            .as_ref()
            .and_then(PreparedWireSchema::unwrap_key)
    }
}

struct PreparedStep {
    index: u32,
    model: Arc<dyn LanguageModel>,
    request: LanguageRequest,
    control: StepControl,
    wire_schema: Option<PreparedWireSchema>,
    active_tools: ToolSet,
    target: ModelTarget,
}

impl PreparedStep {
    async fn establish_stream(
        &self,
        timeouts: Option<RunTimeouts>,
    ) -> Result<LanguageStream, Error> {
        let model_deadline = timeout_deadline(timeouts.map(RunTimeouts::model_step));
        let mut provider_stream = self
            .control
            .wait(
                model_deadline,
                self.model.stream(
                    self.request.clone(),
                    self.control.model_options(model_deadline),
                ),
            )
            .await??;

        // Keep the canonical stream's bounded partial observations when a runtime limit fires.
        let control = self.control.clone();
        Ok(established_stream(
            control.options.cancellation().clone(),
            move |_| {
                async_stream::try_stream! {
                    let mut chunk_timeout = timeouts.map(RunTimeouts::first_chunk);
                    loop {
                        let deadline = model_deadline.into_iter().chain(timeout_deadline(chunk_timeout)).min();
                        let Some(event) = control.wait(deadline, provider_stream.next()).await? else {
                            break;
                        };
                        let terminal = event.terminal().is_some();
                        yield event;
                        if terminal {
                            break;
                        }
                        chunk_timeout = timeouts.map(RunTimeouts::inter_chunk);
                    }
                }
            },
        ))
    }

    fn into_repair_seed(self) -> RepairSeed {
        RepairSeed {
            model: self.model,
            base_request: self.request,
            control: self.control,
            wire_schema: self.wire_schema,
        }
    }
}

#[derive(Clone)]
struct StepControl {
    options: CallOptions,
    override_cancellation: Option<Cancellation>,
}

impl StepControl {
    fn new(parent: &CallOptions, overrides: Option<CallOptions>) -> Result<Self, Error> {
        let Some(overrides) = overrides else {
            return Ok(Self {
                options: parent.clone(),
                override_cancellation: None,
            });
        };
        let mut options = overrides.resolve_deadline().map_err(Error::from)?;
        let override_cancellation = options.cancellation().clone();
        let tools_disabled = parent.tools_disabled() || options.tools_disabled();
        options = options
            .with_cancellation(parent.cancellation().child())
            .with_tools_disabled(tools_disabled);
        if let Some(deadline) = parent
            .deadline()
            .into_iter()
            .chain(options.deadline())
            .min()
        {
            options = options.with_deadline(deadline);
        }
        Ok(Self {
            options,
            override_cancellation: Some(override_cancellation),
        })
    }

    fn model_options(&self, model_deadline: Option<Instant>) -> CallOptions {
        let options = self.options.clone();
        match self.earliest_deadline(model_deadline) {
            Some(deadline) => options.with_deadline(deadline),
            None => options,
        }
    }

    fn earliest_deadline(&self, deadline: Option<Instant>) -> Option<Instant> {
        self.options.deadline().into_iter().chain(deadline).min()
    }

    async fn wait<T>(
        &self,
        deadline: Option<Instant>,
        operation: impl Future<Output = T>,
    ) -> Result<T, Error> {
        let cancellation = self.options.cancellation();
        let override_cancelled =
            wait_for_optional_cancellation(self.override_cancellation.as_ref());
        let deadline = self.earliest_deadline(deadline);
        let expired = async {
            match deadline {
                Some(deadline) if Instant::now() < deadline => {
                    tokio::time::sleep_until(deadline.into()).await;
                }
                Some(_) => {}
                None => pending().await,
            }
        };
        tokio::select! {
            biased;
            _ = cancellation.cancelled() => Err(Error::cancelled("language call cancelled")),
            _ = override_cancelled => {
                cancellation.cancel();
                Err(Error::cancelled("language step cancelled"))
            }
            _ = expired => Err(Error::new(ErrorKind::Timeout, "language call deadline exceeded")),
            value = operation => Ok(value),
        }
    }
}

async fn wait_for_optional_cancellation(cancellation: Option<&Cancellation>) {
    match cancellation {
        Some(token) => token.cancelled().await,
        None => pending().await,
    }
}

fn timeout_deadline(timeout: Option<Duration>) -> Option<Instant> {
    let now = Instant::now();
    timeout.map(|timeout| now.checked_add(timeout).unwrap_or(now))
}

impl<O> ResolvedCall<O> {
    fn budget(&self) -> Option<&RunBudget> {
        self.agent_loop
            .as_ref()
            .map(|tool_loop| tool_loop.runtime().run_budget())
    }

    fn timeouts(&self) -> Option<RunTimeouts> {
        self.budget().map(RunBudget::timeouts)
    }

    fn start(&mut self) -> Result<CancelOnDrop, Error> {
        let options = std::mem::take(&mut self.call_options)
            .resolve_deadline()
            .map_err(Error::from)?;
        let cancellation = CancelOnDrop(options.cancellation().child());
        let mut options = options.with_cancellation(cancellation.0.clone());
        if let Some(budget) = self.budget() {
            let deadline = budget.deadline_from(Instant::now(), options.deadline());
            options = options.with_deadline(deadline);
        }
        self.call_options = options;
        Ok(cancellation)
    }

    fn prepare_step(
        &mut self,
        index: u32,
        history: &mut CallHistory,
    ) -> Result<PreparedStep, Error> {
        self.delegation.budget.charge_step().map_err(budget_error)?;
        if let Some(budget) = self.budget() {
            history
                .ledger
                .charge_model_step(budget)
                .map_err(budget_error)?;
        }
        let current_target = ModelTarget::from_model(self.model.as_ref());
        let overrides = self
            .prepare_step
            .as_ref()
            .map_or_else(PrepareStepResult::new, |hook| {
                hook(&PrepareStepContext {
                    step_index: index,
                    messages: &history.messages,
                    steps: &history.steps,
                    model_target: &current_target,
                })
            });
        let model = overrides.model.unwrap_or_else(|| Arc::clone(&self.model));
        let mut control = StepControl::new(&self.call_options, overrides.call_options)?;
        if let Some(tool_loop) = &self.agent_loop {
            control.options = tool_loop.runtime().prepare_options(
                model.as_ref(),
                tool_loop.step_options(),
                control.options,
            )?;
        }
        crate::call::validate_tool_suppression(model.as_ref(), &control.options)?;

        let has_history_overrides = overrides.messages.is_some() || overrides.system.is_some();
        let mut messages = overrides
            .messages
            .unwrap_or_else(|| history.messages.clone());
        if let Some(system) = overrides.system {
            if let Some(first) = messages
                .first_mut()
                .filter(|message| message.role() == MessageRole::System)
            {
                *first = Message::system(system);
            } else {
                messages.insert(0, Message::system(system));
            }
        }
        let mut request = LanguageRequest::new(messages);
        request.generation = self.request.generation.clone();
        request.tool_choice = overrides
            .tool_choice
            .or_else(|| self.request.tool_choice.clone());
        if control.options.tools_disabled() {
            request.tool_choice = None;
        }
        let suppressed =
            control.options.tools_disabled() || request.tool_choice == Some(ToolChoice::None);
        let filter = overrides
            .active_tools
            .map(|names| names.into_iter().collect::<BTreeSet<_>>());
        let allowed = |name: &str| filter.as_ref().is_none_or(|names| names.contains(name));
        let active_tools = if suppressed {
            ToolSet::default()
        } else if filter.is_some() {
            ToolSet::from_bindings(
                self.tools
                    .bindings()
                    .filter(|binding| allowed(binding.name()))
                    .cloned(),
            )
            .map_err(|err| Error::configuration("invalid active tool set").with_source(err))?
        } else {
            self.tools.clone()
        };
        if !suppressed {
            request.tools.extend(
                self.request
                    .tools
                    .iter()
                    .filter(|spec| allowed(spec.name()))
                    .cloned(),
            );
            request.tools.extend_from_slice(active_tools.specs());
        }

        let dialect = self
            .schema_dialect
            .unwrap_or_else(|| SchemaDialect::for_model(model.descriptor()));
        let wire_schema = match self.output.prepare_wire(dialect)? {
            Some((spec, schema)) => {
                request.structured_output = Some(spec);
                Some(schema)
            }
            None => {
                request.structured_output = self.request.structured_output.clone();
                None
            }
        };
        let target = ModelTarget::from_model(model.as_ref());
        let projection_source = if index == 0 {
            self.conversation_history
                .as_ref()
                .map(|history| history.source.as_ref())
        } else if target != current_target {
            Some(Some(&current_target))
        } else {
            None
        };
        if let Some(source) = projection_source {
            let project = |request| {
                project_history_from(request, source, &target, ProjectionPolicy::Strict)
                    .map(|projected| projected.into_request())
                    .map_err(|source| {
                        Error::unsupported("selected model cannot replay the current history")
                            .with_source(source)
                    })
            };
            request = project(request)?;
            if self.conversation_history.is_some() {
                if has_history_overrides {
                    let canonical = LanguageRequest::new(std::mem::take(&mut history.messages));
                    history.messages = project(canonical)?.messages;
                } else {
                    history.messages.clone_from(&request.messages);
                }
            }
        }
        crate::call::validate_request(&request)?;
        self.model = Arc::clone(&model);
        Ok(PreparedStep {
            index,
            model,
            request,
            control,
            wire_schema,
            active_tools,
            target,
        })
    }

    async fn complete_step(
        &self,
        step: &PreparedStep,
        history: &mut CallHistory,
        response: LanguageResponse,
        usage: Usage,
    ) -> Result<bool, Error> {
        if let Some(budget) = self.budget() {
            history
                .ledger
                .charge_usage(&usage, budget)
                .map_err(budget_error)?;
        }
        let calls = extract_local_tool_calls(&response);
        let summary = StepSummary {
            step_index: step.index,
            steps_completed: step.index + 1,
            has_tool_calls: !calls.is_empty(),
            tool_calls: calls.iter().map(|call| call.name().to_owned()).collect(),
            finish_reason: response.termination().clone(),
        };
        let policy = self.agent_loop.as_ref().map(ToolLoop::outcome_policy);
        let results =
            if !calls.is_empty() && !self.tools.is_empty() && permits_local_tools(&response) {
                execute_local_tool_batch(
                    step,
                    calls,
                    self.approval_decider.as_ref(),
                    BatchDispatch {
                        control: &step.control,
                        budget: self.budget(),
                        ledger: &mut history.ledger,
                        policy,
                        delegation: &self.delegation,
                    },
                )
                .await?
            } else {
                Vec::new()
            };
        let continue_loop = !results.is_empty()
            && !results
                .iter()
                .any(|result| stops_on_outcome(policy, &result.outcome));
        let record = StepRecord::new(step.index, step.target.clone(), response, results);
        history.record(record, usage, self.on_step_finish.as_ref());
        Ok(continue_loop
            && !self
                .stop_when
                .should_stop(&summary, history.known_total_tokens))
    }
}

#[derive(Default)]
struct CallHistory {
    messages: Vec<Message>,
    steps: Vec<StepRecord>,
    total_usage: Option<Usage>,
    known_total_tokens: u64,
    ledger: BudgetLedger,
}

impl CallHistory {
    fn record(&mut self, step: StepRecord, usage: Usage, on_step_finish: Option<&OnStepFinishFn>) {
        if let Some(hook) = on_step_finish {
            hook(&step);
        }
        if let Some(assistant) = step.response().project_assistant_history().into_message() {
            self.messages.push(assistant);
        }
        self.messages.extend(
            step.tool_results()
                .iter()
                .cloned()
                .map(Message::tool_result),
        );
        if let Some(tokens) = usage.total_tokens_opt() {
            self.known_total_tokens = self.known_total_tokens.saturating_add(tokens);
        }
        self.total_usage = Some(match &self.total_usage {
            Some(total) => total.checked_add(&usage),
            None => usage,
        });
        self.steps.push(step);
    }
}

async fn execute_generate<O>(
    mut resolved: ResolvedCall<O>,
) -> Result<GenerateTextResult<O>, Error> {
    let _cancellation = resolved.start()?;
    let mut history = CallHistory {
        messages: std::mem::take(&mut resolved.request.messages),
        ..CallHistory::default()
    };
    let timeouts = resolved.timeouts();
    let cap = resolved.step_cap;
    let mut index = 0;
    let repair_seed = loop {
        let prepared = resolved.prepare_step(index, &mut history)?;
        let span = tracing::info_span!(
            "siumai.generate_step",
            step = index,
            provider = %prepared.target.provider(),
            model = %prepared.target.model(),
        );
        let deadline = timeout_deadline(timeouts.map(RunTimeouts::model_step));
        let response = prepared
            .control
            .wait(
                deadline,
                prepared
                    .model
                    .generate(
                        prepared.request.clone(),
                        prepared.control.model_options(deadline),
                    )
                    .instrument(span),
            )
            .await?
            .map_err(Error::from)?;
        let usage = response.usage().clone();
        if !resolved
            .complete_step(&prepared, &mut history, response, usage)
            .await?
            || index + 1 >= cap
        {
            break prepared.into_repair_seed();
        }
        index += 1;
    };
    finalize_result(
        &resolved.output,
        CompletedCall {
            history,
            repair_seed,
            delegation: resolved.delegation.clone(),
        },
        resolved.budget(),
        resolved.on_step_finish.as_ref(),
        resolved.on_finish.as_ref(),
    )
    .await
}

async fn establish_stream_text<O: Send + 'static>(
    mut resolved: ResolvedCall<O>,
) -> Result<StreamText<O>, Error> {
    let cancellation = resolved.start()?;
    let mut history = CallHistory {
        messages: std::mem::take(&mut resolved.request.messages),
        ..CallHistory::default()
    };
    let mut prepared = resolved.prepare_step(0, &mut history)?;
    let timeouts = resolved.timeouts();
    let mut established = prepared.establish_stream(timeouts).await?;
    let output = resolved.output.clone();
    let cap = resolved.step_cap;
    let budget = resolved.budget().cloned();
    let on_finish = resolved.on_finish.take();
    let on_step_finish = resolved.on_step_finish.clone();
    let on_chunk = resolved.on_chunk.take();

    let inner = async_stream::try_stream! {
        loop {
            let mut lang_stream = established;
            let mut usage = CallUsageReconciler::default();
            yield InternalStreamItem::StepStart {
                step_index: prepared.index,
                target: prepared.target.clone(),
                wire_schema: prepared.wire_schema.clone(),
                override_cancellation: prepared.control.override_cancellation.clone(),
            };

            let response = loop {
                let event = lang_stream.next().await.ok_or_else(Error::unexpected_eof)?;
                let part = match event {
                    LanguageStreamEvent::Started { id, model } => StreamPart::Started { id, model },
                    LanguageStreamEvent::TextStart { id } => StreamPart::TextStart { id },
                    LanguageStreamEvent::TextDelta { id, delta } => StreamPart::TextDelta { id, delta },
                    LanguageStreamEvent::TextEnd { id } => StreamPart::TextEnd { id },
                    LanguageStreamEvent::ReasoningStart { id } => StreamPart::ReasoningStart { id },
                    LanguageStreamEvent::ReasoningDelta { id, delta } => StreamPart::ReasoningDelta { id, delta },
                    LanguageStreamEvent::ReasoningEnd { id } => StreamPart::ReasoningEnd { id },
                    LanguageStreamEvent::ToolInputStart { id, name, owner } => StreamPart::ToolInputStart { id, name, owner },
                    LanguageStreamEvent::ToolInputDelta { id, delta } => StreamPart::ToolInputDelta { id, delta },
                    LanguageStreamEvent::ToolCall(call) => StreamPart::ToolCall(call),
                    LanguageStreamEvent::ToolResult(result) => StreamPart::ToolResult(result),
                    LanguageStreamEvent::Citation(citation) => StreamPart::Citation(citation),
                    LanguageStreamEvent::Refusal { reason } => StreamPart::Refusal { reason },
                    LanguageStreamEvent::ProviderDeferred { id, state } => StreamPart::ProviderDeferred { id, state },
                    LanguageStreamEvent::ProviderOpaque(item) => StreamPart::ProviderOpaque(item),
                    LanguageStreamEvent::Usage(update) => {
                        usage.observe(&update);
                        StreamPart::Usage(update)
                    }
                    LanguageStreamEvent::Terminal(terminal) => match terminal {
                        StreamTerminal::Completed { response } => break *response,
                        StreamTerminal::Failed { error, partial } => {
                            Err(attach_partial(error, partial))?
                        }
                        StreamTerminal::Cancelled { reason, partial } => {
                            let error = Error::cancelled("language stream cancelled")
                                .with_source(std::io::Error::other(reason));
                            Err(attach_partial(error, partial))?
                        }
                        _ => Err(Error::unexpected_eof())?,
                    },
                    _ => continue,
                };
                yield InternalStreamItem::Part(part);
            };
            drop(lang_stream);

            let usage = usage.settle(Some(response.usage()));
            let continue_loop = resolved.complete_step(&prepared, &mut history, response, usage).await?;
            let record = history.steps.last().ok_or_else(Error::unexpected_eof)?;
            for result in record.tool_results() {
                yield InternalStreamItem::Part(StreamPart::ToolResult(result.clone()));
            }
            let index = prepared.index;
            yield InternalStreamItem::Part(StreamPart::StepFinish {
                step_index: index,
                record: Box::new(record.clone()),
            });
            if !continue_loop || index + 1 >= cap {
                let repair_seed = prepared.into_repair_seed();
                yield InternalStreamItem::Finished(Box::new(CompletedCall {
                    history,
                    repair_seed,
                    delegation: resolved.delegation,
                }));
                break;
            }
            prepared = resolved.prepare_step(index + 1, &mut history)?;
            established = prepared.establish_stream(timeouts).await?;
        }
    };

    Ok(StreamText {
        inner: Box::pin(inner.map(|item| item.unwrap_or_else(InternalStreamItem::Failed))),
        cancellation,
        step_cancellation: None,
        output,
        on_finish,
        on_step_finish,
        on_chunk,
        last_wire_schema: None,
        pending_text: TextBuffer::default(),
        steps_completed: 0,
        terminal_error: None,
        completed: None,
        budget,
        done: false,
    })
}

fn attach_partial(mut error: Error, partial: Option<siumai_core::PartialLanguageOutput>) -> Error {
    if error.partial().is_none()
        && let Some(partial) = partial
    {
        error = error.with_partial(partial);
    }
    error
}

struct CompletedCall {
    history: CallHistory,
    repair_seed: RepairSeed,
    delegation: Delegation,
}

async fn finalize_result<O>(
    output: &OutputMode<O>,
    completed: CompletedCall,
    budget: Option<&RunBudget>,
    on_step_finish: Option<&OnStepFinishFn>,
    on_finish: Option<&OnFinishFn>,
) -> Result<GenerateTextResult<O>, Error> {
    let CompletedCall {
        mut history,
        repair_seed: seed,
        delegation,
    } = completed;
    let last_step = history.steps.last().ok_or_else(Error::unexpected_eof)?;
    let mut response = last_step.response().clone();
    let mut was_repaired = false;
    let decoded = match output.decode_response(&response, seed.wire_schema.as_ref()) {
        Ok(value) => value,
        Err(initial_err)
            if output.repair_policy() == RepairPolicy::OneAttempt
                && initial_err.is_repairable() =>
        {
            let mut control = seed.control;
            control.options = control.options.with_tools_disabled(true);
            crate::call::validate_tool_suppression(seed.model.as_ref(), &control.options)?;
            delegation.budget.charge_step().map_err(budget_error)?;
            if let Some(budget) = budget {
                history
                    .ledger
                    .charge_model_step(budget)
                    .map_err(budget_error)?;
            }

            let mut repair_request = seed.base_request;
            if let Some(assistant) = response.project_assistant_history().into_message() {
                repair_request.messages.push(assistant);
            }
            repair_request
                .messages
                .push(Message::text(MessageRole::User, REPAIR_INSTRUCTION));
            repair_request.tools.clear();
            repair_request.tool_choice = None;
            let deadline = timeout_deadline(budget.map(|budget| budget.timeouts().model_step()));
            response = control
                .wait(
                    deadline,
                    seed.model
                        .generate(repair_request, control.model_options(deadline)),
                )
                .await?
                .map_err(Error::from)?;

            let usage = response.usage().clone();
            if let Some(budget) = budget {
                history
                    .ledger
                    .charge_usage(&usage, budget)
                    .map_err(budget_error)?;
            }
            let record = StepRecord::new(
                last_step.index().saturating_add(1),
                ModelTarget::from_model(seed.model.as_ref()),
                response.clone(),
                Vec::new(),
            );
            history.record(record, usage, on_step_finish);
            was_repaired = true;
            output
                .decode_response(&response, seed.wire_schema.as_ref())
                .map_err(DecodeOutcomeError::into_error)?
        }
        Err(error) => return Err(error.into_error()),
    };

    let result = GenerateTextResult {
        text: response.output_text().unwrap_or_default(),
        output: decoded,
        reasoning: extract_reasoning_text(&response),
        steps: history.steps,
        messages: history.messages,
        total_usage: history.total_usage.unwrap_or_default(),
        finish_reason: response.termination().clone(),
        response,
        was_repaired,
    };
    if let Some(hook) = on_finish {
        hook(&FinishEvent {
            text: &result.text,
            reasoning: result.reasoning.as_deref(),
            steps: &result.steps,
            total_usage: &result.total_usage,
            finish_reason: &result.finish_reason,
            was_repaired: result.was_repaired,
        });
    }
    Ok(result)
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
    step: &PreparedStep,
    calls: Vec<ToolCall>,
    approval_decider: &dyn ApprovalDecider,
    mut dispatch: BatchDispatch<'_>,
) -> Result<Vec<ToolResult>, Error> {
    step.control.wait(None, async {}).await?;
    let mut ids = BTreeSet::new();
    if calls.iter().any(|call| !ids.insert(call.id())) {
        return Err(Error::tool(
            "completed model step contains duplicate local tool call identifiers",
        ));
    }

    // Resolve and validate the entire batch before consulting the host or dispatching a call.
    let requests = calls
        .into_iter()
        .map(|call| {
            let request = step.active_tools.resolve(call).map_err(|err| {
                Error::tool("local tool call does not resolve to an active binding")
                    .with_source(err)
            })?;
            let validated = request.into_validated().map_err(|err| {
                Error::tool("local tool call has invalid arguments").with_source(err)
            })?;
            if let Some(budget) = dispatch.budget {
                dispatch
                    .ledger
                    .charge_tool_call(
                        validated.request().call().input().encoded_json_bytes(),
                        budget,
                    )
                    .map_err(budget_error)?;
            }
            Ok(validated)
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let mut results = vec![None; requests.len()];
    let mut authorized = VecDeque::new();
    for (ordinal, validated) in requests.into_iter().enumerate() {
        let request = validated.request();
        match request.approval_policy() {
            ApprovalPolicy::NotRequired => {
                let permit = validated.authorize_not_required().map_err(|err| {
                    Error::tool("failed to authorize local tool call").with_source(err)
                })?;
                authorized.push_back((ordinal, permit));
            }
            ApprovalPolicy::Required => {
                let approval_req =
                    ApprovalRequest::from_frozen(step.index, ordinal, step.target.clone(), request);
                let decision = step
                    .control
                    .wait(None, async { approval_decider.decide(&approval_req).await })
                    .await?
                    .map_err(|err| Error::tool("host approval decider failed").with_source(err))?;
                match decision {
                    ApprovalDecision::Approve => {
                        authorized.push_back((ordinal, validated.authorize_host_auto_approved()));
                    }
                    ApprovalDecision::Deny(denial) => {
                        let stop = dispatch.record(
                            ordinal,
                            ToolResult {
                                call_id: request.call_id().to_owned(),
                                name: request.name().to_owned(),
                                outcome: ToolOutcome::Denied {
                                    reason: denial.reason().to_owned(),
                                },
                            },
                            &mut results,
                        )?;
                        if stop {
                            return Ok(results.into_iter().flatten().collect());
                        }
                    }
                    ApprovalDecision::AwaitExternal => {
                        return Err(Error::unsupported(
                            "tool requires host approval; install an ApprovalDecider or use ToolLoop",
                        ));
                    }
                }
            }
        }
    }

    while let Some((ordinal, permit)) = authorized.pop_front() {
        let stop = if let Some(limit) = parallel_limit(&permit) {
            let mut batch = VecDeque::from([(ordinal, permit, limit)]);
            while let Some(limit) = authorized
                .front()
                .and_then(|(_, permit)| parallel_limit(permit))
            {
                if let Some((ordinal, permit)) = authorized.pop_front() {
                    batch.push_back((ordinal, permit, limit));
                }
            }
            dispatch.parallel(batch, &mut results).await?
        } else {
            let request = permit.request();
            let effect =
                (request.effect() == ToolEffect::SideEffecting).then(|| IndeterminateEffect {
                    call_id: request.call_id().to_owned(),
                    binding_fingerprint: request.binding_identity().fingerprint.clone(),
                    reason: "tool result could not be recorded".to_owned(),
                });
            let result = dispatch_authorized(
                dispatch.control,
                dispatch.tool_timeout(),
                permit,
                dispatch.policy.is_some(),
                dispatch.delegation,
            )
            .await?;
            dispatch
                .record(ordinal, result, &mut results)
                .map_err(|error| {
                    let Some(mut effect) = effect else {
                        return error;
                    };
                    if error.kind() == ErrorKind::LimitExceeded {
                        effect.reason = "tool result exceeded budget".to_owned();
                    }
                    effect.into_tool_error(error)
                })?
        };
        if stop {
            break;
        }
    }
    Ok(results.into_iter().flatten().collect())
}

fn parallel_limit(permit: &AuthorizedToolCall) -> Option<usize> {
    let request = permit.request();
    match (request.effect(), request.concurrency()) {
        (ToolEffect::ReadOnly, ToolConcurrency::SafeParallel { max_in_flight }) => {
            Some(max_in_flight.get())
        }
        _ => None,
    }
}

struct BatchDispatch<'a> {
    control: &'a StepControl,
    budget: Option<&'a RunBudget>,
    ledger: &'a mut BudgetLedger,
    policy: Option<ToolOutcomePolicy>,
    delegation: &'a Delegation,
}

impl BatchDispatch<'_> {
    fn tool_timeout(&self) -> Option<Duration> {
        self.budget.map(|budget| budget.timeouts().tool())
    }

    fn record(
        &mut self,
        ordinal: usize,
        result: ToolResult,
        results: &mut [Option<ToolResult>],
    ) -> Result<bool, Error> {
        if let Some(budget) = self.budget {
            let bytes = serde_json::to_vec(&result)
                .map_err(|err| {
                    Error::tool("local tool result could not be measured for budget accounting")
                        .with_source(err)
                })?
                .len();
            self.ledger
                .charge_tool_result(bytes, budget)
                .map_err(budget_error)?;
        }
        let stop = stops_on_outcome(self.policy, &result.outcome);
        results[ordinal] = Some(result);
        Ok(stop)
    }

    async fn parallel(
        &mut self,
        mut pending: VecDeque<(usize, AuthorizedToolCall, usize)>,
        results: &mut [Option<ToolResult>],
    ) -> Result<bool, Error> {
        let mut active = FuturesUnordered::new();
        let mut active_by_binding = BTreeMap::<String, usize>::new();
        let max_concurrent = self
            .budget
            .map_or(usize::MAX, RunBudget::max_concurrent_tools);
        let control = self.control;
        let timeout = self.tool_timeout();
        let settle_errors = self.policy.is_some();
        let delegation = self.delegation;
        let mut stop = false;
        loop {
            while !stop && active.len() < max_concurrent {
                let eligible = pending.iter().position(|(_, permit, limit)| {
                    active_by_binding
                        .get(permit.request().name())
                        .copied()
                        .unwrap_or(0)
                        < *limit
                });
                let Some((ordinal, permit, _)) = eligible.and_then(|index| pending.remove(index))
                else {
                    break;
                };
                let name = permit.request().name().to_owned();
                *active_by_binding.entry(name.clone()).or_default() += 1;
                active.push(async move {
                    (
                        ordinal,
                        name,
                        dispatch_authorized(control, timeout, permit, settle_errors, delegation)
                            .await,
                    )
                });
            }
            let Some((ordinal, name, result)) = active.next().await else {
                return Ok(stop);
            };
            if let Some(count) = active_by_binding.get_mut(&name) {
                *count -= 1;
            }
            stop |= self.record(ordinal, result?, results)?;
        }
    }
}

async fn dispatch_authorized(
    control: &StepControl,
    timeout: Option<Duration>,
    permit: AuthorizedToolCall,
    settle_errors: bool,
    delegation: &Delegation,
) -> Result<ToolResult, Error> {
    let attempt_deadline = timeout_deadline(timeout);
    let dispatch = delegation.start_attempt(
        permit.request(),
        control.earliest_deadline(attempt_deadline),
        control.override_cancellation.clone(),
    );
    let request = settle_errors.then(|| permit.request().clone());
    let result = control
        .wait(
            attempt_deadline,
            permit.dispatch(control.options.cancellation(), delegation, &dispatch),
        )
        .await;
    delegation.finish_attempt(&dispatch);
    let result = result.map_err(|error| {
        let reason = match error.kind() {
            ErrorKind::Timeout => "tool execution timed out after dispatch",
            ErrorKind::Cancelled => "tool execution was cancelled after dispatch",
            _ => return error,
        };
        match dispatch.interrupt(reason) {
            Some(effect) => effect.into_tool_error(error),
            None => error,
        }
    })?;
    match result {
        Ok(result) => Ok(result),
        Err(error @ ToolExecutionError::IndeterminateDelegation { .. }) => Err(Error::tool(
            "delegated agent reported an indeterminate tool effect",
        )
        .with_source(error)),
        Err(error) => {
            if error.effect_certainty() == EffectCertainty::Indeterminate
                && let Some(effect) =
                    dispatch.effect("tool effect is indeterminate after executor failure")
            {
                return Err(effect.into_tool_error(error));
            }
            if settle_errors
                && let Some(request) = request
                && (request.effect() == ToolEffect::ReadOnly
                    || error.effect_certainty() != EffectCertainty::Indeterminate)
            {
                return Ok(ToolResult {
                    call_id: request.call_id().to_owned(),
                    name: request.name().to_owned(),
                    outcome: crate::engine::execution_error_outcome(error),
                });
            }
            Err(Error::tool("local tool execution failed").with_source(error))
        }
    }
}

fn stops_on_outcome(policy: Option<ToolOutcomePolicy>, outcome: &ToolOutcome) -> bool {
    policy.is_some_and(|policy| policy.action(outcome) == ToolOutcomeAction::Stop)
}

fn budget_error(error: BudgetError) -> Error {
    Error::new(ErrorKind::LimitExceeded, "agent run budget exceeded").with_source(error)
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
mod tests;
