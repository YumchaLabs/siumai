//! Ergonomic typed local tool definitions backed by [`crate::tool::ToolBinding`].
//!
//! [`Tool`] wraps [`ToolBinding`] with automatic JSON Schema generation via `schemars`,
//! typed argument deserialization, sensible quickstart defaults (`ApprovalPolicy::NotRequired`,
//! `ToolEffect::SideEffecting`, `ToolConcurrency::Sequential`), and zero-panic validation.

use std::any::Any;
use std::fmt;
use std::future::Future;
use std::io;
use std::num::NonZeroUsize;
use std::sync::Arc;

use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use siumai_core::{Cancellation, Error, ToolOutcome, ToolResultPart, ToolSpec};
use tokio::sync::{Semaphore, mpsc};

use crate::RunEvent;
use crate::call::CancelOnDrop;
use crate::schema_dialect::schema_for;
use crate::tool::{
    ApprovalPolicy, Delegation, EffectCertainty, RecoveryPolicy, ToolArgumentError, ToolBinding,
    ToolConcurrency, ToolDispatch, ToolEffect, ToolExecutionAttempt, ToolExecutionError,
    ToolExecutionRequest, ToolIdempotencyKey,
};

#[cfg(feature = "json-schema")]
use crate::JsonSchemaValidator;

const DEFAULT_PARALLEL_TOOL_CONCURRENCY: NonZeroUsize = NonZeroUsize::new(8).unwrap();
const MAX_TOOL_PROGRESS_BYTES: usize = 16 * 1024;
static BLOCKING_TOOL_SLOTS: Semaphore = Semaphore::const_new(64);

/// Runtime metadata passed to [context-aware typed tools](Tool::typed_with_context) and dynamic tools.
#[derive(Clone)]
pub struct ToolContext {
    call_id: String,
    tool_name: String,
    attempt: ToolExecutionAttempt,
    idempotency_key: Option<ToolIdempotencyKey>,
    cancellation: Cancellation,
    delegation: Option<(Delegation, ToolDispatch)>,
    progress_sender: Option<mpsc::Sender<RunEvent>>,
}

impl fmt::Debug for ToolContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ToolContext")
            .field("call_id_len", &self.call_id.len())
            .field("tool_name_len", &self.tool_name.len())
            .field("attempt", &self.attempt.get())
            .field("has_idempotency_key", &self.idempotency_key.is_some())
            .finish()
    }
}

impl ToolContext {
    pub(crate) fn from_request(request: &ToolExecutionRequest) -> Self {
        Self {
            call_id: request.call().id().to_string(),
            tool_name: request.call().name().to_string(),
            attempt: request.attempt(),
            idempotency_key: request.idempotency_key().cloned(),
            cancellation: request.cancellation(),
            delegation: request.delegation().cloned(),
            progress_sender: request.progress_sender().cloned(),
        }
    }

    /// Provider-assigned identifier for this tool call.
    pub fn call_id(&self) -> &str {
        &self.call_id
    }

    /// Name of the tool being executed.
    pub fn tool_name(&self) -> &str {
        &self.tool_name
    }

    /// One-based attempt number for this execution.
    pub fn attempt(&self) -> ToolExecutionAttempt {
        self.attempt
    }

    /// Stable logical-call idempotency key, when configured on the binding.
    pub fn idempotency_key(&self) -> Option<&str> {
        self.idempotency_key
            .as_ref()
            .map(ToolIdempotencyKey::as_str)
    }

    /// Cooperative cancellation for this tool invocation, inherited from the enclosing step.
    ///
    /// The runtime cancels this token when the invocation ends or is dropped. Cancelling it
    /// directly only affects this invocation and its children.
    pub fn cancellation(&self) -> &Cancellation {
        &self.cancellation
    }

    /// Report an application-visible progress event for a streaming run.
    ///
    /// The payload is visible to stream readers. Reporting never waits for the reader. Events
    /// are dropped if the invocation has ended, the receiver is unavailable or full, or the
    /// payload exceeds 16 KiB of encoded JSON.
    pub fn report_progress(&self, payload: Value) {
        let Some(sender) = &self.progress_sender else {
            return;
        };
        if self.cancellation.is_cancelled()
            || serde_json::to_writer(ProgressByteLimit(MAX_TOOL_PROGRESS_BYTES), &payload).is_err()
        {
            return;
        }
        if !self.cancellation.is_cancelled() {
            let _ = sender.try_send(RunEvent::ToolProgress {
                call_id: self.call_id.clone(),
                tool_name: self.tool_name.clone(),
                payload,
            });
        }
    }

    pub(crate) fn child_delegation(&self, max_steps: u32) -> Option<Delegation> {
        let (delegation, dispatch) = self.delegation.as_ref()?;
        delegation.child(max_steps, dispatch)
    }
}

struct ProgressByteLimit(usize);

impl io::Write for ProgressByteLimit {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self
            .0
            .checked_sub(bytes.len())
            .ok_or_else(|| io::Error::other("tool progress payload exceeded its byte limit"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Explicit output returned by typed and dynamic tool handlers.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolOutput {
    /// Structured JSON payload returned as a successful tool outcome.
    Value(Value),
    /// Plain text payload returned as a successful tool outcome.
    Text(String),
    /// Multimodal successful tool outcome containing text, media, or JSON parts.
    Parts(Vec<ToolResultPart>),
    /// Recoverable error message fed back to the model so it can self-correct.
    RecoverableError(String),
}

impl ToolOutput {
    /// Construct a structured JSON tool output from any serializable value.
    pub fn json<T: Serialize>(value: T) -> Result<Self, serde_json::Error> {
        serde_json::to_value(value).map(Self::Value)
    }

    /// Construct a structured JSON tool output directly from a [`serde_json::Value`].
    pub fn value(value: Value) -> Self {
        Self::Value(value)
    }

    /// Construct a plain-text tool output.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(text.into())
    }

    /// Construct a multimodal tool output from structured parts (text, media, or JSON).
    pub fn parts(parts: Vec<ToolResultPart>) -> Self {
        Self::Parts(parts)
    }

    /// Construct a recoverable error outcome with a message intended for the model.
    ///
    /// The message can be included verbatim when the tool loop continues. Supply only text safe
    /// to share with the model.
    pub fn recoverable_error(message: impl Into<String>) -> Self {
        Self::RecoverableError(message.into())
    }

    pub(crate) fn into_outcome(self) -> ToolOutcome {
        match self {
            Self::Value(value) => ToolOutcome::Success { value },
            Self::Text(text) => ToolOutcome::Success {
                value: Value::String(text),
            },
            Self::Parts(parts) => ToolOutcome::Parts { parts },
            Self::RecoverableError(message) => ToolOutcome::ExecutionFailed {
                message,
                retryable: false,
                details: None,
            },
        }
    }
}

impl From<Value> for ToolOutput {
    fn from(value: Value) -> Self {
        Self::Value(value)
    }
}

impl From<String> for ToolOutput {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

impl From<&str> for ToolOutput {
    fn from(text: &str) -> Self {
        Self::Text(text.to_string())
    }
}

/// An explicit tool failure with either model-visible feedback or a host error.
#[derive(thiserror::Error)]
#[non_exhaustive]
pub enum ToolError {
    /// Feedback a model can use to correct its next call.
    #[error("tool reported a recoverable error")]
    Recoverable {
        message: String,
        details: Option<Value>,
    },
    /// An SDK error returned to the host when the run ends.
    #[error("tool reported a fatal error")]
    Fatal(#[from] Error),
}

impl ToolError {
    /// Create a recoverable failure with a message safe to share with the model.
    pub fn recoverable(message: impl Into<String>) -> Self {
        Self::Recoverable {
            message: message.into(),
            details: None,
        }
    }

    /// Create a recoverable failure with model-safe text and structured details.
    pub fn recoverable_with_details(message: impl Into<String>, details: Value) -> Self {
        Self::Recoverable {
            message: message.into(),
            details: Some(details),
        }
    }

    /// End the run with the supplied SDK error.
    pub fn fatal(error: Error) -> Self {
        Self::Fatal(error)
    }
}

impl fmt::Debug for ToolError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Recoverable { .. } => formatter.write_str("ToolError::Recoverable(..)"),
            Self::Fatal(error) => formatter
                .debug_tuple("ToolError::Fatal")
                .field(error)
                .finish(),
        }
    }
}

mod typed_output {
    use super::{Serialize, ToolOutput};

    pub trait TypedToolOutput {
        fn into_tool_output(self) -> Result<ToolOutput, serde_json::Error>;
    }

    impl<T: Serialize> TypedToolOutput for T {
        fn into_tool_output(self) -> Result<ToolOutput, serde_json::Error> {
            ToolOutput::json(self)
        }
    }

    impl TypedToolOutput for ToolOutput {
        fn into_tool_output(self) -> Result<ToolOutput, serde_json::Error> {
            Ok(self)
        }
    }
}

use typed_output::TypedToolOutput;

/// An `Option` downcast takes the SDK error without boxing ordinary handler errors.
fn finish_typed_tool<Out: TypedToolOutput, E: 'static>(
    result: Result<Out, E>,
) -> Result<ToolOutcome, ToolExecutionError> {
    let mut error = match result {
        Ok(output) => {
            return output
                .into_tool_output()
                .map(ToolOutput::into_outcome)
                .map_err(ToolExecutionError::output_serialization_failed);
        }
        Err(error) => Some(error),
    };

    match (&mut error as &mut dyn Any)
        .downcast_mut::<Option<ToolError>>()
        .and_then(Option::take)
    {
        Some(ToolError::Recoverable { message, details }) => Ok(ToolOutcome::ExecutionFailed {
            message,
            retryable: false,
            details,
        }),
        Some(ToolError::Fatal(error)) => Err(ToolExecutionError::fatal(error)),
        None => Ok(ToolOutput::recoverable_error("tool execution failed").into_outcome()),
    }
}

/// Ergonomic executable tool wrapper around [`ToolBinding`].
///
/// Configuration errors (such as invalid tool names or invalid schemas) are deferred and
/// surfaced as typed [`siumai_core::Error`] values when the tool is registered on a call
/// or converted via [`Tool::try_into_binding`], avoiding panic-based builder APIs.
#[derive(Clone)]
pub struct Tool {
    inner: Result<ToolBinding, ToolConfigFailure>,
}

#[derive(Debug, Clone)]
struct ToolConfigFailure {
    summary: &'static str,
    detail: Arc<str>,
}

impl ToolConfigFailure {
    fn invalid(summary: &'static str, detail: impl fmt::Display) -> Self {
        Self {
            summary,
            detail: Arc::from(detail.to_string()),
        }
    }

    fn into_error(self) -> Error {
        Error::invalid_input(self.summary).with_source(io::Error::other(self.detail.as_ref()))
    }
}

fn local_tool_spec(
    name: impl Into<String>,
    description: impl Into<String>,
    input_schema: Value,
) -> Result<ToolSpec, ToolConfigFailure> {
    let description = description.into();
    let description = (!description.trim().is_empty()).then_some(description);
    ToolSpec::new(name, description, input_schema)
        .map_err(|error| ToolConfigFailure::invalid("invalid tool definition", error))
}

/// Produce a bounded, secret-free diagnostic for a serde argument deserialization error.
///
/// Redacts double-quoted string literals (which serde includes for invalid string values)
/// while preserving structural messages such as missing field names and expected types.
pub(crate) fn sanitize_serde_argument_error(error: &serde_json::Error) -> String {
    sanitize_argument_diagnostic(&format!("invalid tool arguments: {error}"))
}

pub(crate) fn sanitize_argument_diagnostic(raw: &str) -> String {
    const MAX_BYTES: usize = 512;
    let mut sanitized = String::with_capacity(raw.len().min(MAX_BYTES));
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if sanitized.len() >= MAX_BYTES {
            break;
        }
        if ch == '"' {
            // Skip quoted literal contents (which may carry raw caller/model input)
            // and replace with `<redacted>`.
            let mut escaped = false;
            for inner in chars.by_ref() {
                if escaped {
                    escaped = false;
                } else if inner == '\\' {
                    escaped = true;
                } else if inner == '"' {
                    break;
                }
            }
            if sanitized.len() + "<redacted>".len() <= MAX_BYTES {
                sanitized.push_str("<redacted>");
            } else {
                break;
            }
            continue;
        }
        let clean = if ch.is_control() { ' ' } else { ch };
        if sanitized.len() + clean.len_utf8() > MAX_BYTES {
            break;
        }
        sanitized.push(clean);
    }
    let trimmed = sanitized.trim();
    if trimmed.is_empty() {
        "invalid tool arguments".to_owned()
    } else {
        trimmed.to_owned()
    }
}

impl fmt::Debug for Tool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.inner {
            Ok(binding) => formatter
                .debug_struct("Tool")
                .field("binding", binding)
                .finish(),
            Err(error) => formatter
                .debug_struct("Tool")
                .field("config_error", &error.summary)
                .finish(),
        }
    }
}

impl Tool {
    #[doc(hidden)]
    pub async fn run_blocking_tool<F, Out, E>(
        context: ToolContext,
        run: F,
    ) -> Result<ToolOutcome, ToolExecutionError>
    where
        F: FnOnce() -> Result<Out, E> + Send + 'static,
        Out: TypedToolOutput,
        E: 'static,
    {
        let failure = |message, certainty| {
            ToolExecutionError::executor_failed(context.tool_name(), message, false, certainty)
        };
        let Some((_, dispatch)) = &context.delegation else {
            return Err(failure(
                "blocking tool is unavailable",
                EffectCertainty::NotDispatched,
            ));
        };
        dispatch.defer_to_worker();
        let permit = tokio::select! {
            biased;
            () = context.cancellation().cancelled() => {
                return Err(failure("blocking tool was cancelled", EffectCertainty::NotDispatched));
            }
            permit = BLOCKING_TOOL_SLOTS.acquire() => {
                permit.map_err(|_| failure("blocking tool is unavailable", EffectCertainty::NotDispatched))?
            }
        };
        let cancellation = CancelOnDrop(context.cancellation().clone());
        let worker_cancellation = cancellation.0.clone();
        let worker = dispatch.clone();
        let mut task = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            worker
                .start_worker(&worker_cancellation)
                .then(|| finish_typed_tool(run()))
        });
        tokio::select! {
            biased;
            result = &mut task => match result {
                Ok(Some(result)) => result,
                Ok(None) => Err(failure("blocking tool stopped before dispatch", EffectCertainty::NotDispatched)),
                Err(_) => Err(failure("blocking tool interrupted", EffectCertainty::Indeterminate)),
            },
            () = context.cancellation().cancelled() => {
                task.abort();
                let certainty = if dispatch.was_started() {
                    EffectCertainty::Indeterminate
                } else {
                    EffectCertainty::NotDispatched
                };
                Err(failure("blocking tool was cancelled", certainty))
            }
        }
    }

    /// Wrap an existing low-level [`ToolBinding`].
    pub fn from_binding(binding: ToolBinding) -> Self {
        Self { inner: Ok(binding) }
    }

    /// Define a strongly-typed async tool whose JSON Schema is derived from `Args`.
    ///
    /// Successful handlers return a serializable value or an explicit [`ToolOutput`]. Use
    /// [`ToolError`] to provide model-visible feedback or end the run with an SDK error.
    /// Other handler error types produce the fixed tool failure message `tool execution failed`.
    /// Output serialization failures retain the serializer error for explicit inspection and
    /// use the model-visible message `tool output serialization failed`.
    ///
    /// By default, typed tools run sequentially (`ToolEffect::SideEffecting`,
    /// `ToolConcurrency::Sequential`) without requiring interactive host approval.
    /// Call [`Tool::read_only`] for pure/read-only tools to enable automatic parallel
    /// execution, or [`Tool::needs_approval`] to require explicit host authorization.
    pub fn typed<Args, Out, E, F, Fut>(
        name: impl Into<String>,
        description: impl Into<String>,
        handler: F,
    ) -> Self
    where
        Args: DeserializeOwned + JsonSchema + Send + 'static,
        Out: TypedToolOutput + Send + 'static,
        E: Send + 'static,
        F: Fn(Args) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Out, E>> + Send + 'static,
    {
        let handler = Arc::new(handler);
        Self::typed_with_context(name, description, move |args: Args, _ctx: ToolContext| {
            let handler = Arc::clone(&handler);
            async move { handler(args).await }
        })
    }

    /// Define a strongly-typed async tool that also receives a [`ToolContext`].
    ///
    /// See [`Tool::typed`] for output and error handling.
    pub fn typed_with_context<Args, Out, E, F, Fut>(
        name: impl Into<String>,
        description: impl Into<String>,
        handler: F,
    ) -> Self
    where
        Args: DeserializeOwned + JsonSchema + Send + 'static,
        Out: TypedToolOutput + Send + 'static,
        E: Send + 'static,
        F: Fn(Args, ToolContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Out, E>> + Send + 'static,
    {
        Self::typed_with_execution_context(name, description, move |args, ctx| {
            let result = handler(args, ctx);
            async move { finish_typed_tool(result.await) }
        })
    }

    #[doc(hidden)]
    pub fn typed_with_execution_context<Args, F, Fut>(
        name: impl Into<String>,
        description: impl Into<String>,
        handler: F,
    ) -> Self
    where
        Args: DeserializeOwned + JsonSchema + Send + 'static,
        F: Fn(Args, ToolContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolOutcome, ToolExecutionError>> + Send + 'static,
    {
        let spec = match local_tool_spec(name, description, schema_for::<Args>()) {
            Ok(spec) => spec,
            Err(error) => return Self { inner: Err(error) },
        };

        #[cfg(feature = "json-schema")]
        let compiled_validator = match JsonSchemaValidator::new(spec.input_schema()) {
            Ok(validator) => validator,
            Err(error) => {
                return Self {
                    inner: Err(ToolConfigFailure::invalid(
                        "invalid tool argument schema",
                        error,
                    )),
                };
            }
        };

        let validator = move |arguments: &Value| -> Result<(), ToolArgumentError> {
            #[cfg(feature = "json-schema")]
            compiled_validator
                .validate(arguments)
                .map_err(|err| ToolArgumentError::new(err.to_string()))?;
            serde_json::from_value::<Args>(arguments.clone())
                .map(|_| ())
                .map_err(|err| ToolArgumentError::new(sanitize_serde_argument_error(&err)))
        };

        let handler = Arc::new(handler);
        let executor = move |request: ToolExecutionRequest| {
            let handler = Arc::clone(&handler);
            async move {
                let ctx = ToolContext::from_request(&request);
                let tool_name = request.name().to_string();
                let args: Args =
                    serde_json::from_value(request.arguments().clone()).map_err(|err| {
                        ToolExecutionError::executor_failed(
                            tool_name.clone(),
                            err.to_string(),
                            false,
                            EffectCertainty::NotDispatched,
                        )
                    })?;
                handler(args, ctx).await
            }
        };

        let binding = ToolBinding::from_fn(spec, "v1", validator, executor)
            .map(|binding| binding.with_approval_policy(ApprovalPolicy::NotRequired))
            .map_err(|err| ToolConfigFailure::invalid("invalid tool binding", err));

        Self { inner: binding }
    }

    /// Define a dynamic tool that validates raw JSON arguments against a JSON Schema.
    ///
    /// This constructor is available with the `json-schema` feature. Use
    /// [`Tool::dynamic_with_validator`] to provide your own argument validator.
    #[cfg(feature = "json-schema")]
    pub fn dynamic<F, Fut>(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
        handler: F,
    ) -> Self
    where
        F: Fn(Value, ToolContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolOutput, ToolExecutionError>> + Send + 'static,
    {
        let inner = local_tool_spec(name, description, input_schema).and_then(|spec| {
            let compiled_validator = JsonSchemaValidator::new(spec.input_schema())
                .map_err(|err| ToolConfigFailure::invalid("invalid tool argument schema", err))?;
            let validator = move |arguments: &Value| {
                compiled_validator
                    .validate(arguments)
                    .map_err(|err| ToolArgumentError::new(err.to_string()))
            };
            Self::bind_dynamic(spec, validator, handler)
        });
        Self { inner }
    }

    /// Define a dynamic tool with a caller-provided argument validator.
    ///
    /// The schema describes the arguments to the model. The provided validator controls local
    /// validation in both feature configurations and must accept the arguments before dispatch.
    pub fn dynamic_with_validator<V, F, Fut>(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
        validator: V,
        handler: F,
    ) -> Self
    where
        V: Fn(&Value) -> Result<(), ToolArgumentError> + Send + Sync + 'static,
        F: Fn(Value, ToolContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolOutput, ToolExecutionError>> + Send + 'static,
    {
        let inner = local_tool_spec(name, description, input_schema)
            .and_then(|spec| Self::bind_dynamic(spec, validator, handler));
        Self { inner }
    }

    /// Define a dynamic tool that passes raw JSON arguments directly to the handler.
    ///
    /// The schema describes the arguments to the model. The handler is responsible for checking
    /// any input constraints before performing effects.
    pub fn dynamic_unvalidated<F, Fut>(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
        handler: F,
    ) -> Self
    where
        F: Fn(Value, ToolContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolOutput, ToolExecutionError>> + Send + 'static,
    {
        Self::dynamic_with_validator(name, description, input_schema, |_| Ok(()), handler)
    }

    fn bind_dynamic<V, F, Fut>(
        spec: ToolSpec,
        validator: V,
        handler: F,
    ) -> Result<ToolBinding, ToolConfigFailure>
    where
        V: Fn(&Value) -> Result<(), ToolArgumentError> + Send + Sync + 'static,
        F: Fn(Value, ToolContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolOutput, ToolExecutionError>> + Send + 'static,
    {
        let handler = Arc::new(handler);
        let executor = move |request: ToolExecutionRequest| {
            let handler = Arc::clone(&handler);
            async move {
                let ctx = ToolContext::from_request(&request);
                let output = handler(request.arguments().clone(), ctx).await?;
                Ok(output.into_outcome())
            }
        };

        ToolBinding::from_fn(spec, "v1", validator, executor)
            .map(|binding| binding.with_approval_policy(ApprovalPolicy::NotRequired))
            .map_err(|err| ToolConfigFailure::invalid("invalid tool binding", err))
    }

    /// Mark this tool as pure / read-only and safe to execute in parallel across tool calls.
    pub fn read_only(mut self) -> Self {
        if let Ok(binding) = self.inner {
            self.inner = Ok(binding.with_effect(ToolEffect::ReadOnly).with_concurrency(
                ToolConcurrency::SafeParallel {
                    max_in_flight: DEFAULT_PARALLEL_TOOL_CONCURRENCY,
                },
            ));
        }
        self
    }

    /// Mark this tool as side-effecting and sequential.
    pub fn side_effecting(mut self) -> Self {
        if let Ok(binding) = self.inner {
            self.inner = Ok(binding
                .with_effect(ToolEffect::SideEffecting)
                .with_concurrency(ToolConcurrency::Sequential));
        }
        self
    }

    /// Allow this tool to execute concurrently with other parallel-safe tool calls.
    pub fn parallel_safe(mut self) -> Self {
        if let Ok(binding) = self.inner {
            self.inner = Ok(binding.with_concurrency(ToolConcurrency::SafeParallel {
                max_in_flight: DEFAULT_PARALLEL_TOOL_CONCURRENCY,
            }));
        }
        self
    }

    /// Allow concurrent execution with an explicit per-binding in-flight bound.
    pub fn parallel_safe_limit(mut self, max_in_flight: NonZeroUsize) -> Self {
        if let Ok(binding) = self.inner {
            self.inner =
                Ok(binding.with_concurrency(ToolConcurrency::SafeParallel { max_in_flight }));
        }
        self
    }

    /// Require explicit host approval before executing this tool.
    pub fn needs_approval(mut self) -> Self {
        if let Ok(binding) = self.inner {
            self.inner = Ok(binding.with_approval_policy(ApprovalPolicy::Required));
        }
        self
    }

    /// Require host approval when the predicate returns `true` for the validated arguments.
    ///
    /// The runtime evaluates the predicate once and keeps that decision while awaiting approval.
    /// Change the binding revision when changing the predicate's behavior.
    pub fn with_approval_predicate(
        mut self,
        predicate: impl Fn(&Value) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.inner = self
            .inner
            .map(|binding| binding.with_approval_predicate(predicate));
        self
    }

    /// Explicitly opt out of interactive host approval for this tool.
    pub fn no_approval(mut self) -> Self {
        if let Ok(binding) = self.inner {
            self.inner = Ok(binding.with_approval_policy(ApprovalPolicy::NotRequired));
        }
        self
    }

    /// Project a successful JSON-encoded result into its model-visible output.
    ///
    /// The mapper runs synchronously. It receives text outputs as JSON strings. Change the
    /// binding revision when changing the mapper's behavior.
    pub fn with_to_model_output(
        mut self,
        map: impl Fn(Value) -> ToolOutput + Send + Sync + 'static,
    ) -> Self {
        self.inner = self
            .inner
            .map(|binding| binding.with_output_mapper(move |value| map(value).into_outcome()));
        self
    }

    /// Record strict schema adherence on the underlying binding and its wire [`ToolSpec`].
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.inner = self.inner.map(|binding| binding.with_strict(strict));
        self
    }

    /// Record validated model-safe argument examples on the underlying binding and its wire [`ToolSpec`].
    pub fn with_input_examples(mut self, examples: impl IntoIterator<Item = Value>) -> Self {
        let examples: Vec<Value> = examples.into_iter().collect();
        self.inner = self.inner.and_then(|binding| {
            binding
                .with_input_examples(examples)
                .map_err(|error| ToolConfigFailure::invalid("invalid tool input examples", error))
        });
        self
    }

    /// Record validated caller labels on the underlying binding and its wire [`ToolSpec`].
    pub fn with_allowed_callers(
        mut self,
        callers: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        let callers: Vec<String> = callers.into_iter().map(Into::into).collect();
        self.inner = self.inner.and_then(|binding| {
            binding
                .with_allowed_callers(callers)
                .map_err(|error| ToolConfigFailure::invalid("invalid tool allowed callers", error))
        });
        self
    }

    /// Configure the recovery policy on the underlying binding.
    pub fn with_recovery_policy(mut self, policy: RecoveryPolicy) -> Self {
        if let Ok(binding) = self.inner {
            self.inner = Ok(binding.with_recovery_policy(policy));
        }
        self
    }

    /// Set the host-controlled revision included in the binding fingerprint.
    ///
    /// Use a new non-secret revision when changing injected `#[state]`, an [`Agent::as_tool`](crate::Agent::as_tool)
    /// target, or other trusted executor behavior. Frozen calls and approvals are bound to the
    /// resulting fingerprint. The revision must contain 1 to 128 bytes and no control characters.
    /// Invalid revisions surface when the tool is registered or converted to a binding.
    pub fn with_revision(mut self, revision: impl Into<String>) -> Self {
        self.inner = self.inner.and_then(|binding| {
            binding
                .with_revision(revision.into())
                .map_err(|error| ToolConfigFailure::invalid("invalid tool binding revision", error))
        });
        self
    }

    /// Return the underlying [`ToolBinding`] or the deferred configuration error.
    pub fn try_into_binding(self) -> Result<ToolBinding, Error> {
        self.inner.map_err(ToolConfigFailure::into_error)
    }

    /// Borrow the underlying [`ToolBinding`] if configuration succeeded.
    pub fn as_binding(&self) -> Result<&ToolBinding, Error> {
        self.inner.as_ref().map_err(|err| err.clone().into_error())
    }
}

impl From<ToolBinding> for Tool {
    fn from(binding: ToolBinding) -> Self {
        Self::from_binding(binding)
    }
}

/// Conversion trait accepted by `.tool(...)` and `.tools(...)` builders.
///
/// Implemented for [`Tool`], [`ToolBinding`], and zero-argument factory functions
/// `FnOnce() -> Tool` (such as functions generated by `#[tool]`), so callers can pass
/// either `.tool(get_weather_tool)` or `.tool(get_weather_tool())`.
pub trait IntoTool {
    fn into_tool(self) -> Result<ToolBinding, Error>;
}

impl IntoTool for Tool {
    fn into_tool(self) -> Result<ToolBinding, Error> {
        self.try_into_binding()
    }
}

impl IntoTool for ToolBinding {
    fn into_tool(self) -> Result<ToolBinding, Error> {
        Ok(self)
    }
}

impl<F> IntoTool for F
where
    F: FnOnce() -> Tool,
{
    fn into_tool(self) -> Result<ToolBinding, Error> {
        self().try_into_binding()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use serde_json::json;
    use siumai_core::{ErrorKind, ToolCall, ToolResult};

    use super::*;
    use crate::tool::ToolSet;

    #[derive(Debug, serde::Deserialize, JsonSchema)]
    struct WeatherArgs {
        city: String,
    }

    #[derive(Debug, Serialize)]
    struct WeatherReply {
        city: String,
        temp_c: i32,
    }

    fn weather_factory() -> Tool {
        Tool::typed(
            "get_weather",
            "Fetch current weather",
            |args: WeatherArgs| async move {
                Ok::<_, std::convert::Infallible>(WeatherReply {
                    city: args.city,
                    temp_c: 22,
                })
            },
        )
        .read_only()
    }

    fn resolve(binding: ToolBinding, arguments: Value) -> ToolExecutionRequest {
        let call = ToolCall::local("internal-call-id", binding.name(), arguments).unwrap();
        ToolSet::from_bindings([binding])
            .unwrap()
            .resolve(call)
            .unwrap()
    }

    async fn execute(request: ToolExecutionRequest) -> Result<ToolResult, ToolExecutionError> {
        let delegation = Delegation::root(1, 0);
        let dispatch = delegation.start_attempt(&request, None, None);
        request
            .into_validated()?
            .authorize_not_required()
            .expect("test tools do not require approval")
            .dispatch(&Cancellation::new(), &delegation, &dispatch)
            .await
    }

    #[tokio::test]
    async fn typed_tool_validates_schema_and_executes_cleanly() {
        let binding = weather_factory
            .into_tool()
            .expect("factory converts into binding");
        assert_eq!(binding.name(), "get_weather");
        assert_eq!(binding.effect(), ToolEffect::ReadOnly);
        assert!(matches!(
            binding.concurrency(),
            ToolConcurrency::SafeParallel { .. }
        ));
        assert_eq!(binding.approval_policy(), ApprovalPolicy::NotRequired);

        let tools = crate::tool::ToolSet::from_bindings([binding]).expect("valid tool set");

        // Missing required field fails argument validation.
        let bad_call = ToolCall::new(
            "c1",
            "get_weather",
            json!({}),
            siumai_core::ExecutionOwner::Local,
        )
        .unwrap();
        let bad_req = tools.resolve(bad_call).expect("binding resolves");
        assert!(bad_req.validate().is_err());

        // Valid input resolves and executes.
        let good_call = ToolCall::new(
            "c2",
            "get_weather",
            json!({"city": "Tokyo"}),
            siumai_core::ExecutionOwner::Local,
        )
        .unwrap();
        let req = tools.resolve(good_call).expect("valid args");
        let result = execute(req).await.expect("tool executes");
        assert!(matches!(result.outcome, ToolOutcome::Success { .. }));
    }

    #[tokio::test]
    async fn typed_tool_sanitizes_handler_errors() {
        let binding = Tool::typed("weather", "", |_: WeatherArgs| async {
            Err::<WeatherReply, _>("private handler diagnostic".to_owned())
        })
        .try_into_binding()
        .unwrap();

        let result = execute(resolve(binding, json!({"city": "Tokyo"})))
            .await
            .unwrap();
        assert_eq!(
            result.outcome,
            ToolOutcome::ExecutionFailed {
                message: "tool execution failed".to_owned(),
                retryable: false,
                details: None,
            }
        );
    }

    #[tokio::test]
    async fn typed_tool_accepts_explicit_recoverable_errors() {
        let binding = Tool::typed("weather", "", |_: WeatherArgs| async {
            Ok::<_, String>(ToolOutput::recoverable_error("choose a supported city"))
        })
        .try_into_binding()
        .unwrap();

        let result = execute(resolve(binding, json!({"city": "Tokyo"})))
            .await
            .unwrap();
        assert_eq!(
            result.outcome,
            ToolOutcome::ExecutionFailed {
                message: "choose a supported city".to_owned(),
                retryable: false,
                details: None,
            }
        );
    }

    #[test]
    fn tool_context_debug_redacts_call_metadata_and_idempotency_key() {
        let key = "private-idempotency-key";
        let binding = weather_factory()
            .try_into_binding()
            .unwrap()
            .with_stable_idempotency_key(move |_| ToolIdempotencyKey::new(key));
        let request = resolve(binding, json!({"city": "Tokyo"}));
        let context = ToolContext::from_request(&request);

        assert_eq!(context.idempotency_key(), Some(key));
        assert_eq!(context.call_id(), request.call_id());
        assert_eq!(context.tool_name(), request.name());
        assert_eq!(context.attempt(), ToolExecutionAttempt::INITIAL);
        let debug = format!("{context:?}");
        assert!(!debug.contains(key));
        assert!(!debug.contains(context.call_id()));
        assert!(!debug.contains(context.tool_name()));
        assert!(debug.contains("has_idempotency_key: true"));
    }

    #[test]
    fn tool_progress_drops_unavailable_oversized_and_cancelled_events() {
        let (sender, mut receiver) = mpsc::channel(1);
        let binding = weather_factory().try_into_binding().unwrap();
        let permit = resolve(binding, json!({"city": "Tokyo"}))
            .into_validated()
            .unwrap()
            .authorize_not_required()
            .unwrap()
            .with_progress_sender(sender);
        let context = ToolContext::from_request(permit.request());

        let oversized_when_escaped = Value::String("\n".repeat(MAX_TOOL_PROGRESS_BYTES / 2));
        context.report_progress(oversized_when_escaped);
        assert!(matches!(
            receiver.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
        let boundary = Value::String("x".repeat(MAX_TOOL_PROGRESS_BYTES - 2));
        context.report_progress(boundary.clone());
        context.report_progress(json!({"status": "queue already full"}));
        let RunEvent::ToolProgress {
            call_id,
            tool_name,
            payload,
        } = receiver.try_recv().unwrap()
        else {
            panic!("expected progress event");
        };
        assert_eq!(call_id, context.call_id());
        assert_eq!(tool_name, context.tool_name());
        assert_eq!(payload, boundary);
        context.cancellation().cancel();
        context.report_progress(json!({"status": "cancelled"}));
        assert!(matches!(
            receiver.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
    }

    #[test]
    fn tool_approval_predicate_is_evaluated_after_validation_and_frozen_once() {
        let invocations = Arc::new(AtomicUsize::new(0));
        let require_approval = Arc::new(AtomicBool::new(true));
        let tool = weather_factory();
        let binding = tool
            .clone()
            .with_approval_predicate({
                let invocations = Arc::clone(&invocations);
                let require_approval = Arc::clone(&require_approval);
                move |arguments| {
                    invocations.fetch_add(1, Ordering::SeqCst);
                    assert_eq!(arguments["city"], "Tokyo");
                    require_approval.load(Ordering::SeqCst)
                }
            })
            .try_into_binding()
            .unwrap();
        assert_ne!(
            binding.identity(),
            tool.needs_approval().as_binding().unwrap().identity()
        );
        let invalid = resolve(binding.clone(), json!({}));
        assert!(matches!(
            invalid.into_validated(),
            Err(ToolExecutionError::InvalidArguments { .. })
        ));
        assert_eq!(invocations.load(Ordering::SeqCst), 0);

        let validated = resolve(binding.clone(), json!({"city": "Tokyo"}))
            .into_validated()
            .unwrap();
        require_approval.store(false, Ordering::SeqCst);
        assert_eq!(
            validated.request().approval_policy(),
            ApprovalPolicy::Required
        );
        assert!(validated.authorize_not_required().is_err());
        assert_eq!(invocations.load(Ordering::SeqCst), 1);

        let validated = resolve(binding, json!({"city": "Tokyo"}))
            .into_validated()
            .unwrap();
        assert_eq!(
            validated.request().approval_policy(),
            ApprovalPolicy::NotRequired
        );
        assert!(validated.authorize_not_required().is_ok());
        assert_eq!(invocations.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn tool_binding_fingerprints_metadata_and_forwards_it_to_tool_spec() {
        let original = weather_factory().try_into_binding().unwrap();
        let configured = weather_factory()
            .with_strict(true)
            .with_input_examples([json!({"city": "Tokyo"})])
            .with_allowed_callers(["host"])
            .with_revision("v1")
            .needs_approval()
            .no_approval()
            .try_into_binding()
            .unwrap();
        assert_ne!(configured.spec(), original.spec());
        assert_ne!(configured.identity(), original.identity());
        assert!(configured.strict());
        assert_eq!(configured.spec().strict(), Some(true));
        assert_eq!(configured.input_examples(), &[json!({"city": "Tokyo"})]);
        assert_eq!(
            configured.spec().input_examples(),
            &[json!({"city": "Tokyo"})]
        );
        assert_eq!(configured.allowed_callers(), &["host"]);
        assert_eq!(configured.spec().allowed_callers(), &["host"]);

        let relaxed = configured
            .with_strict(false)
            .with_input_examples([])
            .unwrap()
            .with_allowed_callers(std::iter::empty::<String>())
            .unwrap();
        assert!(!relaxed.strict());
        assert_eq!(relaxed.spec().strict(), Some(false));
        assert!(relaxed.spec().input_examples().is_empty());
        assert!(relaxed.spec().allowed_callers().is_empty());
        assert_ne!(relaxed.identity(), original.identity());
    }

    #[cfg(feature = "json-schema")]
    #[tokio::test]
    async fn dynamic_tool_validates_its_json_schema() {
        let binding = Tool::dynamic(
            "weather",
            "",
            json!({"type": "object", "required": ["city"]}),
            |args, _| async move { Ok(ToolOutput::value(args)) },
        )
        .try_into_binding()
        .unwrap();

        let invalid = resolve(binding.clone(), json!({}));
        assert!(matches!(
            execute(invalid).await,
            Err(ToolExecutionError::InvalidArguments { .. })
        ));
        let args = json!({"city": "Tokyo"});
        let result = execute(resolve(binding, args.clone())).await.unwrap();
        assert_eq!(result.outcome, ToolOutcome::Success { value: args });
    }

    #[tokio::test]
    async fn dynamic_tool_enforces_a_caller_provided_validator() {
        let binding = Tool::dynamic_with_validator(
            "weather",
            "",
            json!({"type": "object"}),
            |args| match args.get("city").and_then(Value::as_str) {
                Some("Tokyo") => Ok(()),
                _ => Err(ToolArgumentError::new("expected Tokyo")),
            },
            |args, _| async move { Ok(ToolOutput::value(args)) },
        )
        .try_into_binding()
        .unwrap();

        let invalid = resolve(binding.clone(), json!({"city": "Oslo"}));
        assert!(matches!(
            execute(invalid).await,
            Err(ToolExecutionError::InvalidArguments { message, .. }) if message == "expected Tokyo"
        ));
        let args = json!({"city": "Tokyo"});
        let result = execute(resolve(binding, args.clone())).await.unwrap();
        assert_eq!(result.outcome, ToolOutcome::Success { value: args });
    }

    #[tokio::test]
    async fn dynamic_unvalidated_tool_passes_raw_arguments_through() {
        let binding = Tool::dynamic_unvalidated(
            "weather",
            "",
            json!({"type": "object", "required": ["city"]}),
            |args, _| async move { Ok(ToolOutput::value(args)) },
        )
        .try_into_binding()
        .unwrap();

        let args = json!({});
        let result = execute(resolve(binding, args.clone())).await.unwrap();
        assert_eq!(result.outcome, ToolOutcome::Success { value: args });
    }

    #[test]
    fn invalid_tool_name_defers_typed_error_without_panicking() {
        let tool = Tool::typed("", "bad", |_args: WeatherArgs| async move {
            Ok::<_, std::convert::Infallible>(json!({}))
        })
        .read_only();
        let err = tool
            .try_into_binding()
            .expect_err("empty name returns error");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn tool_revision_changes_the_fingerprint_and_rejects_frozen_calls() {
        let first = weather_factory()
            .needs_approval()
            .with_revision("state-v1")
            .try_into_binding()
            .unwrap();
        let second = weather_factory()
            .needs_approval()
            .with_revision("state-v2")
            .try_into_binding()
            .unwrap();
        assert_eq!(second.approval_policy(), ApprovalPolicy::Required);
        assert_eq!(second.effect(), ToolEffect::ReadOnly);
        let request = resolve(first, json!({"city": "Tokyo"}));
        assert_ne!(request.binding_identity(), second.identity());
        let replacement = ToolSet::from_bindings([second]).unwrap();
        let error = replacement
            .resolve_frozen(request.call().clone(), request.binding_identity())
            .unwrap_err();
        assert!(matches!(
            error,
            ToolExecutionError::BindingIdentityMismatch { .. }
        ));
        let error = weather_factory()
            .with_revision("")
            .try_into_binding()
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
}
