//! Ergonomic typed local tool definitions backed by [`crate::tool::ToolBinding`].
//!
//! [`Tool`] wraps [`ToolBinding`] with automatic JSON Schema generation via `schemars`,
//! typed argument deserialization, sensible quickstart defaults (`ApprovalPolicy::NotRequired`,
//! `ToolEffect::SideEffecting`, `ToolConcurrency::Sequential`), and zero-panic validation.

use std::fmt;
use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::Arc;

use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use siumai_core::{Error, ErrorKind, ToolOutcome, ToolSpec};

use crate::schema_dialect::schema_for;
use crate::tool::{
    ApprovalPolicy, EffectCertainty, RecoveryPolicy, ToolArgumentError, ToolBinding,
    ToolConcurrency, ToolEffect, ToolExecutionAttempt, ToolExecutionError, ToolExecutionRequest,
};

#[cfg(feature = "json-schema")]
use crate::JsonSchemaValidator;

const DEFAULT_PARALLEL_TOOL_CONCURRENCY: NonZeroUsize = NonZeroUsize::new(8).unwrap();

/// Runtime metadata passed to tools that opt into [`Tool::typed_with_context`] or [`Tool::dynamic`].
#[derive(Debug, Clone)]
pub struct ToolContext {
    call_id: String,
    tool_name: String,
    attempt: ToolExecutionAttempt,
    idempotency_key: Option<String>,
}

impl ToolContext {
    pub(crate) fn from_request(request: &ToolExecutionRequest) -> Self {
        Self {
            call_id: request.call().id().to_string(),
            tool_name: request.call().name().to_string(),
            attempt: request.attempt(),
            idempotency_key: request
                .idempotency_key()
                .map(|key| key.as_str().to_string()),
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
        self.idempotency_key.as_deref()
    }
}

/// Output returned by dynamic tool handlers.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolOutput {
    /// Structured JSON payload returned as a successful tool outcome.
    Value(Value),
    /// Plain text payload returned as a successful tool outcome.
    Text(String),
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

    /// Construct a recoverable error outcome that the model can observe and retry around.
    pub fn recoverable_error(message: impl Into<String>) -> Self {
        Self::RecoverableError(message.into())
    }

    pub(crate) fn into_outcome(self) -> ToolOutcome {
        match self {
            Self::Value(value) => ToolOutcome::Success { value },
            Self::Text(text) => ToolOutcome::Success {
                value: Value::String(text),
            },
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
    kind: ErrorKind,
    summary: &'static str,
    detail: Arc<str>,
}

impl ToolConfigFailure {
    fn invalid(summary: &'static str, detail: impl fmt::Display) -> Self {
        Self {
            kind: ErrorKind::InvalidInput,
            summary,
            detail: Arc::from(detail.to_string()),
        }
    }

    fn into_error(self) -> Error {
        Error::new(self.kind, self.summary).with_source(std::io::Error::other(self.detail.as_ref()))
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
    /// Wrap an existing low-level [`ToolBinding`].
    pub fn from_binding(binding: ToolBinding) -> Self {
        Self { inner: Ok(binding) }
    }

    /// Define a strongly-typed async tool whose JSON Schema is derived from `Args`.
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
        Out: Serialize + Send + 'static,
        E: fmt::Display + Send + 'static,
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
    pub fn typed_with_context<Args, Out, E, F, Fut>(
        name: impl Into<String>,
        description: impl Into<String>,
        handler: F,
    ) -> Self
    where
        Args: DeserializeOwned + JsonSchema + Send + 'static,
        Out: Serialize + Send + 'static,
        E: fmt::Display + Send + 'static,
        F: Fn(Args, ToolContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Out, E>> + Send + 'static,
    {
        let schema = schema_for::<Args>();
        let description = description.into();
        let description = (!description.trim().is_empty()).then_some(description);
        let spec = match ToolSpec::new(name, description, schema.clone()) {
            Ok(spec) => spec,
            Err(error) => {
                return Self {
                    inner: Err(ToolConfigFailure::invalid("invalid tool definition", error)),
                };
            }
        };

        #[cfg(feature = "json-schema")]
        let compiled_validator = match JsonSchemaValidator::new(&schema) {
            Ok(v) => Some(Arc::new(v)),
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
            if let Some(validator) = &compiled_validator {
                validator
                    .validate(arguments)
                    .map_err(|err| ToolArgumentError::new(err.to_string()))?;
            }
            serde_json::from_value::<Args>(arguments.clone())
                .map(|_| ())
                .map_err(|err| ToolArgumentError::new(format!("invalid tool arguments: {err}")))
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
                match handler(args, ctx).await {
                    Ok(output) => {
                        let json_value = serde_json::to_value(output).map_err(|err| {
                            ToolExecutionError::executor_failed(
                                tool_name,
                                format!("failed to serialize tool output: {err}"),
                                false,
                                EffectCertainty::Indeterminate,
                            )
                        })?;
                        Ok(ToolOutcome::Success { value: json_value })
                    }
                    Err(err) => Ok(ToolOutcome::ExecutionFailed {
                        message: err.to_string(),
                        retryable: false,
                        details: None,
                    }),
                }
            }
        };

        let binding = ToolBinding::from_fn(spec, "v1", validator, executor)
            .map(|binding| binding.with_approval_policy(ApprovalPolicy::NotRequired))
            .map_err(|err| ToolConfigFailure::invalid("invalid tool binding", err));

        Self { inner: binding }
    }

    /// Define a dynamic tool accepting raw JSON arguments and a caller-provided JSON Schema.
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
        let description = description.into();
        let description = (!description.trim().is_empty()).then_some(description);
        let spec = match ToolSpec::new(name, description, input_schema.clone()) {
            Ok(spec) => spec,
            Err(error) => {
                return Self {
                    inner: Err(ToolConfigFailure::invalid("invalid tool definition", error)),
                };
            }
        };

        #[cfg(feature = "json-schema")]
        let compiled_validator = match JsonSchemaValidator::new(&input_schema) {
            Ok(v) => Some(Arc::new(v)),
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
            if let Some(validator) = &compiled_validator {
                validator
                    .validate(arguments)
                    .map_err(|err| ToolArgumentError::new(err.to_string()))?;
            }
            let _ = arguments;
            Ok(())
        };

        let handler = Arc::new(handler);
        let executor = move |request: ToolExecutionRequest| {
            let handler = Arc::clone(&handler);
            async move {
                let ctx = ToolContext::from_request(&request);
                let output = handler(request.arguments().clone(), ctx).await?;
                Ok(output.into_outcome())
            }
        };

        let binding = ToolBinding::from_fn(spec, "v1", validator, executor)
            .map(|binding| binding.with_approval_policy(ApprovalPolicy::NotRequired))
            .map_err(|err| ToolConfigFailure::invalid("invalid tool binding", err));

        Self { inner: binding }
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

    /// Explicitly opt out of interactive host approval for this tool.
    pub fn no_approval(mut self) -> Self {
        if let Ok(binding) = self.inner {
            self.inner = Ok(binding.with_approval_policy(ApprovalPolicy::NotRequired));
        }
        self
    }

    /// Configure the recovery policy on the underlying binding.
    pub fn with_recovery_policy(mut self, policy: RecoveryPolicy) -> Self {
        if let Ok(binding) = self.inner {
            self.inner = Ok(binding.with_recovery_policy(policy));
        }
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
/// either `.tool(get_weather)` or `.tool(get_weather())`.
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
    use serde_json::json;
    use siumai_core::ToolCall;

    use super::*;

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
        let result = req.execute().await.expect("tool executes");
        assert!(matches!(result.outcome, ToolOutcome::Success { .. }));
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
}
