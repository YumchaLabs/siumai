use std::fmt;
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{
    Cancellation, ExecutionOwner, ToolBindingIdentity, ToolCall, ToolResult, ToolSpec,
};
use thiserror::Error;
use tokio::sync::mpsc::Sender;

use crate::call::CancelOnDrop;
use crate::{IndeterminateEffect, RunEvent};

use super::binding::ToolBinding;
use super::binding::canonical_arguments_digest;
use super::dispatch::{Delegation, ToolDispatch};

/// Whether a tool can change state outside the runtime.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ToolEffect {
    ReadOnly,
    #[default]
    SideEffecting,
}

/// Per-binding concurrency contract used by the step engine.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ToolConcurrency {
    #[default]
    Sequential,
    /// The host explicitly declares this binding safe for concurrent calls.
    SafeParallel { max_in_flight: NonZeroUsize },
}

/// Whether a local call needs host approval before dispatch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ApprovalPolicy {
    NotRequired,
    #[default]
    Required,
}

/// What is known about an external effect when execution does not complete normally.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum EffectCertainty {
    #[default]
    NotDispatched,
    KnownNotApplied,
    Applied,
    Indeterminate,
}

/// Binding-owned recovery contract for an interrupted execution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum RecoveryPolicy {
    #[default]
    NeverReplay,
    RetryWhenKnownNotApplied,
    /// Indeterminate recovery additionally requires a stable idempotency key.
    ReplayWithStableIdempotencyKey,
}

impl RecoveryPolicy {
    /// Return whether the runtime may retry under the supplied evidence.
    ///
    /// `Applied` is never retried. An indeterminate execution is retried only
    /// when the binding selected the idempotent policy and the engine has a
    /// stable key bound to the frozen request.
    pub fn permits_retry(
        self,
        certainty: EffectCertainty,
        has_stable_idempotency_key: bool,
    ) -> bool {
        match (self, certainty) {
            (_, EffectCertainty::Applied) => false,
            (Self::NeverReplay, _) => false,
            (
                Self::RetryWhenKnownNotApplied | Self::ReplayWithStableIdempotencyKey,
                EffectCertainty::NotDispatched | EffectCertainty::KnownNotApplied,
            ) => true,
            (Self::ReplayWithStableIdempotencyKey, EffectCertainty::Indeterminate) => {
                has_stable_idempotency_key
            }
            _ => false,
        }
    }
}

/// Stable binding-owned key reused for every attempt of one logical tool call.
///
/// The runtime freezes this value before approval or dispatch. Executors can
/// forward it to an external service that provides idempotent request keys.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ToolIdempotencyKey(String);

impl ToolIdempotencyKey {
    pub fn new(value: impl Into<String>) -> Result<Self, ToolIdempotencyKeyError> {
        let value = value.into();
        if value.is_empty() {
            return Err(ToolIdempotencyKeyError::Empty);
        }
        if value.len() > 512 {
            return Err(ToolIdempotencyKeyError::TooLong {
                actual: value.len(),
                maximum: 512,
            });
        }
        if value.chars().any(char::is_control) {
            return Err(ToolIdempotencyKeyError::ControlCharacter);
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for ToolIdempotencyKey {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("ToolIdempotencyKey")
            .field(&"<redacted>")
            .finish()
    }
}

/// Invalid stable idempotency key returned by a trusted binding.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ToolIdempotencyKeyError {
    #[error("tool idempotency key must not be empty")]
    Empty,
    #[error("tool idempotency key is {actual} bytes; maximum is {maximum}")]
    TooLong { actual: usize, maximum: usize },
    #[error("tool idempotency key must not contain control characters")]
    ControlCharacter,
}

/// Binding-owned synchronous seam for deriving a stable logical-call key.
///
/// Implementations must return the same key whenever the same frozen call is
/// restored. Changes to the derivation contract require a binding revision
/// change so snapshots and approvals receive a new binding fingerprint.
pub trait ToolIdempotencyKeyProvider: Send + Sync + 'static {
    fn stable_key(&self, call: &ToolCall) -> Result<ToolIdempotencyKey, ToolIdempotencyKeyError>;
}

/// One-based attempt number frozen into the executor request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ToolExecutionAttempt(u32);

impl ToolExecutionAttempt {
    pub const INITIAL: Self = Self(1);

    pub fn get(self) -> u32 {
        self.0
    }
}

/// A rejected tool argument payload.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct ToolArgumentError {
    message: String,
}

impl ToolArgumentError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

/// Always-on validation seam for untrusted model arguments.
pub trait ToolArgumentValidator: Send + Sync + 'static {
    fn validate(&self, arguments: &Value) -> Result<(), ToolArgumentError>;
}

/// Boxed future returned by an object-safe [`ToolExecutor`].
pub type ToolExecutionFuture<'a> =
    Pin<Box<dyn Future<Output = Result<siumai_core::ToolOutcome, ToolExecutionError>> + Send + 'a>>;

/// Trusted host implementation for one local tool binding.
pub trait ToolExecutor: Send + Sync + 'static {
    fn execute<'a>(&'a self, request: &'a ToolExecutionRequest) -> ToolExecutionFuture<'a>;
}

/// A frozen local call bound to the exact executor selected by its [`ToolSet`](super::ToolSet).
///
/// The call, binding, recovery contract, stable idempotency key, and attempt
/// are immutable after resolution. This public value deliberately has no
/// execution method: local code can run only after the runtime constructs a
/// single-use authorization permit.
///
/// ```compile_fail
/// use siumai_runtime::tool::ToolExecutionRequest;
///
/// async fn bypass_approval(request: ToolExecutionRequest) {
///     let _ = request.execute().await;
/// }
/// ```
#[derive(Clone)]
pub struct ToolExecutionRequest {
    binding: ToolBinding,
    call: ToolCall,
    idempotency_key: Option<ToolIdempotencyKey>,
    recovery_policy: RecoveryPolicy,
    approval_policy: ApprovalPolicy,
    attempt: ToolExecutionAttempt,
    cancellation: Option<Cancellation>,
    delegation: Option<(Delegation, ToolDispatch)>,
    progress_sender: Option<Sender<RunEvent>>,
}

impl std::fmt::Debug for ToolExecutionRequest {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ToolExecutionRequest")
            .field("binding", &self.binding.identity())
            .field("call_id", &self.call.id())
            .field("tool", &self.call.name())
            .field("owner", &self.call.owner())
            .field("arguments", &"<redacted>")
            .field("has_idempotency_key", &self.idempotency_key.is_some())
            .field("recovery_policy", &self.recovery_policy)
            .field("attempt", &self.attempt)
            .finish()
    }
}

impl ToolExecutionRequest {
    pub(crate) fn local(binding: ToolBinding, call: ToolCall) -> Result<Self, ToolExecutionError> {
        debug_assert!(matches!(call.owner(), ExecutionOwner::Local));
        debug_assert_eq!(binding.name(), call.name());
        let idempotency_key = binding.stable_idempotency_key(&call).map_err(|source| {
            ToolExecutionError::InvalidIdempotencyKey {
                call_id: call.id().to_owned(),
                tool: call.name().to_owned(),
                message: source.to_string(),
            }
        })?;
        let recovery_policy = binding.recovery_policy();
        let approval_policy = binding.approval_policy();
        Ok(Self {
            binding,
            call,
            idempotency_key,
            recovery_policy,
            approval_policy,
            attempt: ToolExecutionAttempt::INITIAL,
            cancellation: None,
            delegation: None,
            progress_sender: None,
        })
    }

    pub fn call(&self) -> &ToolCall {
        &self.call
    }

    pub fn call_id(&self) -> &str {
        self.call.id()
    }

    pub fn name(&self) -> &str {
        self.call.name()
    }

    pub fn arguments(&self) -> &Value {
        self.call.arguments()
    }

    pub fn owner(&self) -> &ExecutionOwner {
        self.call.owner()
    }

    pub fn binding_identity(&self) -> &ToolBindingIdentity {
        self.binding.identity()
    }

    pub fn canonical_arguments_digest(&self) -> String {
        canonical_arguments_digest(self.arguments())
    }

    pub fn spec(&self) -> &ToolSpec {
        self.binding.spec()
    }

    pub fn effect(&self) -> ToolEffect {
        self.binding.effect()
    }

    pub fn concurrency(&self) -> ToolConcurrency {
        self.binding.concurrency()
    }

    /// Approval policy frozen after validation. Before validation, a binding with
    /// a predicate is conservatively treated as requiring approval.
    pub fn approval_policy(&self) -> ApprovalPolicy {
        self.approval_policy
    }

    pub fn recovery_policy(&self) -> RecoveryPolicy {
        self.recovery_policy
    }

    pub fn idempotency_key(&self) -> Option<&ToolIdempotencyKey> {
        self.idempotency_key.as_ref()
    }

    pub fn attempt(&self) -> ToolExecutionAttempt {
        self.attempt
    }

    pub(crate) fn cancellation(&self) -> Cancellation {
        self.cancellation.clone().unwrap_or_default()
    }

    pub(crate) fn delegation(&self) -> Option<&(Delegation, ToolDispatch)> {
        self.delegation.as_ref()
    }

    pub(crate) fn with_progress_sender(mut self, sender: Sender<RunEvent>) -> Self {
        self.progress_sender = Some(sender);
        self
    }

    pub(crate) fn progress_sender(&self) -> Option<&Sender<RunEvent>> {
        self.progress_sender.as_ref()
    }

    /// Return whether this exact frozen request may be retried under the
    /// supplied effect evidence.
    pub fn permits_retry(&self, certainty: EffectCertainty) -> bool {
        self.recovery_policy
            .permits_retry(certainty, self.idempotency_key.is_some())
    }

    /// Validate arguments before the engine records `Prepared` or requests approval.
    ///
    /// The request already owns the exact frozen binding, so a successful
    /// validation can be persisted together with its binding identity.
    pub fn validate(&self) -> Result<(), ToolExecutionError> {
        self.binding.validate(self.arguments()).map_err(|source| {
            ToolExecutionError::InvalidArguments {
                tool: self.name().to_string(),
                message: source.message,
            }
        })
    }

    /// Validate the frozen arguments and decide whether they require approval.
    pub(crate) fn into_validated(mut self) -> Result<ValidatedToolCall, ToolExecutionError> {
        self.validate()?;
        self.approval_policy = self.binding.approval_policy_for(self.arguments());
        Ok(ValidatedToolCall(self))
    }
}

/// A frozen call whose arguments passed batch validation.
pub(crate) struct ValidatedToolCall(ToolExecutionRequest);

impl ValidatedToolCall {
    pub(crate) fn request(&self) -> &ToolExecutionRequest {
        &self.0
    }

    pub(crate) fn into_request(self) -> ToolExecutionRequest {
        self.0
    }

    /// Authorize a binding that explicitly opted out of approval.
    pub(crate) fn authorize_not_required(
        self,
    ) -> Result<AuthorizedToolCall, ToolAuthorizationError> {
        if self.0.approval_policy() != ApprovalPolicy::NotRequired {
            return Err(ToolAuthorizationError::ApprovalRequired {
                call_id: self.0.call_id().to_owned(),
                tool: self.0.name().to_owned(),
            });
        }
        Ok(AuthorizedToolCall::new(
            self,
            AuthorizationEvidence::NotRequired,
        ))
    }

    /// Authorize a call through an explicit trusted host auto-approve policy.
    pub(crate) fn authorize_host_auto_approved(self) -> AuthorizedToolCall {
        AuthorizedToolCall::new(self, AuthorizationEvidence::HostAutoApproved)
    }
}

enum AuthorizationEvidence {
    NotRequired,
    HostAutoApproved,
}

impl std::fmt::Debug for AuthorizationEvidence {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::NotRequired => "NotRequired",
            Self::HostAutoApproved => "HostAutoApproved",
        })
    }
}

/// Single-use proof that the exact frozen request may be dispatched.
///
/// This type intentionally does not implement `Clone`. Construction and
/// dispatch remain crate-private so public callers cannot bypass runtime authorization.
pub(crate) struct AuthorizedToolCall {
    request: ToolExecutionRequest,
    evidence: AuthorizationEvidence,
}

impl std::fmt::Debug for AuthorizedToolCall {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AuthorizedToolCall")
            .field("request", &self.request)
            .field("evidence", &self.evidence)
            .finish()
    }
}

impl AuthorizedToolCall {
    fn new(call: ValidatedToolCall, evidence: AuthorizationEvidence) -> Self {
        Self {
            request: call.into_request(),
            evidence,
        }
    }

    pub(crate) fn request(&self) -> &ToolExecutionRequest {
        &self.request
    }

    pub(crate) fn with_progress_sender(mut self, sender: Sender<RunEvent>) -> Self {
        self.request = self.request.with_progress_sender(sender);
        self
    }

    /// Dispatch the validated, authorized call, retaining executor error certainty.
    pub(crate) async fn dispatch(
        self,
        parent_cancellation: &Cancellation,
        delegation: &Delegation,
        dispatch: &ToolDispatch,
    ) -> Result<ToolResult, ToolExecutionError> {
        let Self { mut request, .. } = self;
        let cancellation = CancelOnDrop(parent_cancellation.child());
        request.cancellation = Some(cancellation.0.clone());
        request.delegation = Some((delegation.clone(), dispatch.clone()));
        dispatch.started();
        let outcome = request.binding.execute(&request).await?;
        Ok(ToolResult {
            call_id: request.call_id().to_owned(),
            name: request.name().to_owned(),
            outcome,
        })
    }
}

/// Failure to authorize a frozen local tool call.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub(crate) enum ToolAuthorizationError {
    #[error("tool `{tool}` requires approval before dispatch")]
    ApprovalRequired { call_id: String, tool: String },
}

/// A serialization failure whose underlying diagnostic may contain private output.
#[derive(Clone, Error)]
#[error("tool output serialization failed")]
pub struct ToolOutputSerializationError(Arc<serde_json::Error>);

impl ToolOutputSerializationError {
    /// Explicitly inspect the original serializer error in trusted code.
    pub fn expose(&self) -> &serde_json::Error {
        &self.0
    }
}

impl fmt::Debug for ToolOutputSerializationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("ToolOutputSerializationError([REDACTED])")
    }
}

impl PartialEq for ToolOutputSerializationError {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for ToolOutputSerializationError {}

/// Host evidence and the original SDK error from a delegated tool interruption.
#[derive(Clone, Error)]
#[error("delegated agent reported an indeterminate tool effect")]
pub struct IndeterminateDelegationError {
    effect: IndeterminateEffect,
    #[source]
    cause: Arc<siumai_core::Error>,
}

impl IndeterminateDelegationError {
    pub fn effect(&self) -> &IndeterminateEffect {
        &self.effect
    }

    /// Inspect the original child error in trusted code.
    pub fn expose(&self) -> &siumai_core::Error {
        &self.cause
    }

    pub(crate) fn into_effect(self) -> IndeterminateEffect {
        self.effect
    }
}

impl fmt::Debug for IndeterminateDelegationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IndeterminateDelegationError")
            .finish_non_exhaustive()
    }
}

impl PartialEq for IndeterminateDelegationError {
    fn eq(&self, other: &Self) -> bool {
        self.effect == other.effect && Arc::ptr_eq(&self.cause, &other.cause)
    }
}

impl Eq for IndeterminateDelegationError {}

/// Failure to resolve, validate, or dispatch a local tool call.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ToolExecutionError {
    #[error("no local binding exists for tool `{tool}`")]
    UnknownLocalTool { call_id: String, tool: String },
    #[error("the frozen binding identity for tool `{tool}` no longer matches the trusted catalog")]
    BindingIdentityMismatch {
        call_id: String,
        tool: String,
        expected: Box<ToolBindingIdentity>,
        actual: Box<ToolBindingIdentity>,
    },
    #[error("invalid arguments for tool `{tool}`: {message}")]
    InvalidArguments { tool: String, message: String },
    #[error("tool `{tool}` produced an invalid stable idempotency key: {message}")]
    InvalidIdempotencyKey {
        call_id: String,
        tool: String,
        message: String,
    },
    #[error("tool `{tool}` executor failed: {message}")]
    ExecutorFailed {
        tool: String,
        message: String,
        retryable: bool,
        certainty: EffectCertainty,
    },
    /// An explicit host error that terminates the run.
    #[non_exhaustive]
    #[error("tool reported a fatal error")]
    Fatal {
        #[source]
        source: siumai_core::Error,
    },
    /// A delegated agent reported an interrupted side effect. The source is host evidence.
    #[non_exhaustive]
    #[error("delegated agent reported an indeterminate tool effect")]
    IndeterminateDelegation {
        #[source]
        source: IndeterminateDelegationError,
    },
    #[error("{0}")]
    OutputSerializationFailed(#[source] ToolOutputSerializationError),
}

impl ToolExecutionError {
    /// End the run with the original SDK error.
    pub fn fatal(source: siumai_core::Error) -> Self {
        Self::Fatal { source }
    }

    /// Extract the original SDK error if this failure terminates the run.
    pub fn into_fatal(self) -> Result<siumai_core::Error, Self> {
        match self {
            Self::Fatal { source } => Ok(source),
            other => Err(other),
        }
    }

    pub(crate) fn indeterminate_delegation(
        effect: IndeterminateEffect,
        cause: siumai_core::Error,
    ) -> Self {
        Self::IndeterminateDelegation {
            source: IndeterminateDelegationError {
                effect,
                cause: Arc::new(cause),
            },
        }
    }

    pub fn executor_failed(
        tool: impl Into<String>,
        message: impl Into<String>,
        retryable: bool,
        certainty: EffectCertainty,
    ) -> Self {
        Self::ExecutorFailed {
            tool: tool.into(),
            message: message.into(),
            retryable,
            certainty,
        }
    }

    pub(crate) fn output_serialization_failed(error: serde_json::Error) -> Self {
        Self::OutputSerializationFailed(ToolOutputSerializationError(Arc::new(error)))
    }

    /// Effect evidence available to the step engine after this failure.
    pub fn effect_certainty(&self) -> EffectCertainty {
        match self {
            Self::ExecutorFailed { certainty, .. } => *certainty,
            Self::Fatal { .. }
            | Self::IndeterminateDelegation { .. }
            | Self::OutputSerializationFailed(_) => EffectCertainty::Indeterminate,
            _ => EffectCertainty::NotDispatched,
        }
    }
}
