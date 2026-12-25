//! Explicit local tool bindings and execution contracts.
//!
//! Model-visible definitions and outcomes remain owned by `siumai-core`. This
//! module binds those portable values to trusted host executors without making
//! ordinary model calls capable of executing local code.

mod approval;
mod binding;
mod dispatch;
mod execution;
mod outcome;
mod search;

pub use approval::{
    ApprovalDecider, ApprovalDecision, ApprovalDecisionError, ApprovalDecisionFuture,
    ApprovalDenial, ApprovalPolicyFingerprint, ApprovalRequest, ExternalApprovalDecider,
};
pub use binding::{
    CatalogFingerprint, ToolBinding, ToolBindingConfigError, ToolSet, ToolSetBuildError,
    ToolSetBuilder, canonical_arguments_digest,
};
pub(crate) use binding::{prepare_visible_tool_catalog, validate_visible_tool_catalog};
pub(crate) use dispatch::{Delegation, ToolDispatch};
pub use execution::{
    ApprovalPolicy, EffectCertainty, IndeterminateDelegationError, RecoveryPolicy,
    ToolArgumentError, ToolArgumentValidator, ToolConcurrency, ToolEffect, ToolExecutionAttempt,
    ToolExecutionError, ToolExecutionFuture, ToolExecutionRequest, ToolExecutor,
    ToolIdempotencyKey, ToolIdempotencyKeyError, ToolIdempotencyKeyProvider,
    ToolOutputSerializationError,
};
pub(crate) use execution::{AuthorizedToolCall, ValidatedToolCall};
pub(crate) use outcome::tool_result_bytes;
pub use outcome::{InvalidArgumentsPolicy, ToolOutcomeAction, ToolOutcomePolicy};
pub use search::{DeferredTool, DeferredToolSet, ToolSearchOptions};
pub(crate) use search::{ToolSearchConfig, ToolVisibility};
