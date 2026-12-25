//! Provider-neutral high-level execution runtime for Siumai language models.
//!
//! Build a reusable [`Agent`] or start a call with [`generate_text`], [`stream_text`],
//! [`generate_object`], or [`stream_object`]. All use the same run policies, [`RunOutcome`],
//! and typed [`Output`] contracts.
//!
//! ```
//! use siumai_core::testing::MockLanguageModel;
//! use siumai_runtime::{Agent, Conversation, RunOutcome};
//!
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let agent = Agent::builder(MockLanguageModel::new().with_text("Ready"))
//!     .instructions("Reply briefly")
//!     .max_steps(3)
//!     .build()?;
//! let mut stream = agent.stream("Are you ready?").await?;
//! while let Some(event) = stream.next_event().await {
//!     let _ = event?;
//! }
//! let outcome = stream.finish().await?;
//! if let RunOutcome::Completed(result) = &outcome {
//!     assert_eq!(result.text, "Ready");
//!     let mut conversation = Conversation::new();
//!     conversation.commit(&outcome)?;
//! }
//! # Ok(())
//! # }
//! ```

#![deny(unsafe_code)]

pub mod approval;
#[cfg(feature = "json-schema")]
pub mod json_schema;
pub mod partial_json;
pub mod schema_dialect;
pub mod sdk;
pub mod tool;
pub mod typed_tool;

/// Re-exports used internally by `siumai-macros` generated code.
#[doc(hidden)]
pub mod __private {
    use std::convert::Infallible;
    use std::marker::PhantomData;

    pub use schemars;
    pub use serde;
    pub use serde_json;
    // Used by macro integration tests to script model responses through the public runtime.
    pub use siumai_core;

    // A type witness lets generated code select an adapter while moving the output only once.
    pub struct ToolReturn<T>(PhantomData<fn() -> T>);

    impl<T> ToolReturn<T> {
        pub fn of(_: &T) -> Self {
            Self(PhantomData)
        }
    }

    pub trait IntoToolResult<T> {
        type Output;
        type Error;

        fn into_tool_result(self, output: T) -> Result<Self::Output, Self::Error>;
    }

    // Method lookup on &ToolReturn selects this implementation for Result, including aliases.
    impl<T, E> IntoToolResult<Result<T, E>> for &ToolReturn<Result<T, E>> {
        type Output = T;
        type Error = E;

        fn into_tool_result(self, output: Result<T, E>) -> Result<T, E> {
            output
        }
    }

    // For other types, lookup adds a reference and selects the infallible adapter.
    impl<T> IntoToolResult<T> for &&ToolReturn<T> {
        type Output = T;
        type Error = Infallible;

        fn into_tool_result(self, output: T) -> Result<T, Infallible> {
            Ok(output)
        }
    }
}

mod agent;
mod batch;
mod budget;
mod call;
mod conversation;
mod decide;
mod engine;
pub mod history;
mod middleware;
mod output;
mod provider_deferred;
mod run;
mod smooth_stream;
mod step_options;
mod usage;

pub use agent::{Agent, AgentBuilder};
pub use approval::{ApprovalContinuation, ApprovalSuspension};
pub use batch::{BatchOptions, batch_map, batch_map_bounded};
pub use budget::{BudgetError, BudgetKind, BudgetLedger, RunBudget, RunBudgetBuilder, RunTimeouts};
pub use conversation::{Conversation, ConversationError};
#[cfg(feature = "json-schema")]
pub use decide::decide_typed;
pub use decide::{DecideCall, DecideChoice, DecideResult, decide, decide_bool};
pub use history::{
    HistoryProjectionError, ProjectedHistory, ProjectionLocation, ProjectionLoss,
    ProjectionLossReason, ProjectionPolicy, ProjectionScope, ProjectionSeverity, project_history,
};
#[cfg(feature = "json-schema")]
pub use json_schema::{
    JsonSchemaCompilationError, JsonSchemaError, JsonSchemaValidationError, JsonSchemaValidator,
    JsonSchemaViolation, validate_json,
};
pub use middleware::AddToolInputExamplesMiddleware;
pub use output::{
    Output, OutputMode, OutputSchemaValidator, RepairPolicy, RepairTextFn, SchemaValidationError,
    StructuredOutputAttemptKind, StructuredOutputError, StructuredOutputFailureKind,
    StructuredOutputRepair, strip_markdown_code_fences,
};
pub use partial_json::{
    ArrayElementExtractor, DEFAULT_MAX_PARTIAL_JSON_BYTES, repair_partial_json,
    repair_partial_json_with_limit,
};
pub use provider_deferred::ProviderDeferredObservation;
pub use run::{
    IndeterminateEffect, ModelTransitionOutcome, ModelTransitionRecord, ResumedStepProgress,
    RunEvent, RunOutcome, RunReport, RunResult, RunStatus, RunStopReason, RunStopReport, RunStream,
    RunTimeoutKind, StepRecord, StepResetReason,
};
pub use schema_dialect::{PreparedWireSchema, SchemaDialectError, schema_for};
pub use sdk::{
    FinishEvent, GenerateTextCall, LazyModel, ModelSource, OnFinishFn, OnStartFn, OnStepFinishFn,
    OnStepStartFn, OnToolEndFn, OnToolStartFn, PrepareStepContext, PrepareStepFn,
    PrepareStepResult, RepairToolCallFn, RunCall, RunStartEvent, StepStartEvent, StepSummary,
    StopWhen, StreamTextCall, ToolCallRepairContext, ToolCallRepairFailureKind, ToolEndEvent,
    ToolStartEvent, generate_object, generate_text, stream_object, stream_text,
};
pub use siumai_core::ToolResultPart;
pub use smooth_stream::{SmoothChunking, SmoothStreamOptions, smooth_text_stream};
pub use step_options::StepOptions;
pub use tool::{
    DeferredTool, DeferredToolSet, InvalidArgumentsPolicy, ToolOutcomeAction, ToolOutcomePolicy,
    ToolSearchOptions,
};
pub use typed_tool::{IntoTool, Tool, ToolContext, ToolError, ToolOutput};
pub use usage::{StepUsageSummary, UsageCoverage};
