//! Provider-neutral high-level execution runtime for Siumai language models.
//!
//! Offers both ergonomic high-level entry points ([`generate_text`], [`stream_text`],
//! [`generate_object`], [`stream_object`], [`Agent`], [`Tool`], [`Output`]), stateful
//! [`Conversation`] history, [`decide`] for routing, [`batch_map`] for bounded concurrency,
//! and lower-level primitives ([`Runtime`], [`ToolLoop`], [`OutputDescriptor`]).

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
mod history;
mod options;
mod output;
mod provider_deferred;
mod run;
mod selection;
mod single_step;
mod smooth_stream;
mod structured_run;
mod tool_loop;
mod usage;

pub use agent::{Agent, AgentBuilder, AgentConfigError};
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
pub use options::{ModelTarget, Runtime, RuntimeBuilder, RuntimeConfigError, StepOptions};
pub use output::{
    OutputDescriptor, OutputDescriptorError, OutputSchemaValidator, RepairPolicy,
    SchemaValidationError, StructuredOutputAttemptKind, StructuredOutputError,
    StructuredOutputFailureKind, StructuredOutputRepair, StructuredOutputResult,
};
pub use partial_json::{
    ArrayElementExtractor, DEFAULT_MAX_PARTIAL_JSON_BYTES, repair_partial_json,
    repair_partial_json_with_limit,
};
pub use provider_deferred::ProviderDeferredObservation;
pub use run::{
    IndeterminateEffect, ModelTransitionOutcome, ModelTransitionRecord, RunEvent, RunReport,
    RunStopReason, RunStream, RunTerminal, RunTimeoutKind, StepRecord, SuspensionReason,
};
pub use schema_dialect::{PreparedWireSchema, SchemaDialect, SchemaDialectError, schema_for};
pub use sdk::{
    FinishEvent, GenerateTextCall, GenerateTextResult, LazyModel, ModelSource, OnFinishFn,
    OnStepFinishFn, Output, OutputMode, PrepareStepContext, PrepareStepFn, PrepareStepResult,
    StepSummary, StopWhen, StreamPart, StreamText, StreamTextCall, generate_object, generate_text,
    stream_object, stream_text,
};
pub use selection::{StepModelContext, StepModelSelector};
pub use smooth_stream::{SmoothChunking, SmoothStreamOptions, smooth_text_stream};
pub use structured_run::{
    StructuredOutputRunError, StructuredOutputRunResult, StructuredOutputRunner,
};
pub use tool::{DeferredTool, DeferredToolSet, ToolSearchOptions};
pub use tool_loop::{ToolLoop, ToolOutcomeAction, ToolOutcomePolicy};
pub use typed_tool::{IntoTool, Tool, ToolContext, ToolOutput};
