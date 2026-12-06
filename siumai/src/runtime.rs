//! High-level execution runtime, agents, structured outputs, and typed tools.

pub use siumai_runtime::{
    Agent, AgentBuilder, AgentConfigError, ArrayElementExtractor, BatchOptions, BudgetError,
    BudgetKind, Conversation, ConversationError, DecideCall, DecideChoice, DecideResult,
    DeferredTool, DeferredToolSet, FinishEvent, GenerateTextCall, GenerateTextResult, IntoTool,
    LazyModel, ModelSource, ModelTarget, OnFinishFn, OnStepFinishFn, Output, OutputDescriptor,
    OutputDescriptorError, OutputMode, OutputSchemaValidator, PrepareStepContext, PrepareStepFn,
    PrepareStepResult, PreparedWireSchema, RepairPolicy, RunBudget, RunBudgetBuilder, RunEvent,
    RunReport, RunStopReason, RunStream, RunTerminal, RunTimeoutKind, RunTimeouts, Runtime,
    RuntimeBuilder, RuntimeConfigError, SchemaDialect, SchemaDialectError, SchemaValidationError,
    SmoothChunking, SmoothStreamOptions, StepModelContext, StepModelSelector, StepOptions,
    StepRecord, StepSummary, StopWhen, StreamPart, StreamText, StreamTextCall,
    StructuredOutputAttemptKind, StructuredOutputError, StructuredOutputFailureKind,
    StructuredOutputRepair, StructuredOutputResult, StructuredOutputRunError,
    StructuredOutputRunResult, StructuredOutputRunner, SuspensionReason, Tool, ToolContext,
    ToolLoop, ToolOutcomeAction, ToolOutcomePolicy, ToolOutput, ToolSearchOptions, batch_map,
    batch_map_bounded, decide, decide_bool, generate_object, generate_text, repair_partial_json,
    schema_for, smooth_text_stream, stream_object, stream_text, tool,
};

#[cfg(feature = "json-schema")]
pub use siumai_runtime::decide_typed;

#[cfg(feature = "json-schema")]
pub mod json_schema {
    pub use siumai_runtime::{
        JsonSchemaCompilationError, JsonSchemaError, JsonSchemaValidationError,
        JsonSchemaValidator, JsonSchemaViolation, validate_json,
    };
}
