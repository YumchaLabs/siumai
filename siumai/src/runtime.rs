//! High-level execution runtime, agents, structured outputs, and typed tools.

pub use siumai_runtime::{
    Agent, AgentBuilder, AgentConfigError, ArrayElementExtractor, BudgetError, BudgetKind,
    GenerateTextCall, GenerateTextResult, IntoTool, LazyModel, ModelSource, ModelTarget,
    OnStepFinishFn, Output, OutputDescriptor, OutputDescriptorError, OutputMode,
    OutputSchemaValidator, PrepareStepContext, PrepareStepFn, PrepareStepResult,
    PreparedWireSchema, RepairPolicy, RunBudget, RunBudgetBuilder, RunEvent, RunReport,
    RunStopReason, RunStream, RunTerminal, RunTimeoutKind, RunTimeouts, Runtime, RuntimeBuilder,
    RuntimeConfigError, SchemaDialect, SchemaDialectError, SchemaValidationError, StepModelContext,
    StepModelSelector, StepOptions, StepRecord, StepSummary, StopWhen, StreamPart, StreamText,
    StreamTextCall, StructuredOutputAttemptKind, StructuredOutputError,
    StructuredOutputFailureKind, StructuredOutputRepair, StructuredOutputResult,
    StructuredOutputRunError, StructuredOutputRunResult, StructuredOutputRunner, SuspensionReason,
    Tool, ToolContext, ToolLoop, ToolOutcomeAction, ToolOutcomePolicy, ToolOutput, generate_object,
    generate_text, repair_partial_json, schema_for, stream_object, stream_text, tool,
};

#[cfg(feature = "json-schema")]
pub mod json_schema {
    pub use siumai_runtime::{
        JsonSchemaCompilationError, JsonSchemaError, JsonSchemaValidationError,
        JsonSchemaValidator, JsonSchemaViolation, validate_json,
    };
}
