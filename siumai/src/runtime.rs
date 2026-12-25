//! High-level execution runtime, agents, structured outputs, and typed tools.

pub use siumai_runtime::{
    AddToolInputExamplesMiddleware, Agent, AgentBuilder, ApprovalContinuation, ApprovalSuspension,
    ArrayElementExtractor, BatchOptions, BudgetError, BudgetKind, BudgetLedger, Conversation,
    ConversationError, DecideCall, DecideChoice, DecideResult, DeferredTool, DeferredToolSet,
    FinishEvent, GenerateTextCall, IndeterminateEffect, IntoTool, InvalidArgumentsPolicy,
    LazyModel, ModelSource, ModelTransitionOutcome, ModelTransitionRecord, OnFinishFn, OnStartFn,
    OnStepFinishFn, OnStepStartFn, OnToolEndFn, OnToolStartFn, Output, OutputMode,
    OutputSchemaValidator, PrepareStepContext, PrepareStepFn, PrepareStepResult,
    PreparedWireSchema, RepairPolicy, RepairTextFn, RepairToolCallFn, ResumedStepProgress,
    RunBudget, RunBudgetBuilder, RunCall, RunEvent, RunOutcome, RunReport, RunResult,
    RunStartEvent, RunStatus, RunStopReason, RunStopReport, RunStream, RunTimeoutKind, RunTimeouts,
    SchemaValidationError, SmoothChunking, SmoothStreamOptions, StepOptions, StepRecord,
    StepResetReason, StepStartEvent, StepSummary, StepUsageSummary, StopWhen, StreamTextCall,
    StructuredOutputAttemptKind, StructuredOutputError, StructuredOutputFailureKind,
    StructuredOutputRepair, Tool, ToolCallRepairContext, ToolCallRepairFailureKind, ToolContext,
    ToolEndEvent, ToolError, ToolOutcomeAction, ToolOutcomePolicy, ToolOutput, ToolSearchOptions,
    ToolStartEvent, UsageCoverage, approval, batch_map, batch_map_bounded, decide, decide_bool,
    generate_object, generate_text, history, repair_partial_json, schema_for, smooth_text_stream,
    stream_object, stream_text, strip_markdown_code_fences, tool,
};

#[cfg(feature = "json-schema")]
pub use siumai_runtime::decide_typed;

/// Local JSON Schema compilation and validation utilities (`json-schema` feature).
#[cfg(feature = "json-schema")]
pub mod json_schema {
    pub use siumai_runtime::{
        JsonSchemaCompilationError, JsonSchemaError, JsonSchemaValidationError,
        JsonSchemaValidator, JsonSchemaViolation, validate_json,
    };
}
