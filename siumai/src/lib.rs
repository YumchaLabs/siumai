//! Ergonomic, provider-faithful AI SDK and agent runtime for Rust.
//!
//! Siumai offers three complementary entry paths sharing one type-safe core:
//!
//! 1. **Zero-ceremony selectors**: `generate_text(openai("gpt-6.2-sol")).prompt("...").await?`
//!    (reads env once into a process-shared provider pool).
//! 2. **Typed provider hub**: `Siumai::builder().openai_from_env()?` /
//!    `Siumai::builder().ollama().build()?` / `Siumai::builder().openai_compatible(name, url)?.build()?`.
//! 3. **Direct provider crates & Registry**: full access to native resources, custom
//!    transports, and immutable multi-provider routing.

#![doc = include_str!("../README.md")]
#![deny(unsafe_code)]

mod call;
pub mod catalog;
pub mod embedding;
pub mod image;
pub mod image_edit;
pub mod language;
pub mod prelude;
pub mod providers;
#[cfg(feature = "registry")]
pub mod registry;
pub mod rerank;
#[cfg(feature = "runtime")]
pub mod runtime;
pub mod selectors;
mod siumai;
pub mod speech;
pub mod transcription;
#[cfg(feature = "transport")]
pub mod transport;
pub mod video;

#[cfg(feature = "mcp")]
pub use siumai_mcp as mcp;
#[cfg(any(
    feature = "server",
    feature = "server-ui",
    feature = "server-openai",
    feature = "server-openai-responses",
    feature = "server-anthropic",
    feature = "server-gemini",
))]
pub use siumai_server as server;

/// Internal re-exports consumed by `#[siumai::tool]` macro expansion.
#[doc(hidden)]
#[cfg(feature = "runtime")]
pub mod __private {
    pub use siumai_runtime;
    pub use siumai_runtime::__private::{IntoToolResult, ToolReturn, schemars, serde, serde_json};
}

pub use self::catalog::{
    ListModelsCall, ListModelsPageCall, ProbeConnectionCall, list_models, list_models_page,
    probe_connection,
};
pub use self::embedding::{
    EmbedManyCall, EmbedResult, EmbedTextCall, EmbeddingModelSource, embed_many, embed_text,
};
pub use self::image::{GenerateImageCall, ImageModelSource, generate_image};
pub use self::image_edit::{EditImageCall, ImageEditModelSource, edit_image};
pub use self::rerank::{RerankDocumentsCall, RerankModelSource, fluent::rerank};
pub use self::selectors::{
    EmbeddingSelector, ImageEditSelector, ImageSelector, ModelSelector, RerankSelector,
    SpeechSelector, TranscriptionSelector, VideoSelector,
};
pub use self::siumai::{Siumai, SiumaiBuilder, SiumaiProviderBuilder};
pub use self::speech::{GenerateSpeechCall, SpeechModelSource, generate_speech};
pub use self::transcription::{TranscribeCall, TranscriptionModelSource, fluent::transcribe};
pub use self::video::{
    GenerateVideoCall, SubmitVideoCall, VideoModelSource, VideoStatusCall, WaitVideoCall,
    generate_video, start_video, video_status, wait_for_video,
};

// Vendor modules share their names with lazy language selectors.
#[cfg(feature = "deepgram")]
pub use self::providers::deepgram;
#[cfg(feature = "elevenlabs")]
pub use self::providers::elevenlabs;
#[cfg(feature = "alibaba")]
pub use self::{providers::alibaba, selectors::alibaba};
#[cfg(feature = "anthropic")]
pub use self::{providers::anthropic, selectors::anthropic};
#[cfg(feature = "aws-bedrock")]
pub use self::{providers::aws_bedrock as bedrock, selectors::bedrock};
#[cfg(feature = "azure-openai")]
pub use self::{providers::azure_openai, selectors::azure_openai};
#[cfg(feature = "cerebras")]
pub use self::{providers::cerebras, selectors::cerebras};
#[cfg(feature = "cohere")]
pub use self::{providers::cohere, selectors::cohere};
#[cfg(feature = "deepinfra")]
pub use self::{providers::deepinfra, selectors::deepinfra};
#[cfg(feature = "deepseek")]
pub use self::{providers::deepseek, selectors::deepseek};
#[cfg(feature = "fireworks")]
pub use self::{providers::fireworks, selectors::fireworks};
#[cfg(feature = "google")]
pub use self::{providers::google as gemini, selectors::gemini};
#[cfg(feature = "google")]
pub use self::{providers::google, selectors::google};
#[cfg(feature = "google-vertex-gemini")]
pub use self::{providers::google_vertex_gemini as vertex_gemini, selectors::vertex_gemini};
#[cfg(feature = "groq")]
pub use self::{providers::groq, selectors::groq};
#[cfg(feature = "lmstudio")]
pub use self::{providers::lmstudio, selectors::lmstudio};
#[cfg(feature = "minimax")]
pub use self::{providers::minimax, selectors::minimax};
#[cfg(feature = "mistral")]
pub use self::{providers::mistral, selectors::mistral};
#[cfg(feature = "moonshotai")]
pub use self::{providers::moonshotai, selectors::moonshotai};
#[cfg(feature = "nvidia")]
pub use self::{providers::nvidia, selectors::nvidia};
#[cfg(feature = "ollama")]
pub use self::{providers::ollama, selectors::ollama};
#[cfg(feature = "openai")]
pub use self::{providers::openai, selectors::openai};
#[cfg(feature = "openrouter")]
pub use self::{providers::openrouter, selectors::openrouter};
#[cfg(feature = "perplexity")]
pub use self::{providers::perplexity, selectors::perplexity};
#[cfg(feature = "siliconflow")]
pub use self::{providers::siliconflow, selectors::siliconflow};
#[cfg(feature = "together")]
pub use self::{providers::together, selectors::together};
#[cfg(feature = "vllm")]
pub use self::{providers::vllm, selectors::vllm};
#[cfg(feature = "volcengine")]
pub use self::{providers::volcengine, selectors::volcengine};
#[cfg(feature = "xai")]
pub use self::{providers::xai, selectors::xai};

// Re-export high-level runtime primitives & `#[tool]` macro directly at crate root.
#[cfg(feature = "json-schema")]
pub use self::runtime::decide_typed;
#[cfg(feature = "runtime")]
pub use self::runtime::{
    AddToolInputExamplesMiddleware, Agent, AgentBuilder, ApprovalContinuation, ApprovalSuspension,
    BatchOptions, BudgetError, Conversation, ConversationError, DecideCall, DecideChoice,
    DecideResult, DeferredTool, DeferredToolSet, FinishEvent, GenerateTextCall, IntoTool,
    InvalidArgumentsPolicy, LazyModel, ModelSource, Output, OutputMode, PrepareStepContext,
    PrepareStepResult, RepairPolicy, RepairTextFn, RepairToolCallFn, ResumedStepProgress,
    RunBudget, RunBudgetBuilder, RunEvent, RunOutcome, RunResult, RunStopReason, RunStopReport,
    RunStream, RunTimeouts, SmoothChunking, SmoothStreamOptions, StepOptions, StepRecord,
    StepResetReason, StepSummary, StepUsageSummary, StopWhen, StreamTextCall, Tool,
    ToolCallRepairContext, ToolCallRepairFailureKind, ToolContext, ToolError, ToolOutput,
    ToolSearchOptions, UsageCoverage, batch_map, batch_map_bounded, decide, decide_bool,
    generate_object, generate_text, smooth_text_stream, stream_object, stream_text,
    strip_markdown_code_fences,
};
#[cfg(feature = "macros")]
pub use siumai_macros::tool;

// Re-export middleware system and offline testing harness directly at crate root.
pub use siumai_core::fallback::{
    self, FallbackConfigError, FallbackEvent, FallbackLanguageModel, FallbackLanguageModelBuilder,
    FallbackObserver, FallbackPolicy, MAX_FALLBACK_CANDIDATES,
};
pub use siumai_core::middleware::{
    self, CacheMiddleware, DefaultSettingsMiddleware, EmbeddingModelMiddleware,
    ExtractJsonMiddleware, ExtractReasoningMiddleware, GuardrailDecision, GuardrailMiddleware,
    GuardrailMiddlewareBuilder, ImageModelMiddleware, InMemoryResponseCache,
    LanguageModelMiddleware, NextEmbed, NextGenerate, NextGenerateImage, NextStream, ResponseCache,
    SimulateStreamingMiddleware, TelemetryEvent, TelemetryMiddleware, TracingMiddleware,
    WrappedEmbeddingModel, WrappedImageModel, WrappedLanguageModel, wrap_embedding_model,
    wrap_image_model, wrap_language_model, wrap_shared_embedding_model, wrap_shared_image_model,
    wrap_shared_language_model,
};
pub use siumai_core::testing;

pub use siumai_core as core;
pub use siumai_core::{
    AssistantHistoryOmission, AssistantHistoryOmissionKind, AssistantHistoryProjection,
    AudioChunkStream, CallOptions, CallOptionsError, Cancellation, Citation, CollectedSpeechStream,
    ConnectionProbe, ContentPart, DEFAULT_MODEL_LIST_MAX_CURSOR_BYTES,
    DEFAULT_MODEL_LIST_MAX_MODELS, DEFAULT_MODEL_LIST_MAX_PAGES, EmbeddingLimits, EmbeddingModel,
    EmbeddingModelProvider, EmbeddingRequest, EmbeddingResponse, Error, ErrorKind,
    GenerationConfig, GenerationConfigError, ImageArtifact, ImageEditInput, ImageEditMask,
    ImageEditModel, ImageEditModelProvider, ImageEditRequest, ImageLimits, ImageModel,
    ImageModelProvider, ImageRequest, ImageResponse, ImageSize, InvalidId, InvalidToolCall,
    InvalidToolInput, InvalidToolSpec, LanguageCompletionReason, LanguageIncompleteReason,
    LanguageInput, LanguageModel, LanguageModelProvider, LanguageRequest, LanguageRequestError,
    LanguageResponse, LanguageResponseError, LanguageStream, LanguageStreamEvent,
    LanguageTermination, MAX_CALL_HEADERS, MAX_MODEL_LIST_PAGE_LIMIT, MAX_TOOL_ALLOWED_CALLERS,
    MAX_TOOL_INPUT_EXAMPLES, MAX_TOOL_INPUT_EXAMPLES_BYTES, MaskSemantics, MediaData, MediaPart,
    Message, MessagePart, MessageRole, MessageValidationError, Model, ModelDescriptor, ModelFamily,
    ModelId, ModelListLimits, ModelListPage, ModelListRequest, ModelLookupError,
    OpaqueProviderItem, PartialLanguageOutput, PartialLanguageOutputBudget,
    PartialLanguageOutputError, PartialLanguageOutputPart, PartialStructuredOutput, Provider,
    ProviderId, ProviderOptionError, ProviderOptions, ProviderProvenanceError, ReasoningEffort,
    RemoteModelCatalog, RemoteModelInfo, ReplayAudience, ReplayDomain, ReplayDomainId,
    RerankCandidate, RerankLimits, RerankModel, RerankModelProvider, RerankRequest, RerankResponse,
    RerankResult, ResponseDiagnostics, ResponseMetadata, RetryIntent, SpeechLimits, SpeechModel,
    SpeechModelProvider, SpeechRequest, SpeechResponse, SpeechStream, SpeechStreamCompletion,
    SpeechStreamEvent, SpeechStreamTerminal, StreamTerminal, StreamingSpeechModel,
    StreamingSpeechModelProvider, StreamingTranscriptionModel, StreamingTranscriptionModelProvider,
    StreamingTranscriptionRequest, StructuredOutputSpec, ToolCall, ToolCallParts, ToolChoice,
    ToolInput, ToolOutcome, ToolResult, ToolResultPart, ToolSpec, ToolSpecParts, TranscriptSegment,
    TranscriptionLimits, TranscriptionModel, TranscriptionModelProvider, TranscriptionRequest,
    TranscriptionResponse, TranscriptionStream, TranscriptionStreamCompletion,
    TranscriptionStreamEvent, TranscriptionStreamTerminal, TypedProviderOptions, Usage,
    UsageUpdate, UsageUpdateKind, UsageValue, VideoArtifact, VideoJobId, VideoJobState,
    VideoJobStatus, VideoModel, VideoModelProvider, VideoPollOptions, VideoRequest, Warning,
    WarningKind, cosine_similarity,
};
