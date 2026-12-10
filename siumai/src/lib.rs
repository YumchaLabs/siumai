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
pub mod embedding;
pub mod image;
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

pub use self::embedding::{EmbedResult, EmbeddingModelSource, embed_many, embed_text};
pub use self::image::{GenerateImageCall, ImageModelSource, generate_image};
pub use self::rerank::{RerankDocumentsCall, RerankModelSource, fluent::rerank};
pub use self::selectors::{
    EmbeddingSelector, ImageSelector, ModelSelector, RerankSelector, SpeechSelector,
    TranscriptionSelector,
};
pub use self::siumai::{
    EmbeddingClient, ImageClient, LanguageClient, RerankClient, Siumai, SiumaiBuilder,
    SiumaiProviderBuilder, SpeechClient, TranscriptionClient,
};
pub use self::speech::{GenerateSpeechCall, SpeechModelSource, generate_speech};
pub use self::transcription::{TranscribeCall, TranscriptionModelSource, fluent::transcribe};

// Re-export feature-gated lazy model selectors directly at crate root.
#[cfg(feature = "anthropic")]
pub use self::selectors::anthropic;
#[cfg(feature = "cerebras")]
pub use self::selectors::cerebras;
#[cfg(feature = "deepinfra")]
pub use self::selectors::deepinfra;
#[cfg(feature = "deepseek")]
pub use self::selectors::deepseek;
#[cfg(feature = "fireworks")]
pub use self::selectors::fireworks;
#[cfg(feature = "lmstudio")]
pub use self::selectors::lmstudio;
#[cfg(feature = "moonshotai")]
pub use self::selectors::moonshotai;
#[cfg(feature = "nvidia")]
pub use self::selectors::nvidia;
#[cfg(feature = "ollama")]
pub use self::selectors::ollama;
#[cfg(feature = "openrouter")]
pub use self::selectors::openrouter;
#[cfg(feature = "perplexity")]
pub use self::selectors::perplexity;
#[cfg(feature = "siliconflow")]
pub use self::selectors::siliconflow;
#[cfg(feature = "together")]
pub use self::selectors::together;
#[cfg(feature = "vllm")]
pub use self::selectors::vllm;
#[cfg(feature = "alibaba")]
pub use self::selectors::{alibaba, alibaba_embedding};
#[cfg(feature = "azure-openai")]
pub use self::selectors::{
    azure_openai, azure_openai_embedding, azure_openai_image, azure_openai_speech,
    azure_openai_transcription,
};
#[cfg(feature = "aws-bedrock")]
pub use self::selectors::{bedrock, bedrock_embedding, bedrock_image, bedrock_rerank};
#[cfg(feature = "cohere")]
pub use self::selectors::{cohere, cohere_embedding, cohere_rerank};
#[cfg(feature = "deepgram")]
pub use self::selectors::{deepgram_speech, deepgram_transcription};
#[cfg(feature = "elevenlabs")]
pub use self::selectors::{elevenlabs_speech, elevenlabs_transcription};
#[cfg(feature = "google")]
pub use self::selectors::{
    gemini, gemini_embedding, gemini_image, gemini_speech, google, google_embedding, google_image,
    google_speech,
};
#[cfg(feature = "groq")]
pub use self::selectors::{groq, groq_speech, groq_transcription};
#[cfg(feature = "minimax")]
pub use self::selectors::{minimax, minimax_image, minimax_speech};
#[cfg(feature = "mistral")]
pub use self::selectors::{mistral, mistral_embedding, mistral_transcription};
#[cfg(feature = "openai")]
pub use self::selectors::{
    openai, openai_embedding, openai_image, openai_speech, openai_transcription,
};
#[cfg(feature = "google-vertex-gemini")]
pub use self::selectors::{vertex_gemini, vertex_gemini_embedding, vertex_gemini_image};
#[cfg(feature = "volcengine")]
pub use self::selectors::{volcengine, volcengine_image};
#[cfg(feature = "xai")]
pub use self::selectors::{xai, xai_image, xai_speech, xai_transcription};

// Re-export high-level runtime primitives & `#[tool]` macro directly at crate root.
#[cfg(feature = "json-schema")]
pub use self::runtime::decide_typed;
#[cfg(feature = "runtime")]
pub use self::runtime::{
    Agent, AgentBuilder, BatchOptions, BudgetError, Conversation, ConversationError, DecideCall,
    DecideChoice, DecideResult, DeferredTool, DeferredToolSet, FinishEvent, GenerateTextCall,
    GenerateTextResult, IntoTool, LazyModel, ModelSource, ModelTarget, Output, OutputMode,
    PrepareStepContext, PrepareStepResult, RepairPolicy, RunBudget, RunBudgetBuilder, RunTimeouts,
    Runtime, RuntimeBuilder, RuntimeConfigError, SchemaDialect, SmoothChunking,
    SmoothStreamOptions, StepOptions, StepRecord, StepSummary, StopWhen, StreamPart, StreamText,
    StreamTextCall, Tool, ToolContext, ToolOutput, ToolSearchOptions, batch_map, batch_map_bounded,
    decide, decide_bool, generate_object, generate_text, smooth_text_stream, stream_object,
    stream_text,
};
#[cfg(feature = "macros")]
pub use siumai_macros::tool;

// Re-export middleware system and offline testing harness directly at crate root.
pub use siumai_core::fallback::{
    self, FallbackConfigError, FallbackEvent, FallbackLanguageModel, FallbackLanguageModelBuilder,
    FallbackObserver, FallbackPolicy, MAX_FALLBACK_CANDIDATES,
};
pub use siumai_core::middleware::{
    self, CacheMiddleware, DefaultSettingsMiddleware, ExtractJsonMiddleware,
    ExtractReasoningMiddleware, GuardrailDecision, GuardrailMiddleware, GuardrailMiddlewareBuilder,
    InMemoryResponseCache, LanguageModelMiddleware, NextGenerate, NextStream, ResponseCache,
    SimulateStreamingMiddleware, TelemetryEvent, TelemetryMiddleware, TracingMiddleware,
    WrappedLanguageModel, wrap_language_model, wrap_shared_language_model,
};
pub use siumai_core::testing;

pub use siumai_core as core;
pub use siumai_core::{
    AssistantHistoryOmission, AssistantHistoryOmissionKind, AssistantHistoryProjection,
    CallOptions, CallOptionsError, Cancellation, Citation, ContentPart, EmbeddingLimits,
    EmbeddingModel, EmbeddingModelProvider, EmbeddingRequest, EmbeddingResponse, Error, ErrorKind,
    GenerationConfig, GenerationConfigError, ImageArtifact, ImageLimits, ImageModel,
    ImageModelProvider, ImageRequest, ImageResponse, ImageSize, InvalidId, InvalidToolCall,
    InvalidToolInput, InvalidToolSpec, LanguageCallError, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageInput, LanguageModel, LanguageModelProvider, LanguageRequest,
    LanguageRequestError, LanguageResponse, LanguageResponseError, LanguageStream,
    LanguageStreamEvent, LanguageTermination, MediaData, MediaPart, Message, MessagePart,
    MessageRole, MessageValidationError, Model, ModelDescriptor, ModelFamily, ModelId,
    ModelLookupError, OpaqueProviderItem, PartialLanguageOutput, PartialLanguageOutputBudget,
    PartialLanguageOutputError, PartialLanguageOutputPart, PartialStructuredOutput, Provider,
    ProviderId, ProviderOptionError, ProviderOptions, ProviderProvenanceError, ReasoningEffort,
    ReplayAudience, ReplayDomain, ReplayDomainId, RerankCandidate, RerankLimits, RerankModel,
    RerankModelProvider, RerankRequest, RerankResponse, RerankResult, ResponseDiagnostics,
    ResponseMetadata, RetryIntent, SpeechLimits, SpeechModel, SpeechModelProvider, SpeechRequest,
    SpeechResponse, StreamTerminal, StructuredOutputSpec, ToolCall, ToolCallParts, ToolChoice,
    ToolInput, ToolOutcome, ToolResult, ToolSpec, TranscriptSegment, TranscriptionLimits,
    TranscriptionModel, TranscriptionModelProvider, TranscriptionRequest, TranscriptionResponse,
    TypedProviderOptions, Usage, UsageUpdate, UsageUpdateKind, UsageValue, Warning, WarningKind,
    cosine_similarity,
};
