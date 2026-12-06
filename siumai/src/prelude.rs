//! Common imports for the flagship Siumai surface.

pub use crate::embedding::{EmbedResult, EmbeddingModelSource, embed_many, embed_text};
pub use crate::middleware::{
    DefaultSettingsMiddleware, ExtractJsonMiddleware, ExtractReasoningMiddleware,
    LanguageModelMiddleware, SimulateStreamingMiddleware, TracingMiddleware, WrappedLanguageModel,
    wrap_language_model, wrap_shared_language_model,
};
pub use crate::selectors::{EmbeddingSelector, ModelSelector};
pub use crate::{
    CallOptions, Cancellation, ContentPart, EmbeddingClient, EmbeddingModel, EmbeddingRequest,
    EmbeddingResponse, Error, GenerationConfig, ImageClient, ImageModel, ImageRequest,
    ImageResponse, LanguageCallError, LanguageClient, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageInput, LanguageModel, LanguageRequest, LanguageResponse,
    LanguageStream, LanguageStreamEvent, LanguageTermination, MediaData, MediaPart, Message,
    MessagePart, MessageRole, Model, ModelDescriptor, ModelFamily, ModelId, PartialLanguageOutput,
    Provider, ProviderId, ReasoningEffort, RerankCandidate, RerankClient, RerankModel,
    RerankRequest, RerankResponse, ResponseMetadata, RetryIntent, Siumai, SiumaiBuilder,
    SiumaiProviderBuilder, SpeechClient, SpeechModel, SpeechRequest, SpeechResponse,
    StreamTerminal, ToolChoice, ToolSpec, TranscriptionClient, TranscriptionModel,
    TranscriptionRequest, TranscriptionResponse, Usage, UsageUpdate, UsageUpdateKind,
    cosine_similarity,
};
pub use crate::{embedding, image, language, rerank, speech, transcription};

#[cfg(feature = "runtime")]
pub use crate::runtime::{
    Agent, AgentBuilder, GenerateTextCall, GenerateTextResult, IntoTool, LazyModel, ModelSource,
    Output, OutputMode, PrepareStepContext, PrepareStepResult, RepairPolicy, RunBudget,
    RunTimeouts, Runtime, SchemaDialect, StepOptions, StepRecord, StepSummary, StopWhen,
    StreamPart, StreamText, StreamTextCall, Tool, ToolContext, ToolOutput, generate_object,
    generate_text, stream_object, stream_text,
};

#[cfg(feature = "macros")]
pub use siumai_macros::tool;

#[cfg(feature = "registry")]
pub use crate::registry::{
    ModelReference, RegisterProviderError, Registry, RegistryBuildError, RegistryBuilder,
    RegistryBuilderExt, RegistryModelContext, RegistryResolveError, RegistrySnapshot, RouteId,
};

// Feature-gated lazy model selectors
#[cfg(feature = "alibaba")]
pub use crate::selectors::alibaba;
#[cfg(feature = "anthropic")]
pub use crate::selectors::anthropic;
#[cfg(feature = "azure-openai")]
pub use crate::selectors::azure_openai;
#[cfg(feature = "cerebras")]
pub use crate::selectors::cerebras;
#[cfg(feature = "deepseek")]
pub use crate::selectors::deepseek;
#[cfg(feature = "fireworks")]
pub use crate::selectors::fireworks;
#[cfg(feature = "groq")]
pub use crate::selectors::groq;
#[cfg(feature = "minimax")]
pub use crate::selectors::minimax;
#[cfg(feature = "mistral")]
pub use crate::selectors::mistral;
#[cfg(feature = "moonshotai")]
pub use crate::selectors::moonshotai;
#[cfg(feature = "ollama")]
pub use crate::selectors::ollama;
#[cfg(feature = "openai")]
pub use crate::selectors::openai;
#[cfg(feature = "openrouter")]
pub use crate::selectors::openrouter;
#[cfg(feature = "perplexity")]
pub use crate::selectors::perplexity;
#[cfg(feature = "together")]
pub use crate::selectors::together;
#[cfg(feature = "volcengine")]
pub use crate::selectors::volcengine;
#[cfg(feature = "xai")]
pub use crate::selectors::xai;
#[cfg(feature = "google")]
pub use crate::selectors::{gemini, google};

// Feature-gated lazy embedding selectors
#[cfg(feature = "alibaba")]
pub use crate::selectors::alibaba_embedding;
#[cfg(feature = "azure-openai")]
pub use crate::selectors::azure_openai_embedding;
#[cfg(feature = "cohere")]
pub use crate::selectors::cohere_embedding;
#[cfg(feature = "openai")]
pub use crate::selectors::openai_embedding;
#[cfg(feature = "google")]
pub use crate::selectors::{gemini_embedding, google_embedding};
