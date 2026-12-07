//! Common imports for the flagship Siumai surface.

pub use crate::embedding::{EmbedResult, EmbeddingModelSource, embed_many, embed_text};
pub use crate::fallback::{
    FallbackConfigError, FallbackEvent, FallbackLanguageModel, FallbackLanguageModelBuilder,
    FallbackObserver, FallbackPolicy,
};
pub use crate::middleware::{
    CacheMiddleware, DefaultSettingsMiddleware, ExtractJsonMiddleware, ExtractReasoningMiddleware,
    GuardrailDecision, GuardrailMiddleware, InMemoryResponseCache, LanguageModelMiddleware,
    ResponseCache, SimulateStreamingMiddleware, TelemetryEvent, TelemetryMiddleware,
    TracingMiddleware, WrappedLanguageModel, wrap_language_model, wrap_shared_language_model,
};
pub use crate::{
    CallOptions, Cancellation, ContentPart, EmbeddingClient, EmbeddingModel, EmbeddingRequest,
    EmbeddingResponse, EmbeddingSelector, Error, GenerateImageCall, GenerateSpeechCall,
    GenerationConfig, ImageClient, ImageModel, ImageModelSource, ImageRequest, ImageResponse,
    ImageSelector, ImageSize, LanguageCallError, LanguageClient, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageInput, LanguageModel, LanguageRequest, LanguageResponse,
    LanguageStream, LanguageStreamEvent, LanguageTermination, MediaData, MediaPart, Message,
    MessagePart, MessageRole, Model, ModelDescriptor, ModelFamily, ModelId, ModelSelector,
    PartialLanguageOutput, Provider, ProviderId, ReasoningEffort, RerankCandidate, RerankClient,
    RerankDocumentsCall, RerankModel, RerankModelSource, RerankRequest, RerankResponse,
    RerankResult, RerankSelector, ResponseMetadata, RetryIntent, Siumai, SiumaiBuilder,
    SiumaiProviderBuilder, SpeechClient, SpeechModel, SpeechModelSource, SpeechRequest,
    SpeechResponse, SpeechSelector, StreamTerminal, ToolChoice, ToolSpec, TranscribeCall,
    TranscriptionClient, TranscriptionModel, TranscriptionModelSource, TranscriptionRequest,
    TranscriptionResponse, TranscriptionSelector, Usage, UsageUpdate, UsageUpdateKind,
    cosine_similarity, embedding, generate_image, generate_speech, image, language, rerank, speech,
    transcribe, transcription,
};

#[cfg(feature = "json-schema")]
pub use crate::runtime::decide_typed;
#[cfg(feature = "runtime")]
pub use crate::runtime::{
    Agent, AgentBuilder, BatchOptions, Conversation, ConversationError, DecideCall, DecideChoice,
    DecideResult, DeferredTool, DeferredToolSet, FinishEvent, GenerateTextCall, GenerateTextResult,
    IntoTool, LazyModel, ModelSource, Output, OutputMode, PrepareStepContext, PrepareStepResult,
    RepairPolicy, RunBudget, RunTimeouts, Runtime, SchemaDialect, SmoothChunking,
    SmoothStreamOptions, StepOptions, StepRecord, StepSummary, StopWhen, StreamPart, StreamText,
    StreamTextCall, Tool, ToolContext, ToolOutput, ToolSearchOptions, batch_map, batch_map_bounded,
    decide, decide_bool, generate_object, generate_text, smooth_text_stream, stream_object,
    stream_text,
};

#[cfg(feature = "macros")]
pub use siumai_macros::tool;

#[cfg(feature = "registry")]
pub use crate::registry::{
    ModelReference, RegisterProviderError, Registry, RegistryBuildError, RegistryBuilder,
    RegistryBuilderExt, RegistryModelContext, RegistryResolveError, RegistrySnapshot, RouteId,
};

// Feature-gated lazy model selectors
#[cfg(feature = "anthropic")]
pub use crate::anthropic;
#[cfg(feature = "cerebras")]
pub use crate::cerebras;
#[cfg(feature = "deepinfra")]
pub use crate::deepinfra;
#[cfg(feature = "deepseek")]
pub use crate::deepseek;
#[cfg(feature = "fireworks")]
pub use crate::fireworks;
#[cfg(feature = "lmstudio")]
pub use crate::lmstudio;
#[cfg(feature = "moonshotai")]
pub use crate::moonshotai;
#[cfg(feature = "nvidia")]
pub use crate::nvidia;
#[cfg(feature = "ollama")]
pub use crate::ollama;
#[cfg(feature = "openrouter")]
pub use crate::openrouter;
#[cfg(feature = "perplexity")]
pub use crate::perplexity;
#[cfg(feature = "siliconflow")]
pub use crate::siliconflow;
#[cfg(feature = "together")]
pub use crate::together;
#[cfg(feature = "vllm")]
pub use crate::vllm;
#[cfg(feature = "alibaba")]
pub use crate::{alibaba, alibaba_embedding};
#[cfg(feature = "azure-openai")]
pub use crate::{
    azure_openai, azure_openai_embedding, azure_openai_image, azure_openai_speech,
    azure_openai_transcription,
};
#[cfg(feature = "aws-bedrock")]
pub use crate::{bedrock, bedrock_embedding, bedrock_image, bedrock_rerank};
#[cfg(feature = "cohere")]
pub use crate::{cohere, cohere_embedding, cohere_rerank};
#[cfg(feature = "deepgram")]
pub use crate::{deepgram_speech, deepgram_transcription};
#[cfg(feature = "elevenlabs")]
pub use crate::{elevenlabs_speech, elevenlabs_transcription};
#[cfg(feature = "google")]
pub use crate::{
    gemini, gemini_embedding, gemini_image, gemini_speech, google, google_embedding, google_image,
    google_speech,
};
#[cfg(feature = "groq")]
pub use crate::{groq, groq_speech, groq_transcription};
#[cfg(feature = "minimax")]
pub use crate::{minimax, minimax_image, minimax_speech};
#[cfg(feature = "mistral")]
pub use crate::{mistral, mistral_embedding, mistral_transcription};
#[cfg(feature = "openai")]
pub use crate::{openai, openai_embedding, openai_image, openai_speech, openai_transcription};
#[cfg(feature = "google-vertex-gemini")]
pub use crate::{vertex_gemini, vertex_gemini_embedding, vertex_gemini_image};
#[cfg(feature = "volcengine")]
pub use crate::{volcengine, volcengine_image};
#[cfg(feature = "xai")]
pub use crate::{xai, xai_image, xai_speech, xai_transcription};
