//! Provider-neutral model-family contracts for Siumai.
//!
//! `siumai-core` defines the shared, transport-free abstractions implemented by all Siumai
//! provider crates and consumed by `siumai-registry`, `siumai-runtime`, and the `siumai` facade.
//! It intentionally owns no HTTP clients, wire schemas, credentials, or workflow loops.
//!
//! # Model-Family Traits
//!
//! Siumai models capabilities through eight portable model-family traits plus two real-time
//! streaming audio traits:
//!
//! - [`LanguageModel`] — text/multimodal generation, tool calling, structured outputs, and SSE
//!   streaming ([`LanguageRequest`], [`LanguageResponse`], [`LanguageStream`]).
//! - [`EmbeddingModel`] — batch text embeddings and vector math ([`cosine_similarity`]).
//! - [`RerankModel`] — query-to-document relevance scoring.
//! - [`ImageModel`] and [`ImageEditModel`] — image generation and mask/reference-based editing.
//! - [`SpeechModel`] and [`TranscriptionModel`] — buffered text-to-speech and speech-to-text.
//! - [`VideoModel`] — asynchronous video generation job submission, polling, and download.
//! - [`StreamingSpeechModel`] and [`StreamingTranscriptionModel`] — incremental real-time audio
//!   synthesis and live transcription streams.
//!
//! # Shared Contracts & Utilities
//!
//! - **Errors & usage**: sanitized, matchable [`Error`] and [`ErrorKind`], plus [`Usage`] and
//!   [`UsageValue`] that preserve unknown provider counts instead of normalizing them to zero.
//! - **Options & annotations**: per-call [`CallOptions`] (deadlines, [`Cancellation`], headers,
//!   [`RetryIntent`]), typed namespaced [`ProviderOptions`], and node-scoped
//!   [`ProviderAnnotations`] attached to messages, content parts, or tools.
//! - **Middleware & failover**: composable [`LanguageModelMiddleware`],
//!   [`EmbeddingModelMiddleware`], and [`ImageModelMiddleware`] chains (caching, guardrails,
//!   telemetry, tracing, reasoning/JSON extraction, simulated streaming), plus
//!   [`FallbackLanguageModel`] for deterministic ordered failover.
//! - **Catalog & offline testing**: [`RemoteModelCatalog`] for explicit remote model discovery and
//!   [`testing`] for deterministic, secret-free mock models in unit and integration tests.
#![deny(unsafe_code)]

pub mod annotations;
pub mod audio_stream;
pub mod catalog;
pub mod error;
pub mod experimental;
pub mod fallback;
mod json_budget;
pub mod language;
pub mod middleware;
pub mod model;
pub mod options;
pub mod profile;
pub mod provider;
pub mod stream;
pub mod testing;
pub mod tool;
pub mod usage;

pub use annotations::{
    ContentAnnotationTarget, ContentAnnotations, DEFAULT_PROVIDER_ANNOTATION_COLLECTION_BYTE_LIMIT,
    DEFAULT_PROVIDER_ANNOTATION_ENTRY_BYTE_LIMIT, DEFAULT_PROVIDER_ANNOTATION_ENTRY_COUNT_LIMIT,
    DEFAULT_PROVIDER_ANNOTATION_NAMESPACE_LIMIT, MessageAnnotationTarget, MessageAnnotations,
    ProviderAnnotation, ProviderAnnotationBudget, ProviderAnnotationError, ProviderAnnotationKind,
    ProviderAnnotationTarget, ProviderAnnotations, ToolAnnotationTarget, ToolAnnotations,
    TypedProviderAnnotation,
};
pub use audio_stream::{
    AudioChunkStream, CollectedSpeechStream, SpeechStream, SpeechStreamCompletion,
    SpeechStreamEvent, SpeechStreamTerminal, StreamingSpeechModel, StreamingTranscriptionModel,
    StreamingTranscriptionRequest, TranscriptionStream, TranscriptionStreamCompletion,
    TranscriptionStreamEvent, TranscriptionStreamTerminal, established_speech_stream,
    established_transcription_stream,
};
pub use catalog::{
    ConnectionProbe, DEFAULT_MODEL_LIST_MAX_CURSOR_BYTES, DEFAULT_MODEL_LIST_MAX_MODELS,
    DEFAULT_MODEL_LIST_MAX_PAGES, MAX_MODEL_LIST_PAGE_LIMIT, ModelListLimits, ModelListPage,
    ModelListRequest, RemoteModelCatalog, RemoteModelInfo, list_all_models,
    probe_catalog_connection,
};
pub use error::{
    DiagnosticTextError, Error, ErrorContext, ErrorDetail, ErrorKind, MAX_RETRY_AFTER_HINT,
    PublicDiagnosticText, ResourceKind, ResponseDiagnostics, SensitiveErrorSource,
    SensitiveResponse,
};
pub use fallback::{
    FallbackConfigError, FallbackEvent, FallbackLanguageModel, FallbackLanguageModelBuilder,
    FallbackObserver, FallbackPlan, FallbackPolicy, MAX_FALLBACK_CANDIDATES,
};
pub use language::{
    AssistantHistoryOmission, AssistantHistoryOmissionKind, AssistantHistoryProjection, Citation,
    ContentPart, DEFAULT_OPAQUE_COLLECTION_BYTE_LIMIT, DEFAULT_OPAQUE_ITEM_COUNT_LIMIT,
    DEFAULT_OPAQUE_ITEM_LIMIT, DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT,
    DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_COUNT_LIMIT,
    DEFAULT_PARTIAL_LANGUAGE_OUTPUT_TOTAL_BYTE_LIMIT, GenerationConfig, GenerationConfigError,
    LanguageCompletionReason, LanguageIncompleteReason, LanguageInput, LanguageRequest,
    LanguageRequestBudget, LanguageRequestError, LanguageResponse, LanguageResponseError,
    LanguageTermination, MediaData, MediaPart, Message, MessagePart, MessageRole,
    MessageValidationError, OpaqueProviderBudget, OpaqueProviderItem, OpaqueProviderItemBuilder,
    OpaqueProviderItemError, PartialLanguageOutput, PartialLanguageOutputBudget,
    PartialLanguageOutputError, PartialLanguageOutputPart, PartialStructuredOutput,
    ProviderItemRelation, ProviderProvenance, ProviderProvenanceError, ReasoningEffort,
    StructuredOutputSpec, ToolChoice, Warning, WarningKind,
};
pub use middleware::{
    CacheMiddleware, DefaultSettingsMiddleware, EmbeddingModelMiddleware, ExtractJsonMiddleware,
    ExtractReasoningMiddleware, GuardrailDecision, GuardrailMiddleware, GuardrailMiddlewareBuilder,
    ImageModelMiddleware, InMemoryResponseCache, LanguageModelMiddleware, NextEmbed, NextGenerate,
    NextGenerateImage, NextStream, ResponseCache, SimulateStreamingMiddleware, TelemetryEvent,
    TelemetryMiddleware, TracingMiddleware, WrappedEmbeddingModel, WrappedImageModel,
    WrappedLanguageModel, wrap_embedding_model, wrap_image_model, wrap_language_model,
    wrap_shared_embedding_model, wrap_shared_image_model, wrap_shared_language_model,
};
pub use model::{
    EmbeddingLimits, EmbeddingModel, EmbeddingRequest, EmbeddingResponse, ImageArtifact,
    ImageEditInput, ImageEditMask, ImageEditModel, ImageEditRequest, ImageLimits, ImageModel,
    ImageRequest, ImageResponse, ImageSize, LanguageModel, MaskSemantics, Model, ModelDescriptor,
    ModelFamily, RerankCandidate, RerankLimits, RerankModel, RerankRequest, RerankResponse,
    RerankResult, ResponseMetadata, SpeechLimits, SpeechModel, SpeechRequest, SpeechResponse,
    StructuredOutputSchemaRules, TranscriptSegment, TranscriptionLimits, TranscriptionModel,
    TranscriptionRequest, TranscriptionResponse, VideoArtifact, VideoJobId, VideoJobState,
    VideoJobStatus, VideoModel, VideoPollOptions, VideoRequest, cosine_similarity,
};
pub use options::{
    CallOptions, CallOptionsError, Cancellation, MAX_CALL_HEADERS, MAX_PROVIDER_OPTION_ENTRIES,
    MAX_PROVIDER_OPTION_TARGETS, MAX_PROVIDER_OPTION_TOTAL_BYTES, ProviderOptionBindingRequirement,
    ProviderOptionError, ProviderOptionPatch, ProviderOptionSelection, ProviderOptionTarget,
    ProviderOptions, RetryIntent, TypedProviderOptions,
};
#[doc(hidden)]
pub use profile::{
    ApiStability, CatalogError, GenericSupportClaim, ModelCatalog, ModelLifecycle, ModelProfile,
    NativeSupportScope, NativeSurfaceBinding, NativeSurfaceKind, NativeVerificationEvidence,
    OfficialSource, ProfileError, ProviderProfile, ProviderSupportManifest, SupportFidelity,
    SupportManifestError, SupportScope, UpstreamLifecycle, UpstreamMaturity, UpstreamSupportStatus,
    VerificationDate, VerificationEvidence, VerifiedFidelity, VerifiedNativeSupportClaim,
    VerifiedSupportClaim,
};
pub use provider::{
    ApiModeId, EmbeddingModelProvider, ImageEditModelProvider, ImageModelProvider, InvalidId,
    LanguageModelProvider, ModelFactory, ModelId, ModelLookupError, ModelOperation,
    NativeSurfaceId, PlatformId, ProfileId, ProtocolContractId, ProtocolId, Provider, ProviderId,
    ProviderInstanceId, ProviderRegistration, ProviderRegistrationError, ProviderScope,
    ReplayAudience, ReplayDomain, ReplayDomainId, RerankModelProvider, RouteId,
    SpeechModelProvider, StreamingSpeechModelProvider, StreamingTranscriptionModelProvider,
    TranscriptionModelProvider, VideoModelProvider,
};
pub use stream::{
    DecoderLifecycle, LanguageStream, LanguageStreamDecoder, LanguageStreamEvent,
    StreamContractError, StreamLifecycle, StreamTerminal, UsageUpdate, UsageUpdateKind,
};
pub use tool::{
    DEFAULT_TOOL_INPUT_BYTE_LIMIT, ExecutionOwner, InvalidToolCall, InvalidToolInput,
    InvalidToolSpec, MAX_TOOL_ALLOWED_CALLERS, MAX_TOOL_INPUT_EXAMPLES,
    MAX_TOOL_INPUT_EXAMPLES_BYTES, ToolBindingIdentity, ToolCall, ToolCallParts, ToolInput,
    ToolOutcome, ToolResult, ToolResultPart, ToolSpec, ToolSpecParts,
};
pub use usage::{Usage, UsageValue};
