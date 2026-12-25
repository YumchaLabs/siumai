//! siumai-core
//!
//! Provider-neutral model-family contracts for Siumai.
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
