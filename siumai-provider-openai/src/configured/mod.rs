//! Rust-first configured OpenAI provider surface.
//!
//! Responses and Chat Completions are explicit language-model types backed by one
//! clone-cheap provider runtime. The same provider owns portable embedding, image generation and editing,
//! buffered speech, and final-result transcription adapters plus typed native
//! resources. The default language-model path is Responses.

mod annotations;
mod catalog;
mod credential;
mod embedding;
mod http_error;
mod image;
mod image_edit;
mod language_execution;
mod mode;
mod model;
mod options;
mod persistent_reasoning;
mod profile;
mod provider;
#[cfg(feature = "openai-realtime")]
mod realtime;
#[cfg(feature = "openai-realtime")]
mod realtime_resource;
/// Provider-owned lifecycle clients and their native request and response types.
pub mod resources;
mod responses_content;
mod responses_input;
mod responses_native;
mod responses_resource;
#[cfg(feature = "openai-responses-websocket")]
mod responses_websocket;
mod speech;
mod tools;
mod transcription;
mod web_search_results;

#[cfg(any(feature = "openai-realtime", feature = "openai-responses-websocket"))]
fn effective_deadline(
    explicit: Option<std::time::Instant>,
    timeout: std::time::Duration,
) -> Option<std::time::Instant> {
    let configured = std::time::Instant::now().checked_add(timeout);
    match (explicit, configured) {
        (Some(explicit), Some(configured)) => Some(explicit.min(configured)),
        (Some(explicit), None) => Some(explicit),
        (None, configured) => configured,
    }
}

#[cfg(any(feature = "openai-realtime", feature = "openai-responses-websocket"))]
async fn wait_for_deadline(deadline: Option<std::time::Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline.into()).await,
        None => std::future::pending::<()>().await,
    }
}

pub use annotations::OpenAiContentOptions;
pub use catalog::{
    GPT_5_1, GPT_5_2, GPT_5_2_PRO, GPT_5_4, GPT_5_4_MINI, GPT_5_4_NANO, GPT_5_4_PRO, GPT_5_5,
    GPT_5_5_PRO, GPT_5_6, GPT_5_6_LUNA, GPT_5_6_SOL, GPT_5_6_TERRA, GPT_6_1_SOL, GPT_6_1_TERRA,
    GPT_6_2_ASTRA, GPT_6_2_SOL, GPT_6_3_ASTRA, GPT_6_ASTRA, GPT_6_LUNA, GPT_6_SOL, GPT_AUDIO_1_5,
    GPT_LIVE_1_1, GPT_LIVE_1_2, GPT_LIVE_TRANSCRIBE, GPT_REALTIME_2_1, GPT_REALTIME_2_1_MINI,
    OpenAiModelClass, OpenAiModelShutdown, classify_model, model_shutdown_advisory,
};
pub use credential::{OpenAiCredential, OpenAiCredentialError};
pub use embedding::{
    OpenAiEmbeddingModel, OpenAiEmbeddingOptions, TEXT_EMBEDDING_3_LARGE, TEXT_EMBEDDING_3_SMALL,
    TEXT_EMBEDDING_ADA_002,
};
pub use image::{
    CHATGPT_IMAGE_LATEST, DALL_E_2, DALL_E_3, GPT_IMAGE_1, GPT_IMAGE_1_5, GPT_IMAGE_1_5_2025_12_16,
    GPT_IMAGE_1_MINI, GPT_IMAGE_2, GPT_IMAGE_2_5_FLARE, GPT_IMAGE_2_5_FLARE_2026_09_08,
    GPT_IMAGE_2_5_SUNBURST, GPT_IMAGE_2_5_SUNBURST_2026_09_08, GPT_IMAGE_2_6_FLARE,
    GPT_IMAGE_2_6_SUNBURST, GPT_IMAGE_2_2026_04_21, OpenAiImageGenerationQuality, OpenAiImageModel,
    OpenAiImageOptions, OpenAiImageResponseFormat, OpenAiImageStyle,
};
pub use image_edit::{OpenAiImageEditModel, OpenAiImageEditOptions, OpenAiImageEditQuality};
pub use mode::OpenAiApiMode;
pub use model::{OpenAiChatCompletionsModel, OpenAiResponsesModel};
pub use options::{
    OpenAiChatCompletionsOptions, OpenAiChatWebSearchOptions, OpenAiContextManagement,
    OpenAiFunctionToolOptions, OpenAiPromptCacheMode, OpenAiPromptCacheOptions,
    OpenAiPromptCacheRetention, OpenAiPromptCacheTtl, OpenAiReasoning, OpenAiReasoningContext,
    OpenAiReasoningEffort, OpenAiReasoningMode, OpenAiReasoningSummary, OpenAiResponseInclude,
    OpenAiResponsesOptions, OpenAiResponsesStreamOptions, OpenAiServiceTier, OpenAiTextVerbosity,
    OpenAiTruncation,
};
pub use profile::{OpenAiLanguageCapabilities, OpenAiProfile};
pub use provider::{OpenAiConfigError, OpenAiProvider, OpenAiProviderBuilder};
#[cfg(feature = "openai-realtime")]
pub use realtime::{
    OPENAI_REALTIME_CLIENT_SECRETS_URL, OPENAI_REALTIME_MODEL, OPENAI_REALTIME_TRANSCRIPTION_MODEL,
    OPENAI_REALTIME_TRANSCRIPTION_SOURCE_URL, OPENAI_REALTIME_TRANSCRIPTION_WEBSOCKET_URL,
    OPENAI_REALTIME_TRANSLATION_CLIENT_SECRETS_URL, OPENAI_REALTIME_TRANSLATION_MODEL,
    OPENAI_REALTIME_TRANSLATION_SOURCE_URL, OPENAI_REALTIME_TRANSLATION_WEBRTC_CALLS_URL,
    OPENAI_REALTIME_TRANSLATION_WEBSOCKET_URL, OPENAI_REALTIME_WEBRTC_CALLS_URL,
    OPENAI_REALTIME_WEBRTC_DATA_CHANNEL, OPENAI_REALTIME_WEBSOCKET_SOURCE_URL,
    OPENAI_REALTIME_WEBSOCKET_URL, OpenAiRealtimeBootstrapMetadata,
    OpenAiRealtimeClientSecretExpiry, OpenAiRealtimeClientSecretExpiryAnchor,
    OpenAiRealtimeClientSecretRequest, OpenAiRealtimeClientSecretResource, OpenAiRealtimeConfig,
    OpenAiRealtimeConfigError, OpenAiRealtimeEndpoint, OpenAiRealtimeEndpointKind,
    OpenAiRealtimeInbound, OpenAiRealtimeResourceError, OpenAiRealtimeRoute, OpenAiRealtimeSession,
    OpenAiRealtimeTranscriptionConfig, OpenAiRealtimeTranscriptionDelay, OpenAiTranslationConfig,
    OpenAiTranslationInbound, OpenAiTranslationSession,
};
#[cfg(feature = "openai-realtime")]
pub use realtime_resource::OpenAiRealtimeResource;
pub use resources::*;
pub use responses_content::{
    OpenAiAudioInputFormat, OpenAiAudioInputOptions, OpenAiFileReference,
    OpenAiResponsesContentOptions, OpenAiResponsesMediaIntent, OpenAiVideoId, OpenAiVideoReference,
};
pub use responses_input::{
    OpenAiClientVideoOutput, OpenAiResponsesInput, OpenAiResponsesOutputBatch, OpenAiVideoAudio,
    OpenAiVideoCacheBreakpoint, OpenAiVideoCrop, OpenAiVideoFrame, OpenAiVideoFrameOptions,
    OpenAiVideoFrameSize, OpenAiVideoItem, OpenAiVideoMedia, OpenAiVideoMetadata,
    OpenAiVideoMetadataCall, OpenAiVideoMetadataCallOutput, OpenAiVideoModality,
    OpenAiVideoReadCall, OpenAiVideoReadCallOutput, OpenAiVideoResult,
};
pub use responses_native::{
    OpenAiResponsesResponse, OpenAiResponsesStream, OpenAiResponsesStreamFrame,
};
pub use responses_resource::{
    OpenAiBackgroundResponse, OpenAiDeletedResponse, OpenAiResponsesCompactRequest,
    OpenAiResponsesCompaction, OpenAiResponsesInputItemsOptions, OpenAiResponsesInputItemsOrder,
    OpenAiResponsesInputItemsPage, OpenAiResponsesInputTokenCount,
    OpenAiResponsesInputTokenCountRequest, OpenAiResponsesResource, OpenAiResponsesRetrieveOptions,
};
#[cfg(feature = "openai-responses-websocket")]
pub use responses_websocket::{
    OPENAI_RESPONSES_WEBSOCKET_URL, OpenAiResponsesWarmUpFrame, OpenAiResponsesWarmUpOutcome,
    OpenAiResponsesWebSocketConfig, OpenAiResponsesWebSocketConfigError,
    OpenAiResponsesWebSocketEvent, OpenAiResponsesWebSocketSession,
    OpenAiResponsesWebSocketSubmissionState, OpenAiResponsesWebSocketTurn,
    OpenAiResponsesWebSocketTurnKind,
};
pub use siumai_protocol_openai::responses::{ResponsesMessagePhase, SystemMessageMode};
pub use speech::{
    GPT_4O_MINI_TTS, GPT_4O_MINI_TTS_2025_03_20, GPT_4O_MINI_TTS_2025_12_15, OpenAiSpeechModel,
    OpenAiSpeechOptions, TTS_1, TTS_1_1106, TTS_1_HD, TTS_1_HD_1106,
};
pub use tools::{
    OpenAiApplyPatchTool, OpenAiApproximateLocation, OpenAiCodeInterpreterAutoContainer,
    OpenAiCodeInterpreterContainer, OpenAiCodeInterpreterTool, OpenAiComputerEnvironment,
    OpenAiComputerUsePreviewTool, OpenAiContainerMemoryLimit, OpenAiContainerNetworkPolicy,
    OpenAiCustomTool, OpenAiCustomToolFormat, OpenAiDomainSecret, OpenAiFileSearchFilter,
    OpenAiFileSearchFilterList, OpenAiFileSearchFilterScalar, OpenAiFileSearchHybridSearch,
    OpenAiFileSearchRankingOptions, OpenAiFileSearchTool, OpenAiGrammarSyntax, OpenAiImageAction,
    OpenAiImageBackground, OpenAiImageComplexity, OpenAiImageGenerationTool,
    OpenAiImageInputFidelity, OpenAiImageInputMask, OpenAiImageModeration, OpenAiImageOutputFormat,
    OpenAiImageQuality, OpenAiImageSize, OpenAiImageSvgOptions, OpenAiImageSvgReasoning,
    OpenAiInlineSkillSource, OpenAiLocalShellSkill, OpenAiMcpAllowedTools, OpenAiMcpApproval,
    OpenAiMcpApprovalFilter, OpenAiMcpEndpoint, OpenAiMcpTool, OpenAiRawTool, OpenAiResponsesTool,
    OpenAiShellEnvironment, OpenAiShellSkill, OpenAiShellTool, OpenAiToolCaller,
    OpenAiToolNamespace, OpenAiToolSearchExecution, OpenAiToolSearchTool, OpenAiVideoReadExecution,
    OpenAiVideoReadTool, OpenAiWebSearchContentType, OpenAiWebSearchContextSize,
    OpenAiWebSearchFilters, OpenAiWebSearchImageSettings, OpenAiWebSearchPreviewTool,
    OpenAiWebSearchPreviewVersion, OpenAiWebSearchReturnTokenBudget, OpenAiWebSearchTool,
};
pub use transcription::{
    GPT_4O_MINI_TRANSCRIBE, GPT_4O_MINI_TRANSCRIBE_2025_03_20, GPT_4O_MINI_TRANSCRIBE_2025_12_15,
    GPT_4O_TRANSCRIBE, GPT_4O_TRANSCRIBE_DIARIZE, GPT_TRANSCRIBE,
    OpenAiTranscriptionChunkingStrategy, OpenAiTranscriptionInclude, OpenAiTranscriptionModel,
    OpenAiTranscriptionOptions, OpenAiTranscriptionResponseFormat,
    OpenAiTranscriptionSpeakerReference, OpenAiTranscriptionTimestampGranularity, WHISPER_1,
};

pub use web_search_results::{OpenAiWebSearchResponseExt, OpenAiWebSearchResult};

/// Provider-faithful Responses models, options, resources, and native wire values.
pub mod responses {
    pub use crate::configured::{
        OpenAiApplyPatchTool, OpenAiApproximateLocation, OpenAiCodeInterpreterAutoContainer,
        OpenAiCodeInterpreterContainer, OpenAiCodeInterpreterTool, OpenAiComputerEnvironment,
        OpenAiComputerUsePreviewTool, OpenAiContainerMemoryLimit, OpenAiContainerNetworkPolicy,
        OpenAiCustomTool, OpenAiCustomToolFormat, OpenAiDomainSecret, OpenAiFileSearchFilter,
        OpenAiFileSearchFilterList, OpenAiFileSearchFilterScalar, OpenAiFileSearchHybridSearch,
        OpenAiFileSearchRankingOptions, OpenAiFileSearchTool, OpenAiGrammarSyntax,
        OpenAiImageAction, OpenAiImageBackground, OpenAiImageComplexity, OpenAiImageGenerationTool,
        OpenAiImageInputFidelity, OpenAiImageInputMask, OpenAiImageModeration,
        OpenAiImageOutputFormat, OpenAiImageQuality, OpenAiImageSize, OpenAiImageSvgOptions,
        OpenAiImageSvgReasoning, OpenAiInlineSkillSource, OpenAiLocalShellSkill,
        OpenAiMcpAllowedTools, OpenAiMcpApproval, OpenAiMcpApprovalFilter, OpenAiMcpEndpoint,
        OpenAiMcpTool, OpenAiRawTool, OpenAiResponsesTool, OpenAiShellEnvironment,
        OpenAiShellSkill, OpenAiShellTool, OpenAiToolNamespace, OpenAiToolSearchExecution,
        OpenAiToolSearchTool, OpenAiWebSearchContentType, OpenAiWebSearchContextSize,
        OpenAiWebSearchFilters, OpenAiWebSearchImageSettings, OpenAiWebSearchPreviewTool,
        OpenAiWebSearchPreviewVersion, OpenAiWebSearchReturnTokenBudget, OpenAiWebSearchTool,
    };
    pub use crate::configured::{
        OpenAiAudioInputFormat, OpenAiAudioInputOptions, OpenAiBackgroundResponse,
        OpenAiDeletedResponse, OpenAiFileReference, OpenAiFunctionToolOptions, OpenAiReasoning,
        OpenAiReasoningContext, OpenAiReasoningEffort, OpenAiReasoningMode, OpenAiReasoningSummary,
        OpenAiResponseInclude, OpenAiResponsesCompactRequest, OpenAiResponsesCompaction,
        OpenAiResponsesContentOptions, OpenAiResponsesInputItemsOptions,
        OpenAiResponsesInputItemsOrder, OpenAiResponsesInputItemsPage,
        OpenAiResponsesInputTokenCount, OpenAiResponsesInputTokenCountRequest,
        OpenAiResponsesMediaIntent, OpenAiResponsesModel, OpenAiResponsesOptions,
        OpenAiResponsesResource, OpenAiResponsesResponse, OpenAiResponsesRetrieveOptions,
        OpenAiResponsesStream, OpenAiResponsesStreamFrame, OpenAiResponsesStreamOptions,
        OpenAiServiceTier, OpenAiTextVerbosity, OpenAiToolCaller, OpenAiTruncation,
        ResponsesMessagePhase, SystemMessageMode,
    };
    pub use crate::configured::{
        OpenAiClientVideoOutput, OpenAiResponsesInput, OpenAiResponsesOutputBatch,
        OpenAiVideoAudio, OpenAiVideoCacheBreakpoint, OpenAiVideoCrop, OpenAiVideoFrame,
        OpenAiVideoFrameOptions, OpenAiVideoFrameSize, OpenAiVideoId, OpenAiVideoItem,
        OpenAiVideoMedia, OpenAiVideoMetadata, OpenAiVideoMetadataCall,
        OpenAiVideoMetadataCallOutput, OpenAiVideoModality, OpenAiVideoReadCall,
        OpenAiVideoReadCallOutput, OpenAiVideoReadExecution, OpenAiVideoReadTool,
        OpenAiVideoReference, OpenAiVideoResult,
    };
    pub use crate::configured::{OpenAiWebSearchResponseExt, OpenAiWebSearchResult};
    pub use siumai_protocol_openai::responses::{
        AnnotationWire, CustomToolCallItemWire, FunctionCallItemWire, IncompleteDetailsWire,
        InputTokenDetailsWire, ItemStatus, MessageItemWire, OutputContentPart, OutputItem,
        OutputRefusalWire, OutputTextWire, OutputTokenDetailsWire, ProgramItemWire,
        ProgramOutputItemWire, ProviderToolItemWire, ReasoningItemWire, ReasoningTextWire,
        ResponseErrorWire, ResponseReasoningConfigWire, ResponseStatus, ResponseUsageWire,
        ResponseWire, ResponsesReplayStatus, ResponsesStreamEvent, ResponsesStreamEventKind,
        StreamEventWire, ToolCallerWire, UnknownContentPartWire, UnknownOutputItemWire,
    };
}

/// Experimental provider-native contracts that are intentionally outside the stable families.
pub mod experimental {
    /// OpenAI Responses beta APIs.
    pub mod responses {
        pub use super::super::persistent_reasoning::{
            OpenAiPersistentReasoning, OpenAiPersistentReasoningDeadline,
        };
    }
    /// Provider-native OpenAI Skills directory lifecycle.
    pub mod skills {
        pub use crate::configured::resources::skills::{
            OpenAiSkillFile, OpenAiSkillListOptions, OpenAiSkillUpload, OpenAiSkillVersionUpload,
            OpenAiSkills, OpenAiSkillsProviderExt,
        };
        pub use siumai_protocol_openai::experimental::skills::{
            OpenAiDeletedSkill, OpenAiDeletedSkillVersion, OpenAiSkill, OpenAiSkillUpdateRequest,
            OpenAiSkillVersion,
        };
    }

    /// Typed OpenAI Realtime and Realtime Translation sessions.
    #[cfg(feature = "openai-realtime")]
    pub mod realtime {
        pub use crate::configured::{
            OPENAI_REALTIME_CLIENT_SECRETS_URL, OPENAI_REALTIME_MODEL,
            OPENAI_REALTIME_TRANSCRIPTION_MODEL, OPENAI_REALTIME_TRANSCRIPTION_SOURCE_URL,
            OPENAI_REALTIME_TRANSCRIPTION_WEBSOCKET_URL,
            OPENAI_REALTIME_TRANSLATION_CLIENT_SECRETS_URL, OPENAI_REALTIME_TRANSLATION_MODEL,
            OPENAI_REALTIME_TRANSLATION_SOURCE_URL, OPENAI_REALTIME_TRANSLATION_WEBRTC_CALLS_URL,
            OPENAI_REALTIME_TRANSLATION_WEBSOCKET_URL, OPENAI_REALTIME_WEBRTC_CALLS_URL,
            OPENAI_REALTIME_WEBRTC_DATA_CHANNEL, OPENAI_REALTIME_WEBSOCKET_SOURCE_URL,
            OPENAI_REALTIME_WEBSOCKET_URL, OpenAiRealtimeBootstrapMetadata,
            OpenAiRealtimeClientSecretExpiry, OpenAiRealtimeClientSecretExpiryAnchor,
            OpenAiRealtimeClientSecretRequest, OpenAiRealtimeClientSecretResource,
            OpenAiRealtimeConfig, OpenAiRealtimeConfigError, OpenAiRealtimeEndpoint,
            OpenAiRealtimeEndpointKind, OpenAiRealtimeInbound, OpenAiRealtimeResource,
            OpenAiRealtimeResourceError, OpenAiRealtimeRoute, OpenAiRealtimeSession,
            OpenAiRealtimeTranscriptionConfig, OpenAiRealtimeTranscriptionDelay,
            OpenAiTranslationConfig, OpenAiTranslationInbound, OpenAiTranslationSession,
        };
        pub use siumai_protocol_openai::realtime::{
            DecodedRealtimeEvent, FunctionCallArgumentsDeltaEvent, FunctionCallArgumentsDoneEvent,
            IncompleteFunctionCall, OpenAiRealtimeClientEvent, OpenAiRealtimeServerError,
            OpenAiRealtimeServerEvent, OpenAiTranslationClientEvent, OpenAiTranslationServerEvent,
            RealtimeCodecError, RealtimeCodecLimits, RealtimeResponseDoneEvent,
            RealtimeResponseStatus, TranslationAudioDeltaEvent, TranslationSessionState,
            UnknownRealtimeEvent,
        };

        /// Connector seams for custom transports and deterministic integration tests.
        pub mod advanced {
            pub use crate::configured::realtime::{
                OpenAiRealtimeConnectRequest, OpenAiRealtimeConnector, OpenAiRealtimeSocket,
                OpenAiRealtimeSocketReceiver, OpenAiRealtimeSocketSender, OpenAiWebSocketConnector,
            };
        }
    }

    /// Persistent provider-owned Responses WebSocket sessions.
    #[cfg(feature = "openai-responses-websocket")]
    pub mod responses_websocket {
        pub use crate::configured::{
            OPENAI_RESPONSES_WEBSOCKET_URL, OpenAiResponsesWarmUpFrame,
            OpenAiResponsesWarmUpOutcome, OpenAiResponsesWebSocketConfig,
            OpenAiResponsesWebSocketConfigError, OpenAiResponsesWebSocketEvent,
            OpenAiResponsesWebSocketSession, OpenAiResponsesWebSocketSubmissionState,
            OpenAiResponsesWebSocketTurn, OpenAiResponsesWebSocketTurnKind,
        };
    }
}
