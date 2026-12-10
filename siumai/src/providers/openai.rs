//! Curated OpenAI provider facade.

crate::selectors::vendor_selectors! {
    OPENAI_SLOT;
    /// Select an OpenAI embedding model using the shared OpenAI provider.
    embedding: EmbeddingSelector,
    /// Select an OpenAI image model using the shared OpenAI provider.
    image: ImageSelector,
    /// Select an OpenAI image editing model using the shared OpenAI provider.
    image_edit: ImageEditSelector,
    /// Select an OpenAI speech model using the shared OpenAI provider.
    speech: SpeechSelector,
    /// Select an OpenAI transcription model using the shared OpenAI provider.
    transcription: TranscriptionSelector,
}

pub use siumai_provider_openai::{
    OpenAiApiMode, OpenAiConfigError, OpenAiCredential, OpenAiCredentialError, OpenAiProfile,
    OpenAiProvider, OpenAiProviderBuilder,
};

pub mod models {
    pub use siumai_provider_openai::{
        GPT_5_5, GPT_5_5_PRO, GPT_5_6, GPT_5_6_LUNA, GPT_5_6_SOL, GPT_5_6_TERRA, GPT_6_1_SOL,
        GPT_6_1_TERRA, GPT_6_2_ASTRA, GPT_6_2_SOL, GPT_6_ASTRA, GPT_6_LUNA, GPT_6_SOL,
        GPT_AUDIO_1_5, GPT_LIVE_1_1, GPT_LIVE_TRANSCRIBE, GPT_REALTIME_2_1, GPT_REALTIME_2_1_MINI,
        OpenAiModelClass, OpenAiModelShutdown, classify_model, model_shutdown_advisory,
    };
}

pub mod common {
    pub use siumai_provider_openai::{
        OpenAiReasoningEffort, OpenAiServiceTier, OpenAiTextVerbosity,
    };
}

pub mod chat_completions {
    pub use super::common::{OpenAiReasoningEffort, OpenAiServiceTier, OpenAiTextVerbosity};
    pub use siumai_provider_openai::{
        OpenAiApproximateLocation, OpenAiChatCompletionsModel, OpenAiChatCompletionsOptions,
        OpenAiChatWebSearchOptions, OpenAiWebSearchContextSize,
    };
}

pub mod prompt_cache {
    pub use siumai_provider_openai::prompt_cache::{
        OpenAiContentOptions, OpenAiPromptCacheMode, OpenAiPromptCacheOptions,
        OpenAiPromptCacheRetention, OpenAiPromptCacheTtl,
    };
}

pub mod embeddings {
    pub use siumai_provider_openai::{
        OpenAiEmbeddingModel, OpenAiEmbeddingOptions, TEXT_EMBEDDING_3_LARGE,
        TEXT_EMBEDDING_3_SMALL, TEXT_EMBEDDING_ADA_002,
    };
}

pub mod images {
    pub use siumai_provider_openai::{
        CHATGPT_IMAGE_LATEST, DALL_E_2, DALL_E_3, GPT_IMAGE_1, GPT_IMAGE_1_5,
        GPT_IMAGE_1_5_2025_12_16, GPT_IMAGE_1_MINI, GPT_IMAGE_2, GPT_IMAGE_2_5_FLARE,
        GPT_IMAGE_2_5_FLARE_2026_09_08, GPT_IMAGE_2_5_SUNBURST, GPT_IMAGE_2_5_SUNBURST_2026_09_08,
        GPT_IMAGE_2_6_FLARE, GPT_IMAGE_2_6_SUNBURST, GPT_IMAGE_2_2026_04_21, OpenAiImageBackground,
        OpenAiImageComplexity, OpenAiImageEditModel, OpenAiImageEditOptions,
        OpenAiImageEditQuality, OpenAiImageGenerationQuality, OpenAiImageInputFidelity,
        OpenAiImageModel, OpenAiImageModeration, OpenAiImageOptions, OpenAiImageOutputFormat,
        OpenAiImageResponseFormat, OpenAiImageStyle, OpenAiImageSvgOptions,
        OpenAiImageSvgReasoning,
    };
}

pub mod audio {
    pub mod speech {
        pub use siumai_provider_openai::{
            GPT_4O_MINI_TTS, GPT_4O_MINI_TTS_2025_03_20, GPT_4O_MINI_TTS_2025_12_15,
            OpenAiSpeechModel, OpenAiSpeechOptions, TTS_1, TTS_1_1106, TTS_1_HD, TTS_1_HD_1106,
        };
    }

    pub mod transcription {
        pub use siumai_provider_openai::{
            GPT_4O_MINI_TRANSCRIBE, GPT_4O_MINI_TRANSCRIBE_2025_03_20,
            GPT_4O_MINI_TRANSCRIBE_2025_12_15, GPT_4O_TRANSCRIBE, GPT_4O_TRANSCRIBE_DIARIZE,
            GPT_TRANSCRIBE, OpenAiTranscriptionChunkingStrategy, OpenAiTranscriptionInclude,
            OpenAiTranscriptionModel, OpenAiTranscriptionOptions,
            OpenAiTranscriptionResponseFormat, OpenAiTranscriptionSpeakerReference,
            OpenAiTranscriptionTimestampGranularity, WHISPER_1,
        };
    }
}

pub mod resources {
    pub mod batches {
        pub use siumai_provider_openai::{
            OpenAiBatch, OpenAiBatchCompletionWindow, OpenAiBatchCreateRequest,
            OpenAiBatchEndpoint, OpenAiBatchError, OpenAiBatchErrors, OpenAiBatchInputTokenDetails,
            OpenAiBatchListOptions, OpenAiBatchOutputTokenDetails, OpenAiBatchRequestCounts,
            OpenAiBatchStatus, OpenAiBatchUsage, OpenAiBatches,
        };
    }

    pub mod conversations {
        pub use siumai_provider_openai::{
            OpenAiConversation, OpenAiConversationCreateRequest, OpenAiConversationDeleted,
            OpenAiConversationInputItem, OpenAiConversationItem,
            OpenAiConversationItemsCreateRequest, OpenAiConversationItemsListOptions,
            OpenAiConversationRole, OpenAiConversationUpdateRequest, OpenAiConversations,
        };
    }

    pub mod files {
        pub use siumai_provider_openai::{
            OpenAiBinaryContent, OpenAiFile, OpenAiFileDeleted, OpenAiFileExpirationAnchor,
            OpenAiFileExpiresAfter, OpenAiFileListOptions, OpenAiFilePurpose, OpenAiFileUpload,
            OpenAiFileUploadPurpose, OpenAiFiles,
        };
    }

    pub mod vector_stores {
        pub use siumai_provider_openai::{
            OpenAiChunkingStrategy, OpenAiStaticChunkingSettings, OpenAiVectorStore,
            OpenAiVectorStoreCreateRequest, OpenAiVectorStoreDeleted, OpenAiVectorStoreExpiration,
            OpenAiVectorStoreExpirationAnchor, OpenAiVectorStoreFile,
            OpenAiVectorStoreFileAttachRequest, OpenAiVectorStoreFileCounts,
            OpenAiVectorStoreFileDeleted, OpenAiVectorStoreFileError,
            OpenAiVectorStoreFileListOptions, OpenAiVectorStoreFileStatusFilter,
            OpenAiVectorStoreListOptions, OpenAiVectorStoreUpdateRequest, OpenAiVectorStores,
        };
    }

    pub use siumai_provider_openai::{OpenAiCursorPage, OpenAiListOrder, OpenAiMetadata};
}

pub mod responses {
    pub use siumai_provider_openai::responses::{
        ResponsesReplayStatus, ResponsesStreamEvent, ResponsesStreamEventKind, StreamEventWire,
    };
    pub use siumai_provider_openai::{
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
    pub use siumai_provider_openai::{
        OpenAiBackgroundResponse, OpenAiContextManagement, OpenAiDeletedResponse,
        OpenAiFunctionToolOptions, OpenAiReasoning, OpenAiReasoningContext, OpenAiReasoningEffort,
        OpenAiReasoningMode, OpenAiReasoningSummary, OpenAiResponseInclude,
        OpenAiResponsesCompactRequest, OpenAiResponsesCompaction, OpenAiResponsesInputItemsOptions,
        OpenAiResponsesInputItemsOrder, OpenAiResponsesInputItemsPage,
        OpenAiResponsesInputTokenCount, OpenAiResponsesInputTokenCountRequest,
        OpenAiResponsesModel, OpenAiResponsesOptions, OpenAiResponsesResource,
        OpenAiResponsesResponse, OpenAiResponsesRetrieveOptions, OpenAiResponsesStream,
        OpenAiResponsesStreamFrame, OpenAiServiceTier, OpenAiTextVerbosity, OpenAiToolCaller,
        OpenAiTruncation,
    };
}

pub mod experimental {
    pub mod skills {
        pub use siumai_provider_openai::experimental::skills::{
            OpenAiDeletedSkill, OpenAiDeletedSkillVersion, OpenAiSkill, OpenAiSkillFile,
            OpenAiSkillListOptions, OpenAiSkillUpdateRequest, OpenAiSkillUpload,
            OpenAiSkillVersion, OpenAiSkillVersionUpload, OpenAiSkills, OpenAiSkillsProviderExt,
        };
    }

    #[cfg(feature = "openai-realtime")]
    pub mod realtime {
        pub use siumai_provider_openai::experimental::realtime::{
            DecodedRealtimeEvent, FunctionCallArgumentsDeltaEvent, FunctionCallArgumentsDoneEvent,
            IncompleteFunctionCall, OPENAI_REALTIME_CLIENT_SECRETS_URL, OPENAI_REALTIME_MODEL,
            OPENAI_REALTIME_TRANSLATION_CLIENT_SECRETS_URL, OPENAI_REALTIME_TRANSLATION_MODEL,
            OPENAI_REALTIME_TRANSLATION_SOURCE_URL, OPENAI_REALTIME_TRANSLATION_WEBRTC_CALLS_URL,
            OPENAI_REALTIME_TRANSLATION_WEBSOCKET_URL, OPENAI_REALTIME_WEBRTC_CALLS_URL,
            OPENAI_REALTIME_WEBRTC_DATA_CHANNEL, OPENAI_REALTIME_WEBSOCKET_SOURCE_URL,
            OPENAI_REALTIME_WEBSOCKET_URL, OpenAiRealtimeBootstrapMetadata,
            OpenAiRealtimeClientEvent, OpenAiRealtimeClientSecretExpiry,
            OpenAiRealtimeClientSecretExpiryAnchor, OpenAiRealtimeClientSecretRequest,
            OpenAiRealtimeClientSecretResource, OpenAiRealtimeConfig, OpenAiRealtimeConfigError,
            OpenAiRealtimeEndpoint, OpenAiRealtimeEndpointKind, OpenAiRealtimeInbound,
            OpenAiRealtimeResource, OpenAiRealtimeResourceError, OpenAiRealtimeRoute,
            OpenAiRealtimeServerError, OpenAiRealtimeServerEvent, OpenAiRealtimeSession,
            OpenAiTranslationClientEvent, OpenAiTranslationConfig, OpenAiTranslationInbound,
            OpenAiTranslationServerEvent, OpenAiTranslationSession, RealtimeCodecError,
            RealtimeCodecLimits, RealtimeResponseDoneEvent, RealtimeResponseStatus,
            TranslationAudioDeltaEvent, TranslationSessionState, UnknownRealtimeEvent,
        };

        pub mod advanced {
            pub use siumai_provider_openai::experimental::realtime::advanced::{
                OpenAiRealtimeConnectRequest, OpenAiRealtimeConnector, OpenAiRealtimeSocket,
                OpenAiRealtimeSocketReceiver, OpenAiRealtimeSocketSender, OpenAiWebSocketConnector,
            };
        }
    }

    #[cfg(feature = "openai-responses-websocket")]
    pub mod responses_websocket {
        pub use siumai_provider_openai::experimental::responses_websocket::{
            OPENAI_RESPONSES_WEBSOCKET_URL, OpenAiResponsesWarmUpFrame,
            OpenAiResponsesWarmUpOutcome, OpenAiResponsesWebSocketConfig,
            OpenAiResponsesWebSocketConfigError, OpenAiResponsesWebSocketEvent,
            OpenAiResponsesWebSocketSession, OpenAiResponsesWebSocketSubmissionState,
            OpenAiResponsesWebSocketTurn, OpenAiResponsesWebSocketTurnKind,
        };
    }
}
