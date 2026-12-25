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
    OpenAiApiMode, OpenAiConfigError, OpenAiCredential, OpenAiCredentialError,
    OpenAiLanguageCapabilities, OpenAiProfile, OpenAiProvider, OpenAiProviderBuilder,
};

/// Known OpenAI model identifier constants, classification, and shutdown advisories.
pub mod models {
    pub use siumai_provider_openai::{
        GPT_5_5, GPT_5_5_PRO, GPT_5_6, GPT_5_6_LUNA, GPT_5_6_SOL, GPT_5_6_TERRA, GPT_6_1_SOL,
        GPT_6_1_TERRA, GPT_6_2_ASTRA, GPT_6_2_SOL, GPT_6_3_ASTRA, GPT_6_ASTRA, GPT_6_LUNA,
        GPT_6_SOL, GPT_AUDIO_1_5, GPT_LIVE_1_1, GPT_LIVE_1_2, GPT_LIVE_TRANSCRIBE,
        GPT_REALTIME_2_1, GPT_REALTIME_2_1_MINI, OpenAiModelClass, OpenAiModelShutdown,
        classify_model, model_shutdown_advisory,
    };
}

/// Shared OpenAI request controls used across Chat Completions and Responses.
pub mod common {
    pub use siumai_provider_openai::{
        OpenAiReasoningEffort, OpenAiServiceTier, OpenAiTextVerbosity,
    };
}

/// OpenAI Chat Completions model handle and typed request options.
pub mod chat_completions {
    pub use super::common::{OpenAiReasoningEffort, OpenAiServiceTier, OpenAiTextVerbosity};
    pub use siumai_provider_openai::{
        OpenAiApproximateLocation, OpenAiChatCompletionsModel, OpenAiChatCompletionsOptions,
        OpenAiChatWebSearchOptions, OpenAiWebSearchContextSize,
    };
}

/// OpenAI prompt-cache options and content-level cache annotations.
pub mod prompt_cache {
    pub use siumai_provider_openai::prompt_cache::{
        OpenAiContentOptions, OpenAiPromptCacheMode, OpenAiPromptCacheOptions,
        OpenAiPromptCacheRetention, OpenAiPromptCacheTtl,
    };
}

/// OpenAI text embedding model handle, options, and model constants.
pub mod embeddings {
    pub use siumai_provider_openai::{
        OpenAiEmbeddingModel, OpenAiEmbeddingOptions, TEXT_EMBEDDING_3_LARGE,
        TEXT_EMBEDDING_3_SMALL, TEXT_EMBEDDING_ADA_002,
    };
}

/// OpenAI image generation and image editing models, options, and constants.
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

/// OpenAI buffered speech synthesis and audio transcription APIs.
pub mod audio {
    /// OpenAI text-to-speech model handle, options, and model constants.
    pub mod speech {
        pub use siumai_provider_openai::{
            GPT_4O_MINI_TTS, GPT_4O_MINI_TTS_2025_03_20, GPT_4O_MINI_TTS_2025_12_15,
            OpenAiSpeechModel, OpenAiSpeechOptions, TTS_1, TTS_1_1106, TTS_1_HD, TTS_1_HD_1106,
        };
    }

    /// OpenAI audio transcription model handle, options, and model constants.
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

/// OpenAI-native REST resource APIs (batches, conversations, files, models, and vector stores).
pub mod resources {
    /// OpenAI Batch API resource client and typed batch records.
    pub mod batches {
        pub use siumai_provider_openai::{
            OpenAiBatch, OpenAiBatchCompletionWindow, OpenAiBatchCreateRequest,
            OpenAiBatchEndpoint, OpenAiBatchError, OpenAiBatchErrors, OpenAiBatchInputTokenDetails,
            OpenAiBatchListOptions, OpenAiBatchOutputTokenDetails, OpenAiBatchRequestCounts,
            OpenAiBatchStatus, OpenAiBatchUsage, OpenAiBatches,
        };
    }

    /// OpenAI Conversations resource client and item types.
    pub mod conversations {
        pub use siumai_provider_openai::{
            OpenAiConversation, OpenAiConversationCreateRequest, OpenAiConversationDeleted,
            OpenAiConversationInputItem, OpenAiConversationItem,
            OpenAiConversationItemsCreateRequest, OpenAiConversationItemsListOptions,
            OpenAiConversationRole, OpenAiConversationUpdateRequest, OpenAiConversations,
        };
    }

    /// OpenAI Files upload, download, and reference types.
    pub mod files {
        pub use siumai_provider_openai::{
            OpenAiBinaryContent, OpenAiFile, OpenAiFileDeleted, OpenAiFileExpirationAnchor,
            OpenAiFileExpiresAfter, OpenAiFileListOptions, OpenAiFilePurpose, OpenAiFileReference,
            OpenAiFileUpload, OpenAiFileUploadPurpose, OpenAiFiles,
        };
    }

    /// OpenAI remote model catalog client and model object types.
    pub mod remote_models {
        pub use siumai_provider_openai::{OpenAiModelObject, OpenAiModels};
    }

    /// OpenAI Vector Stores resource client and chunking configuration types.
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

    pub use siumai_provider_openai::{
        OpenAiCursorPage, OpenAiListOrder, OpenAiMetadata, OpenAiModelObject, OpenAiModels,
    };
}

/// OpenAI Responses models, content annotations, and native resources.
///
/// Pass `LanguageRequest` to `generate_native`, `stream_native`, or `create_background`.
/// For ordered continuation with `OpenAiResponsesInput`, use their `_input` variants.
///
/// Inspect image results while keeping the original items available for replay.
///
/// ```
/// use siumai::core::LanguageResponse;
/// use siumai::openai::responses::{OpenAiWebSearchResponseExt, OpenAiWebSearchResult};
///
/// fn first_image(response: &LanguageResponse) -> Option<&str> {
///     response.openai_web_search_results().find_map(|result| match result {
///         OpenAiWebSearchResult::Image { image_url, .. } => Some(image_url),
///         _ => None,
///     })
/// }
/// ```
///
/// Bind an uploaded recording to the configured provider before adding it to a user message.
///
/// ```
/// use siumai::core::{LanguageRequest, Message, MessagePart, MessageRole, ReplayDomain, ReplayDomainId};
/// use siumai::openai::models::GPT_6_3_ASTRA;
/// use siumai::openai::responses::{
///     OpenAiAudioInputOptions, OpenAiResponsesContentOptions, OpenAiResponsesMediaIntent,
/// };
/// use siumai::openai::{OpenAiCredential, OpenAiProvider};
///
/// let domain = ReplayDomain::official(ReplayDomainId::new("official")?)
///     .with_caller_scope(ReplayDomainId::new("example-project")?);
/// let provider = OpenAiProvider::builder(OpenAiCredential::api_key("example-key"))
///     .with_replay_domain(domain)
///     .build()?;
/// let model = provider.responses(GPT_6_3_ASTRA)?;
/// let file = provider.files().reference("file-recording")?;
/// let options = OpenAiResponsesContentOptions::new().with_media(
///     OpenAiResponsesMediaIntent::Audio(OpenAiAudioInputOptions::from_file(file)),
/// );
/// let recording = MessagePart::text("").with_provider_annotation(&options)?;
/// let request = LanguageRequest::new(vec![Message::new(
///     MessageRole::User,
///     [recording, MessagePart::text("Summarize the recording.")],
/// )]);
/// # let _ = (model, request);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod responses {
    pub use siumai_provider_openai::responses::{
        OpenAiClientVideoOutput, OpenAiResponsesInput, OpenAiResponsesOutputBatch,
        OpenAiVideoAudio, OpenAiVideoCacheBreakpoint, OpenAiVideoCrop, OpenAiVideoFrame,
        OpenAiVideoFrameOptions, OpenAiVideoFrameSize, OpenAiVideoId, OpenAiVideoItem,
        OpenAiVideoMedia, OpenAiVideoMetadata, OpenAiVideoMetadataCall,
        OpenAiVideoMetadataCallOutput, OpenAiVideoModality, OpenAiVideoReadCall,
        OpenAiVideoReadCallOutput, OpenAiVideoReadExecution, OpenAiVideoReadTool,
        OpenAiVideoReference, OpenAiVideoResult, OpenAiWebSearchResponseExt, OpenAiWebSearchResult,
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
        OpenAiAudioInputFormat, OpenAiAudioInputOptions, OpenAiBackgroundResponse,
        OpenAiContextManagement, OpenAiDeletedResponse, OpenAiFileReference,
        OpenAiFunctionToolOptions, OpenAiReasoning, OpenAiReasoningContext, OpenAiReasoningEffort,
        OpenAiReasoningMode, OpenAiReasoningSummary, OpenAiResponseInclude,
        OpenAiResponsesCompactRequest, OpenAiResponsesCompaction, OpenAiResponsesContentOptions,
        OpenAiResponsesInputItemsOptions, OpenAiResponsesInputItemsOrder,
        OpenAiResponsesInputItemsPage, OpenAiResponsesInputTokenCount,
        OpenAiResponsesInputTokenCountRequest, OpenAiResponsesMediaIntent, OpenAiResponsesModel,
        OpenAiResponsesOptions, OpenAiResponsesResource, OpenAiResponsesResponse,
        OpenAiResponsesRetrieveOptions, OpenAiResponsesStream, OpenAiResponsesStreamFrame,
        OpenAiResponsesStreamOptions, OpenAiServiceTier, OpenAiTextVerbosity, OpenAiToolCaller,
        OpenAiTruncation, ResponsesMessagePhase, SystemMessageMode,
    };
}

/// Explicit opt-in namespace for unstable OpenAI APIs (skills, Realtime, Responses WebSocket).
pub mod experimental {
    /// OpenAI Responses beta APIs.
    pub mod responses {
        pub use siumai_provider_openai::experimental::responses::{
            OpenAiPersistentReasoning, OpenAiPersistentReasoningDeadline,
        };
    }
    /// OpenAI Skills directory and version management APIs.
    pub mod skills {
        pub use siumai_provider_openai::experimental::skills::{
            OpenAiDeletedSkill, OpenAiDeletedSkillVersion, OpenAiSkill, OpenAiSkillFile,
            OpenAiSkillListOptions, OpenAiSkillUpdateRequest, OpenAiSkillUpload,
            OpenAiSkillVersion, OpenAiSkillVersionUpload, OpenAiSkills, OpenAiSkillsProviderExt,
        };
    }

    /// OpenAI Realtime and Realtime Translation WebSocket sessions (`openai-realtime` feature).
    #[cfg(feature = "openai-realtime")]
    pub mod realtime {
        pub use siumai_provider_openai::experimental::realtime::{
            DecodedRealtimeEvent, FunctionCallArgumentsDeltaEvent, FunctionCallArgumentsDoneEvent,
            IncompleteFunctionCall, OPENAI_REALTIME_CLIENT_SECRETS_URL, OPENAI_REALTIME_MODEL,
            OPENAI_REALTIME_TRANSCRIPTION_MODEL, OPENAI_REALTIME_TRANSCRIPTION_SOURCE_URL,
            OPENAI_REALTIME_TRANSCRIPTION_WEBSOCKET_URL,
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
            OpenAiRealtimeTranscriptionConfig, OpenAiRealtimeTranscriptionDelay,
            OpenAiTranslationClientEvent, OpenAiTranslationConfig, OpenAiTranslationInbound,
            OpenAiTranslationServerEvent, OpenAiTranslationSession, RealtimeCodecError,
            RealtimeCodecLimits, RealtimeResponseDoneEvent, RealtimeResponseStatus,
            TranslationAudioDeltaEvent, TranslationSessionState, UnknownRealtimeEvent,
        };

        /// Low-level connector and socket primitives for custom Realtime transports.
        pub mod advanced {
            pub use siumai_provider_openai::experimental::realtime::advanced::{
                OpenAiRealtimeConnectRequest, OpenAiRealtimeConnector, OpenAiRealtimeSocket,
                OpenAiRealtimeSocketReceiver, OpenAiRealtimeSocketSender, OpenAiWebSocketConnector,
            };
        }
    }

    /// Persistent OpenAI Responses WebSocket sessions (`openai-responses-websocket` feature).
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
