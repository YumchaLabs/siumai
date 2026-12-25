//! Native Google Gemini provider integration for Siumai.
//!
//! `siumai-provider-gemini` owns Google Gemini authentication, official endpoint policy, model
//! handles across both the modern Interactions API and the classic Generate Content API, typed
//! provider options, and Gemini-native resource clients.
//!
//! # Primary Entry Points
//!
//! - [`GeminiProvider`] / [`GeminiProviderBuilder`] — synchronous, network-free provider setup via
//!   [`GeminiProvider::from_env`] or [`GeminiProvider::builder`] with [`GeminiCredential`].
//! - **Language models**: [`GeminiProvider::language`] and [`GeminiProvider::interactions`] target
//!   the modern Interactions API ([`GeminiLanguageModel`], [`GeminiInteractionsOptions`]), while
//!   [`GeminiProvider::generate_content`] targets classic Generate Content
//!   ([`GeminiGenerateContentModel`], [`GeminiGenerateContentOptions`]).
//! - **Multimodal & media families**: [`GeminiEmbeddingModel`], [`GeminiMultimodalEmbeddingModel`],
//!   [`GeminiImageModel`], [`GeminiSpeechModel`], and [`GeminiVideoModel`] (backed by Veo).
//! - **Native resources**: [`GeminiProvider::files`] ([`GeminiFiles`]),
//!   [`GeminiProvider::cached_contents`] ([`GeminiCachedContents`]), [`GeminiProvider::veo`]
//!   ([`GeminiVeo`]), and [`GeminiProvider::models`] ([`GeminiModels`]).
//!
//! # Optional Features
//!
//! - `vertex` — enables the `vertex` module (`VertexGeminiProvider`, `VertexGeminiProviderBuilder`,
//!   Google bearer authentication, regional/global Vertex endpoints, and Vertex-specific Generate
//!   Content, Imagen, embedding, and Veo options).
#![deny(unsafe_code)]

mod cached_contents;
mod embedding;
mod files;
mod generate_content;
mod http;
mod image;
mod language;
mod models;
mod multimodal_embedding;
mod options;
mod profile;
mod provider;
mod remote_models;
mod speech;
mod veo;

#[cfg(feature = "vertex")]
pub mod vertex;

#[cfg(test)]
fn request_target(target: impl Into<String>) -> impl wiremock::Match {
    let target = target.into();
    move |request: &wiremock::Request| {
        let (path, query) = target
            .split_once('?')
            .map_or((target.as_str(), None), |(path, query)| (path, Some(query)));
        request.url.path() == path && request.url.query() == query
    }
}

pub use cached_contents::{
    GeminiCachedContent, GeminiCachedContentExpiration, GeminiCachedContentListQuery,
    GeminiCachedContentName, GeminiCachedContentNameError, GeminiCachedContentPage,
    GeminiCachedContentUsageMetadata, GeminiCachedContents, GeminiCreateCachedContentRequest,
};
pub use embedding::{
    GEMINI_EMBEDDING_001, GEMINI_EMBEDDING_2, GEMINI_EMBEDDING_API_MODE_ID, GeminiEmbeddingModel,
    GeminiEmbeddingOptions, GeminiEmbeddingTaskType,
};
pub use files::{
    GeminiDownloadUri, GeminiFile, GeminiFileListQuery, GeminiFileName, GeminiFileNameError,
    GeminiFilePage, GeminiFilePollOptions, GeminiFileProcessingError, GeminiFileSource,
    GeminiFileState, GeminiFileUploadRequest, GeminiFiles,
};
pub use generate_content::{
    GEMINI_GENERATE_CONTENT_API_MODE_ID, GeminiGenerateContentCacheControl,
    GeminiGenerateContentCacheControlMode, GeminiGenerateContentControls,
    GeminiGenerateContentGoogleSearchConfig, GeminiGenerateContentHarmBlockMethod,
    GeminiGenerateContentHarmBlockThreshold, GeminiGenerateContentHarmCategory,
    GeminiGenerateContentHostedTool, GeminiGenerateContentMediaProcessing,
    GeminiGenerateContentMediaProcessingMode, GeminiGenerateContentMediaResolution,
    GeminiGenerateContentModel, GeminiGenerateContentOptions,
    GeminiGenerateContentPhishBlockThreshold, GeminiGenerateContentSafetySetting,
    GeminiGenerateContentSearchTypes, GeminiGenerateContentServiceTier,
    GeminiGenerateContentThinking, GeminiGenerateContentThinkingLevel,
};
pub use image::GeminiImageModel;
pub use language::GeminiLanguageModel;
pub use models::{
    GEMINI_2_0_FLASH, GEMINI_2_5_FLASH, GEMINI_2_5_FLASH_IMAGE, GEMINI_2_5_FLASH_LITE,
    GEMINI_2_5_PRO, GEMINI_3_1_FLASH_IMAGE, GEMINI_3_1_FLASH_IMAGE_PREVIEW, GEMINI_3_1_FLASH_LITE,
    GEMINI_3_1_FLASH_LITE_IMAGE, GEMINI_3_1_FLASH_LITE_PREVIEW, GEMINI_3_1_PRO_PREVIEW,
    GEMINI_3_5_FLASH, GEMINI_3_5_FLASH_LITE, GEMINI_3_6_FLASH, GEMINI_3_7_FLASH, GEMINI_3_8_FLASH,
    GEMINI_3_FLASH_PREVIEW, GEMINI_3_PRO_IMAGE, GEMINI_3_PRO_IMAGE_PREVIEW, GEMINI_3_PRO_PREVIEW,
    GEMINI_4_ARGON, GEMINI_4_CARBON, GEMINI_4_HYDROGEN, GEMINI_4_NEON, GEMINI_EMBEDDING_2_PREVIEW,
    GEMINI_HELIUM, GEMINI_NANO_BANANA_2_1, GEMINI_NANO_BANANA_3, current_image_models,
    current_interactions_models,
};
pub use multimodal_embedding::{
    GEMINI_MULTIMODAL_EMBEDDING_API_MODE_ID, GeminiMultimodalEmbeddingModel,
};
pub use options::{
    GeminiImageAspectRatio, GeminiImageOptions, GeminiImageSize, GeminiInteractionStorage,
    GeminiInteractionsControls, GeminiInteractionsHostedTool, GeminiInteractionsMcpServerTool,
    GeminiInteractionsOptions, GeminiInteractionsSearchType, GeminiInteractionsServiceTier,
    GeminiInteractionsVideoProcessing, GeminiInteractionsVideoProcessingMode, GeminiThinkingLevel,
    GeminiThinkingSummaries,
};
pub use profile::{GeminiProfile, GeminiProfileError};
pub use provider::{GeminiConfigError, GeminiCredential, GeminiProvider, GeminiProviderBuilder};
pub use remote_models::{
    GeminiModelInfo, GeminiModelListPage, GeminiModelListRequest, GeminiModels,
};
pub use siumai_protocol_gemini::generate_content::DecodedGenerateContent as GeminiDecodedGenerateContent;
pub use siumai_protocol_gemini::interactions::{
    DecodedInteraction as GeminiDecodedInteraction, ImageBackground as GeminiImageBackground,
    InteractionStatus as GeminiInteractionStatus,
};
pub use siumai_protocol_gemini::multimodal_embedding::{
    GeminiEmbeddingContentPart, GeminiEmbeddingModalityUsage, GeminiMultimodalEmbeddingRequest,
    GeminiMultimodalEmbeddingResponse,
};
pub use speech::{
    GEMINI_2_5_FLASH_PREVIEW_TTS, GEMINI_2_5_PRO_PREVIEW_TTS, GEMINI_3_1_FLASH_TTS_PREVIEW,
    GEMINI_3_8_FLASH_LITE_TTS, GEMINI_3_8_FLASH_TTS, GEMINI_SPEECH_API_MODE_ID, GeminiSpeechModel,
    GeminiSpeechOptions, GeminiSpeechStyle,
};
pub use veo::{
    GeminiGeneratedVideo, GeminiGeneratedVideoUri, GeminiVeo, GeminiVeoAspectRatio,
    GeminiVeoConfig, GeminiVeoFailure, GeminiVeoImage, GeminiVeoOperation,
    GeminiVeoOperationMetadata, GeminiVeoOperationRef, GeminiVeoOperationState,
    GeminiVeoPersonGeneration, GeminiVeoRequest, GeminiVeoResolution, GeminiVeoResult,
    GeminiVeoSource, GeminiVideoModel, VEO_2_0_GENERATE_001, VEO_3_0_FAST_GENERATE_001,
    VEO_3_0_GENERATE_001, VEO_3_1_FAST_GENERATE_PREVIEW, VEO_3_1_GENERATE, VEO_3_1_GENERATE_001,
    VEO_3_1_GENERATE_PREVIEW, VEO_3_1_LITE_GENERATE_PREVIEW,
};
