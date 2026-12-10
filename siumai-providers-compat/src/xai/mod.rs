//! Rust-first xAI provider for Siumai.
//!
//! The configured provider is long-lived and model-independent. Language handles default to the
//! xAI Responses API, while Chat Completions remains explicit.

mod files;
mod language;
mod media;
mod models;
mod provider;
pub mod provider_options;
pub mod providers;
pub mod tools;
mod video;

pub use crate::openai_compatible::{CredentialSourceError, DynamicCredentialSource};
pub use provider_options::{
    NewsSearchSource, RssSearchSource, SearchMode, SearchSource, WebSearchSource, XSearchSource,
    XaiChatOptions, XaiChatReasoningEffort, XaiReasoningSummary, XaiResponseInclude,
    XaiResponsesOptions, XaiResponsesReasoningEffort, XaiSearchParameters, XaiServiceTier,
};
pub use providers::xai::{
    XaiConfigError, XaiCredential, XaiDeletedFile, XaiErrorData, XaiErrorPayload, XaiFile,
    XaiFileContent, XaiFileId, XaiFileList, XaiFileListOptions, XaiFileOrder, XaiFileUpload,
    XaiFiles, XaiImageModel, XaiLanguageApi, XaiLanguageModel, XaiProvider, XaiProviderBuilder,
    XaiSpeechModel, XaiTranscriptionModel, XaiVideoArtifact, XaiVideoAspectRatio,
    XaiVideoCreateRequest, XaiVideoImage, XaiVideoJob, XaiVideoJobId, XaiVideoJobState,
    XaiVideoJobs, XaiVideoModel, XaiVideoResolution,
};
