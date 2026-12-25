//! Curated Groq provider facade.

crate::selectors::vendor_selectors! {
    GROQ_SLOT;
    /// Select a Groq speech model using `GROQ_API_KEY`.
    speech: SpeechSelector,
    /// Select a Groq transcription model using `GROQ_API_KEY`.
    transcription: TranscriptionSelector,
}

pub use siumai_providers_compat::groq::{
    BearerCredential, CredentialRequest, CredentialSourceError, DynamicCredentialSource, GroqAudio,
    GroqAudioResponse, GroqConfigError, GroqCredential, GroqLanguageApi, GroqLanguageModel,
    GroqProvider, GroqProviderBuilder, GroqSpeechModel, GroqTranscriptionModel,
    GroqUrlAudioRequest,
};

/// Known Groq language, speech, and transcription model constants.
pub mod models {
    pub use siumai_providers_compat::groq::models::{
        CURRENT_SPEECH_MODELS, DEFAULT_SPEECH, VERIFIED_ON, language, preview, speech,
        transcription,
    };
}

/// Typed Groq options for language, Responses, and transcription calls.
pub mod options {
    pub use siumai_providers_compat::groq::{
        GroqLanguageOptions, GroqReasoningEffort, GroqReasoningFormat, GroqResponsesOptions,
        GroqResponsesServiceTier, GroqServiceTier, GroqTimestampGranularity,
        GroqTranscriptionOptions, GroqTranscriptionResponseFormat,
    };
}

/// Typed Groq response metadata extensions and remote MCP output helpers.
pub mod metadata {
    pub use siumai_providers_compat::groq::{
        GroqLanguageMetadata, GroqLanguageResponseExt, GroqMcpOutput, GroqMcpOutputKind,
        GroqTranscriptionMetadata, GroqTranscriptionResponseExt,
    };
}

/// Groq hosted tools (browser search, code execution, and remote MCP).
pub mod tools {
    pub use siumai_providers_compat::groq::tools::{
        browser_search, code_execution, responses_browser_search, responses_code_execution,
        responses_remote_mcp,
    };
    pub use siumai_providers_compat::groq::{GroqMcpApproval, GroqRemoteMcpTool};
}
