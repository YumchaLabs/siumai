//! Curated Groq provider facade.

pub use siumai_providers_compat::groq::{
    BearerCredential, CredentialRequest, CredentialSourceError, DynamicCredentialSource, GroqAudio,
    GroqAudioResponse, GroqConfigError, GroqCredential, GroqLanguageApi, GroqLanguageModel,
    GroqProvider, GroqProviderBuilder, GroqSpeechModel, GroqTranscriptionModel,
    GroqUrlAudioRequest,
};

pub mod models {
    pub use siumai_providers_compat::groq::models::{
        CURRENT_SPEECH_MODELS, DEFAULT_SPEECH, VERIFIED_ON, language, preview, speech,
        transcription,
    };
}

pub mod options {
    pub use siumai_providers_compat::groq::{
        GroqLanguageOptions, GroqReasoningEffort, GroqReasoningFormat, GroqResponsesOptions,
        GroqResponsesServiceTier, GroqServiceTier, GroqTimestampGranularity,
        GroqTranscriptionOptions, GroqTranscriptionResponseFormat,
    };
}

pub mod metadata {
    pub use siumai_providers_compat::groq::{
        GroqLanguageMetadata, GroqLanguageResponseExt, GroqMcpOutput, GroqMcpOutputKind,
        GroqTranscriptionMetadata, GroqTranscriptionResponseExt,
    };
}

pub mod tools {
    pub use siumai_providers_compat::groq::tools::{
        browser_search, code_execution, responses_browser_search, responses_code_execution,
        responses_remote_mcp,
    };
    pub use siumai_providers_compat::groq::{GroqMcpApproval, GroqRemoteMcpTool};
}
