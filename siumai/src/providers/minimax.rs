//! Curated MiniMax provider facade.

crate::selectors::vendor_selectors! {
    MINIMAX_SLOT;
    /// Select a MiniMax image model using `MINIMAX_API_KEY`.
    image: ImageSelector,
    /// Select a MiniMax speech model using `MINIMAX_API_KEY`.
    speech: SpeechSelector,
    /// Select a MiniMax video generation model using `MINIMAX_API_KEY`.
    video: VideoSelector,
}

pub use siumai_providers_compat::minimax::{
    MinimaxAnnotationResolver, MinimaxChatCompletionsOptions, MinimaxConfigError,
    MinimaxContentCache, MinimaxCredential, MinimaxCredentialError, MinimaxImageModel,
    MinimaxLanguageApi, MinimaxLanguageModel, MinimaxLanguageProfileError, MinimaxMessageCache,
    MinimaxMessagesOptions, MinimaxProvider, MinimaxProviderBuilder, MinimaxReasoningEffort,
    MinimaxResponsesOptions, MinimaxResponsesReasoning, MinimaxServiceTier, MinimaxSpeechModel,
    MinimaxThinking, MinimaxToolCache,
};

/// Known MiniMax language, image, music, speech, and video model constants.
pub mod models {
    pub use siumai_providers_compat::minimax::models::{
        ALL_LANGUAGE, MINIMAX_M2, MINIMAX_M2_1, MINIMAX_M2_1_HIGHSPEED, MINIMAX_M2_5,
        MINIMAX_M2_5_HIGHSPEED, MINIMAX_M2_7, MINIMAX_M2_7_HIGHSPEED, MINIMAX_M3,
        MINIMAX_M3_1_FLASH, MINIMAX_M4, MODEL_CATALOG_SOURCE, MODEL_CATALOG_VERIFIED_ON, image,
        music, speech, video,
    };
}

/// Typed MiniMax options for Chat Completions, Responses, and Messages modes.
pub mod options {
    pub use siumai_providers_compat::minimax::{
        MinimaxChatCompletionsOptions, MinimaxMessagesOptions, MinimaxReasoningEffort,
        MinimaxResponsesOptions, MinimaxResponsesReasoning, MinimaxServiceTier, MinimaxThinking,
    };
}

/// MiniMax-native media and resource APIs.
pub mod resources {
    pub use siumai_providers_compat::minimax::resources::*;
}
