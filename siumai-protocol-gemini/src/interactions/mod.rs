//! Stable Gemini Interactions protocol mapping.

mod controls;
mod image;
mod language;
mod speech;
mod stream;

pub use controls::{
    InteractionHostedTool, InteractionMcpServerTool, InteractionSearchType, InteractionServiceTier,
    InteractionVideoProcessing, InteractionVideoProcessingMode, validate_hosted_tools,
};
pub use image::{
    ImageAspectRatio, ImageBackground, ImageDelivery, ImageMimeType, ImageResponseFormat,
    ImageSize, STABLE_V1_CREATE_TARGET, decode_image_response, encode_image_request,
};
pub use language::{
    DecodedInteraction, INTERACTIONS_CONTENT_KIND, INTERACTIONS_STEP_KIND,
    InteractionLanguageConfig, InteractionStatus, InteractionStorage, InteractionThinkingLevel,
    InteractionThinkingSummaries, STABLE_V1_LANGUAGE_TARGET, decode_interaction_resource,
    decode_language_response, encode_language_request, encode_language_request_with_tools,
    valid_interaction_id,
};
pub use speech::{
    InteractionSpeechConfig, InteractionSpeechFormat, V1BETA_SPEECH_TARGET, decode_speech_response,
    encode_speech_request, encode_speech_turn_request,
};
pub use stream::InteractionsStreamDecoder;
