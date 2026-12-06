//! Wire mapping for Google's Legacy Generate Content API mode.
//!
//! "Legacy" describes Google's current product posture. The wire endpoints in
//! this module remain published by the stable v1 discovery document.

mod controls;
mod language;
mod stream;

pub(crate) use language::partial_output;

pub use controls::{
    GenerateContentGoogleSearchConfig, GenerateContentHarmBlockMethod,
    GenerateContentHarmBlockThreshold, GenerateContentHarmCategory, GenerateContentHostedTool,
    GenerateContentMediaResolution, GenerateContentPhishBlockThreshold,
    GenerateContentSafetySetting, GenerateContentSearchTypes, valid_developer_cached_content_name,
    valid_vertex_cached_content_name, validate_hosted_tools, validate_safety_settings,
};
pub use language::{
    DecodedGenerateContent, GENERATE_CONTENT_PART_KIND, GenerateContentLanguageConfig,
    GenerateContentServiceTier, GenerateContentThinkingConfig, GenerateContentThinkingLevel,
    LEGACY_STABLE_V1_GENERATE_CONTENT_TARGET, LEGACY_STABLE_V1_STREAM_GENERATE_CONTENT_TARGET,
    decode_language_response, encode_cached_content_context,
    encode_cached_content_context_with_limit, encode_language_request,
};
pub use stream::GenerateContentStreamDecoder;
