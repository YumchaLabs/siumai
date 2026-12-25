//! HTTP-independent request, response, and SSE codecs for Google's Generate Content API.
//!
//! "Legacy" describes Google's current product posture. The wire endpoints in
//! this module remain published by the stable v1 discovery document.
//!
//! A gateway supplies the model and streaming mode from its route, then passes
//! the portable request to a language model. Use the corresponding codec to send
//! downstream JSON or SSE. SSE integrations write the returned frames in order
//! and call `finish` when the upstream event stream ends.
//!
//! ```
//! use siumai_core::{ContentPart, LanguageCompletionReason, LanguageResponse,
//!     LanguageStreamEvent, LanguageTermination, StreamTerminal, Usage};
//! use siumai_protocol_gemini::generate_content::{GenerateContentSseEncoder,
//!     decode_generate_content_request, encode_generate_content_response};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let decoded = decode_generate_content_request(
//!     br#"{"store":false,"contents":[{"role":"user","parts":[{"text":"Hello"}]}]}"#,
//!     "gateway-model",
//!     true,
//! )?;
//! assert_eq!(decoded.store, Some(false));
//! let response = LanguageResponse::new(
//!     LanguageTermination::Completed(LanguageCompletionReason::Stop),
//!     vec![ContentPart::text("Hello!")],
//!     Usage::default(),
//! )?;
//! let json = encode_generate_content_response(&response, decoded.model.as_str())?;
//! assert_eq!(json["candidates"][0]["content"]["parts"][0]["text"], "Hello!");
//!
//! let mut encoder = GenerateContentSseEncoder::new(decoded.model.as_str())?;
//! let terminal = StreamTerminal::Completed { response: Box::new(response) };
//! let frames = encoder.encode(&LanguageStreamEvent::Terminal(terminal))?;
//! assert!(frames.iter().all(|frame| frame.starts_with(b"data: ")));
//! encoder.finish()?;
//! # Ok(())
//! # }
//! ```

mod controls;
mod inbound;
mod language;
mod sse;
mod stream;

pub use controls::{
    GenerateContentCacheControl, GenerateContentCacheControlMode,
    GenerateContentGoogleSearchConfig, GenerateContentHarmBlockMethod,
    GenerateContentHarmBlockThreshold, GenerateContentHarmCategory, GenerateContentHostedTool,
    GenerateContentMediaProcessing, GenerateContentMediaProcessingMode,
    GenerateContentMediaResolution, GenerateContentPhishBlockThreshold,
    GenerateContentSafetySetting, GenerateContentSearchTypes, valid_developer_cached_content_name,
    valid_vertex_cached_content_name, validate_hosted_tools, validate_safety_settings,
};
pub use inbound::{
    DecodedGenerateContentRequest, GenerateContentFunctionCallingMode, MAX_INBOUND_REQUEST_BYTES,
    decode_generate_content_request,
};
pub use language::{
    DecodedGenerateContent, GENERATE_CONTENT_PART_KIND, GenerateContentLanguageConfig,
    GenerateContentServiceTier, GenerateContentThinkingConfig, GenerateContentThinkingLevel,
    LEGACY_STABLE_V1_GENERATE_CONTENT_TARGET, LEGACY_STABLE_V1_STREAM_GENERATE_CONTENT_TARGET,
    decode_language_response, decode_usage_metadata, encode_cached_content_context,
    encode_cached_content_context_with_limit, encode_language_request,
};
pub use sse::{GenerateContentSseEncoder, encode_generate_content_response};
pub use stream::GenerateContentStreamDecoder;
