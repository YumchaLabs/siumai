//! Moonshot AI-owned durable message annotations.

use crate::internal::language_codec::annotation_marker;
use siumai_core::MessageAnnotationTarget;
use siumai_protocol_openai::chat_completions::API_MODE_ID;

annotation_marker!(
    /// Mark the final assistant message as the text prefix for Kimi Partial Mode.
    ///
    /// The annotation belongs to the semantic assistant node instead of a request-wide numeric index.
    /// The Moonshot AI codec validates that it appears exactly once, on the final assistant message,
    /// and projects it to Kimi's `partial: true` wire field.
    KimiAssistantPartial,
    MessageAnnotationTarget,
    "moonshotai",
    Some(API_MODE_ID)
);
