//! DeepSeek-owned durable message annotations.

use crate::internal::language_codec::annotation_marker;
use siumai_core::MessageAnnotationTarget;
use siumai_protocol_openai::chat_completions::API_MODE_ID;

annotation_marker!(
    /// Mark the final assistant message as a DeepSeek beta prefix-completion seed.
    ///
    /// The beta Chat handle requires this marker to appear on exactly the final message, and that
    /// message must have the assistant role. Stable Chat handles reject the marker before transport.
    DeepSeekAssistantPrefix,
    MessageAnnotationTarget,
    "deepseek",
    Some(API_MODE_ID)
);
