use crate::internal::language_codec::{annotation_marker, project_messages_cache};
use siumai_core::{
    ContentAnnotationTarget, ContentAnnotations, MessageAnnotationTarget, MessageAnnotations,
    ToolAnnotationTarget, ToolAnnotations,
};
use siumai_protocol_anthropic::messages::{
    API_MODE_ID, ContentNodeOptions, MessageNodeOptions, MessagesAnnotationResolver,
    MessagesCodecError, ToolNodeOptions,
};

annotation_marker!(
    MinimaxMessageCache,
    MessageAnnotationTarget,
    "minimax",
    Some(API_MODE_ID)
);
annotation_marker!(
    MinimaxContentCache,
    ContentAnnotationTarget,
    "minimax",
    Some(API_MODE_ID)
);
annotation_marker!(
    MinimaxToolCache,
    ToolAnnotationTarget,
    "minimax",
    Some(API_MODE_ID)
);

/// Strict projection from typed MiniMax cache markers to Messages wire controls.
///
/// MiniMax currently exposes only the fixed ephemeral cache marker. The
/// compatible encoder's `FiveMinutesImplicit` dialect rule therefore emits
/// `{ "type": "ephemeral" }` and never invents an Anthropic TTL extension.
#[derive(Debug, Clone, Copy, Default)]
pub struct MinimaxAnnotationResolver;

impl MessagesAnnotationResolver for MinimaxAnnotationResolver {
    fn resolve_message(
        &self,
        annotations: &MessageAnnotations,
    ) -> Result<MessageNodeOptions, MessagesCodecError> {
        project_messages_cache::<MinimaxMessageCache, _, _>(
            annotations,
            "message",
            MessageNodeOptions::with_cache_control,
        )
    }

    fn resolve_content(
        &self,
        annotations: &ContentAnnotations,
    ) -> Result<ContentNodeOptions, MessagesCodecError> {
        project_messages_cache::<MinimaxContentCache, _, _>(
            annotations,
            "content",
            ContentNodeOptions::with_cache_control,
        )
    }

    fn resolve_tool(
        &self,
        annotations: &ToolAnnotations,
    ) -> Result<ToolNodeOptions, MessagesCodecError> {
        project_messages_cache::<MinimaxToolCache, _, _>(
            annotations,
            "tool",
            ToolNodeOptions::with_cache_control,
        )
    }
}
