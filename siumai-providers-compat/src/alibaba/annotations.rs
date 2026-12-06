use crate::internal::language_codec::{annotation_marker, project_messages_cache};
use siumai_core::{
    ContentAnnotationTarget, ContentAnnotations, Error, ErrorKind, MessageAnnotationTarget,
    MessageAnnotations, ToolAnnotationTarget, ToolAnnotations,
};
use siumai_protocol_anthropic::messages::{
    API_MODE_ID, ContentNodeOptions, MessageNodeOptions, MessagesAnnotationResolver,
    MessagesCodecError, ToolNodeOptions,
};
use siumai_protocol_openai::{PromptCacheAnnotationResolver, PromptCacheNodeOptions};

annotation_marker!(
    AlibabaMessageCache,
    MessageAnnotationTarget,
    "alibaba",
    Some(API_MODE_ID)
);
annotation_marker!(
    AlibabaContentCache,
    ContentAnnotationTarget,
    "alibaba",
    None
);
annotation_marker!(
    AlibabaToolCache,
    ToolAnnotationTarget,
    "alibaba",
    Some(API_MODE_ID)
);

/// Project Alibaba's fixed ephemeral cache markers into Messages wire controls.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AlibabaAnnotationResolver;

impl MessagesAnnotationResolver for AlibabaAnnotationResolver {
    fn resolve_message(
        &self,
        annotations: &MessageAnnotations,
    ) -> Result<MessageNodeOptions, MessagesCodecError> {
        project_messages_cache::<AlibabaMessageCache, _, _>(
            annotations,
            "message",
            MessageNodeOptions::with_cache_control,
        )
    }

    fn resolve_content(
        &self,
        annotations: &ContentAnnotations,
    ) -> Result<ContentNodeOptions, MessagesCodecError> {
        project_messages_cache::<AlibabaContentCache, _, _>(
            annotations,
            "content",
            ContentNodeOptions::with_cache_control,
        )
    }

    fn resolve_tool(
        &self,
        annotations: &ToolAnnotations,
    ) -> Result<ToolNodeOptions, MessagesCodecError> {
        project_messages_cache::<AlibabaToolCache, _, _>(
            annotations,
            "tool",
            ToolNodeOptions::with_cache_control,
        )
    }
}

/// Project Alibaba content cache annotations into its OpenAI-shaped Chat wire.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AlibabaChatAnnotationResolver;

impl PromptCacheAnnotationResolver for AlibabaChatAnnotationResolver {
    fn resolve_content(
        &self,
        annotations: &ContentAnnotations,
    ) -> Result<PromptCacheNodeOptions, Error> {
        annotations
            .decode::<AlibabaContentCache>()
            .map(|marker| PromptCacheNodeOptions::new().with_explicit_breakpoint(marker.is_some()))
            .map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "invalid Alibaba content annotation",
                )
                .with_source(source)
            })
    }
}
