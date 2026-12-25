use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use siumai_core::{
    ContentAnnotationTarget, ContentPart, Error, MediaPart, MessagePart, ToolOutcome, ToolResult,
    ToolResultPart, TypedProviderAnnotation,
};

use crate::BEDROCK_CONVERSE_API_MODE_ID;

use super::{
    media::{self, DocumentNameRegistry},
    response::valid_tool_id,
};

const MAX_RESULT_BLOCKS: usize = 64;

/// A typed result block for a caller-executed tool.
#[non_exhaustive]
pub enum BedrockToolResultContent {
    Text(String),
    Json(Value),
    Image(MediaPart),
}

impl fmt::Debug for BedrockToolResultContent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BedrockToolResultContent")
            .finish_non_exhaustive()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeToolResult {}

impl TypedProviderAnnotation for NativeToolResult {
    type Target = ContentAnnotationTarget;
    const NAMESPACE: &'static str = "bedrock-tool-result";
    const API_MODE: Option<&'static str> = Some(BEDROCK_CONVERSE_API_MODE_ID);
}

impl BedrockToolResultContent {
    /// Build a tool-role message part with explicitly typed Bedrock result blocks.
    /// Use `Message::new(MessageRole::Tool, [part])` to include it in history.
    pub fn success(
        call_id: impl Into<String>,
        name: impl Into<String>,
        blocks: impl IntoIterator<Item = Self>,
    ) -> Result<MessagePart, Error> {
        let call_id = call_id.into();
        if !valid_tool_id(&call_id) {
            return Err(Error::invalid_input("invalid Bedrock tool result ID"));
        }
        let mut content = Vec::new();
        for block in blocks {
            if content.len() == MAX_RESULT_BLOCKS {
                return Err(Error::invalid_input(
                    "Bedrock tool result has too many content blocks",
                ));
            }
            content.push(match block {
                Self::Text(text) => json!({"text": text}),
                Self::Json(value) => json!({"json": value}),
                Self::Image(media) => {
                    let (mut wire, source) = media::plan_image(&media, None)?;
                    if let Some(source) = source {
                        source.encode(&mut wire);
                    }
                    wire
                }
            });
        }
        if content.is_empty() {
            return Err(Error::invalid_input(
                "Bedrock tool result requires at least one content block",
            ));
        }
        MessagePart::new(ContentPart::ToolResult(ToolResult {
            call_id,
            name: name.into(),
            outcome: ToolOutcome::Success {
                value: Value::Array(content),
            },
        }))
        .with_provider_annotation(&NativeToolResult {})
        .map_err(|source| {
            Error::invalid_input("invalid Bedrock tool result annotation").with_source(source)
        })
    }
}

pub(super) fn encode(
    result: &ToolResult,
    part: &MessagePart,
    document_names: &mut DocumentNameRegistry,
) -> Result<Value, Error> {
    if !valid_tool_id(&result.call_id) {
        return Err(Error::invalid_input("invalid Bedrock tool result ID"));
    }
    let native = part
        .annotations()
        .decode::<NativeToolResult>()
        .map_err(|source| {
            Error::invalid_input("invalid Bedrock tool result annotation").with_source(source)
        })?
        .is_some();
    let (status, content) = match &result.outcome {
        ToolOutcome::Success { value } => {
            let content = if native {
                validate_blocks(value)?;
                value.clone()
            } else if let Some(text) = value.as_str() {
                json!([{"text": text}])
            } else {
                json!([{"json": value}])
            };
            (None, content)
        }
        _ if native => {
            return Err(Error::invalid_input(
                "native Bedrock tool blocks require a successful result",
            ));
        }
        ToolOutcome::Parts { parts } => {
            if parts.is_empty() || parts.len() > MAX_RESULT_BLOCKS {
                return Err(Error::invalid_input(
                    "Bedrock multimodal tool result requires 1 to 64 content parts",
                ));
            }
            let mut blocks = Vec::with_capacity(parts.len());
            for item in parts {
                blocks.push(match item {
                    ToolResultPart::Text { text } => json!({"text": text}),
                    ToolResultPart::Json { value } => json!({"json": value}),
                    ToolResultPart::Media(media) => {
                        let (mut wire, inline) = if media::image_format(&media.media_type).is_some()
                        {
                            media::plan_image(media, None)?
                        } else if media::video_format(&media.media_type).is_some() {
                            media::plan_video(media, None)?
                        } else {
                            media::plan_document(media, false, None, document_names)?
                        };
                        if let Some(inline) = inline {
                            inline.encode(&mut wire);
                        }
                        wire
                    }
                    _ => {
                        return Err(Error::unsupported(
                            "unsupported Bedrock tool result content part",
                        ));
                    }
                });
            }
            (None, Value::Array(blocks))
        }
        ToolOutcome::ExecutionFailed { message, .. } => (Some("error"), json!([{"text": message}])),
        ToolOutcome::Denied { reason } | ToolOutcome::Cancelled { reason } => {
            (Some("error"), json!([{"text": reason}]))
        }
        _ => return Err(Error::unsupported("unsupported Bedrock tool outcome")),
    };
    let mut wire = json!({"toolUseId": result.call_id, "content": content});
    if let Some(status) = status {
        wire["status"] = json!(status);
    }
    Ok(json!({"toolResult": wire}))
}

fn validate_blocks(value: &Value) -> Result<(), Error> {
    let invalid = || Error::invalid_input("invalid Bedrock tool result content blocks");
    let blocks = value
        .as_array()
        .filter(|blocks| (1..=MAX_RESULT_BLOCKS).contains(&blocks.len()))
        .ok_or_else(invalid)?;
    for block in blocks {
        let block = block
            .as_object()
            .filter(|block| block.len() == 1)
            .ok_or_else(invalid)?;
        if block.contains_key("json") || block.get("text").is_some_and(Value::is_string) {
            continue;
        }
        media::validate_encoded_image(block.get("image").ok_or_else(invalid)?)?;
    }
    Ok(())
}
