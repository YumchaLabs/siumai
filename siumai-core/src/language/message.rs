use super::opaque::OpaqueProviderItem;
use crate::annotations::{
    ContentAnnotationTarget, ContentAnnotations, MessageAnnotationTarget, MessageAnnotations,
    ProviderAnnotationError, TypedProviderAnnotation,
};
use crate::tool::{ToolCall, ToolResult};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;
use thiserror::Error;
/// Canonical participant role for a conversation [`Message`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum MessageRole {
    /// High-level system instruction governing assistant behavior.
    System,
    /// Developer instruction distinct from end-user input on supporting APIs.
    Developer,
    /// Input authored by the end user.
    User,
    /// Output or tool calls produced by the model.
    Assistant,
    /// Result returned from executing one or more tool calls.
    Tool,
}

/// Owned media input or output.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum MediaData {
    /// Raw inline media bytes.
    Bytes(Bytes),
    /// Remote or data URL referencing media content (redacted in `Debug`).
    Url(String),
}

impl fmt::Debug for MediaData {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bytes(bytes) => formatter
                .debug_struct("Bytes")
                .field("len", &bytes.len())
                .finish(),
            Self::Url(_) => formatter.debug_tuple("Url").field(&"<redacted>").finish(),
        }
    }
}

/// Multimodal attachment carrying a MIME type, [`MediaData`], and optional filename.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaPart {
    /// IANA MIME media type (for example `"image/png"`, `"audio/wav"`, or `"application/pdf"`).
    pub media_type: String,
    /// Inline bytes or remote URL payload.
    pub data: MediaData,
    /// Optional display filename hint.
    pub name: Option<String>,
}

impl MediaPart {
    /// Construct a media attachment from inline bytes and a MIME media type.
    pub fn bytes(media_type: impl Into<String>, data: impl Into<Bytes>) -> Self {
        Self {
            media_type: media_type.into(),
            data: MediaData::Bytes(data.into()),
            name: None,
        }
    }

    /// Construct a media attachment referencing a URL and a MIME media type.
    pub fn url(media_type: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            media_type: media_type.into(),
            data: MediaData::Url(url.into()),
            name: None,
        }
    }

    /// Attach an optional display filename for this media part.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
}

/// A source cited by generated content. Debug output redacts source data.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Citation {
    /// Provider-supplied or local identifier for the cited source.
    pub source_id: String,
    /// Optional human-readable title of the cited source.
    pub title: Option<String>,
    /// Optional URL of the cited source (redacted in `Debug`).
    pub url: Option<String>,
    /// Optional inclusive start offset in the generated text.
    pub start: Option<u64>,
    /// Optional exclusive end offset in the generated text.
    pub end: Option<u64>,
    /// Additional provider-specific citation metadata.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider: BTreeMap<String, Value>,
}

impl Citation {
    /// Borrow the original source URL, which may contain private access parameters.
    pub fn url(&self) -> Option<&str> {
        self.url.as_deref()
    }
}

impl fmt::Debug for Citation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Citation")
            .field("source_id_bytes", &self.source_id.len())
            .field("title_present", &self.title.is_some())
            .field("url_present", &self.url.is_some())
            .field("start", &self.start)
            .field("end", &self.end)
            .field("provider_entries", &self.provider.len())
            .finish()
    }
}

/// One canonical unit of content inside a [`Message`] or [`LanguageResponse`](super::LanguageResponse).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ContentPart {
    /// Plain UTF-8 text.
    Text {
        /// Text content.
        text: String,
    },
    /// Model-emitted reasoning or thinking text.
    Reasoning {
        /// Reasoning text content.
        text: String,
    },
    /// Multimodal attachment (image, audio, PDF, or file).
    Media(MediaPart),
    /// Source citation emitted by the model.
    Citation(Citation),
    /// Model safety or policy refusal.
    Refusal {
        /// Optional provider-supplied refusal explanation.
        reason: Option<String>,
    },
    /// Executable tool invocation emitted by the assistant.
    ToolCall(ToolCall),
    /// Tool execution output sent back to the model.
    ToolResult(ToolResult),
    /// Replay-scoped opaque provider item preserved across turns.
    ProviderOpaque(OpaqueProviderItem),
}

impl ContentPart {
    /// Construct a portable text content part.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    /// Construct an inline image attachment from bytes (e.g. `"image/png"`, `"image/jpeg"`).
    pub fn image_bytes(media_type: impl Into<String>, data: impl Into<Bytes>) -> Self {
        Self::Media(MediaPart::bytes(media_type, data))
    }

    /// Construct an image attachment from a URL and MIME media type.
    pub fn image_url(media_type: impl Into<String>, url: impl Into<String>) -> Self {
        Self::Media(MediaPart::url(media_type, url))
    }

    /// Construct an inline audio attachment from bytes (e.g. `"audio/wav"`, `"audio/mpeg"`).
    pub fn audio_bytes(media_type: impl Into<String>, data: impl Into<Bytes>) -> Self {
        Self::Media(MediaPart::bytes(media_type, data))
    }

    /// Construct an inline file attachment from bytes and MIME media type.
    pub fn file_bytes(media_type: impl Into<String>, data: impl Into<Bytes>) -> Self {
        Self::Media(MediaPart::bytes(media_type, data))
    }

    /// Construct a file attachment referencing a URL and MIME media type.
    pub fn file_url(media_type: impl Into<String>, url: impl Into<String>) -> Self {
        Self::Media(MediaPart::url(media_type, url))
    }

    /// Construct an inline PDF document attachment (`application/pdf`).
    pub fn pdf_bytes(data: impl Into<Bytes>) -> Self {
        Self::Media(MediaPart::bytes("application/pdf", data))
    }

    /// Construct a PDF document attachment referencing a URL (`application/pdf`).
    pub fn pdf_url(url: impl Into<String>) -> Self {
        Self::Media(MediaPart::url("application/pdf", url))
    }
}

/// One role-attributed conversation message with content parts and optional provider annotations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    role: MessageRole,
    content: Vec<MessagePart>,
    #[serde(
        default,
        rename = "providerAnnotations",
        skip_serializing_if = "MessageAnnotations::is_empty"
    )]
    provider_annotations: MessageAnnotations,
}

/// One request content part plus provider-owned durable annotations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MessagePart {
    content: ContentPart,
    #[serde(
        default,
        rename = "providerAnnotations",
        skip_serializing_if = "ContentAnnotations::is_empty"
    )]
    provider_annotations: ContentAnnotations,
}

impl MessagePart {
    /// Wrap a [`ContentPart`] without provider annotations.
    pub fn new(content: ContentPart) -> Self {
        Self::from_parts(content, ContentAnnotations::default())
    }

    /// Rebuild a content node while preserving previously validated annotations.
    pub fn from_parts(content: ContentPart, provider_annotations: ContentAnnotations) -> Self {
        Self {
            content,
            provider_annotations,
        }
    }

    /// Construct a plain text [`MessagePart`].
    pub fn text(text: impl Into<String>) -> Self {
        Self::new(ContentPart::Text { text: text.into() })
    }

    /// Construct a message part carrying inline image bytes.
    pub fn image_bytes(media_type: impl Into<String>, data: impl Into<Bytes>) -> Self {
        Self::new(ContentPart::image_bytes(media_type, data))
    }

    /// Construct a message part carrying an image URL.
    pub fn image_url(media_type: impl Into<String>, url: impl Into<String>) -> Self {
        Self::new(ContentPart::image_url(media_type, url))
    }

    /// Construct a message part carrying inline audio bytes.
    pub fn audio_bytes(media_type: impl Into<String>, data: impl Into<Bytes>) -> Self {
        Self::new(ContentPart::audio_bytes(media_type, data))
    }

    /// Construct a message part carrying inline file bytes.
    pub fn file_bytes(media_type: impl Into<String>, data: impl Into<Bytes>) -> Self {
        Self::new(ContentPart::file_bytes(media_type, data))
    }

    /// Construct a message part carrying a file URL.
    pub fn file_url(media_type: impl Into<String>, url: impl Into<String>) -> Self {
        Self::new(ContentPart::file_url(media_type, url))
    }

    /// Construct a message part carrying an inline PDF document (`application/pdf`).
    pub fn pdf_bytes(data: impl Into<Bytes>) -> Self {
        Self::new(ContentPart::pdf_bytes(data))
    }

    /// Construct a message part carrying a PDF document URL (`application/pdf`).
    pub fn pdf_url(url: impl Into<String>) -> Self {
        Self::new(ContentPart::pdf_url(url))
    }

    /// Borrow the underlying [`ContentPart`].
    pub fn content(&self) -> &ContentPart {
        &self.content
    }

    /// Mutably borrow the underlying [`ContentPart`].
    pub fn content_mut(&mut self) -> &mut ContentPart {
        &mut self.content
    }

    /// Borrow content-scoped durable provider annotations attached to this part.
    pub fn annotations(&self) -> &ContentAnnotations {
        &self.provider_annotations
    }

    /// Attach a typed content-scoped provider annotation (for example a prompt-cache breakpoint).
    pub fn with_provider_annotation<T>(
        mut self,
        annotation: &T,
    ) -> Result<Self, ProviderAnnotationError>
    where
        T: TypedProviderAnnotation<Target = ContentAnnotationTarget>,
    {
        self.provider_annotations.insert(annotation)?;
        Ok(self)
    }

    /// Decompose this message part into its content and annotations.
    pub fn into_parts(self) -> (ContentPart, ContentAnnotations) {
        (self.content, self.provider_annotations)
    }
}

impl From<ContentPart> for MessagePart {
    fn from(content: ContentPart) -> Self {
        Self::new(content)
    }
}

impl Message {
    /// Construct a message with the given [`MessageRole`] and content parts.
    pub fn new<I, Part>(role: MessageRole, content: I) -> Self
    where
        I: IntoIterator<Item = Part>,
        Part: Into<MessagePart>,
    {
        Self::from_parts(role, content, MessageAnnotations::default())
    }

    /// Rebuild a message while preserving previously validated annotations.
    pub fn from_parts<I, Part>(
        role: MessageRole,
        content: I,
        provider_annotations: MessageAnnotations,
    ) -> Self
    where
        I: IntoIterator<Item = Part>,
        Part: Into<MessagePart>,
    {
        Self {
            role,
            content: content.into_iter().map(Into::into).collect(),
            provider_annotations,
        }
    }

    /// Construct a single-part plain text message with the given [`MessageRole`].
    pub fn text(role: MessageRole, text: impl Into<String>) -> Self {
        Self::new(role, [MessagePart::text(text)])
    }

    /// Construct a system instruction containing portable text.
    pub fn system(text: impl Into<String>) -> Self {
        Self::text(MessageRole::System, text)
    }

    /// Construct a developer instruction containing portable text.
    pub fn developer(text: impl Into<String>) -> Self {
        Self::text(MessageRole::Developer, text)
    }

    /// Construct a user message containing portable text.
    pub fn user(text: impl Into<String>) -> Self {
        Self::text(MessageRole::User, text)
    }

    /// Construct an assistant message containing portable text.
    pub fn assistant(text: impl Into<String>) -> Self {
        Self::text(MessageRole::Assistant, text)
    }

    /// Construct and validate a user message containing text and/or input media.
    pub fn user_parts<I, Part>(content: I) -> Result<Self, MessageValidationError>
    where
        I: IntoIterator<Item = Part>,
        Part: Into<MessagePart>,
    {
        Self::validated(MessageRole::User, content)
    }

    /// Construct and validate assistant history or replay content.
    pub fn assistant_parts<I, Part>(content: I) -> Result<Self, MessageValidationError>
    where
        I: IntoIterator<Item = Part>,
        Part: Into<MessagePart>,
    {
        Self::validated(MessageRole::Assistant, content)
    }

    /// Construct a canonical message for one tool result.
    pub fn tool_result(result: ToolResult) -> Self {
        Self::new(MessageRole::Tool, [ContentPart::ToolResult(result)])
    }

    /// Construct and validate a canonical message for one or more tool results.
    pub fn tool_results<I>(results: I) -> Result<Self, MessageValidationError>
    where
        I: IntoIterator<Item = ToolResult>,
    {
        Self::validated(
            MessageRole::Tool,
            results.into_iter().map(ContentPart::ToolResult),
        )
    }

    fn validated<I, Part>(role: MessageRole, content: I) -> Result<Self, MessageValidationError>
    where
        I: IntoIterator<Item = Part>,
        Part: Into<MessagePart>,
    {
        let message = Self::new(role, content);
        message.validate()?;
        Ok(message)
    }

    /// Validate the provider-neutral role/content contract for this message.
    pub fn validate(&self) -> Result<(), MessageValidationError> {
        for (content_index, part) in self.content.iter().enumerate() {
            if !content_allowed_for_role(self.role, part.content()) {
                return Err(MessageValidationError::ContentNotAllowed {
                    role: self.role,
                    content_index,
                    content_kind: content_kind(part.content()),
                });
            }
        }
        Ok(())
    }

    /// Return the role of this message.
    pub fn role(&self) -> MessageRole {
        self.role
    }

    /// Borrow the ordered slice of content parts in this message.
    pub fn content(&self) -> &[MessagePart] {
        &self.content
    }

    /// Mutably borrow the content parts vector in this message.
    pub fn content_mut(&mut self) -> &mut Vec<MessagePart> {
        &mut self.content
    }

    /// Borrow message-scoped durable provider annotations attached to this message.
    pub fn annotations(&self) -> &MessageAnnotations {
        &self.provider_annotations
    }

    /// Attach a typed message-scoped provider annotation.
    pub fn with_provider_annotation<T>(
        mut self,
        annotation: &T,
    ) -> Result<Self, ProviderAnnotationError>
    where
        T: TypedProviderAnnotation<Target = MessageAnnotationTarget>,
    {
        self.provider_annotations.insert(annotation)?;
        Ok(self)
    }

    /// Decompose this message into its role, content parts, and provider annotations.
    pub fn into_parts(self) -> (MessageRole, Vec<MessagePart>, MessageAnnotations) {
        (self.role, self.content, self.provider_annotations)
    }
}

/// Invalid provider-neutral message role/content combination.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum MessageValidationError {
    /// A content part variant is disallowed for the message's role.
    #[error("{content_kind} content at index {content_index} is not allowed for role {role:?}")]
    ContentNotAllowed {
        /// Message role that rejected the content.
        role: MessageRole,
        /// Zero-based index of the disallowed content part.
        content_index: usize,
        /// Human-readable label of the rejected content kind.
        content_kind: &'static str,
    },
}

/// Response-only content omitted while projecting an assistant response into history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum AssistantHistoryOmissionKind {
    /// A [`ContentPart::Citation`] part was omitted.
    Citation,
    /// A [`ContentPart::Refusal`] part was omitted.
    Refusal,
    /// A [`ContentPart::ToolResult`] part was omitted.
    ToolResult,
}

/// One observable omission made by assistant-history projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssistantHistoryOmission {
    pub(super) content_index: usize,
    pub(super) kind: AssistantHistoryOmissionKind,
}

impl AssistantHistoryOmission {
    /// Zero-based index of the omitted part in the original response content.
    pub const fn content_index(self) -> usize {
        self.content_index
    }

    /// Category of the response-only part that was omitted.
    pub const fn kind(self) -> AssistantHistoryOmissionKind {
        self.kind
    }
}

/// A role-safe assistant history message and its explicit projection diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct AssistantHistoryProjection {
    pub(super) message: Option<Message>,
    pub(super) omissions: Vec<AssistantHistoryOmission>,
}

impl AssistantHistoryProjection {
    /// Borrow the projected assistant [`Message`], or `None` if all parts were omitted.
    pub fn message(&self) -> Option<&Message> {
        self.message.as_ref()
    }

    /// Borrow the list of response-only parts omitted during projection.
    pub fn omissions(&self) -> &[AssistantHistoryOmission] {
        &self.omissions
    }

    /// Consume the projection into its optional message and omission diagnostics.
    pub fn into_parts(self) -> (Option<Message>, Vec<AssistantHistoryOmission>) {
        (self.message, self.omissions)
    }

    /// Consume the projection and return only the projected assistant [`Message`].
    pub fn into_message(self) -> Option<Message> {
        self.message
    }
}

fn content_allowed_for_role(role: MessageRole, content: &ContentPart) -> bool {
    match role {
        MessageRole::System | MessageRole::Developer => {
            matches!(content, ContentPart::Text { .. })
        }
        MessageRole::User => matches!(
            content,
            ContentPart::Text { .. } | ContentPart::Media(_) | ContentPart::ProviderOpaque(_)
        ),
        MessageRole::Assistant => matches!(
            content,
            ContentPart::Text { .. }
                | ContentPart::Reasoning { .. }
                | ContentPart::Media(_)
                | ContentPart::ToolCall(_)
                | ContentPart::ProviderOpaque(_)
        ),
        MessageRole::Tool => matches!(content, ContentPart::ToolResult(_)),
    }
}

fn content_kind(content: &ContentPart) -> &'static str {
    match content {
        ContentPart::Text { .. } => "text",
        ContentPart::Reasoning { .. } => "reasoning",
        ContentPart::Media(_) => "media",
        ContentPart::Citation(_) => "citation",
        ContentPart::Refusal { .. } => "refusal",
        ContentPart::ToolCall(_) => "tool call",
        ContentPart::ToolResult(_) => "tool result",
        ContentPart::ProviderOpaque(_) => "provider-opaque",
    }
}
