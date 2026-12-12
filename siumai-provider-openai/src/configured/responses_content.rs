use std::fmt;

use serde::{Deserialize, Serialize};
use siumai_core::{
    ContentAnnotationTarget, ContentAnnotations, Error, ErrorKind, MessagePart,
    ProviderAnnotationError, ProviderScope, TypedProviderAnnotation,
};
use siumai_protocol_openai::responses::{
    API_MODE_ID, ResponsesCacheBreakpoint, ResponsesContentAnnotationResolver,
    ResponsesContentNodeOptions, ResponsesFileReference, ResponsesMediaIntent,
    ResponsesVideoReference,
};

pub use siumai_protocol_openai::responses::ResponsesAudioFormat as OpenAiAudioInputFormat;
pub use siumai_protocol_openai::responses::ResponsesVideoId as OpenAiVideoId;

use super::annotations::explicit_breakpoint;
use super::options::OpenAiPromptCacheTtl;

/// An uploaded OpenAI file ID bound to the provider's Responses replay scope.
/// Create a reference with [`OpenAiFiles::reference`](super::OpenAiFiles::reference).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OpenAiFileReference(ResponsesFileReference);

impl OpenAiFileReference {
    pub(super) fn bind(
        file_id: impl Into<String>,
        scope: ProviderScope,
    ) -> Result<Self, ProviderAnnotationError> {
        ResponsesFileReference::new(file_id, scope)
            .map(Self)
            .map_err(|error| rejected("content.file", &error))
    }

    pub fn file_id(&self) -> &str {
        self.0.file_id()
    }

    pub fn scope(&self) -> &ProviderScope {
        self.0.scope()
    }
}

impl fmt::Debug for OpenAiFileReference {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiFileReference")
            .field("file_id_bytes", &self.file_id().len())
            .finish_non_exhaustive()
    }
}

/// A video available to OpenAI through the Files API or to the caller under a local ID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "execution",
    content = "reference",
    rename_all = "lowercase",
    deny_unknown_fields
)]
pub enum OpenAiVideoReference {
    Server(OpenAiFileReference),
    Client(OpenAiVideoId),
}

impl OpenAiVideoReference {
    pub fn server(file: OpenAiFileReference) -> Self {
        Self::Server(file)
    }

    pub fn client(id: impl Into<String>) -> Result<Self, Error> {
        OpenAiVideoId::new(id).map(Self::Client)
    }

    /// Create an annotated part for a user message.
    pub fn into_part(self) -> Result<MessagePart, ProviderAnnotationError> {
        MessagePart::text("")
            .with_provider_annotation(&OpenAiResponsesContentOptions::new().with_video(self))
    }
}

/// Direct Responses audio input options. Audio bytes or a data URL live on the message part.
/// Uploaded file references use an empty text part as their anchor.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiAudioInputOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    file: Option<OpenAiFileReference>,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<OpenAiAudioInputFormat>,
}

impl OpenAiAudioInputOptions {
    /// Use the bytes or data URL on the annotated media part.
    pub const fn inline() -> Self {
        Self {
            file: None,
            format: None,
        }
    }

    /// Use an uploaded audio file. For raw PCM, also set the actual sample rate with `with_format`.
    pub fn from_file(file: OpenAiFileReference) -> Self {
        Self {
            file: Some(file),
            ..Self::inline()
        }
    }

    /// Specify a container format or the actual sample rate for raw PCM.
    pub const fn with_format(mut self, format: OpenAiAudioInputFormat) -> Self {
        self.format = Some(format);
        self
    }

    pub const fn format(&self) -> Option<OpenAiAudioInputFormat> {
        self.format
    }

    pub fn file(&self) -> Option<&OpenAiFileReference> {
        self.file.as_ref()
    }
}

/// Select one native Responses media interpretation for a user content node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "options",
    rename_all = "snake_case",
    deny_unknown_fields
)]
#[non_exhaustive]
pub enum OpenAiResponsesMediaIntent {
    Audio(OpenAiAudioInputOptions),
    /// Project generic file input. `None` uses the bytes or URL on the media part.
    /// `Some` uses the uploaded file on an empty text part.
    File(Option<OpenAiFileReference>),
    /// A video reference carried on an empty text part in a user message.
    Video(OpenAiVideoReference),
}

/// Controls attached to one Responses content node.
///
/// `with_cache_ttl` marks an explicit cache breakpoint with a TTL override. Use
/// [`OpenAiContentOptions`](super::OpenAiContentOptions) on the same node to mark a breakpoint
/// that inherits the request TTL when an override is omitted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiResponsesContentOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_ttl: Option<OpenAiPromptCacheTtl>,
    #[serde(skip_serializing_if = "Option::is_none")]
    media: Option<OpenAiResponsesMediaIntent>,
}

impl OpenAiResponsesContentOptions {
    pub const fn new() -> Self {
        Self {
            cache_ttl: None,
            media: None,
        }
    }

    pub const fn with_cache_ttl(mut self, ttl: OpenAiPromptCacheTtl) -> Self {
        self.cache_ttl = Some(ttl);
        self
    }

    pub fn with_media(mut self, media: OpenAiResponsesMediaIntent) -> Self {
        self.media = Some(media);
        self
    }

    pub fn with_video(self, reference: OpenAiVideoReference) -> Self {
        self.with_media(OpenAiResponsesMediaIntent::Video(reference))
    }

    pub const fn cache_ttl(&self) -> Option<OpenAiPromptCacheTtl> {
        self.cache_ttl
    }

    pub fn media(&self) -> Option<&OpenAiResponsesMediaIntent> {
        self.media.as_ref()
    }
}

impl TypedProviderAnnotation for OpenAiResponsesContentOptions {
    type Target = ContentAnnotationTarget;

    const NAMESPACE: &'static str = "openai.responses";
    const API_MODE: Option<&'static str> = Some(API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderAnnotationError> {
        if let Some(OpenAiResponsesMediaIntent::Audio(options)) = &self.media
            && let Some(format) = options.format
        {
            format
                .validate()
                .map_err(|error| rejected("content.audio.format", &error))?;
        }
        Ok(())
    }
}

fn rejected(path: &str, error: &Error) -> ProviderAnnotationError {
    ProviderAnnotationError::Rejected {
        path: path.to_string(),
        reason: error.message().to_string(),
    }
}

pub(super) struct OpenAiResponsesAnnotationResolver;

impl ResponsesContentAnnotationResolver for OpenAiResponsesAnnotationResolver {
    fn resolve_content(
        &self,
        annotations: &ContentAnnotations,
    ) -> Result<ResponsesContentNodeOptions, Error> {
        let explicit = explicit_breakpoint(annotations)?;
        let options = annotations
            .decode::<OpenAiResponsesContentOptions>()
            .map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "invalid OpenAI Responses content annotation",
                )
                .with_source(source)
            })?
            .unwrap_or_default();
        let mut node = ResponsesContentNodeOptions::default();
        let breakpoint = match options.cache_ttl {
            Some(OpenAiPromptCacheTtl::ThirtyMinutes) => {
                Some(ResponsesCacheBreakpoint::ThirtyMinutes)
            }
            Some(OpenAiPromptCacheTtl::TwelveHours) => Some(ResponsesCacheBreakpoint::TwelveHours),
            None => explicit.then_some(ResponsesCacheBreakpoint::Inherit),
        };
        if let Some(breakpoint) = breakpoint {
            node = node.with_cache_breakpoint(breakpoint);
        }
        if let Some(media) = options.media {
            node = node.with_media(match media {
                OpenAiResponsesMediaIntent::Audio(options) => ResponsesMediaIntent::Audio {
                    file: options.file.map(|file| file.0),
                    format: options.format,
                },
                OpenAiResponsesMediaIntent::File(file) => {
                    ResponsesMediaIntent::File(file.map(|file| file.0))
                }
                OpenAiResponsesMediaIntent::Video(video) => {
                    ResponsesMediaIntent::Video(match video {
                        OpenAiVideoReference::Server(file) => {
                            ResponsesVideoReference::Server(file.0)
                        }
                        OpenAiVideoReference::Client(id) => ResponsesVideoReference::Client(id),
                    })
                }
            });
        }
        Ok(node)
    }
}
