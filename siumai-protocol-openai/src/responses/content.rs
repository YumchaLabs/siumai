use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Value, json};
use siumai_core::{
    ApiModeId, ContentAnnotations, Error, MessageAnnotationTarget, PlatformId, ProtocolId,
    ProviderId, ProviderScope, ReplayDomain, ReplayDomainId, TypedProviderAnnotation,
};

use super::video::ResponsesVideoId;
use super::{API_MODE_ID, OPENAI_RESPONSES_PROTOCOL};

/// One Responses prompt-cache breakpoint's lifetime override.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResponsesCacheBreakpoint {
    Inherit,
    ThirtyMinutes,
    TwelveHours,
}

impl ResponsesCacheBreakpoint {
    pub(super) fn wire(self) -> Value {
        match self {
            Self::Inherit => json!({"mode": "explicit"}),
            Self::ThirtyMinutes => json!({"mode": "explicit", "ttl": "30m"}),
            Self::TwelveHours => json!({"mode": "explicit", "ttl": "12h"}),
        }
    }
}

impl Serialize for ResponsesCacheBreakpoint {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.wire().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ResponsesCacheBreakpoint {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        enum Mode {
            #[serde(rename = "explicit")]
            Explicit,
        }
        #[derive(Deserialize)]
        enum Ttl {
            #[serde(rename = "30m")]
            ThirtyMinutes,
            #[serde(rename = "12h")]
            TwelveHours,
        }
        #[derive(Deserialize)]
        struct Wire {
            #[serde(rename = "mode")]
            _mode: Mode,
            ttl: Option<Ttl>,
        }
        Ok(match Wire::deserialize(deserializer)?.ttl {
            None => Self::Inherit,
            Some(Ttl::ThirtyMinutes) => Self::ThirtyMinutes,
            Some(Ttl::TwelveHours) => Self::TwelveHours,
        })
    }
}

/// An uploaded file ID and the complete execution scope authorized to replay it.
/// Serialization retains the scope for annotation storage. Requests project only the file ID.
#[derive(Clone, PartialEq, Eq, Deserialize)]
#[serde(try_from = "FileReferenceFields")]
pub struct ResponsesFileReference {
    file_id: String,
    scope: ProviderScope,
}

impl ResponsesFileReference {
    pub fn new(file_id: impl Into<String>, scope: ProviderScope) -> Result<Self, Error> {
        let file_id = file_id.into();
        if !valid_file_id(&file_id) {
            return Err(Error::invalid_input(
                "OpenAI Responses file IDs must start with file and contain at most 64 ASCII letters, digits, hyphens, or underscores",
            ));
        }
        if scope.platform().is_none()
            || scope.protocol().map(|id| id.as_str()) != Some(OPENAI_RESPONSES_PROTOCOL)
            || scope.api_mode().map(|id| id.as_str()) != Some(API_MODE_ID)
            || scope
                .replay_domain()
                .and_then(|domain| domain.caller_scope())
                .is_none()
        {
            return Err(Error::invalid_input(
                "OpenAI Responses file references require a complete Responses replay scope with a caller scope",
            ));
        }
        Ok(Self { file_id, scope })
    }

    pub fn file_id(&self) -> &str {
        &self.file_id
    }

    pub fn scope(&self) -> &ProviderScope {
        &self.scope
    }

    pub(super) fn file_id_for(&self, scope: &ProviderScope) -> Result<&str, Error> {
        if !self.scope.shares_replay_domain(scope) {
            return Err(Error::invalid_input(
                "OpenAI Responses file reference belongs to a different replay scope",
            ));
        }
        Ok(self.file_id())
    }
}

pub(super) fn valid_file_id(file_id: &str) -> bool {
    file_id.len() <= 64
        && file_id.starts_with("file")
        && file_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

impl fmt::Debug for ResponsesFileReference {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResponsesFileReference")
            .field("file_id_bytes", &self.file_id.len())
            .finish_non_exhaustive()
    }
}

// Store the non-secret replay identity as annotation fields. The request only projects file_id.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileReferenceFields {
    file_id: String,
    provider_id: ProviderId,
    platform_id: PlatformId,
    protocol_id: ProtocolId,
    api_mode_id: ApiModeId,
    replay_kind: FileReplayKind,
    replay_domain_id: ReplayDomainId,
    caller_scope_id: ReplayDomainId,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FileReplayKind {
    Official,
    Custom,
}

impl Serialize for ResponsesFileReference {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let missing_scope = || serde::ser::Error::custom("missing OpenAI Responses file scope");
        let domain = self.scope.replay_domain().ok_or_else(missing_scope)?;
        let audience = domain.audience();
        FileReferenceFields {
            file_id: self.file_id.clone(),
            provider_id: self.scope.provider_id().clone(),
            platform_id: self.scope.platform().cloned().ok_or_else(missing_scope)?,
            protocol_id: self.scope.protocol().cloned().ok_or_else(missing_scope)?,
            api_mode_id: self.scope.api_mode().cloned().ok_or_else(missing_scope)?,
            replay_kind: if audience.is_official() {
                FileReplayKind::Official
            } else {
                FileReplayKind::Custom
            },
            replay_domain_id: audience.id().clone(),
            caller_scope_id: domain.caller_scope().cloned().ok_or_else(missing_scope)?,
        }
        .serialize(serializer)
    }
}

impl TryFrom<FileReferenceFields> for ResponsesFileReference {
    type Error = Error;

    fn try_from(fields: FileReferenceFields) -> Result<Self, Error> {
        let domain = match fields.replay_kind {
            FileReplayKind::Official => ReplayDomain::official(fields.replay_domain_id),
            FileReplayKind::Custom => ReplayDomain::custom(fields.replay_domain_id),
        }
        .with_caller_scope(fields.caller_scope_id);
        let scope = ProviderScope::new(fields.provider_id)
            .with_platform(fields.platform_id)
            .with_protocol(fields.protocol_id)
            .with_api_mode(fields.api_mode_id)
            .with_replay_domain(domain);
        Self::new(fields.file_id, scope)
    }
}

/// Direct audio format metadata for an `input_audio` block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", try_from = "AudioFormatFields")]
#[non_exhaustive]
pub enum ResponsesAudioFormat {
    #[serde(rename = "audio/wav")]
    Wav,
    #[serde(rename = "audio/mpeg")]
    Mp3,
    #[serde(rename = "audio/mp4")]
    M4a,
    #[serde(rename = "audio/webm")]
    Webm,
    #[serde(rename = "audio/ogg")]
    Ogg,
    /// Headerless mono, signed 16-bit little-endian PCM at the actual source rate.
    #[serde(rename = "audio/pcm")]
    Pcm { sample_rate: u32 },
}

impl ResponsesAudioFormat {
    pub const fn media_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Mp3 => "audio/mpeg",
            Self::M4a => "audio/mp4",
            Self::Webm => "audio/webm",
            Self::Ogg => "audio/ogg",
            Self::Pcm { .. } => "audio/pcm",
        }
    }

    pub fn validate(self) -> Result<(), Error> {
        if let Self::Pcm { sample_rate } = self
            && !(8_000..=48_000).contains(&sample_rate)
        {
            return Err(Error::invalid_input(
                "OpenAI Responses PCM sample rate must be an integer from 8000 to 48000 Hz",
            ));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AudioFormatFields {
    #[serde(rename = "type")]
    media_type: String,
    #[serde(default, deserialize_with = "present_sample_rate")]
    sample_rate: Option<u32>,
}

fn present_sample_rate<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<u32>, D::Error> {
    u32::deserialize(deserializer).map(Some)
}

impl TryFrom<AudioFormatFields> for ResponsesAudioFormat {
    type Error = Error;

    fn try_from(fields: AudioFormatFields) -> Result<Self, Error> {
        let format = match (fields.media_type.as_str(), fields.sample_rate) {
            ("audio/pcm", Some(sample_rate)) => Self::Pcm { sample_rate },
            ("audio/pcm", None) => {
                return Err(Error::invalid_input(
                    "OpenAI Responses raw PCM requires format.sample_rate",
                ));
            }
            (_, Some(_)) => {
                return Err(Error::invalid_input(
                    "OpenAI Responses container audio must omit format.sample_rate",
                ));
            }
            ("audio/wav", None) => Self::Wav,
            ("audio/mpeg", None) => Self::Mp3,
            ("audio/mp4", None) => Self::M4a,
            ("audio/webm", None) => Self::Webm,
            ("audio/ogg", None) => Self::Ogg,
            _ => {
                return Err(Error::unsupported(
                    "OpenAI Responses audio input has an unsupported format",
                ));
            }
        };
        format.validate()?;
        Ok(format)
    }
}

/// The wire interpretation of one Responses input content node.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResponsesMediaIntent {
    /// Encode audio from the media part, or use an empty text anchor for an uploaded file.
    Audio {
        file: Option<ResponsesFileReference>,
        format: Option<ResponsesAudioFormat>,
    },
    /// Encode generic file input. An uploaded file reference uses an empty text anchor.
    File(Option<ResponsesFileReference>),
    Video(ResponsesVideoReference),
}

/// A video source referenced from an empty user text anchor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResponsesVideoReference {
    Server(ResponsesFileReference),
    Client(ResponsesVideoId),
}

/// Provider-owned content annotations projected into Responses wire controls.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResponsesContentNodeOptions {
    pub(super) breakpoint: Option<ResponsesCacheBreakpoint>,
    pub(super) media: Option<ResponsesMediaIntent>,
}

impl ResponsesContentNodeOptions {
    pub fn with_cache_breakpoint(mut self, breakpoint: ResponsesCacheBreakpoint) -> Self {
        self.breakpoint = Some(breakpoint);
        self
    }

    pub fn with_media(mut self, media: ResponsesMediaIntent) -> Self {
        self.media = Some(media);
        self
    }
}

/// Resolves annotations owned by a configured Responses provider or dialect.
pub trait ResponsesContentAnnotationResolver: Send + Sync {
    fn resolve_content(
        &self,
        annotations: &ContentAnnotations,
    ) -> Result<ResponsesContentNodeOptions, Error>;
}

const MAX_MESSAGE_PHASE_BYTES: usize = 128;

/// Explicit OpenAI Responses `phase` annotation attached to an assistant [`siumai_core::Message`].
///
/// Common Responses phase labels include `"commentary"` and `"final_answer"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponsesMessagePhase {
    phase: String,
}

impl ResponsesMessagePhase {
    /// Construct a validated message phase annotation.
    pub fn new(phase: impl Into<String>) -> Result<Self, Error> {
        let phase = phase.into();
        validate_message_phase(&phase)?;
        Ok(Self { phase })
    }

    /// Construct the standard `"commentary"` assistant message phase.
    pub fn commentary() -> Self {
        Self {
            phase: "commentary".to_string(),
        }
    }

    /// Construct the standard `"final_answer"` assistant message phase.
    pub fn final_answer() -> Self {
        Self {
            phase: "final_answer".to_string(),
        }
    }

    /// Return the wire phase string.
    pub fn as_str(&self) -> &str {
        &self.phase
    }

    pub(crate) fn validate(&self) -> Result<(), Error> {
        validate_message_phase(&self.phase)
    }
}

impl TypedProviderAnnotation for ResponsesMessagePhase {
    type Target = MessageAnnotationTarget;

    const NAMESPACE: &'static str = "openai.responses.message_phase";
}

pub(crate) fn validate_message_phase(phase: &str) -> Result<(), Error> {
    if phase.trim().is_empty()
        || phase.len() > MAX_MESSAGE_PHASE_BYTES
        || phase.chars().any(char::is_control)
    {
        return Err(Error::invalid_input(
            "OpenAI Responses message phase must be 1..=128 non-control characters",
        ));
    }
    Ok(())
}
