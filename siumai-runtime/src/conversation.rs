//! Serializable message history for repeated model and agent calls.

use std::fmt;

use serde::de::{self, DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::error::Category;
use siumai_core::{
    ContentPart, Error, ErrorKind, MediaData, Message, MessageRole, ModelDescriptor, ToolOutcome,
    ToolResultPart,
};

use crate::history::{HistoryValidationError, ProjectionPolicy, validate_messages};
use crate::{Agent, ModelSource, RunOutcome, RunReport, RunResult, generate_text};

const DEFAULT_MAX_JSON_BYTES: usize = 4 * 1024 * 1024;
const DEFAULT_MAX_MESSAGES: usize = 2_048;

/// A conversation snapshot error with input-independent diagnostics.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ConversationError {
    #[error("an approval suspension has no settled turn to commit")]
    Suspended,
    #[error("the run transcript is not replayable")]
    InvalidHistory(#[from] HistoryValidationError),
    #[error("conversation contains URL-backed media")]
    MediaUrls,
    #[error("conversation JSON exceeds the {maximum}-byte limit")]
    JsonTooLarge { maximum: usize },
    #[error("conversation contains more than {maximum} messages")]
    TooManyMessages { maximum: usize },
    #[error("conversation JSON {kind:?} error at line {line}, column {column}")]
    Json {
        kind: Category,
        line: usize,
        column: usize,
    },
}

impl ConversationError {
    fn json(error: serde_json::Error) -> Self {
        Self::Json {
            kind: error.classify(),
            line: error.line(),
            column: error.column(),
        }
    }
}

/// Mutable history for a multi-turn conversation.
///
/// Sending a turn updates the stored history only after generation succeeds. The history
/// includes the assistant and tool messages produced by the runtime. Snapshots serialize
/// message contents together with optional replay-scope metadata (`source`) so deserialized
/// conversations can continue cleanly on the same model/replay domain or transition to another
/// model using [`Conversation::with_projection_policy`]. Serialization rejects URL-backed media
/// by default.
///
/// ```no_run
/// use siumai_runtime::{Agent, Conversation};
///
/// async fn follow_up(agent: &Agent) -> Result<(), siumai_core::Error> {
///     let mut conversation = Conversation::new();
///     conversation.send_with_agent(agent, "List two hiking routes").await?;
///     let reply = conversation.send_with_agent(agent, "Which route is shorter?").await?;
///     println!("{}", reply.text());
///     Ok(())
/// }
/// ```
#[derive(Clone, Default, Deserialize)]
pub struct Conversation {
    messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source: Option<ModelDescriptor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    projection_policy: Option<ProjectionPolicy>,
}

#[derive(Serialize)]
#[serde(rename = "Conversation")]
struct Snapshot<'a> {
    messages: &'a [Message],
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<&'a ModelDescriptor>,
    #[serde(skip_serializing_if = "Option::is_none")]
    projection_policy: Option<ProjectionPolicy>,
}

impl Serialize for Conversation {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.check_media_urls().map_err(serde::ser::Error::custom)?;
        self.snapshot().serialize(serializer)
    }
}

impl fmt::Debug for Conversation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Conversation")
            .field("message_count", &self.len())
            .finish()
    }
}

impl Conversation {
    /// Start an empty conversation.
    pub fn new() -> Self {
        Self::default()
    }

    /// Start a conversation with a system message.
    pub fn with_system(system: impl Into<String>) -> Self {
        Self::from_messages(vec![Message::system(system)])
    }

    /// Start a conversation with existing history in chronological order.
    pub fn from_messages(messages: Vec<Message>) -> Self {
        Self {
            messages,
            source: None,
            projection_policy: None,
        }
    }

    /// Configure the history projection policy used when continuing this conversation
    /// across providers, protocols, or deserialized replay boundaries.
    pub fn with_projection_policy(mut self, policy: ProjectionPolicy) -> Self {
        self.projection_policy = Some(policy);
        self
    }

    /// Update the history projection policy in place.
    pub fn set_projection_policy(&mut self, policy: ProjectionPolicy) {
        self.projection_policy = Some(policy);
    }

    /// Return the effective projection policy configured on this conversation.
    pub fn projection_policy(&self) -> ProjectionPolicy {
        self.projection_policy.unwrap_or_default()
    }

    /// Borrow the recorded replay source descriptor from the last committed turn, if any.
    pub fn source(&self) -> Option<&ModelDescriptor> {
        self.source.as_ref()
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    pub fn into_messages(self) -> Vec<Message> {
        self.messages
    }

    pub fn len(&self) -> usize {
        self.messages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }

    /// Remove all messages.
    pub fn clear(&mut self) {
        self.messages.clear();
        self.source = None;
    }

    /// Append one canonical message to the history.
    pub fn push(&mut self, message: Message) {
        self.messages.push(message);
    }

    /// Append a user text message.
    pub fn push_user(&mut self, text: impl Into<String>) {
        self.push(Message::user(text));
    }

    /// Append an assistant text message.
    pub fn push_assistant(&mut self, text: impl Into<String>) {
        self.push(Message::assistant(text));
    }

    /// Keep at most `max_messages` messages, prioritizing leading system and developer
    /// messages and then the most recent messages. If an assistant tool-call message and its
    /// consecutive tool-result messages would straddle the boundary, drop the entire group.
    pub fn truncate(&mut self, max_messages: usize) {
        let remove = self.len().saturating_sub(max_messages);
        if remove > 0 {
            let prefix = self
                .messages
                .iter()
                .take(max_messages)
                .take_while(|message| {
                    matches!(message.role(), MessageRole::System | MessageRole::Developer)
                })
                .count();
            let suffix = prefix + remove;
            let end = suffix
                + self.messages[suffix..]
                    .iter()
                    .take_while(|message| message.role() == MessageRole::Tool)
                    .count();
            self.messages.drain(prefix..end);
        }
        if self.is_empty() {
            self.source = None;
        }
    }

    /// Serialize the entire message history to JSON, rejecting all URL-backed media.
    pub fn to_json(&self) -> Result<String, ConversationError> {
        self.check_media_urls()?;
        self.to_json_allowing_media_urls()
    }

    /// Serialize the history with media URLs verbatim. Use only with URLs safe to persist.
    /// Signed URLs may grant access to private media and should be replaced before opting in.
    pub fn to_json_allowing_media_urls(&self) -> Result<String, ConversationError> {
        serde_json::to_string(&self.snapshot()).map_err(ConversationError::json)
    }

    /// Deserialize a conversation of at most 4 MiB and 2,048 messages.
    pub fn from_json(json: &str) -> Result<Self, ConversationError> {
        Self::from_json_with_limits(json, DEFAULT_MAX_JSON_BYTES, DEFAULT_MAX_MESSAGES)
    }

    /// Deserialize with caller-supplied encoded byte and message count limits.
    pub fn from_json_with_limits(
        json: &str,
        max_bytes: usize,
        max_messages: usize,
    ) -> Result<Self, ConversationError> {
        if json.len() > max_bytes {
            return Err(ConversationError::JsonTooLarge { maximum: max_bytes });
        }
        let mut deserializer = serde_json::Deserializer::from_str(json);
        let mut reader = SnapshotReader {
            max_messages,
            exceeded: false,
        };
        let snapshot = reader.deserialize(&mut deserializer).map_err(|error| {
            if reader.exceeded {
                ConversationError::TooManyMessages {
                    maximum: max_messages,
                }
            } else {
                ConversationError::json(error)
            }
        })?;
        deserializer.end().map_err(ConversationError::json)?;
        Ok(Self {
            messages: snapshot.messages,
            source: snapshot.source,
            projection_policy: snapshot.projection_policy,
        })
    }

    /// Send a user text message with the stored history and commit the successful turn.
    pub async fn send<M: ModelSource>(
        &mut self,
        model: M,
        user_message: impl Into<String>,
    ) -> Result<RunResult<String>, Error> {
        let messages = self.next_messages(Message::user(user_message))?;
        let mut call = generate_text(model)
            .messages(messages)
            .with_conversation_history(self.source.clone());
        if let Some(policy) = self.projection_policy {
            call = call.projection_policy(policy);
        }
        let result = call.await?.into_completed()?;
        self.commit_report(result.report()).map_err(commit_error)?;
        Ok(result)
    }

    /// Send a user text message through an agent and commit the successful turn.
    pub async fn send_with_agent<T: Send + 'static>(
        &mut self,
        agent: &Agent<T>,
        user_message: impl Into<String>,
    ) -> Result<RunResult<T>, Error> {
        self.send_message_with_agent(agent, Message::user(user_message))
            .await
    }

    /// Send a canonical message, such as a multimodal user message, through an agent.
    ///
    /// Agent instructions apply to each call. Stored history includes the conversation's
    /// existing messages and the messages appended during the successful turn.
    pub async fn send_message_with_agent<T: Send + 'static>(
        &mut self,
        agent: &Agent<T>,
        message: Message,
    ) -> Result<RunResult<T>, Error> {
        let messages = self.next_messages(message)?;
        let mut call = agent
            .generate(messages)
            .with_conversation_history(self.source.clone());
        if let Some(policy) = self.projection_policy {
            call = call.projection_policy(policy);
        }
        let result = call.await?.into_completed()?;
        self.commit_report(result.report()).map_err(commit_error)?;
        Ok(result)
    }

    fn next_messages(&self, message: Message) -> Result<Vec<Message>, Error> {
        let mut messages = self.messages.clone();
        messages.push(message);
        validate_messages(&messages).map_err(|error| {
            Error::invalid_input("conversation history is not replayable").with_source(error)
        })?;
        Ok(messages)
    }

    fn snapshot(&self) -> Snapshot<'_> {
        Snapshot {
            messages: &self.messages,
            source: self.source.as_ref(),
            projection_policy: self.projection_policy,
        }
    }

    fn check_media_urls(&self) -> Result<(), ConversationError> {
        let has_urls =
            self.messages
                .iter()
                .flat_map(Message::content)
                .any(|part| {
                    match part.content() {
                ContentPart::Media(media) => matches!(media.data, MediaData::Url(_)),
                ContentPart::ToolResult(result) => match &result.outcome {
                    ToolOutcome::Parts { parts } => parts.iter().any(|part| {
                        matches!(
                            part,
                            ToolResultPart::Media(media) if matches!(media.data, MediaData::Url(_))
                        )
                    }),
                    _ => false,
                },
                _ => false,
            }
                });
        if has_urls {
            return Err(ConversationError::MediaUrls);
        }
        Ok(())
    }

    /// Replace this conversation with the run's full, validated transcript.
    ///
    /// Pass the conversation's messages plus the new user turn to the run. Completed
    /// and stopped outcomes carry their settled transcript, including any compaction
    /// performed by `prepare_step`. Resume a suspended turn before committing it.
    pub fn commit<T>(&mut self, outcome: &RunOutcome<T>) -> Result<(), ConversationError> {
        if matches!(outcome, RunOutcome::Suspended(_)) {
            return Err(ConversationError::Suspended);
        }
        self.commit_report(outcome.report())
    }

    fn commit_report(&mut self, report: &RunReport) -> Result<(), ConversationError> {
        validate_messages(report.messages())?;
        self.messages = report.messages().to_vec();
        self.source = report.history_source.clone();
        Ok(())
    }
}

fn commit_error(error: ConversationError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "conversation turn could not be committed",
    )
    .with_source(error)
}

struct OwnedSnapshot {
    messages: Vec<Message>,
    source: Option<ModelDescriptor>,
    projection_policy: Option<ProjectionPolicy>,
}

struct SnapshotReader {
    max_messages: usize,
    exceeded: bool,
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum SnapshotField {
    Messages,
    Source,
    ProjectionPolicy,
    #[serde(other)]
    Other,
}

impl<'de> DeserializeSeed<'de> for &mut SnapshotReader {
    type Value = OwnedSnapshot;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_struct(
            "Conversation",
            &["messages", "source", "projection_policy"],
            self,
        )
    }
}

impl<'de> Visitor<'de> for &mut SnapshotReader {
    type Value = OwnedSnapshot;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a conversation snapshot")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut messages = None;
        let mut source = None;
        let mut projection_policy = None;
        while let Some(field) = map.next_key()? {
            match field {
                SnapshotField::Messages => {
                    if messages.is_some() {
                        return Err(de::Error::duplicate_field("messages"));
                    }
                    messages = Some(map.next_value_seed(MessageReader(self))?);
                }
                SnapshotField::Source => {
                    if source.is_some() {
                        return Err(de::Error::duplicate_field("source"));
                    }
                    source = Some(map.next_value::<Option<ModelDescriptor>>()?);
                }
                SnapshotField::ProjectionPolicy => {
                    if projection_policy.is_some() {
                        return Err(de::Error::duplicate_field("projection_policy"));
                    }
                    projection_policy = Some(map.next_value::<Option<ProjectionPolicy>>()?);
                }
                SnapshotField::Other => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        let messages = messages.ok_or_else(|| de::Error::missing_field("messages"))?;
        Ok(OwnedSnapshot {
            messages,
            source: source.flatten(),
            projection_policy: projection_policy.flatten(),
        })
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Self::Value, A::Error> {
        let messages = sequence
            .next_element_seed(MessageReader(self))?
            .ok_or_else(|| de::Error::missing_field("messages"))?;
        let source = sequence
            .next_element::<Option<ModelDescriptor>>()?
            .flatten();
        let projection_policy = sequence
            .next_element::<Option<ProjectionPolicy>>()?
            .flatten();
        Ok(OwnedSnapshot {
            messages,
            source,
            projection_policy,
        })
    }
}

struct MessageReader<'a>(&'a mut SnapshotReader);

impl<'de> DeserializeSeed<'de> for MessageReader<'_> {
    type Value = Vec<Message>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for MessageReader<'_> {
    type Value = Vec<Message>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a bounded sequence of messages")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Self::Value, A::Error> {
        let mut messages = Vec::new();
        while messages.len() < self.0.max_messages {
            match sequence.next_element()? {
                Some(message) => messages.push(message),
                None => return Ok(messages),
            }
        }
        if sequence.next_element::<IgnoredAny>()?.is_some() {
            self.0.exceeded = true;
            return Err(de::Error::custom("conversation message limit exceeded"));
        }
        Ok(messages)
    }
}
