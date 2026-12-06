//! Serializable message history for repeated model and agent calls.

use std::fmt;

use serde::{Deserialize, Serialize};
use siumai_core::{Error, ErrorKind, Message, MessageRole};

use crate::{Agent, GenerateTextResult, ModelSource, generate_text};

/// Mutable history for a multi-turn conversation.
///
/// Sending a turn updates the stored history only after generation succeeds. The history
/// includes the assistant and tool messages produced by the runtime. JSON serialization
/// includes the message contents.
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
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Conversation {
    messages: Vec<Message>,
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
        Self { messages }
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
    /// messages and then the most recent messages. The limit is applied per message.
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
            self.messages.drain(prefix..prefix + remove);
        }
    }

    /// Serialize the entire message history to JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Deserialize a conversation previously serialized with [`Self::to_json`].
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Send a user text message with the stored history and commit the successful turn.
    pub async fn send<M: ModelSource>(
        &mut self,
        model: M,
        user_message: impl Into<String>,
    ) -> Result<GenerateTextResult<String>, Error> {
        let result = generate_text(model)
            .messages(self.next_messages(Message::user(user_message)))
            .await?;
        self.commit_turn(0, result)
    }

    /// Send a user text message through an agent and commit the successful turn.
    pub async fn send_with_agent(
        &mut self,
        agent: &Agent,
        user_message: impl Into<String>,
    ) -> Result<GenerateTextResult<String>, Error> {
        self.send_message_with_agent(agent, Message::user(user_message))
            .await
    }

    /// Send a canonical message, such as a multimodal user message, through an agent.
    ///
    /// Agent instructions apply to each call. Stored history includes the conversation's
    /// existing messages and the messages appended during the successful turn.
    pub async fn send_message_with_agent(
        &mut self,
        agent: &Agent,
        message: Message,
    ) -> Result<GenerateTextResult<String>, Error> {
        let result = agent.generate(self.next_messages(message)).await?;
        self.commit_turn(agent.instruction_count(), result)
    }

    fn next_messages(&self, message: Message) -> Vec<Message> {
        let mut messages = self.messages.clone();
        messages.push(message);
        messages
    }

    fn commit_turn(
        &mut self,
        instruction_count: usize,
        result: GenerateTextResult<String>,
    ) -> Result<GenerateTextResult<String>, Error> {
        let first_new = instruction_count + self.len();
        let turn = result
            .messages
            .get(first_new..)
            .filter(|turn| !turn.is_empty());
        let turn = turn.ok_or_else(|| {
            Error::new(
                ErrorKind::Internal,
                "generation result is missing the conversation turn",
            )
        })?;
        self.messages.extend_from_slice(turn);
        Ok(result)
    }
}
