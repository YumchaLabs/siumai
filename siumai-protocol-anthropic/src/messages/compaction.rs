use std::{collections::BTreeSet, fmt};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::MessagesCodecError;

/// A standalone request to summarize the conversation.
///
/// Use `compact-2026-09-04` on the request and when replaying the signed
/// summary. See <https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand>.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnDemandCompaction {
    #[serde(rename = "type")]
    kind: CompactionKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    instructions: Option<String>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum CompactionKind {
    #[default]
    Summarize,
}

impl OnDemandCompaction {
    pub const fn summarize() -> Self {
        Self {
            kind: CompactionKind::Summarize,
            instructions: None,
        }
    }

    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        let instructions = instructions.into();
        self.instructions = (!instructions.trim().is_empty()).then_some(instructions);
        self
    }

    pub fn instructions(&self) -> Option<&str> {
        self.instructions.as_deref()
    }

    pub(crate) fn validate(&self) -> Result<(), MessagesCodecError> {
        if self.instructions.as_ref().is_some_and(|instructions| {
            !instructions.trim().is_empty() && instructions.chars().count() > 16_384
        }) {
            return Err(invalid(
                "instructions must contain at most 16384 characters",
            ));
        }
        Ok(())
    }
}

impl fmt::Debug for OnDemandCompaction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OnDemandCompaction")
            .field("has_instructions", &self.instructions.is_some())
            .finish()
    }
}

pub(crate) fn validate_compaction_option(value: &Value) -> Result<(), MessagesCodecError> {
    OnDemandCompaction::deserialize(value)
        .map_err(|_| invalid("must be a summarize object with optional instructions"))?
        .validate()
}

/// Validate the compaction contract on an encoded Messages body, including
/// fields added by a provider's checked raw body overlay.
pub fn validate_compaction_request(body: &Value) -> Result<(), MessagesCodecError> {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .map(Vec::as_slice);
    let blocks = messages.into_iter().flatten().flat_map(content_blocks);
    let mut compactions = blocks.filter(|block| block["type"] == "compaction");
    let has_signed_block = compactions.clone().any(is_signed_compaction);
    if !body["thread"].is_null() && (has_signed_block || !body["compaction"].is_null()) {
        return Err(invalid(
            "on-demand compaction cannot be combined with thread",
        ));
    }
    let budget_has_remaining = !body["output_config"]["task_budget"]["remaining"].is_null();
    if has_signed_block {
        if compactions.nth(1).is_some()
            || !messages
                .and_then(|messages| messages.first())
                .and_then(|message| content_blocks(message).next())
                .is_some_and(is_signed_compaction)
        {
            return Err(invalid(
                "exactly one signed compaction block must lead the conversation",
            ));
        }
        if budget_has_remaining
            || body["context_management"]["edits"]
                .as_array()
                .is_some_and(|edits| edits.iter().any(|edit| edit["type"] == "compact_20260112"))
        {
            return Err(invalid(
                "signed compaction history cannot be combined with threshold compaction or task budget remaining",
            ));
        }
    }

    let Some(compaction) = body.get("compaction").filter(|value| !value.is_null()) else {
        return Ok(());
    };
    validate_compaction_option(compaction)?;
    if !body["context_management"].is_null()
        || !body["stop_sequences"].is_null()
        || !body["output_config"]["format"].is_null()
        || !body["output_format"].is_null()
        || budget_has_remaining
        || matches!(body["tool_choice"]["type"].as_str(), Some("any" | "tool"))
    {
        return Err(invalid(
            "cannot be combined with context management, stop sequences, structured output, \
             task budget remaining, or forced tool use",
        ));
    }
    if body["max_tokens"] == 0 {
        return Err(invalid("requires a positive max_tokens value"));
    }
    if messages.is_some_and(has_unanswered_tool_use) {
        return Err(invalid(
            "requires tool results for the final assistant turn",
        ));
    }
    Ok(())
}

pub(crate) fn validate_compaction_block(block: &Value) -> Result<(), MessagesCodecError> {
    if !matches!(block.get("content"), Some(Value::Null))
        && !block["content"]
            .as_str()
            .is_some_and(|content| !content.is_empty())
    {
        return Err(MessagesCodecError::ProtocolViolation {
            reason: "compaction block omitted valid content",
        });
    }
    if block.get("signature").is_some_and(|signature| {
        !signature.is_null() && (!is_signed_compaction(block) || !block["content"].is_string())
    }) {
        return Err(MessagesCodecError::ProtocolViolation {
            reason: "signed compaction block omitted a signature or summary",
        });
    }
    if block
        .get("encrypted_content")
        .is_some_and(|value| !value.is_null() && !value.is_string())
    {
        return Err(MessagesCodecError::ProtocolViolation {
            reason: "compaction block contained invalid encrypted state",
        });
    }
    Ok(())
}

pub(crate) fn is_signed_compaction(block: &Value) -> bool {
    block["type"] == "compaction"
        && block["signature"]
            .as_str()
            .is_some_and(|signature| !signature.is_empty())
}

fn content_blocks(message: &Value) -> impl Iterator<Item = &Value> + Clone {
    message
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

fn has_unanswered_tool_use(messages: &[Value]) -> bool {
    let Some(last_assistant) = messages
        .iter()
        .rposition(|message| message["role"] == "assistant")
    else {
        return false;
    };
    let results = messages[last_assistant + 1..]
        .iter()
        .flat_map(content_blocks)
        .filter(|block| block["type"] == "tool_result")
        .filter_map(|result| result["tool_use_id"].as_str())
        .collect::<BTreeSet<_>>();
    content_blocks(&messages[last_assistant])
        .filter(|block| block["type"] == "tool_use")
        .any(|call| call["id"].as_str().is_none_or(|id| !results.contains(id)))
}

fn invalid(reason: &'static str) -> MessagesCodecError {
    MessagesCodecError::InvalidOption {
        field: "compaction",
        reason,
    }
}
