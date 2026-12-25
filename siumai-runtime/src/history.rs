//! Provider-neutral conversation history, compaction, and replay projection.
//!
//! A [`LanguageRequest`] is intentionally more
//! expressive than the wire format accepted by any one provider.  In
//! particular, it may contain provider-native opaque items. This module makes
//! the boundary explicit: a continuation in the same replay domain is
//! lossless, while another transition either succeeds with an audit trail or
//! is rejected before any provider call is made.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;

use serde::{Deserialize, Serialize};
use siumai_core::{
    ContentPart, ExecutionOwner, LanguageRequest, Message, MessagePart, MessageRole,
    MessageValidationError, ModelDescriptor, OpaqueProviderItem, ProviderItemRelation, ToolOutcome,
    ToolResult,
};
use thiserror::Error;

pub use crate::usage::{StepUsageSummary, UsageCoverage};

/// A contiguous group of messages that can be kept or removed together.
#[derive(Clone, Copy, PartialEq)]
pub struct Exchange<'a> {
    messages: &'a [Message],
}

impl<'a> Exchange<'a> {
    /// Borrow the original messages in chronological order.
    pub fn messages(&self) -> &'a [Message] {
        self.messages
    }
}

impl fmt::Debug for Exchange<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Exchange")
            .field("message_count", &self.messages.len())
            .finish()
    }
}

/// Group consecutive messages into user-led exchanges.
///
/// Messages before the first user message form a leading exchange. When tool
/// links cross user messages, the exchanges at both ends and between them
/// become one contiguous exchange. Opaque envelopes link through shared
/// identities in the same replay scope or through a matching portable call ID.
pub fn group_exchanges(messages: &[Message]) -> Vec<Exchange<'_>> {
    exchange_ranges(messages)
        .into_iter()
        .map(|range| Exchange {
            messages: &messages[range],
        })
        .collect()
}

/// The original history divided at an exchange boundary.
#[derive(Clone, Copy, PartialEq)]
pub struct SplitMessages<'a> {
    /// The leading system and developer messages in their original order.
    pub instructions: &'a [Message],
    /// Messages preceding the requested recent exchanges.
    pub older: &'a [Message],
    /// Messages in the requested recent exchanges.
    pub recent: &'a [Message],
}

impl fmt::Debug for SplitMessages<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SplitMessages")
            .field("instruction_count", &self.instructions.len())
            .field("older_message_count", &self.older.len())
            .field("recent_message_count", &self.recent.len())
            .finish()
    }
}

/// Separate the instruction prefix and up to `keep_last_exchanges` recent exchanges.
///
/// Zero places the entire conversation body in [`SplitMessages::older`].
pub fn split_messages(messages: &[Message], keep_last_exchanges: usize) -> SplitMessages<'_> {
    let prefix = messages
        .iter()
        .take_while(|message| {
            matches!(message.role(), MessageRole::System | MessageRole::Developer)
        })
        .count();
    let (instructions, body) = messages.split_at(prefix);
    let ranges = exchange_ranges(body);
    let first_recent = ranges.len().saturating_sub(keep_last_exchanges);
    let boundary = ranges
        .get(first_recent)
        .map_or(body.len(), |range| range.start);
    let (older, recent) = body.split_at(boundary);
    SplitMessages {
        instructions,
        older,
        recent,
    }
}

/// Retention and redaction settings for [`prune_messages`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PruneOptions {
    /// The number of recent exchanges to keep verbatim.
    pub keep_last_exchanges: usize,
    /// Remove complete older exchanges without replay-critical state.
    pub drop_older_exchanges: bool,
    /// Remove reasoning parts from retained older exchanges.
    pub strip_older_reasoning: bool,
    /// Redact older tool results whose JSON encoding exceeds this byte limit.
    pub max_older_tool_result_bytes: Option<usize>,
}

/// Compact older exchanges and retain the instruction prefix and recent exchanges verbatim.
///
/// Exchanges containing instructions, opaque items, future roles or content, or unresolved tool
/// calls are kept. Redaction preserves tool IDs, names, annotations, and outcome classifications.
pub fn prune_messages(messages: &[Message], options: PruneOptions) -> Vec<Message> {
    let split = split_messages(messages, options.keep_last_exchanges);
    let known_results = collect_result_ids(messages);
    let mut retained = split.instructions.to_vec();
    for exchange in group_exchanges(split.older) {
        let exchange = exchange.messages();
        if options.drop_older_exchanges
            && !exchange
                .iter()
                .any(|message| protects_exchange(message, &known_results))
        {
            continue;
        }
        let first = retained.len();
        retained.extend_from_slice(exchange);
        let older = &mut retained[first..];
        if options.strip_older_reasoning {
            for message in older.iter_mut() {
                message
                    .content_mut()
                    .retain(|part| !matches!(part.content(), ContentPart::Reasoning { .. }));
            }
        }
        if let Some(maximum) = options.max_older_tool_result_bytes {
            for part in older.iter_mut().flat_map(Message::content_mut) {
                if let ContentPart::ToolResult(result) = part.content_mut()
                    && crate::tool::tool_result_bytes(result).is_ok_and(|bytes| bytes > maximum)
                {
                    redact_tool_result(&mut result.outcome);
                }
            }
        }
    }
    retained.extend_from_slice(split.recent);
    retained
}

fn protects_exchange(message: &Message, results: &BTreeSet<&str>) -> bool {
    !matches!(
        message.role(),
        MessageRole::User | MessageRole::Assistant | MessageRole::Tool
    ) || message.content().iter().any(|part| match part.content() {
        ContentPart::ToolCall(call) => !results.contains(call.id()),
        ContentPart::Text { .. }
        | ContentPart::Reasoning { .. }
        | ContentPart::Media(_)
        | ContentPart::Citation(_)
        | ContentPart::Refusal { .. }
        | ContentPart::ToolResult(_) => false,
        _ => true,
    })
}

fn redact_tool_result(outcome: &mut ToolOutcome) {
    const REDACTED: &str = "[tool output pruned]";
    match outcome {
        ToolOutcome::Success { value } => *value = serde_json::Value::String(REDACTED.into()),
        ToolOutcome::Parts { parts } => {
            *parts = vec![siumai_core::ToolResultPart::text(REDACTED)];
        }
        ToolOutcome::ExecutionFailed {
            message, details, ..
        } => {
            *message = REDACTED.into();
            *details = None;
        }
        ToolOutcome::Denied { reason } | ToolOutcome::Cancelled { reason } => {
            *reason = REDACTED.into()
        }
        _ => {}
    }
}

/// Replace tool outcomes in message and content order.
///
/// The callback can inspect each result. Its call ID, tool name, position, and
/// annotations are preserved. Provider-opaque content is left intact.
pub fn map_tool_results(messages: &mut [Message], mut map: impl FnMut(&ToolResult) -> ToolOutcome) {
    for part in messages.iter_mut().flat_map(Message::content_mut) {
        if let ContentPart::ToolResult(result) = part.content_mut() {
            result.outcome = map(result);
        }
    }
}

/// A role or tool-link violation in a conversation history.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum HistoryValidationError {
    /// A local call is still waiting for its tool result.
    #[error("local tool call at {location:?} has no result")]
    UnresolvedToolCall { location: ProjectionLocation },
    /// The message contains content incompatible with its role.
    #[error("invalid history message at index {message_index}")]
    InvalidMessage {
        message_index: usize,
        #[source]
        source: MessageValidationError,
    },
    /// The same local call identity was declared twice.
    #[error("duplicate tool call at {duplicate:?} (first call at {first:?})")]
    DuplicateToolCall {
        first: ProjectionLocation,
        duplicate: ProjectionLocation,
    },
    /// The tool result has no earlier local call in the history.
    #[error("tool result at {location:?} has no preceding call")]
    OrphanedToolResult { location: ProjectionLocation },
    /// More than one result refers to the same local call.
    #[error("duplicate tool result at {duplicate:?} (first result at {first:?})")]
    DuplicateToolResult {
        first: ProjectionLocation,
        duplicate: ProjectionLocation,
    },
    /// The tool result names a different tool than its call.
    #[error("tool result at {result:?} names a different tool than its call at {call:?}")]
    ToolResultNameMismatch {
        call: ProjectionLocation,
        result: ProjectionLocation,
    },
}

/// Validate message roles and the order, identity, and names of portable tool links.
///
/// Every local call must have a result. Provider-native links are checked at their respective
/// provider and projection boundaries.
pub fn validate_messages(messages: &[Message]) -> Result<(), HistoryValidationError> {
    struct SeenCall<'a> {
        location: ProjectionLocation,
        name: &'a str,
        needs_result: bool,
        result: Option<ProjectionLocation>,
    }

    let mut calls = BTreeMap::new();
    for (message_index, message) in messages.iter().enumerate() {
        message
            .validate()
            .map_err(|source| HistoryValidationError::InvalidMessage {
                message_index,
                source,
            })?;

        for (content_index, part) in message.content().iter().enumerate() {
            let location = ProjectionLocation::message_content(message_index, content_index);
            match part.content() {
                ContentPart::ToolCall(call) => {
                    let seen = SeenCall {
                        location,
                        name: call.name(),
                        needs_result: call.owner() == &ExecutionOwner::Local,
                        result: None,
                    };
                    if let Some(first) = calls.insert(call.id(), seen) {
                        return Err(HistoryValidationError::DuplicateToolCall {
                            first: first.location,
                            duplicate: location,
                        });
                    }
                }
                ContentPart::ToolResult(result) => {
                    let call = calls
                        .get_mut(result.call_id.as_str())
                        .ok_or(HistoryValidationError::OrphanedToolResult { location })?;
                    if let Some(first) = call.result {
                        return Err(HistoryValidationError::DuplicateToolResult {
                            first,
                            duplicate: location,
                        });
                    }
                    if result.name != call.name {
                        return Err(HistoryValidationError::ToolResultNameMismatch {
                            call: call.location,
                            result: location,
                        });
                    }
                    call.result = Some(location);
                }
                _ => {}
            }
        }
    }
    if let Some(call) = calls
        .values()
        .filter(|call| call.needs_result && call.result.is_none())
        .min_by_key(|call| (call.location.message_index(), call.location.content_index()))
    {
        return Err(HistoryValidationError::UnresolvedToolCall {
            location: call.location,
        });
    }
    Ok(())
}

fn exchange_ranges(messages: &[Message]) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0;
    let mut linked_through = 0;
    for (index, (message, link)) in messages.iter().zip(message_links(messages)).enumerate() {
        if index > linked_through && message.role() == MessageRole::User {
            ranges.push(start..index);
            start = index;
        }
        linked_through = linked_through.max(link);
    }
    if start < messages.len() {
        ranges.push(start..messages.len());
    }
    ranges
}

fn message_links(messages: &[Message]) -> Vec<usize> {
    // Each entry is the furthest index linked directly to that message.
    let mut links = vec![0; messages.len()];
    let mut tool_starts = BTreeMap::new();
    for (index, message) in messages.iter().enumerate() {
        for part in message.content() {
            let id = match part.content() {
                ContentPart::ToolCall(call) => call.id(),
                ContentPart::ToolResult(result) => result.call_id.as_str(),
                _ => continue,
            };
            let first = *tool_starts.entry(id).or_insert(index);
            links[first] = index;
        }
    }

    let mut provider_starts = BTreeMap::new();
    for (index, message) in messages.iter().enumerate() {
        for part in message.content() {
            let ContentPart::ProviderOpaque(item) = part.content() else {
                continue;
            };
            let scope = item.provenance().scope();
            let ids = item
                .item_id()
                .into_iter()
                .chain(item.relations().iter().map(ProviderItemRelation::target_id));
            for id in ids {
                let first = *provider_starts.entry((scope, id)).or_insert(index);
                links[first] = links[first].max(index);
                if let Some(&tool_index) = tool_starts.get(id) {
                    let first = index.min(tool_index);
                    links[first] = links[first].max(index.max(tool_index));
                }
            }
        }
    }
    links
}

/// How a history projection handles representational loss.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ProjectionPolicy {
    /// Reject required loss. Blocking state is rejected under either policy.
    #[default]
    Strict,
    /// Return the portable request together with diagnostics for dropped data,
    /// stripping bare `ContentPart::Reasoning` across provider/protocol boundaries.
    BestEffort,
    /// Like [`Self::BestEffort`], but preserves bare `ContentPart::Reasoning` parts
    /// when targeting a provider or protocol that explicitly accepts plain reasoning text.
    BestEffortPreserveReasoning,
}

/// Replay scope selected for one projected continuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ProjectionScope {
    /// Source and destination share one provider replay domain.
    ReplayDomain,
    /// Only provider-neutral portable content may cross the transition.
    PortableOnly,
}

/// How serious one projection diagnostic is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ProjectionSeverity {
    /// Provider metadata was removed, but the provider-neutral meaning remains.
    Advisory,
    /// Source data has no provider-neutral representation and was removed.
    Required,
    /// Continuing would leave an unresolved execution or approval state.
    Blocking,
}

/// Why a history item could not be carried to the target protocol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ProjectionLossReason {
    /// An opaque item belongs to another provider, platform, or protocol.
    ForeignProviderOpaque,
    /// Bare reasoning text cannot be replayed verbatim across provider or protocol boundaries.
    ForeignReasoning,
    /// An approval request is still waiting for an explicit decision.
    PendingApproval,
    /// The provider has deferred work that has not reached a terminal state.
    ProviderDeferred,
    /// A local tool call has not received a terminal result.
    UnresolvedLocalToolState,
    /// More than one tool call uses the same call identity.
    AmbiguousToolCallIdentity,
    /// A tool result has no call whose execution ownership can be verified.
    OrphanedToolResult,
    /// The runtime does not understand a newly added content part yet.
    UnsupportedContentPart,
}

/// Location of a content part in the input history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ProjectionLocation {
    /// A content part inside a request message.
    MessageContent {
        /// Zero-based message index.
        message_index: usize,
        /// Zero-based content-part index within the message.
        content_index: usize,
    },
}

impl ProjectionLocation {
    /// Construct a message-content location.
    pub const fn message_content(message_index: usize, content_index: usize) -> Self {
        Self::MessageContent {
            message_index,
            content_index,
        }
    }

    /// Return the zero-based message index.
    pub const fn message_index(self) -> usize {
        match self {
            Self::MessageContent { message_index, .. } => message_index,
        }
    }

    /// Return the zero-based content-part index.
    pub const fn content_index(self) -> usize {
        match self {
            Self::MessageContent { content_index, .. } => content_index,
        }
    }
}

/// One structured explanation of data changed or removed during projection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectionLoss {
    /// The category of state that was changed or removed.
    pub reason: ProjectionLossReason,
    /// Whether the diagnostic is advisory, required, or blocking.
    pub severity: ProjectionSeverity,
    /// Where the affected item appeared in the source request.
    pub location: ProjectionLocation,
}

impl ProjectionLoss {
    fn new(
        reason: ProjectionLossReason,
        severity: ProjectionSeverity,
        location: ProjectionLocation,
    ) -> Self {
        Self {
            reason,
            severity,
            location,
        }
    }
}

/// A projected request and the diagnostics produced while creating it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectedHistory {
    request: LanguageRequest,
    scope: ProjectionScope,
    losses: Vec<ProjectionLoss>,
}

impl ProjectedHistory {
    /// Return the projected request by reference.
    pub fn request(&self) -> &LanguageRequest {
        &self.request
    }

    /// Return the replay scope applied to this projection.
    pub const fn scope(&self) -> ProjectionScope {
        self.scope
    }

    /// Return all diagnostics in source order.
    pub fn losses(&self) -> &[ProjectionLoss] {
        &self.losses
    }

    /// Alias for callers that use diagnostics terminology.
    pub fn diagnostics(&self) -> &[ProjectionLoss] {
        self.losses()
    }

    /// Consume the projection and return the request and diagnostics.
    pub fn into_parts(self) -> (LanguageRequest, ProjectionScope, Vec<ProjectionLoss>) {
        (self.request, self.scope, self.losses)
    }

    /// Consume the projection and return only the request.
    pub fn into_request(self) -> LanguageRequest {
        self.request
    }
}

/// Error returned when the selected policy cannot safely project history.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("history projection under {policy:?} policy contains incompatible provider state")]
pub struct HistoryProjectionError {
    policy: ProjectionPolicy,
    scope: ProjectionScope,
    losses: Vec<ProjectionLoss>,
}

impl HistoryProjectionError {
    fn new(policy: ProjectionPolicy, scope: ProjectionScope, losses: Vec<ProjectionLoss>) -> Self {
        Self {
            policy,
            scope,
            losses,
        }
    }

    /// Return the policy that rejected the projection.
    pub const fn policy(&self) -> ProjectionPolicy {
        self.policy
    }

    /// Return whether the attempted transition stayed inside one replay domain.
    pub const fn scope(&self) -> ProjectionScope {
        self.scope
    }

    /// Return all diagnostics that caused rejection.
    pub fn losses(&self) -> &[ProjectionLoss] {
        &self.losses
    }

    /// Consume the error and return its diagnostics.
    pub fn into_losses(self) -> Vec<ProjectionLoss> {
        self.losses
    }
}

/// Project a request from one model descriptor to another.
///
/// Matching provider/platform/protocol/API mode and an exact non-secret replay
/// domain are treated as one replay boundary. Foreign or unresolved state is
/// still validated inside that domain. Other transitions keep portable content,
/// preserve opaque items already native to the target protocol, and remove
/// source-native state with explicit diagnostics. No response metadata is
/// converted into request options by this function.
pub fn project_history(
    request: LanguageRequest,
    source: &ModelDescriptor,
    target: &ModelDescriptor,
    policy: ProjectionPolicy,
) -> Result<ProjectedHistory, HistoryProjectionError> {
    project_history_from(request, Some(source), target, policy)
}

pub(crate) fn project_history_from(
    request: LanguageRequest,
    source: Option<&ModelDescriptor>,
    target: &ModelDescriptor,
    policy: ProjectionPolicy,
) -> Result<ProjectedHistory, HistoryProjectionError> {
    let same_domain =
        source.is_some_and(|source| source.scope().shares_replay_domain(target.scope()));
    let scope = if same_domain {
        ProjectionScope::ReplayDomain
    } else {
        ProjectionScope::PortableOnly
    };

    let LanguageRequest {
        messages,
        generation,
        tools,
        tool_choice,
        structured_output,
    } = request;

    let call_dispositions =
        collect_call_dispositions(&messages, &collect_result_ids(&messages), same_domain);
    let mut losses = Vec::new();
    let mut projected_messages = Vec::with_capacity(messages.len());

    for (message_index, message) in messages.into_iter().enumerate() {
        let (role, content, message_annotations) = message.into_parts();
        let had_content = !content.is_empty();
        let mut projected_content = Vec::with_capacity(content.len());

        for (content_index, part) in content.into_iter().enumerate() {
            let location = ProjectionLocation::message_content(message_index, content_index);
            let (content, content_annotations) = part.into_parts();
            match content {
                portable @ (ContentPart::Text { .. } | ContentPart::Media(_)) => {
                    projected_content.push(MessagePart::from_parts(portable, content_annotations))
                }
                reasoning @ ContentPart::Reasoning { .. } => {
                    if same_domain || policy == ProjectionPolicy::BestEffortPreserveReasoning {
                        projected_content
                            .push(MessagePart::from_parts(reasoning, content_annotations));
                    } else {
                        losses.push(ProjectionLoss::new(
                            ProjectionLossReason::ForeignReasoning,
                            ProjectionSeverity::Required,
                            location,
                        ));
                    }
                }
                ContentPart::Citation(_) | ContentPart::Refusal { .. } => {
                    losses.push(ProjectionLoss::new(
                        ProjectionLossReason::UnsupportedContentPart,
                        ProjectionSeverity::Required,
                        location,
                    ));
                }
                ContentPart::ProviderOpaque(item) => {
                    if source.is_some() && opaque_matches_target(&item, target) {
                        projected_content.push(MessagePart::from_parts(
                            ContentPart::ProviderOpaque(item),
                            content_annotations,
                        ));
                    } else {
                        let (reason, severity) = classify_opaque_loss(&item);
                        losses.push(ProjectionLoss::new(reason, severity, location));
                    }
                }
                ContentPart::ToolCall(call) => match call_dispositions.get(call.id()) {
                    Some(ToolCallDisposition::Portable) => {
                        projected_content.push(MessagePart::from_parts(
                            ContentPart::ToolCall(call),
                            content_annotations,
                        ));
                    }
                    Some(ToolCallDisposition::Loss { reason, severity }) => {
                        losses.push(ProjectionLoss::new(reason.clone(), *severity, location));
                    }
                    None => unreachable!("every validated tool call has a disposition"),
                },
                ContentPart::ToolResult(result) => match call_dispositions.get(&result.call_id) {
                    Some(ToolCallDisposition::Loss { reason, severity }) => {
                        losses.push(ProjectionLoss::new(reason.clone(), *severity, location));
                    }
                    Some(ToolCallDisposition::Portable) => {
                        projected_content.push(MessagePart::from_parts(
                            ContentPart::ToolResult(result),
                            content_annotations,
                        ));
                    }
                    None if same_domain => projected_content.push(MessagePart::from_parts(
                        ContentPart::ToolResult(result),
                        content_annotations,
                    )),
                    None => losses.push(ProjectionLoss::new(
                        ProjectionLossReason::OrphanedToolResult,
                        ProjectionSeverity::Blocking,
                        location,
                    )),
                },
                other if same_domain => {
                    projected_content.push(MessagePart::from_parts(other, content_annotations))
                }
                _ => losses.push(ProjectionLoss::new(
                    ProjectionLossReason::UnsupportedContentPart,
                    ProjectionSeverity::Required,
                    location,
                )),
            }
        }

        if !projected_content.is_empty() || !had_content {
            projected_messages.push(Message::from_parts(
                role,
                projected_content,
                message_annotations,
            ));
        }
    }

    let projected = ProjectedHistory {
        request: LanguageRequest {
            messages: projected_messages,
            generation,
            tools,
            tool_choice,
            structured_output,
        },
        scope,
        losses,
    };

    if should_reject(policy, projected.losses()) {
        return Err(HistoryProjectionError::new(
            policy,
            scope,
            projected.losses.clone(),
        ));
    }

    Ok(projected)
}

fn opaque_matches_target(item: &OpaqueProviderItem, target: &ModelDescriptor) -> bool {
    item.provenance().matches_replay_target(target.scope())
}

fn collect_result_ids(messages: &[Message]) -> BTreeSet<&str> {
    messages
        .iter()
        .flat_map(Message::content)
        .filter_map(|part| match part.content() {
            ContentPart::ToolResult(result) => Some(result.call_id.as_str()),
            _ => None,
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolCallDisposition {
    Portable,
    Loss {
        reason: ProjectionLossReason,
        severity: ProjectionSeverity,
    },
}

fn collect_call_dispositions(
    messages: &[Message],
    result_ids: &BTreeSet<&str>,
    same_domain: bool,
) -> BTreeMap<String, ToolCallDisposition> {
    let mut dispositions = BTreeMap::new();
    for part in messages.iter().flat_map(Message::content) {
        let ContentPart::ToolCall(call) = part.content() else {
            continue;
        };
        if dispositions.contains_key(call.id()) {
            dispositions.insert(
                call.id().to_owned(),
                ToolCallDisposition::Loss {
                    reason: ProjectionLossReason::AmbiguousToolCallIdentity,
                    severity: ProjectionSeverity::Blocking,
                },
            );
            continue;
        }

        let disposition = if same_domain || result_ids.contains(call.id()) {
            ToolCallDisposition::Portable
        } else {
            ToolCallDisposition::Loss {
                reason: ProjectionLossReason::UnresolvedLocalToolState,
                severity: ProjectionSeverity::Blocking,
            }
        };
        dispositions
            .entry(call.id().to_owned())
            .or_insert(disposition);
    }
    dispositions
}

fn should_reject(policy: ProjectionPolicy, losses: &[ProjectionLoss]) -> bool {
    losses.iter().any(|loss| {
        loss.severity == ProjectionSeverity::Blocking
            || (policy == ProjectionPolicy::Strict && loss.severity == ProjectionSeverity::Required)
    })
}

pub(crate) fn classify_opaque_loss(
    item: &OpaqueProviderItem,
) -> (ProjectionLossReason, ProjectionSeverity) {
    let kind = normalize_kind(item.kind());
    let object = item.data().as_object();
    let top_level =
        |field: &str| object.and_then(|data| data.get(field).and_then(|value| value.as_str()));
    let nested = |parent: &str, field: &str| {
        object.and_then(|data| {
            data.get(parent)
                .and_then(|value| value.as_object())
                .and_then(|nested| nested.get(field))
                .and_then(|value| value.as_str())
        })
    };
    let has_lifecycle_value = |states: &[&str]| {
        if object
            .and_then(|data| data.get("pending"))
            .and_then(|value| value.as_bool())
            .is_some_and(|pending| pending)
            && states.contains(&"pending")
        {
            return true;
        }
        if object
            .and_then(|data| data.get("requires_action"))
            .and_then(|value| value.as_bool())
            .is_some_and(|required| required)
            && states.contains(&"requires_action")
        {
            return true;
        }

        [
            top_level("state"),
            top_level("status"),
            top_level("phase"),
            nested("response", "state"),
            nested("response", "status"),
            nested("item", "state"),
            nested("item", "status"),
        ]
        .into_iter()
        .flatten()
        .map(normalize_kind)
        .any(|state| states.iter().any(|candidate| *candidate == state))
    };
    let discriminators = [
        top_level("type"),
        top_level("event_type"),
        top_level("kind"),
        nested("event", "type"),
        nested("item", "type"),
        nested("response", "type"),
    ];

    if is_pending_approval_kind(&kind)
        || discriminators
            .iter()
            .flatten()
            .map(|value| normalize_kind(value))
            .any(|value| is_pending_approval_kind(&value))
        || has_lifecycle_value(APPROVAL_STATES)
    {
        return (
            ProjectionLossReason::PendingApproval,
            ProjectionSeverity::Blocking,
        );
    }
    if is_provider_deferred_kind(&kind)
        || discriminators
            .iter()
            .flatten()
            .map(|value| normalize_kind(value))
            .any(|value| is_provider_deferred_kind(&value))
        || has_lifecycle_value(DEFERRED_STATES)
    {
        return (
            ProjectionLossReason::ProviderDeferred,
            ProjectionSeverity::Blocking,
        );
    }

    (
        ProjectionLossReason::ForeignProviderOpaque,
        ProjectionSeverity::Required,
    )
}

const APPROVAL_STATES: &[&str] = &[
    "approval_required",
    "awaiting_approval",
    "pending_approval",
    "requires_approval",
];

const DEFERRED_STATES: &[&str] = &[
    "deferred",
    "in_progress",
    "pending",
    "queued",
    "requires_action",
];

fn normalize_kind(kind: &str) -> String {
    kind.trim()
        .to_ascii_lowercase()
        .chars()
        .map(|character| match character {
            '-' | '.' | ':' | '/' | ' ' => '_',
            other => other,
        })
        .collect()
}

fn is_pending_approval_kind(kind: &str) -> bool {
    kind.contains("approval_request")
        || kind.contains("pending_approval")
        || kind.contains("approval_required")
        || kind.contains("requires_approval")
}

fn is_provider_deferred_kind(kind: &str) -> bool {
    kind.contains("deferred")
        || kind.contains("requires_action")
        || kind.contains("provider_pending")
        || kind.contains("pending_provider")
        || kind.ends_with("_in_progress")
        || kind.ends_with("_queued")
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde::{Deserialize, Serialize};
    use serde_json::json;
    use siumai_core::{
        Citation, ContentAnnotationTarget, ContentPart, LanguageRequest, Message,
        MessageAnnotationTarget, MessagePart, MessageRole, ModelFamily, ModelId,
        OpaqueProviderItem, ProtocolId, ProviderId, ProviderProvenance, ReplayDomain,
        ReplayDomainId, ToolCall, ToolOutcome, ToolResult, TypedProviderAnnotation,
    };

    use super::*;

    fn target(provider: &str, protocol: &str, model: &str) -> ModelDescriptor {
        ModelDescriptor::new(
            ProviderId::new(provider).expect("test provider id"),
            ModelId::new(model).expect("test model id"),
            ModelFamily::Language,
        )
        .with_protocol(ProtocolId::new(protocol).expect("test protocol id"))
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("runtime-history-test").expect("test replay domain"),
        ))
    }

    fn opaque(
        provider: &str,
        protocol: &str,
        model: &str,
        kind: &str,
        data: serde_json::Value,
    ) -> OpaqueProviderItem {
        let source = target(provider, protocol, model);
        OpaqueProviderItem::new(
            ProviderProvenance::from_scope(source.scope(), source.model().clone())
                .expect("test provenance"),
            kind,
            data,
        )
        .expect("test opaque item")
    }

    fn request(content: Vec<ContentPart>) -> LanguageRequest {
        LanguageRequest::new(vec![Message::new(MessageRole::User, content)])
    }

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct HistoryMessageAnnotation {
        label: String,
    }

    impl TypedProviderAnnotation for HistoryMessageAnnotation {
        type Target = MessageAnnotationTarget;

        const NAMESPACE: &'static str = "openai";
    }

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct HistoryContentAnnotation {
        cache_boundary: bool,
    }

    impl TypedProviderAnnotation for HistoryContentAnnotation {
        type Target = ContentAnnotationTarget;

        const NAMESPACE: &'static str = "openai";
    }

    #[test]
    fn strict_is_the_default_policy() {
        assert_eq!(ProjectionPolicy::default(), ProjectionPolicy::Strict);
    }

    #[test]
    fn same_target_is_lossless() {
        let source = target("openai", "responses", "gpt-5.6");
        let item = opaque(
            "openai",
            "responses",
            "gpt-5.6",
            "response.output",
            json!({"id": "x"}),
        );
        let input = request(vec![ContentPart::ProviderOpaque(item)]);

        let projected = project_history(input.clone(), &source, &source, ProjectionPolicy::Strict)
            .expect("same target must be lossless");
        assert_eq!(projected.request(), &input);
        assert!(projected.losses().is_empty());
    }

    #[test]
    fn same_protocol_different_model_preserves_native_item() {
        let source = target("openai", "responses", "gpt-5.6");
        let target = target("openai", "responses", "gpt-5.7");
        let item = opaque(
            "openai",
            "responses",
            "gpt-5.6",
            "response.output",
            json!({"id": "x"}),
        );
        let input = request(vec![ContentPart::ProviderOpaque(item.clone())]);

        let projected = project_history(input, &source, &target, ProjectionPolicy::Strict)
            .expect("same protocol must preserve native item");
        assert_eq!(
            projected.request().messages[0].content()[0].content(),
            &ContentPart::ProviderOpaque(item)
        );
        assert!(projected.losses().is_empty());
    }

    #[test]
    fn same_target_still_rejects_foreign_opaque_state() {
        let source = target("openai", "openai.responses", "gpt-5.6");
        let input = request(vec![ContentPart::ProviderOpaque(opaque(
            "anthropic",
            "anthropic.messages",
            "opus-5",
            "message.content_block",
            json!({"type": "thinking"}),
        ))]);

        let error = project_history(input, &source, &source, ProjectionPolicy::Strict)
            .expect_err("foreign opaque state must be checked inside same-target history");
        assert_eq!(
            error.losses()[0].reason,
            ProjectionLossReason::ForeignProviderOpaque
        );
    }

    #[test]
    fn strict_rejects_foreign_opaque_state() {
        let source = target("openai", "responses", "gpt-5.6");
        let target = target("anthropic", "messages", "opus-5");
        let input = request(vec![ContentPart::ProviderOpaque(opaque(
            "openai",
            "responses",
            "gpt-5.6",
            "response.output",
            json!({"id": "x"}),
        ))]);

        let error = project_history(input, &source, &target, ProjectionPolicy::Strict)
            .expect_err("strict must reject foreign opaque state");
        assert_eq!(
            error.losses()[0].reason,
            ProjectionLossReason::ForeignProviderOpaque
        );
        assert_eq!(error.losses()[0].severity, ProjectionSeverity::Required);
    }

    #[test]
    fn best_effort_keeps_request_content_and_reports_response_only_content() {
        let source = target("openai", "responses", "gpt-5.6");
        let target = target("anthropic", "messages", "opus-5");
        let mut citation = Citation {
            source_id: "source-1".to_string(),
            title: None,
            url: None,
            start: None,
            end: None,
            provider: BTreeMap::new(),
        };
        citation
            .provider
            .insert("cache_hit".to_string(), json!(true));
        let input = request(vec![
            ContentPart::Text {
                text: "hello".to_string(),
            },
            ContentPart::Citation(citation),
            ContentPart::ProviderOpaque(opaque(
                "openai",
                "responses",
                "gpt-5.6",
                "response.output",
                json!({"id": "x"}),
            )),
        ]);

        let projected = project_history(input, &source, &target, ProjectionPolicy::BestEffort)
            .expect("best effort may remove representational loss");
        assert_eq!(projected.request().messages[0].content().len(), 1);
        assert!(matches!(
            projected.request().messages[0].content()[0].content(),
            ContentPart::Text { .. }
        ));
        assert!(projected.losses().iter().any(|loss| {
            loss.reason == ProjectionLossReason::UnsupportedContentPart
                && loss.severity == ProjectionSeverity::Required
        }));
        assert!(
            projected
                .losses()
                .iter()
                .any(|loss| loss.reason == ProjectionLossReason::ForeignProviderOpaque)
        );
    }

    #[test]
    fn projection_preserves_message_and_content_annotations() {
        let source = target("openai", "responses", "gpt-5.6");
        let target = target("anthropic", "messages", "opus-5");
        let message_annotation = HistoryMessageAnnotation {
            label: "durable-turn".to_string(),
        };
        let content_annotation = HistoryContentAnnotation {
            cache_boundary: true,
        };
        let mut citation = Citation {
            source_id: "source-1".to_string(),
            title: None,
            url: None,
            start: None,
            end: None,
            provider: BTreeMap::new(),
        };
        citation.provider.insert("trace".to_string(), json!(true));
        let text_part = MessagePart::new(ContentPart::Text {
            text: "portable".to_string(),
        })
        .with_provider_annotation(&content_annotation)
        .expect("valid content annotation");
        let message = Message::new(
            MessageRole::Assistant,
            [text_part, MessagePart::new(ContentPart::Citation(citation))],
        )
        .with_provider_annotation(&message_annotation)
        .expect("valid message annotation");

        let projected = project_history(
            LanguageRequest::new(vec![message]),
            &source,
            &target,
            ProjectionPolicy::BestEffort,
        )
        .expect("best effort reports response-only citation loss");
        let projected_message = &projected.request().messages[0];
        assert_eq!(
            projected_message
                .annotations()
                .decode::<HistoryMessageAnnotation>()
                .expect("message annotation decodes"),
            Some(message_annotation)
        );
        assert_eq!(
            projected_message.content()[0]
                .annotations()
                .decode::<HistoryContentAnnotation>()
                .expect("content annotation decodes"),
            Some(content_annotation)
        );
        assert!(matches!(
            projected_message.content()[0].content(),
            ContentPart::Text { text } if text == "portable"
        ));
        assert!(projected.losses().iter().any(|loss| {
            loss.reason == ProjectionLossReason::UnsupportedContentPart
                && loss.severity == ProjectionSeverity::Required
        }));
    }

    #[test]
    fn blocking_opaque_state_rejects_best_effort() {
        let source = target("openai", "responses", "gpt-5.6");
        let target = target("anthropic", "messages", "opus-5");
        let input = request(vec![ContentPart::ProviderOpaque(opaque(
            "openai",
            "openai.responses",
            "gpt-5.6",
            "response.output_item",
            json!({
                "id": "approval-1",
                "type": "mcp_approval_request"
            }),
        ))]);

        let error = project_history(input, &source, &target, ProjectionPolicy::BestEffort)
            .expect_err("pending approval is blocking even in best effort");
        assert_eq!(
            error.losses()[0].reason,
            ProjectionLossReason::PendingApproval
        );
        assert_eq!(error.losses()[0].severity, ProjectionSeverity::Blocking);
    }

    #[test]
    fn provider_deferred_state_rejects_best_effort() {
        let source = target("openai", "responses", "gpt-5.6");
        let target = target("anthropic", "messages", "opus-5");
        let input = request(vec![ContentPart::ProviderOpaque(opaque(
            "openai",
            "openai.responses",
            "gpt-5.6",
            "response.output_item.stream_event",
            json!({
                "type": "response.updated",
                "response": {"status": "in_progress"}
            }),
        ))]);

        let error = project_history(input, &source, &target, ProjectionPolicy::BestEffort)
            .expect_err("provider-deferred work is blocking even in best effort");
        assert_eq!(
            error.losses()[0].reason,
            ProjectionLossReason::ProviderDeferred
        );
        assert_eq!(error.losses()[0].severity, ProjectionSeverity::Blocking);
    }

    #[test]
    fn unresolved_local_tool_state_is_blocking() {
        let source = target("openai", "responses", "gpt-5.6");
        let target = target("anthropic", "messages", "opus-5");
        let call = ToolCall::local("call-1", "lookup", json!({"q": "rust"})).unwrap();

        let error = project_history(
            request(vec![ContentPart::ToolCall(call)]),
            &source,
            &target,
            ProjectionPolicy::BestEffort,
        )
        .expect_err("unresolved local tool state is blocking");
        assert_eq!(
            error.losses()[0].reason,
            ProjectionLossReason::UnresolvedLocalToolState
        );
        assert_eq!(error.losses()[0].severity, ProjectionSeverity::Blocking);
    }

    #[test]
    fn completed_local_tool_call_remains_portable() {
        let source = target("openai", "responses", "gpt-5.6");
        let target = target("anthropic", "messages", "opus-5");
        let call = ToolCall::local("call-1", "lookup", json!({"q": "rust"})).unwrap();
        let result = ToolResult {
            call_id: "call-1".to_string(),
            name: "lookup".to_string(),
            outcome: ToolOutcome::Success { value: json!("ok") },
        };

        let projected = project_history(
            request(vec![
                ContentPart::ToolCall(call),
                ContentPart::ToolResult(result),
            ]),
            &source,
            &target,
            ProjectionPolicy::Strict,
        )
        .expect("completed local tool state is portable");
        assert_eq!(projected.request().messages[0].content().len(), 2);
        assert!(projected.losses().is_empty());
    }
}
