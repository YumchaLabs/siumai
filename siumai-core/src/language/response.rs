use super::message::{
    AssistantHistoryOmission, AssistantHistoryOmissionKind, AssistantHistoryProjection, Citation,
    ContentPart, Message, MessagePart, MessageRole,
};
use super::opaque::{OpaqueProviderBudget, OpaqueProviderItemError};
use super::output::{
    LanguageCompletionReason, LanguageIncompleteReason, LanguageTermination, concatenate_text_parts,
};
use crate::error::PublicDiagnosticText;
use crate::model::ModelDescriptor;
use crate::provider::{ModelId, RouteId};
use crate::tool::ToolCall;
use crate::usage::Usage;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;
use thiserror::Error;

/// Stable request/result warning categories emitted without changing call success semantics.
///
/// Model lifecycle and catalog advice is provider-owned introspection and is not emitted during
/// ordinary execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum WarningKind {
    /// A requested option was not supported by the target model or API mode.
    UnsupportedOption,
    /// A requested option was ignored or superseded during encoding.
    IgnoredOption,
    /// Only a subset of requested output details was produced.
    PartialResult,
    /// Provider-specific warning identified by a sanitized provider code.
    Provider {
        /// Sanitized provider warning code.
        code: PublicDiagnosticText,
    },
}

/// Non-fatal diagnostic warning attached to a model response or stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Warning {
    kind: WarningKind,
    message: PublicDiagnosticText,
}

impl Warning {
    /// Create a warning with a [`WarningKind`] and approved public diagnostic text.
    pub fn new(kind: WarningKind, message: impl Into<PublicDiagnosticText>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    /// Create a [`WarningKind::Provider`] warning with a provider code and message.
    pub fn provider(
        code: impl Into<PublicDiagnosticText>,
        message: impl Into<PublicDiagnosticText>,
    ) -> Self {
        Self::new(WarningKind::Provider { code: code.into() }, message)
    }

    /// Return the warning category.
    pub fn kind(&self) -> &WarningKind {
        &self.kind
    }

    /// Borrow the sanitized warning message.
    pub fn message(&self) -> &str {
        self.message.as_str()
    }
}

/// Canonical terminal response returned by a [`LanguageModel`](crate::LanguageModel) call.
#[derive(Clone, Serialize)]
pub struct LanguageResponse {
    id: Option<String>,
    model: Option<ModelId>,
    termination: LanguageTermination,
    content: Vec<ContentPart>,
    usage: Usage,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    warnings: Vec<Warning>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    provider: BTreeMap<String, Value>,
    #[serde(skip)]
    executed_descriptor: Option<ModelDescriptor>,
    #[serde(skip)]
    executed_route: Option<RouteId>,
}

impl PartialEq for LanguageResponse {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.model == other.model
            && self.termination == other.termination
            && self.content == other.content
            && self.usage == other.usage
            && self.warnings == other.warnings
            && self.provider == other.provider
    }
}

impl fmt::Debug for LanguageResponse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LanguageResponse")
            .field("id_present", &self.id.is_some())
            .field("model", &self.model)
            .field("termination", &self.termination)
            .field("content", &self.content)
            .field("usage", &self.usage)
            .field("warnings", &self.warnings)
            .field("provider_entries", &self.provider.len())
            .field("executed_descriptor", &self.executed_descriptor)
            .field("executed_route", &self.executed_route)
            .finish()
    }
}

/// Validation failure when constructing or checking a [`LanguageResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum LanguageResponseError {
    /// [`LanguageCompletionReason::Other`] carried an empty or blank string.
    #[error("custom completion reason must not be empty")]
    EmptyCompletionReason,
    /// [`LanguageIncompleteReason::Other`] carried an empty or blank string.
    #[error("custom incomplete reason must not be empty")]
    EmptyIncompleteReason,
    /// Retained opaque provider items violated size or count limits.
    #[error(transparent)]
    OpaqueProviderItems(#[from] OpaqueProviderItemError),
}

impl LanguageResponse {
    /// Construct and validate a [`LanguageResponse`] from its termination, content, and usage.
    pub fn new(
        termination: LanguageTermination,
        content: Vec<ContentPart>,
        usage: Usage,
    ) -> Result<Self, LanguageResponseError> {
        let response = Self {
            id: None,
            model: None,
            termination,
            content,
            usage,
            warnings: Vec::new(),
            provider: BTreeMap::new(),
            executed_descriptor: None,
            executed_route: None,
        };
        response.validate()?;
        Ok(response)
    }

    /// Construct a completed [`LanguageResponse`] with the given [`LanguageCompletionReason`].
    pub fn completed(
        content: Vec<ContentPart>,
        reason: LanguageCompletionReason,
        usage: Usage,
    ) -> Result<Self, LanguageResponseError> {
        Self::new(LanguageTermination::Completed(reason), content, usage)
    }

    /// Construct an incomplete [`LanguageResponse`] with the given [`LanguageIncompleteReason`].
    pub fn incomplete(
        content: Vec<ContentPart>,
        reason: LanguageIncompleteReason,
        usage: Usage,
    ) -> Result<Self, LanguageResponseError> {
        Self::new(LanguageTermination::Incomplete(reason), content, usage)
    }

    /// Attach the provider-assigned response identifier.
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Attach the provider-reported resolved model identifier.
    pub fn with_model(mut self, model: ModelId) -> Self {
        self.model = Some(model);
        self
    }

    /// Attach non-fatal warnings emitted while serving the request.
    pub fn with_warnings(mut self, warnings: Vec<Warning>) -> Self {
        self.warnings = warnings;
        self
    }

    /// Attach provider-specific structured response metadata.
    pub fn with_provider_metadata(mut self, provider: BTreeMap<String, Value>) -> Self {
        self.provider = provider;
        self
    }

    /// Replace the response content parts while preserving response metadata,
    /// provider metadata, warnings, and recorded execution identity.
    pub fn with_content(
        mut self,
        content: Vec<ContentPart>,
    ) -> Result<Self, LanguageResponseError> {
        self.content = content;
        self.validate()?;
        Ok(self)
    }

    /// Record the concrete executing model descriptor and optional Registry route
    /// that produced this response.
    pub fn with_execution_identity(
        mut self,
        descriptor: ModelDescriptor,
        route: Option<RouteId>,
    ) -> Self {
        self.executed_descriptor = Some(descriptor);
        self.executed_route = route;
        self
    }

    /// Record the executing identity only when an inner candidate (such as a
    /// nested fallback chain) has not already stamped one.
    ///
    /// Identity is recorded atomically: once an inner candidate has recorded its
    /// executing descriptor (even with `route = None` for a direct unrouted
    /// model), an outer wrapper will not graft a different candidate's route
    /// onto it. Registry wrappers that explicitly dispatch an inner model under
    /// a route should call [`Self::ensure_executed_route`].
    pub fn ensure_execution_identity(
        mut self,
        descriptor: ModelDescriptor,
        route: Option<RouteId>,
    ) -> Self {
        if self.executed_descriptor.is_none() {
            self.executed_descriptor = Some(descriptor);
            self.executed_route = route;
        }
        self
    }

    /// Attach a Registry route to this response when no route has been recorded
    /// yet. Intended for Registry route wrappers that explicitly executed an
    /// inner model under a configured route.
    pub fn ensure_executed_route(mut self, route: RouteId) -> Self {
        if self.executed_route.is_none() {
            self.executed_route = Some(route);
        }
        self
    }

    /// Return the actual executing model descriptor when recorded by a fallback
    /// chain, route wrapper, or provider.
    pub fn executed_descriptor(&self) -> Option<&ModelDescriptor> {
        self.executed_descriptor.as_ref()
    }

    /// Return the actual executing Registry route when recorded.
    pub fn executed_route(&self) -> Option<&RouteId> {
        self.executed_route.as_ref()
    }

    /// Return the provider-assigned response identifier, if reported.
    pub fn id(&self) -> Option<&str> {
        self.id.as_deref()
    }

    /// Return the upstream-reported model identifier, if reported.
    pub fn model(&self) -> Option<&ModelId> {
        self.model.as_ref()
    }

    /// Return why generation terminated (completed or incomplete).
    pub fn termination(&self) -> &LanguageTermination {
        &self.termination
    }

    /// Borrow all canonical [`ContentPart`] entries in response order.
    pub fn content(&self) -> &[ContentPart] {
        &self.content
    }

    /// Borrow canonical text parts in their original response order.
    ///
    /// This display-oriented view excludes reasoning, refusals, tool content,
    /// citations, media, and provider-native state. Use
    /// [`Self::project_assistant_history`] when constructing assistant history.
    pub fn text_parts(&self) -> impl Iterator<Item = &str> + '_ {
        self.content.iter().filter_map(|part| match part {
            ContentPart::Text { text } => Some(text.as_str()),
            ContentPart::Reasoning { .. }
            | ContentPart::Media(_)
            | ContentPart::Citation(_)
            | ContentPart::Refusal { .. }
            | ContentPart::ToolCall(_)
            | ContentPart::ToolResult(_)
            | ContentPart::ProviderOpaque(_) => None,
        })
    }

    /// Concatenate canonical text parts without separators or normalization.
    ///
    /// Returns `None` when no text part exists and `Some("")` when one or more
    /// text parts concatenate to an empty string. This display-oriented
    /// projection does not replace [`Self::project_assistant_history`].
    pub fn output_text(&self) -> Option<String> {
        concatenate_text_parts(self.text_parts())
    }

    /// Borrow canonical reasoning text parts in their original response order.
    pub fn reasoning_parts(&self) -> impl Iterator<Item = &str> + '_ {
        self.content.iter().filter_map(|part| match part {
            ContentPart::Reasoning { text } => Some(text.as_str()),
            _ => None,
        })
    }

    /// Concatenate canonical reasoning parts without separators or normalization.
    pub fn reasoning_text(&self) -> Option<String> {
        concatenate_text_parts(self.reasoning_parts())
    }

    /// Borrow citations emitted in this response in their original order.
    pub fn citations(&self) -> impl Iterator<Item = &Citation> + '_ {
        self.content.iter().filter_map(|part| match part {
            ContentPart::Citation(citation) => Some(citation),
            _ => None,
        })
    }

    /// Borrow executable tool calls emitted in this response in their original order.
    pub fn tool_calls(&self) -> impl Iterator<Item = &ToolCall> + '_ {
        self.content.iter().filter_map(|part| match part {
            ContentPart::ToolCall(call) => Some(call),
            _ => None,
        })
    }

    /// Borrow the token usage reported for this response.
    pub fn usage(&self) -> &Usage {
        &self.usage
    }

    pub(crate) fn usage_mut(&mut self) -> &mut Usage {
        &mut self.usage
    }

    /// Borrow any non-fatal [`Warning`] diagnostics attached to this response.
    pub fn warnings(&self) -> &[Warning] {
        &self.warnings
    }

    /// Borrow native provider data, which may contain private fields or signed URLs.
    pub fn provider_metadata(&self) -> &BTreeMap<String, Value> {
        &self.provider
    }

    /// Project generated output into canonical assistant history.
    ///
    /// Citations and refusals remain available on this response but are not
    /// request content. The returned diagnostics make those omissions
    /// observable, while replay-critical provider state remains in the
    /// projected message as `ProviderOpaque` content.
    pub fn project_assistant_history(&self) -> AssistantHistoryProjection {
        let mut content = Vec::with_capacity(self.content.len());
        let mut omissions = Vec::new();

        for (content_index, part) in self.content.iter().enumerate() {
            let kind = match part {
                ContentPart::Citation(_) => Some(AssistantHistoryOmissionKind::Citation),
                ContentPart::Refusal { .. } => Some(AssistantHistoryOmissionKind::Refusal),
                ContentPart::ToolResult(_) => Some(AssistantHistoryOmissionKind::ToolResult),
                ContentPart::Text { .. }
                | ContentPart::Reasoning { .. }
                | ContentPart::Media(_)
                | ContentPart::ToolCall(_)
                | ContentPart::ProviderOpaque(_) => {
                    content.push(MessagePart::new(part.clone()));
                    None
                }
            };
            if let Some(kind) = kind {
                omissions.push(AssistantHistoryOmission {
                    content_index,
                    kind,
                });
            }
        }

        let message = (!content.is_empty()).then(|| Message::new(MessageRole::Assistant, content));
        AssistantHistoryProjection { message, omissions }
    }

    /// Validate termination reasons and opaque item budgets using default limits.
    pub fn validate(&self) -> Result<(), LanguageResponseError> {
        self.validate_with_opaque_budget(OpaqueProviderBudget::default())
    }

    /// Validate termination reasons and opaque item budgets using an explicit budget.
    pub fn validate_with_opaque_budget(
        &self,
        opaque_budget: OpaqueProviderBudget,
    ) -> Result<(), LanguageResponseError> {
        validate_language_termination(&self.termination)?;
        opaque_budget.validate(self.content.iter().filter_map(|part| match part {
            ContentPart::ProviderOpaque(item) => Some(item),
            _ => None,
        }))?;
        Ok(())
    }
}

#[derive(Deserialize)]
struct LanguageResponseWire {
    id: Option<String>,
    model: Option<ModelId>,
    termination: LanguageTermination,
    content: Vec<ContentPart>,
    usage: Usage,
    #[serde(default)]
    warnings: Vec<Warning>,
    #[serde(default)]
    provider: BTreeMap<String, Value>,
}

impl<'de> Deserialize<'de> for LanguageResponse {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = LanguageResponseWire::deserialize(deserializer)?;
        let mut response = Self::new(wire.termination, wire.content, wire.usage)
            .map_err(serde::de::Error::custom)?;
        response.id = wire.id;
        response.model = wire.model;
        response.warnings = wire.warnings;
        response.provider = wire.provider;
        Ok(response)
    }
}

fn validate_language_termination(
    termination: &LanguageTermination,
) -> Result<(), LanguageResponseError> {
    match termination {
        LanguageTermination::Completed(LanguageCompletionReason::Other(reason))
            if reason.trim().is_empty() =>
        {
            Err(LanguageResponseError::EmptyCompletionReason)
        }
        LanguageTermination::Incomplete(LanguageIncompleteReason::Other(reason))
            if reason.trim().is_empty() =>
        {
            Err(LanguageResponseError::EmptyIncompleteReason)
        }
        LanguageTermination::Completed(_) | LanguageTermination::Incomplete(_) => Ok(()),
    }
}
