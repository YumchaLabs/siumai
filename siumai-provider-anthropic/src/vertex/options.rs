use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use siumai_compat_core::anthropic_compatible::MessagesCallOptions;
use siumai_core::{
    LanguageRequest, Message, MessageRole, ModelFamily, ProviderOptionError, ProviderOptions,
    TypedProviderOptions,
};
use siumai_protocol_anthropic::messages::{
    API_MODE_ID, ContextManagement, InferenceSpeed, MessagesMetadata, MessagesRequestOptions,
    OnDemandCompaction, OutputEffort, ThinkingBlockBinding, ThinkingConfig,
    ThinkingPrefixMismatchBehavior, TokenTaskBudget,
};

const MAX_VERTEX_LABELS: usize = 64;
const MAX_VERTEX_LABEL_BYTES: usize = 63;

/// Typed request options for Anthropic Messages calls executed by Vertex AI.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GoogleVertexAnthropicMessagesOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<MessagesMetadata>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<ThinkingConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_block_binding: Option<ThinkingBlockBinding>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_effort: Option<OutputEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speed: Option<InferenceSpeed>,
    #[serde(skip_serializing_if = "Option::is_none")]
    task_budget: Option<TokenTaskBudget>,
    #[serde(skip_serializing_if = "Option::is_none")]
    context_management: Option<ContextManagement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    compaction: Option<OnDemandCompaction>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    labels: BTreeMap<String, String>,
}

impl GoogleVertexAnthropicMessagesOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn metadata(&self) -> Option<&MessagesMetadata> {
        self.metadata.as_ref()
    }

    pub const fn thinking(&self) -> Option<ThinkingConfig> {
        self.thinking
    }

    pub const fn thinking_block_binding(&self) -> Option<ThinkingBlockBinding> {
        self.thinking_block_binding
    }

    pub const fn output_effort(&self) -> Option<OutputEffort> {
        self.output_effort
    }

    pub const fn top_k(&self) -> Option<u64> {
        self.top_k
    }

    pub fn with_metadata(mut self, metadata: MessagesMetadata) -> Self {
        self.metadata = Some(metadata);
        self
    }

    pub const fn with_thinking(mut self, thinking: ThinkingConfig) -> Self {
        self.thinking = Some(thinking);
        self
    }

    pub const fn with_thinking_block_binding(mut self, binding: ThinkingBlockBinding) -> Self {
        self.thinking_block_binding = Some(binding);
        self
    }

    pub const fn with_thinking_prefix_mismatch_behavior(
        mut self,
        behavior: ThinkingPrefixMismatchBehavior,
    ) -> Self {
        self.thinking_block_binding = Some(ThinkingBlockBinding::new(behavior));
        self
    }

    pub const fn without_thinking(mut self) -> Self {
        self.thinking = Some(ThinkingConfig::Disabled);
        self
    }

    pub const fn with_adaptive_thinking(mut self) -> Self {
        self.thinking = Some(ThinkingConfig::adaptive());
        self
    }

    pub const fn with_enabled_thinking(mut self, budget_tokens: u64) -> Self {
        self.thinking = Some(ThinkingConfig::enabled(budget_tokens));
        self
    }

    pub const fn with_output_effort(mut self, effort: OutputEffort) -> Self {
        self.output_effort = Some(effort);
        self
    }

    pub const fn with_top_k(mut self, top_k: u64) -> Self {
        self.top_k = Some(top_k);
        self
    }

    pub const fn speed(&self) -> Option<InferenceSpeed> {
        self.speed
    }

    pub const fn with_speed(mut self, speed: InferenceSpeed) -> Self {
        self.speed = Some(speed);
        self
    }

    pub const fn task_budget(&self) -> Option<TokenTaskBudget> {
        self.task_budget
    }

    pub const fn with_task_budget(mut self, budget: TokenTaskBudget) -> Self {
        self.task_budget = Some(budget);
        self
    }

    pub fn context_management(&self) -> Option<&ContextManagement> {
        self.context_management.as_ref()
    }

    pub fn with_context_management(mut self, context_management: ContextManagement) -> Self {
        self.context_management = Some(context_management);
        self
    }

    pub fn compaction(&self) -> Option<&OnDemandCompaction> {
        self.compaction.as_ref()
    }

    /// Summarize the conversation on a Claude model that supports on-demand compaction.
    pub fn with_compaction(mut self, compaction: OnDemandCompaction) -> Self {
        self.compaction = Some(compaction);
        self
    }

    /// Return configured Vertex billing/attribution labels.
    pub fn labels(&self) -> &BTreeMap<String, String> {
        &self.labels
    }

    /// Add one Vertex request label for billing and attribution.
    pub fn with_label(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.labels.insert(key.into(), value.into());
        self
    }

    /// Add multiple Vertex request labels for billing and attribution.
    pub fn with_labels(
        mut self,
        labels: impl IntoIterator<Item = (impl Into<String>, impl Into<String>)>,
    ) -> Self {
        for (key, value) in labels {
            self.labels.insert(key.into(), value.into());
        }
        self
    }

    /// Erase these options into one call-scoped `google` layer.
    pub fn provider_options(&self) -> Result<ProviderOptions, ProviderOptionError> {
        ProviderOptions::typed(self)
    }

    pub(crate) fn to_engine(&self) -> MessagesCallOptions {
        let mut options = MessagesCallOptions::new();
        if let Some(metadata) = &self.metadata {
            options = options.with_metadata(metadata.clone());
        }
        if let Some(thinking) = self.thinking {
            options = options.with_thinking(thinking);
        }
        if let Some(effort) = self.output_effort {
            options = options.with_output_effort(effort);
        }
        if let Some(top_k) = self.top_k {
            options = options.with_top_k(top_k);
        }
        if let Some(speed) = self.speed {
            options = options.with_speed(speed);
        }
        if let Some(budget) = self.task_budget {
            options = options.with_task_budget(budget);
        }
        if let Some(context_management) = &self.context_management {
            options = options.with_context_management(context_management.clone());
        }
        let mut extra = BTreeMap::new();
        if let Some(compaction) = &self.compaction {
            extra.insert("compaction".to_string(), serde_json::json!(compaction));
        }
        if let Some(binding) = self.thinking_block_binding {
            extra.insert(
                "thinking_block_binding".to_string(),
                serde_json::json!(binding),
            );
        }
        if !self.labels.is_empty() {
            extra.insert("labels".to_string(), serde_json::json!(self.labels));
        }
        if !extra.is_empty() {
            options = options.with_extra(extra);
        }
        options
    }

    fn to_protocol(&self) -> MessagesRequestOptions {
        let mut options = MessagesRequestOptions::new(false);
        if let Some(metadata) = &self.metadata {
            options = options.with_metadata(metadata.clone());
        }
        if let Some(thinking) = self.thinking {
            options = options.with_thinking(thinking);
        }
        if let Some(binding) = self.thinking_block_binding {
            options = options.with_thinking_block_binding(binding);
        }
        if let Some(effort) = self.output_effort {
            options = options.with_output_effort(effort);
        }
        if let Some(top_k) = self.top_k {
            options = options.with_top_k(top_k);
        }
        if let Some(speed) = self.speed {
            options = options.with_speed(speed);
        }
        if let Some(budget) = self.task_budget {
            options = options.with_task_budget(budget);
        }
        if let Some(context_management) = &self.context_management {
            options = options.with_context_management(context_management.clone());
        }
        if let Some(compaction) = &self.compaction {
            options = options.with_compaction(compaction.clone());
        }
        if !self.labels.is_empty() {
            options = options.with_extra(BTreeMap::from([(
                "labels".to_string(),
                serde_json::json!(self.labels),
            )]));
        }
        options
    }
}

pub(crate) fn validate_vertex_label_entries<'a>(
    entries: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Result<(), &'static str> {
    let mut count = 0usize;
    for (key, value) in entries {
        count += 1;
        if count > MAX_VERTEX_LABELS {
            return Err("Vertex labels must contain at most 64 entries");
        }
        let mut key_bytes = key.bytes();
        let Some(first) = key_bytes.next() else {
            return Err("Vertex label keys must be non-empty");
        };
        if key.len() > MAX_VERTEX_LABEL_BYTES
            || !first.is_ascii_lowercase()
            || !key_bytes
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_'))
        {
            return Err(
                "Vertex label keys must be 1..=63 lowercase ASCII letters, digits, '-' or '_' starting with a letter",
            );
        }
        if value.len() > MAX_VERTEX_LABEL_BYTES
            || !value
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_'))
        {
            return Err(
                "Vertex label values must be at most 63 lowercase ASCII letters, digits, '-' or '_'",
            );
        }
    }
    Ok(())
}

impl TypedProviderOptions for GoogleVertexAnthropicMessagesOptions {
    const NAMESPACE: &'static str = "google";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_vertex_label_entries(self.labels.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .map_err(|reason| ProviderOptionError::Rejected {
                path: "labels".to_string(),
                reason: reason.to_string(),
            })?;
        let mut request =
            LanguageRequest::new(vec![Message::text(MessageRole::User, "option validation")]);
        request.generation.max_output_tokens = Some(u64::MAX);
        let mut protocol = self.to_protocol();
        if self.thinking.is_none() && self.thinking_block_binding.is_some() {
            protocol = protocol.with_thinking(ThinkingConfig::adaptive());
        }
        protocol
            .validate(&request)
            .map_err(|error| ProviderOptionError::Rejected {
                path: "messages".to_string(),
                reason: error.to_string(),
            })
    }
}
