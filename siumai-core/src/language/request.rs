use super::message::{ContentPart, Message, MessageValidationError};
use super::opaque::{OpaqueProviderBudget, OpaqueProviderItemError};
use crate::annotations::{
    ProviderAnnotationBudget, ProviderAnnotationError, ProviderAnnotationUsage,
};
use crate::tool::ToolSpec;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use thiserror::Error;

/// Aggregate limits applied while validating one language request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageRequestBudget {
    opaque_provider_items: OpaqueProviderBudget,
    provider_annotations: ProviderAnnotationBudget,
}

impl LanguageRequestBudget {
    /// Create a request validation budget with explicit opaque-item and annotation caps.
    pub const fn new(
        opaque_provider_items: OpaqueProviderBudget,
        provider_annotations: ProviderAnnotationBudget,
    ) -> Self {
        Self {
            opaque_provider_items,
            provider_annotations,
        }
    }

    /// Return the budget governing retained opaque provider items.
    pub const fn opaque_provider_items(self) -> OpaqueProviderBudget {
        self.opaque_provider_items
    }

    /// Return the budget governing durable provider annotations.
    pub const fn provider_annotations(self) -> ProviderAnnotationBudget {
        self.provider_annotations
    }
}

impl Default for LanguageRequestBudget {
    fn default() -> Self {
        Self::new(
            OpaqueProviderBudget::default(),
            ProviderAnnotationBudget::default(),
        )
    }
}

/// Canonical provider-neutral request for a language model generation or stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LanguageRequest {
    /// Ordered conversation messages sent to the model.
    pub messages: Vec<Message>,
    /// Portable sampling, output-length, and reasoning controls.
    #[serde(default)]
    pub generation: GenerationConfig,
    /// Executable function tool specifications offered to the model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolSpec>,
    /// Portable directive controlling whether and which tool the model should invoke.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// Optional JSON Schema specification constraining structured response output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured_output: Option<StructuredOutputSpec>,
}

impl LanguageRequest {
    /// Construct a language request from an ordered list of messages with default settings.
    pub fn new(messages: Vec<Message>) -> Self {
        Self {
            messages,
            generation: GenerationConfig::default(),
            tools: Vec::new(),
            tool_choice: None,
            structured_output: None,
        }
    }

    /// Prepend one system instruction message to this request.
    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.messages.insert(0, Message::system(system));
        self
    }

    /// Replace the portable [`GenerationConfig`] on this request.
    pub fn with_generation(mut self, generation: GenerationConfig) -> Self {
        self.generation = generation;
        self
    }

    /// Cap the maximum number of output tokens the model may generate.
    pub fn with_max_output_tokens(mut self, max_output_tokens: u64) -> Self {
        self.generation.max_output_tokens = Some(max_output_tokens);
        self
    }

    /// Set sampling temperature (must be finite and non-negative).
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.generation.temperature = Some(temperature);
        self
    }

    /// Set nucleus sampling probability mass `top_p` in `[0.0, 1.0]`.
    pub fn with_top_p(mut self, top_p: f64) -> Self {
        self.generation.top_p = Some(top_p);
        self
    }

    /// Set top-k sampling candidate cap (must be greater than zero).
    pub fn with_top_k(mut self, top_k: u32) -> Self {
        self.generation.top_k = Some(top_k);
        self
    }

    /// Set presence penalty in `[-2.0, 2.0]`.
    pub fn with_presence_penalty(mut self, presence_penalty: f64) -> Self {
        self.generation.presence_penalty = Some(presence_penalty);
        self
    }

    /// Set frequency penalty in `[-2.0, 2.0]`.
    pub fn with_frequency_penalty(mut self, frequency_penalty: f64) -> Self {
        self.generation.frequency_penalty = Some(frequency_penalty);
        self
    }

    /// Set a best-effort deterministic sampling seed when supported by the provider.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.generation.seed = Some(seed);
        self
    }

    /// Set stop sequences that terminate generation when encountered.
    pub fn with_stop_sequences<I, S>(mut self, sequences: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.generation.stop_sequences = sequences.into_iter().map(Into::into).collect();
        self
    }

    /// Request a portable [`ReasoningEffort`] level on reasoning-capable models.
    pub fn with_reasoning(mut self, reasoning: ReasoningEffort) -> Self {
        self.generation.reasoning = Some(reasoning);
        self
    }

    /// Set the executable [`ToolSpec`] definitions exposed to the model.
    pub fn with_tools<I>(mut self, tools: I) -> Self
    where
        I: IntoIterator<Item = ToolSpec>,
    {
        self.tools = tools.into_iter().collect();
        self
    }

    /// Set the portable [`ToolChoice`] directive for this request.
    pub fn with_tool_choice(mut self, tool_choice: ToolChoice) -> Self {
        self.tool_choice = Some(tool_choice);
        self
    }

    /// Request structured output conforming to `structured_output`.
    pub fn with_structured_output(mut self, structured_output: StructuredOutputSpec) -> Self {
        self.structured_output = Some(structured_output);
        self
    }

    /// Validate cross-field invariants before provider policy and encoding.
    pub fn validate(&self) -> Result<(), LanguageRequestError> {
        self.validate_with_budget(LanguageRequestBudget::default())
    }

    /// Validate with explicit aggregate budgets for retained provider state.
    pub fn validate_with_budget(
        &self,
        budget: LanguageRequestBudget,
    ) -> Result<(), LanguageRequestError> {
        self.generation.validate()?;
        for (message_index, message) in self.messages.iter().enumerate() {
            message
                .validate()
                .map_err(|source| LanguageRequestError::InvalidMessage {
                    message_index,
                    source,
                })?;
        }
        let mut names = BTreeSet::new();
        for tool in &self.tools {
            if !names.insert(tool.name()) {
                return Err(LanguageRequestError::DuplicateTool {
                    name: tool.name().to_string(),
                });
            }
        }
        if let Some(ToolChoice::Named { name }) = &self.tool_choice
            && !names.contains(name.as_str())
        {
            return Err(LanguageRequestError::UnknownToolChoice { name: name.clone() });
        }
        if let Some(output) = &self.structured_output {
            if output.name.trim().is_empty() {
                return Err(LanguageRequestError::EmptyStructuredOutputName);
            }
            if !output.schema.is_object() && !output.schema.is_boolean() {
                return Err(LanguageRequestError::InvalidStructuredOutputSchema);
            }
        }
        budget
            .opaque_provider_items
            .validate(self.messages.iter().flat_map(|message| {
                message
                    .content()
                    .iter()
                    .filter_map(|part| match part.content() {
                        ContentPart::ProviderOpaque(item) => Some(item),
                        _ => None,
                    })
            }))?;

        let mut annotation_usage = ProviderAnnotationUsage::default();
        for message in &self.messages {
            budget
                .provider_annotations
                .validate_node(message.annotations(), &mut annotation_usage)?;
            for part in message.content() {
                budget
                    .provider_annotations
                    .validate_node(part.annotations(), &mut annotation_usage)?;
            }
        }
        for tool in &self.tools {
            budget
                .provider_annotations
                .validate_node(tool.annotations(), &mut annotation_usage)?;
        }
        Ok(())
    }
}

/// Provider-neutral input accepted by ergonomic language entry points.
///
/// Inputs normalize immediately and losslessly into a [`LanguageRequest`].
/// This adapter does not validate the request or retain model, routing, call
/// option, or wire state.
#[derive(Debug, Clone)]
pub struct LanguageInput(LanguageRequest);

impl LanguageInput {
    /// Consume this input and return its canonical request.
    pub fn into_request(self) -> LanguageRequest {
        self.0
    }
}

impl From<LanguageRequest> for LanguageInput {
    fn from(request: LanguageRequest) -> Self {
        Self(request)
    }
}

impl From<Message> for LanguageInput {
    fn from(message: Message) -> Self {
        Self(LanguageRequest::new(vec![message]))
    }
}

impl From<Vec<Message>> for LanguageInput {
    fn from(messages: Vec<Message>) -> Self {
        Self(LanguageRequest::new(messages))
    }
}

impl From<String> for LanguageInput {
    fn from(text: String) -> Self {
        Self(LanguageRequest::new(vec![Message::user(text)]))
    }
}

impl From<&str> for LanguageInput {
    fn from(text: &str) -> Self {
        Self::from(text.to_owned())
    }
}

/// Validation failure for a canonical [`LanguageRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum LanguageRequestError {
    /// Generation parameters violated portable numeric or sequence bounds.
    #[error(transparent)]
    Generation(#[from] GenerationConfigError),
    /// A message violated the canonical role/content contract.
    #[error("message {message_index} violates the canonical role/content contract: {source}")]
    InvalidMessage {
        /// Zero-based index of the offending message.
        message_index: usize,
        /// Underlying role/content validation failure.
        source: MessageValidationError,
    },
    /// Two tool specifications declared the same name.
    #[error("tool `{name}` is defined more than once")]
    DuplicateTool {
        /// Duplicate tool name.
        name: String,
    },
    /// [`ToolChoice::Named`] referenced a tool absent from [`LanguageRequest::tools`].
    #[error("tool choice names undefined tool `{name}`")]
    UnknownToolChoice {
        /// Undefined tool name.
        name: String,
    },
    /// [`StructuredOutputSpec::name`] was empty or whitespace-only.
    #[error("structured output name must not be empty")]
    EmptyStructuredOutputName,
    /// [`StructuredOutputSpec::schema`] was neither a JSON Schema object nor boolean.
    #[error("structured output schema must be a JSON Schema object or boolean")]
    InvalidStructuredOutputSchema,
    /// Retained opaque provider items exceeded validation bounds.
    #[error(transparent)]
    OpaqueProviderItems(#[from] OpaqueProviderItemError),
    /// Attached provider annotations exceeded validation bounds.
    #[error(transparent)]
    ProviderAnnotations(#[from] ProviderAnnotationError),
}

/// Portable reasoning effort level aligned with modern reasoning models.
///
/// Providers map supported levels to their native wire representation and
/// reject levels they cannot faithfully encode rather than silently ignoring them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ReasoningEffort {
    /// Disable explicit reasoning where supported.
    None,
    /// Minimal reasoning effort for low-latency turns.
    Minimal,
    /// Light reasoning effort.
    Low,
    /// Balanced default reasoning effort.
    Medium,
    /// Deep reasoning effort for harder problems.
    High,
    /// Extra-high reasoning effort on models that distinguish it from `High`.
    XHigh,
    /// Maximum supported reasoning effort.
    Max,
}

impl ReasoningEffort {
    /// Canonical lowercase wire string for this effort level.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }
}

/// Common generation controls with omission preserved explicitly.
///
/// Providers reject controls they cannot encode without loss. Model-specific
/// controls remain in typed provider options.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GenerationConfig {
    /// Maximum number of tokens the model may emit.
    pub max_output_tokens: Option<u64>,
    /// Sampling temperature (finite, non-negative).
    pub temperature: Option<f64>,
    /// Nucleus sampling cumulative probability threshold in `[0.0, 1.0]`.
    pub top_p: Option<f64>,
    /// Top-k sampling candidate cap (`>= 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// Presence penalty in `[-2.0, 2.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    /// Frequency penalty in `[-2.0, 2.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    /// Stop sequences that halt generation when matched.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_sequences: Vec<String>,
    /// Best-effort deterministic sampling seed.
    pub seed: Option<u64>,
    /// Portable reasoning effort directive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningEffort>,
}

/// Validation failure for [`GenerationConfig`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum GenerationConfigError {
    /// `temperature` was NaN, infinite, or negative.
    #[error("temperature must be finite and non-negative")]
    InvalidTemperature,
    /// `top_p` was NaN, infinite, or outside `[0.0, 1.0]`.
    #[error("top_p must be finite and between 0 and 1 inclusive")]
    InvalidTopP,
    /// `top_k` was set to `0`.
    #[error("top_k must be greater than zero")]
    InvalidTopK,
    /// `presence_penalty` was NaN, infinite, or outside `[-2.0, 2.0]`.
    #[error("presence_penalty must be finite and between -2 and 2 inclusive")]
    InvalidPresencePenalty,
    /// `frequency_penalty` was NaN, infinite, or outside `[-2.0, 2.0]`.
    #[error("frequency_penalty must be finite and between -2 and 2 inclusive")]
    InvalidFrequencyPenalty,
    /// An entry in `stop_sequences` was empty.
    #[error("stop sequence {index} must not be empty")]
    EmptyStopSequence {
        /// Zero-based index of the empty stop sequence.
        index: usize,
    },
}

impl GenerationConfig {
    /// Set the maximum number of output tokens.
    pub fn with_max_output_tokens(mut self, max_output_tokens: u64) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    /// Set the sampling temperature.
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Set the nucleus sampling `top_p` probability mass.
    pub fn with_top_p(mut self, top_p: f64) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Set the top-k candidate cap.
    pub fn with_top_k(mut self, top_k: u32) -> Self {
        self.top_k = Some(top_k);
        self
    }

    /// Set the presence penalty.
    pub fn with_presence_penalty(mut self, presence_penalty: f64) -> Self {
        self.presence_penalty = Some(presence_penalty);
        self
    }

    /// Set the frequency penalty.
    pub fn with_frequency_penalty(mut self, frequency_penalty: f64) -> Self {
        self.frequency_penalty = Some(frequency_penalty);
        self
    }

    /// Set the stop sequences that halt generation.
    pub fn with_stop_sequences<I, S>(mut self, sequences: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.stop_sequences = sequences.into_iter().map(Into::into).collect();
        self
    }

    /// Set the best-effort deterministic sampling seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Set the portable reasoning effort level.
    pub fn with_reasoning(mut self, reasoning: ReasoningEffort) -> Self {
        self.reasoning = Some(reasoning);
        self
    }

    /// Validate all configured generation bounds.
    pub fn validate(&self) -> Result<(), GenerationConfigError> {
        if self
            .temperature
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return Err(GenerationConfigError::InvalidTemperature);
        }
        if self
            .top_p
            .is_some_and(|value| !value.is_finite() || !(0.0..=1.0).contains(&value))
        {
            return Err(GenerationConfigError::InvalidTopP);
        }
        if self.top_k == Some(0) {
            return Err(GenerationConfigError::InvalidTopK);
        }
        if self
            .presence_penalty
            .is_some_and(|value| !value.is_finite() || !(-2.0..=2.0).contains(&value))
        {
            return Err(GenerationConfigError::InvalidPresencePenalty);
        }
        if self
            .frequency_penalty
            .is_some_and(|value| !value.is_finite() || !(-2.0..=2.0).contains(&value))
        {
            return Err(GenerationConfigError::InvalidFrequencyPenalty);
        }
        if let Some(index) = self
            .stop_sequences
            .iter()
            .position(|sequence| sequence.is_empty())
        {
            return Err(GenerationConfigError::EmptyStopSequence { index });
        }
        Ok(())
    }
}

/// Portable tool selection. Provider-only hosted tools remain typed extensions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ToolChoice {
    /// Let the model decide whether to call tools or respond directly.
    Auto,
    /// Prevent the model from calling any declared tools.
    None,
    /// Require the model to invoke at least one declared tool.
    Required,
    /// Require the model to invoke the specifically named declared tool.
    Named {
        /// Exact name of a tool declared in [`LanguageRequest::tools`].
        name: String,
    },
}

/// Provider-neutral JSON Schema request shaping.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuredOutputSpec {
    /// Identifier for the structured output schema.
    pub name: String,
    /// Optional human-readable description forwarded to supporting providers.
    pub description: Option<String>,
    /// JSON Schema object or boolean constraining the output payload.
    pub schema: Value,
    /// Request strict provider-side schema enforcement where supported.
    pub strict: bool,
}
