//! Typed model-assisted routing and classification.

use std::collections::BTreeSet;
use std::fmt;
use std::future::IntoFuture;
use std::marker::PhantomData;

use futures::future::BoxFuture;
#[cfg(feature = "json-schema")]
use schemars::JsonSchema;
use serde::Deserialize;
#[cfg(feature = "json-schema")]
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use siumai_core::{
    CallOptions, Cancellation, Error, LanguageResponse, Message, ReasoningEffort, Usage,
};

use crate::{
    GenerateTextCall, ModelSource, Output, OutputMode, RepairPolicy, SchemaDialect, generate_text,
};

const MAX_CHOICES: usize = 64;
const MAX_CHOICE_TEXT_BYTES: usize = 64 * 1024;

/// One selectable label with optional guidance for the model.
#[derive(Clone)]
pub struct DecideChoice {
    pub label: String,
    pub description: Option<String>,
}

impl DecideChoice {
    /// Define a label with no additional guidance.
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            description: None,
        }
    }

    /// Add guidance about when to select this label.
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        let description = description.into();
        self.description = (!description.trim().is_empty()).then_some(description);
        self
    }
}

impl<S: Into<String>> From<S> for DecideChoice {
    fn from(label: S) -> Self {
        Self::new(label)
    }
}

impl fmt::Debug for DecideChoice {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DecideChoice")
            .field("has_description", &self.description.is_some())
            .finish_non_exhaustive()
    }
}

/// A decoded decision and its final model response.
pub struct DecideResult<T> {
    pub value: T,
    /// A brief justification requested with [`DecideCall::with_reason`].
    pub reason: Option<String>,
    /// Total usage, including the optional repair attempt.
    pub usage: Usage,
    pub response: LanguageResponse,
}

impl<T> fmt::Debug for DecideResult<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DecideResult")
            .field("has_reason", &self.reason.is_some())
            .field("usage", &self.usage)
            .finish_non_exhaustive()
    }
}

type Decision<T> = (T, Option<String>);
type DecisionOutput<T> = fn(Vec<DecideChoice>, bool) -> Result<OutputMode<Decision<T>>, Error>;

#[derive(Deserialize)]
#[cfg_attr(feature = "json-schema", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
struct ReasonedChoice<T> {
    choice: T,
    /// A brief explanation for the choice.
    reason: String,
}

/// Start deciding between a caller-supplied set of labels.
///
/// ```
/// use serde_json::json;
/// use siumai_core::testing::MockLanguageModel;
/// use siumai_runtime::decide;
///
/// # async fn example() -> Result<(), siumai_core::Error> {
/// let model = MockLanguageModel::new().with_json(json!("billing"));
/// let decision = decide(model)
///     .prompt("Why was my card charged twice?")
///     .choice("billing", "Payment and invoice questions")
///     .choice("support", "Technical problems")
///     .await?;
/// assert_eq!(decision.value, "billing");
/// # Ok(())
/// # }
/// ```
pub fn decide(model: impl ModelSource) -> DecideCall<String> {
    DecideCall::new(model, labeled_output)
}

/// Start a binary decision that decodes `"yes"` as `true` and `"no"` as `false`.
pub fn decide_bool(model: impl ModelSource) -> DecideCall<bool, TypedMode> {
    let mut call = DecideCall::new(model, |choices, with_reason| {
        Ok(labeled_output(choices, with_reason)?
            .try_map(|(choice, reason)| Ok((choice == "yes", reason))))
    });
    call.choices = binary_choices().into_iter().collect();
    call
}

/// Start a decision whose schema and selected value come from a Rust type such as an enum.
///
/// Use [`decide`] to supply labels and guidance.
///
/// ```compile_fail
/// use siumai_core::testing::MockLanguageModel;
/// use siumai_runtime::decide_typed;
///
/// let _ = decide_typed::<String>(MockLanguageModel::new()).choices(["billing", "support"]);
/// ```
#[cfg(feature = "json-schema")]
pub fn decide_typed<T>(model: impl ModelSource) -> DecideCall<T, TypedMode>
where
    T: DeserializeOwned + JsonSchema + Send + 'static,
{
    DecideCall::new(model, |_, with_reason| {
        Ok(if with_reason {
            Output::object::<ReasonedChoice<T>>()
                .try_map(|decision| Ok((decision.choice, Some(decision.reason))))
        } else {
            Output::object::<T>().try_map(|choice| Ok((choice, None)))
        })
    })
}

/// A decision with caller-supplied labels.
pub struct LabeledMode;

/// A decision with a schema determined by its constructor.
pub struct TypedMode;

/// An owned decision builder that can be awaited directly.
pub struct DecideCall<T = String, M = LabeledMode> {
    call: GenerateTextCall,
    choices: Vec<DecideChoice>,
    output: DecisionOutput<T>,
    with_reason: bool,
    repair: RepairPolicy,
    mode: PhantomData<fn() -> M>,
}

impl<T, M> fmt::Debug for DecideCall<T, M> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DecideCall")
            .field("choice_count", &self.choices.len())
            .field("with_reason", &self.with_reason)
            .field("repair", &self.repair)
            .finish_non_exhaustive()
    }
}

impl DecideCall<String, LabeledMode> {
    /// Append one label and optional guidance. An empty description omits guidance.
    pub fn choice(self, label: impl Into<String>, description: impl Into<String>) -> Self {
        self.choices([DecideChoice::new(label).with_description(description)])
    }

    /// Append labels or [`DecideChoice`] values. Decisions require 2 to 64 unique, non-blank labels.
    /// The labels and descriptions share a 64 KiB UTF-8 byte budget.
    pub fn choices<I, C>(mut self, choices: I) -> Self
    where
        I: IntoIterator<Item = C>,
        C: Into<DecideChoice>,
    {
        let remaining = MAX_CHOICES + 1 - self.choices.len();
        self.choices
            .extend(choices.into_iter().take(remaining).map(Into::into));
        self
    }

    /// Replace the current labels with `"yes"` and `"no"`.
    pub fn binary(mut self) -> Self {
        self.choices = binary_choices().into_iter().collect();
        self
    }
}

impl<T, M> DecideCall<T, M> {
    fn new(model: impl ModelSource, output: DecisionOutput<T>) -> Self {
        Self {
            call: generate_text(model),
            choices: Vec::new(),
            output,
            with_reason: false,
            repair: RepairPolicy::Disabled,
            mode: PhantomData,
        }
    }

    /// Append a user prompt.
    pub fn prompt(mut self, prompt: impl Into<String>) -> Self {
        self.call = self.call.prompt(prompt);
        self
    }

    /// Append messages to the input.
    pub fn messages(mut self, messages: impl IntoIterator<Item = Message>) -> Self {
        self.call = self.call.messages(messages);
        self
    }

    /// Prepend a system instruction.
    pub fn system(mut self, instructions: impl Into<String>) -> Self {
        self.call = self.call.system(instructions);
        self
    }

    /// Ask for a brief justification alongside the choice.
    pub fn with_reason(mut self) -> Self {
        self.with_reason = true;
        self
    }

    /// Allow one tool-free repair call when the decision fails output validation.
    pub fn repair_once(mut self) -> Self {
        self.repair = RepairPolicy::OneAttempt;
        self
    }

    /// Set sampling temperature.
    pub fn temperature(mut self, temperature: f64) -> Self {
        self.call = self.call.temperature(temperature);
        self
    }

    /// Set portable model reasoning effort.
    pub fn reasoning(mut self, effort: ReasoningEffort) -> Self {
        self.call = self.call.reasoning(effort);
        self
    }

    /// Replace the underlying call options.
    pub fn call_options(mut self, options: CallOptions) -> Self {
        self.call = self.call.call_options(options);
        self
    }

    /// Attach a cooperative cancellation token.
    pub fn cancellation(mut self, cancellation: Cancellation) -> Self {
        self.call = self.call.cancellation(cancellation);
        self
    }

    /// Override the wire JSON Schema dialect.
    pub fn schema_dialect(mut self, dialect: SchemaDialect) -> Self {
        self.call = self.call.schema_dialect(dialect);
        self
    }

    /// Execute this decision using the structured-output generation path.
    pub fn send(self) -> BoxFuture<'static, Result<DecideResult<T>, Error>>
    where
        T: Send + 'static,
    {
        Box::pin(async move {
            let output = (self.output)(self.choices, self.with_reason)?.with_repair(self.repair);
            let result = self.call.output(output).await?;
            let (value, reason) = result.output;
            Ok(DecideResult {
                value,
                reason,
                usage: result.total_usage,
                response: result.response,
            })
        })
    }
}

impl<T: Send + 'static, M> IntoFuture for DecideCall<T, M> {
    type Output = Result<DecideResult<T>, Error>;
    type IntoFuture = BoxFuture<'static, Self::Output>;

    fn into_future(self) -> Self::IntoFuture {
        self.send()
    }
}

fn binary_choices() -> [DecideChoice; 2] {
    [DecideChoice::new("yes"), DecideChoice::new("no")]
}

fn labeled_output(
    choices: Vec<DecideChoice>,
    with_reason: bool,
) -> Result<OutputMode<Decision<String>>, Error> {
    if !(2..=MAX_CHOICES).contains(&choices.len()) {
        return Err(Error::invalid_input("decide requires 2 to 64 choices"));
    }
    let text_bytes = choices.iter().fold(0usize, |total, choice| {
        total
            .saturating_add(choice.label.len())
            .saturating_add(choice.description.as_ref().map_or(0, String::len))
    });
    if text_bytes > MAX_CHOICE_TEXT_BYTES {
        return Err(Error::invalid_input(
            "decision choice labels and descriptions exceed the total byte limit",
        ));
    }
    let mut unique = BTreeSet::new();
    if choices
        .iter()
        .any(|choice| choice.label.trim().is_empty() || !unique.insert(&choice.label))
    {
        return Err(Error::invalid_input(
            "decision choice labels must be non-blank and unique",
        ));
    }
    let guidance = choices
        .iter()
        .filter_map(|choice| {
            choice
                .description
                .as_deref()
                .map(|description| json!({ "label": choice.label, "description": description }))
        })
        .collect::<Vec<_>>();
    let guidance =
        (!guidance.is_empty()).then(|| format!("Choice guidance {}", Value::Array(guidance)));
    let labels = choices
        .into_iter()
        .map(|choice| choice.label)
        .collect::<Vec<_>>();

    if !with_reason {
        let output = match guidance.as_deref() {
            Some(guidance) => Output::choice_with_guidance(labels, Some(guidance)),
            None => Output::choice(labels),
        };
        return Ok(output.try_map(|choice| Ok((choice, None))));
    }

    let schema = json!({
        "type": "object",
        "properties": {
            "choice": Output::choice_schema(&labels, guidance.as_deref()),
            "reason": { "type": "string", "description": "A brief explanation for the choice." },
        },
        "required": ["choice", "reason"],
        "additionalProperties": false,
    });
    let allowed = labels.into_iter().collect::<BTreeSet<_>>();
    let mut output = Output::structured_from_schema::<ReasonedChoice<String>>(
        "choice_with_reason".to_owned(),
        schema,
        None,
    );
    if let Some(guidance) = guidance {
        output = output.with_description(guidance);
    }
    Ok(output.try_map(move |decision| {
        if !allowed.contains(&decision.choice) {
            return Err(Error::structured_output(
                "structured choice response was not in the allowed option set",
            ));
        }
        Ok((decision.choice, Some(decision.reason)))
    }))
}

#[cfg(test)]
mod tests {
    use siumai_core::ErrorKind;
    use siumai_core::testing::MockLanguageModel;

    use super::{DecideChoice, MAX_CHOICE_TEXT_BYTES, decide};

    #[tokio::test]
    async fn oversized_choice_text_is_rejected_before_the_model_call() {
        let model = MockLanguageModel::new();
        let half = "é".repeat(MAX_CHOICE_TEXT_BYTES / 4);
        for choices in [
            [
                DecideChoice::new("a").with_description(half.repeat(2) + "x"),
                DecideChoice::new("b"),
            ],
            [
                DecideChoice::new("a").with_description(half.clone()),
                DecideChoice::new("b").with_description(half.clone()),
            ],
        ] {
            let error = decide(model.clone())
                .prompt("Classify this.")
                .choices(choices)
                .await
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
        }
        assert_eq!(model.call_count(), 0);
    }
}
