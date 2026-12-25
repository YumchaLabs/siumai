//! Structured output configuration, strict local decoding, and bounded repair.

use std::collections::BTreeSet;
use std::error::Error as StdError;
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use siumai_core::{
    ContentPart, Error, LanguageCompletionReason, LanguageIncompleteReason, LanguageRequest,
    LanguageResponse, LanguageTermination, Message, StructuredOutputSchemaRules,
    StructuredOutputSpec,
};
use thiserror::Error;

#[cfg(feature = "json-schema")]
use crate::JsonSchemaValidator;
use crate::schema_dialect::{PreparedWireSchema, schema_for, validate_schema_budget};

const REPAIR_INSTRUCTION: &str = "The previous structured-output response was invalid. Return one replacement JSON value that matches the requested schema. Do not call tools and do not wrap the JSON in Markdown or prose.";
const MAX_REPAIR_PATHS: usize = 8;
const MAX_REPAIR_PATH_BYTES: usize = 256;

/// Local deterministic text repair hook applied before JSON parsing fails.
pub type RepairTextFn = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// Deterministic helper that extracts JSON enclosed in a Markdown code fence
/// (such as ```` ```json ... ``` ````), returning `None` when the text is not fenced.
pub fn strip_markdown_code_fences(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let after_open = trimmed.strip_prefix("```")?;
    let newline = after_open.find('\n')?;
    let body = &after_open[newline + 1..];
    let body = body.trim_end();
    let body = body.strip_suffix("```")?.trim();
    (!body.is_empty()).then(|| body.to_owned())
}

/// A JSON Schema validation failure reported by a validator adapter.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct SchemaValidationError {
    message: String,
    violation_paths: Vec<String>,
}

impl SchemaValidationError {
    pub fn new(message: impl Into<String>) -> Self {
        let message = message.into();
        Self {
            message: if message.trim().is_empty() {
                "schema validation failed".to_string()
            } else {
                message
            },
            violation_paths: Vec::new(),
        }
    }

    /// Record a sanitized, value-free JSON Pointer violation path (and optional schema keyword)
    /// that may be surfaced in structured-output repair instructions.
    pub fn with_violation_path(
        mut self,
        instance_path: impl AsRef<str>,
        keyword: Option<&str>,
    ) -> Self {
        if self.violation_paths.len() < MAX_REPAIR_PATHS {
            let formatted = format_sanitized_violation_path(instance_path.as_ref(), keyword);
            if !self.violation_paths.contains(&formatted) {
                self.violation_paths.push(formatted);
            }
        }
        self
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    /// Value-free JSON Pointer paths (and optional keywords) for reported schema violations.
    pub fn violation_paths(&self) -> &[String] {
        &self.violation_paths
    }
}

fn format_sanitized_violation_path(instance_path: &str, keyword: Option<&str>) -> String {
    let path = sanitize_pointer_token(instance_path);
    let display_path = if path.is_empty() {
        "root"
    } else {
        path.as_str()
    };
    match keyword
        .map(sanitize_pointer_token)
        .filter(|k| !k.is_empty())
    {
        Some(keyword) => format!("{display_path} ({keyword})"),
        None => display_path.to_owned(),
    }
}

fn sanitize_pointer_token(input: &str) -> String {
    let mut out = String::with_capacity(input.len().min(MAX_REPAIR_PATH_BYTES));
    for ch in input.chars() {
        if ch.is_control() {
            continue;
        }
        if out.len() + ch.len_utf8() > MAX_REPAIR_PATH_BYTES {
            break;
        }
        out.push(ch);
    }
    out.trim().to_owned()
}

/// Pluggable JSON Schema validation owned by the structured-output consumer.
///
/// The runtime intentionally does not implement a partial JSON Schema engine.
/// Applications or facade integrations can adapt a standards-compliant
/// validator without changing the provider-neutral output contract.
pub trait OutputSchemaValidator: Send + Sync {
    /// Validate that the local schema can be used by this validator.
    fn validate_schema(&self, _schema: &Value) -> Result<(), SchemaValidationError> {
        Ok(())
    }

    /// Validate one parsed JSON instance against the local schema.
    fn validate(&self, schema: &Value, instance: &Value) -> Result<(), SchemaValidationError>;
}

impl<F> OutputSchemaValidator for F
where
    F: Fn(&Value, &Value) -> Result<(), SchemaValidationError> + Send + Sync,
{
    fn validate(&self, schema: &Value, instance: &Value) -> Result<(), SchemaValidationError> {
        self(schema, instance)
    }
}

/// Whether the runtime may spend one additional model step repairing output.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum RepairPolicy {
    /// Never issue a repair model call.
    #[default]
    Disabled,
    /// Permit one tool-free repair step for an initial parse, validation, or decode failure.
    OneAttempt,
}

impl RepairPolicy {
    /// Maximum number of additional model steps permitted by this policy.
    pub const fn max_additional_steps(self) -> u8 {
        match self {
            Self::Disabled => 0,
            Self::OneAttempt => 1,
        }
    }

    /// Whether this policy permits a repair plan for the supplied failure.
    pub const fn allows(self, failure: &StructuredOutputError) -> bool {
        matches!(self, Self::OneAttempt) && failure.is_repair_eligible()
    }
}

/// Which model attempt produced a structured-output result or failure.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum StructuredOutputAttemptKind {
    #[default]
    Initial,
    Repair,
}

impl fmt::Display for StructuredOutputAttemptKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Initial => formatter.write_str("initial attempt"),
            Self::Repair => formatter.write_str("repair attempt"),
        }
    }
}

/// Stable classification of a structured-output failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StructuredOutputFailureKind {
    Refusal,
    ContentFilter,
    MissingOutput,
    IncompleteOutput,
    UnexpectedToolCall,
    ProviderFailure,
    TransportFailure,
    Cancelled,
    InvalidJson,
    SchemaMismatch,
    TypedDecodeMismatch,
}

impl StructuredOutputFailureKind {
    /// Only JSON parsing, schema validation, and typed decoding failures can be repaired.
    pub const fn can_repair(self) -> bool {
        matches!(
            self,
            Self::InvalidJson | Self::SchemaMismatch | Self::TypedDecodeMismatch
        )
    }
}

impl fmt::Display for StructuredOutputFailureKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value = match self {
            Self::Refusal => "refusal",
            Self::ContentFilter => "content filter",
            Self::MissingOutput => "missing output",
            Self::IncompleteOutput => "incomplete output",
            Self::UnexpectedToolCall => "unexpected tool call",
            Self::ProviderFailure => "provider failure",
            Self::TransportFailure => "transport failure",
            Self::Cancelled => "cancellation",
            Self::InvalidJson => "invalid JSON",
            Self::SchemaMismatch => "schema mismatch",
            Self::TypedDecodeMismatch => "typed decode mismatch",
        };
        formatter.write_str(value)
    }
}

#[derive(Debug)]
enum StructuredOutputErrorSource {
    Json(serde_json::Error),
    Decode(Error),
    Schema(SchemaValidationError),
    Transport(Error),
}

/// A strict structured-output failure with the completed or incomplete response retained.
///
/// Ordinary `Debug` output is redacted by default and never prints raw model text
/// or parsed JSON payloads. Call [`Self::raw_output`] or [`Self::parsed_value`]
/// explicitly when inspecting untrusted model output.
pub struct StructuredOutputError {
    kind: StructuredOutputFailureKind,
    attempt: StructuredOutputAttemptKind,
    message: String,
    details: Box<StructuredOutputErrorDetails>,
}

impl fmt::Debug for StructuredOutputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StructuredOutputError")
            .field("kind", &self.kind)
            .field("attempt", &self.attempt)
            .field("message", &self.message)
            .field("has_response", &self.details.response.is_some())
            .field(
                "raw_output_bytes",
                &self.details.raw_output.as_ref().map(String::len),
            )
            .field("has_parsed_value", &self.details.parsed_value.is_some())
            .finish()
    }
}

#[derive(Default)]
struct StructuredOutputErrorDetails {
    response: Option<Box<LanguageResponse>>,
    raw_output: Option<String>,
    parsed_value: Option<Value>,
    source: Option<StructuredOutputErrorSource>,
}

impl StructuredOutputError {
    /// Convert a model-call transport failure into a non-repairable output error.
    pub fn from_transport(source: Error, attempt: StructuredOutputAttemptKind) -> Self {
        Self {
            kind: StructuredOutputFailureKind::TransportFailure,
            attempt,
            message: "the model call failed before a final response was available".to_string(),
            details: Box::new(StructuredOutputErrorDetails {
                source: Some(StructuredOutputErrorSource::Transport(source)),
                ..StructuredOutputErrorDetails::default()
            }),
        }
    }

    pub fn kind(&self) -> StructuredOutputFailureKind {
        self.kind
    }

    pub fn attempt(&self) -> StructuredOutputAttemptKind {
        self.attempt
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    pub fn response(&self) -> Option<&LanguageResponse> {
        self.details.response.as_deref()
    }

    pub fn raw_output(&self) -> Option<&str> {
        self.details.raw_output.as_deref()
    }

    pub fn parsed_value(&self) -> Option<&Value> {
        self.details.parsed_value.as_ref()
    }

    /// True when an initial candidate can be repaired.
    pub const fn is_repair_eligible(&self) -> bool {
        matches!(self.attempt, StructuredOutputAttemptKind::Initial) && self.kind.can_repair()
    }

    pub fn into_response(self) -> Option<LanguageResponse> {
        self.details.response.map(|response| *response)
    }

    fn response_failure(
        kind: StructuredOutputFailureKind,
        attempt: StructuredOutputAttemptKind,
        message: impl Into<String>,
        response: LanguageResponse,
    ) -> Self {
        Self {
            kind,
            attempt,
            message: message.into(),
            details: Box::new(StructuredOutputErrorDetails {
                response: Some(Box::new(response)),
                ..StructuredOutputErrorDetails::default()
            }),
        }
    }

    fn invalid_json(
        attempt: StructuredOutputAttemptKind,
        response: LanguageResponse,
        raw_output: String,
        source: serde_json::Error,
    ) -> Self {
        Self {
            kind: StructuredOutputFailureKind::InvalidJson,
            attempt,
            message: "the final response is not one complete JSON value".to_string(),
            details: Box::new(StructuredOutputErrorDetails {
                response: Some(Box::new(response)),
                raw_output: Some(raw_output),
                parsed_value: None,
                source: Some(StructuredOutputErrorSource::Json(source)),
            }),
        }
    }

    fn schema_mismatch(
        attempt: StructuredOutputAttemptKind,
        response: LanguageResponse,
        raw_output: String,
        parsed_value: Value,
        source: SchemaValidationError,
    ) -> Self {
        let message = "the response failed local schema validation".to_owned();
        Self {
            kind: StructuredOutputFailureKind::SchemaMismatch,
            attempt,
            message,
            details: Box::new(StructuredOutputErrorDetails {
                response: Some(Box::new(response)),
                raw_output: Some(raw_output),
                parsed_value: Some(parsed_value),
                source: Some(StructuredOutputErrorSource::Schema(source)),
            }),
        }
    }

    fn typed_decode_mismatch(
        attempt: StructuredOutputAttemptKind,
        response: LanguageResponse,
        raw_output: String,
        parsed_value: Value,
        source: Error,
    ) -> Self {
        Self {
            kind: StructuredOutputFailureKind::TypedDecodeMismatch,
            attempt,
            message: "the schema-valid JSON value cannot be decoded into the requested Rust type"
                .to_string(),
            details: Box::new(StructuredOutputErrorDetails {
                response: Some(Box::new(response)),
                raw_output: Some(raw_output),
                parsed_value: Some(parsed_value),
                source: Some(StructuredOutputErrorSource::Decode(source)),
            }),
        }
    }
}

impl fmt::Display for StructuredOutputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "structured output {} failed ({}): {}",
            self.attempt, self.kind, self.message
        )
    }
}

impl StdError for StructuredOutputError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self.details.source.as_ref()? {
            StructuredOutputErrorSource::Json(source) => Some(source),
            StructuredOutputErrorSource::Decode(source) => Some(source),
            StructuredOutputErrorSource::Schema(source) => Some(source),
            StructuredOutputErrorSource::Transport(source) => Some(source),
        }
    }
}

/// The output contract selected for a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum OutputMode {
    Text,
    Json,
    Object,
    Array,
    Choice,
}

type Decoder<T> = Arc<dyn Fn(Value) -> Result<T, Error> + Send + Sync>;

#[derive(Clone)]
struct StructuredConfig {
    spec: StructuredOutputSpec,
    validator: Arc<dyn OutputSchemaValidator>,
    wrapper_key: Option<&'static str>,
}

/// A validated output contract and decoder for a run. Wire schema lowering happens per model.
pub struct Output<T = String> {
    mode: OutputMode,
    structured: Result<Option<Arc<StructuredConfig>>, Arc<Error>>,
    decoder: Decoder<T>,
    repair: RepairPolicy,
    repair_text: Option<RepairTextFn>,
    provisional_preview: bool,
    preview_min_bytes: usize,
    preview_min_interval: Option<Duration>,
}

impl<T> Clone for Output<T> {
    fn clone(&self) -> Self {
        Self {
            mode: self.mode,
            structured: self.structured.clone(),
            decoder: self.decoder.clone(),
            repair: self.repair,
            repair_text: self.repair_text.clone(),
            provisional_preview: self.provisional_preview,
            preview_min_bytes: self.preview_min_bytes,
            preview_min_interval: self.preview_min_interval,
        }
    }
}

impl<T> fmt::Debug for Output<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Output")
            .field("mode", &self.mode)
            .field("repair", &self.repair)
            .field("has_repair_text", &self.repair_text.is_some())
            .field("provisional_preview", &self.provisional_preview)
            .finish_non_exhaustive()
    }
}

impl Output<String> {
    /// Return the final assistant text.
    pub fn text() -> Self {
        Self {
            mode: OutputMode::Text,
            structured: Ok(None),
            decoder: Arc::new(|value| match value {
                Value::String(text) => Ok(text),
                value => Ok(value.to_string()),
            }),
            repair: RepairPolicy::Disabled,
            repair_text: None,
            provisional_preview: false,
            preview_min_bytes: 0,
            preview_min_interval: None,
        }
    }

    /// Decode a JSON object without requiring a Rust schema type.
    pub fn json() -> Output<Value> {
        let mut output = Output::from_schema(
            OutputMode::Json,
            "json_output".into(),
            json!({"type": "object"}),
            None,
            |_: &Value, value: &Value| {
                if value.is_object() {
                    Ok(())
                } else {
                    Err(SchemaValidationError::new("expected a JSON object"))
                }
            },
        );
        output = output.with_provider_strict(false);
        output
    }

    /// Derive and validate a JSON Schema for `T`. Requires the `json-schema` feature or
    /// a caller-supplied validator via [`Output::with_schema`].
    pub fn object<T: DeserializeOwned + JsonSchema + 'static>() -> Output<T> {
        Self::structured_from_schema(
            sanitize_schema_name(T::schema_name().as_ref()),
            schema_for::<T>(),
            Some("result"),
        )
    }

    /// Validate an array and decode its elements. Use [`crate::RunStream::element_stream`]
    /// to consume elements after the array has passed whole-output validation.
    pub fn array<T: DeserializeOwned + JsonSchema + 'static>() -> Output<Vec<T>> {
        let mut output = Self::structured_from_schema(
            sanitize_schema_name(&format!("{}_list", T::schema_name())),
            schema_for::<Vec<T>>(),
            Some("elements"),
        );
        output.mode = OutputMode::Array;
        output
    }

    /// Decode one of the supplied string labels.
    pub fn choice(choices: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self::choice_with_guidance(choices.into_iter().map(Into::into).collect(), None)
    }

    pub(crate) fn choice_with_guidance(values: Vec<String>, guidance: Option<&str>) -> Self {
        let schema = Self::choice_schema(&values, guidance);
        let allowed = values.into_iter().collect::<BTreeSet<_>>();
        if allowed.is_empty() || allowed.iter().any(|value| value.trim().is_empty()) {
            let mut output = Self::text();
            output.structured = Err(Arc::new(Error::invalid_input(
                "structured choices require non-blank options",
            )));
            return output;
        }
        let output = Self::from_schema(
            OutputMode::Choice,
            "choice".to_owned(),
            schema,
            Some("result"),
            move |_: &Value, value: &Value| {
                if value
                    .as_str()
                    .is_some_and(|choice| allowed.contains(choice))
                {
                    Ok(())
                } else {
                    Err(SchemaValidationError::new(
                        "expected one of the configured choices",
                    ))
                }
            },
        );
        match guidance {
            Some(text) => output.with_description(text),
            None => output,
        }
    }

    pub(crate) fn choice_schema(values: &[String], guidance: Option<&str>) -> Value {
        let mut schema = json!({ "type": "string", "enum": values });
        if let Some(guidance) = guidance {
            schema["description"] = Value::String(guidance.to_owned());
        }
        schema
    }

    pub(crate) fn structured_from_schema<T: DeserializeOwned + 'static>(
        name: String,
        schema: Value,
        wrapper_key: Option<&'static str>,
    ) -> Output<T> {
        let spec = StructuredOutputSpec {
            name,
            description: None,
            schema,
            strict: true,
        };
        Output {
            mode: OutputMode::Object,
            structured: compile_schema(spec, wrapper_key)
                .map(Some)
                .map_err(Arc::new),
            decoder: Arc::new(decode_json::<T>),
            repair: RepairPolicy::Disabled,
            repair_text: None,
            provisional_preview: false,
            preview_min_bytes: 0,
            preview_min_interval: None,
        }
    }
}

impl<T: DeserializeOwned + 'static> Output<T> {
    /// Use a caller-supplied local schema and validator, with or without `json-schema`.
    pub fn with_schema(
        name: impl Into<String>,
        schema: Value,
        validator: impl OutputSchemaValidator + 'static,
    ) -> Self {
        Self::from_schema(OutputMode::Object, name.into(), schema, None, validator)
    }

    fn from_schema(
        mode: OutputMode,
        name: String,
        schema: Value,
        wrapper_key: Option<&'static str>,
        validator: impl OutputSchemaValidator + 'static,
    ) -> Self {
        let spec = StructuredOutputSpec {
            name: sanitize_schema_name(&name),
            description: None,
            schema,
            strict: true,
        };
        let structured = check_schema_budget(&spec.schema).and_then(|()| {
            validator.validate_schema(&spec.schema).map_err(|error| {
                Error::invalid_input("invalid local output schema").with_source(error)
            })?;
            Ok(Some(Arc::new(StructuredConfig {
                spec,
                validator: Arc::new(validator),
                wrapper_key,
            })))
        });
        Self {
            mode,
            structured: structured.map_err(Arc::new),
            decoder: Arc::new(decode_json::<T>),
            repair: RepairPolicy::Disabled,
            repair_text: None,
            provisional_preview: false,
            preview_min_bytes: 0,
            preview_min_interval: None,
        }
    }
}

impl<T> Output<T> {
    pub fn mode(&self) -> OutputMode {
        self.mode
    }

    /// Local schema and provider strictness hint, before candidate wire lowering.
    pub fn spec(&self) -> Option<&StructuredOutputSpec> {
        self.structured
            .as_ref()
            .ok()?
            .as_ref()
            .map(|config| &config.spec)
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.edit_spec(|spec| spec.name = sanitize_schema_name(&name.into()));
        self
    }

    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.edit_spec(|spec| spec.description = Some(description.into()));
        self
    }

    /// Change the provider strictness hint. Local validation still uses the original schema.
    pub fn with_provider_strict(mut self, strict: bool) -> Self {
        self.edit_spec(|spec| spec.strict = strict);
        self
    }

    fn edit_spec(&mut self, edit: impl FnOnce(&mut StructuredOutputSpec)) {
        if let Ok(Some(config)) = &mut self.structured {
            edit(&mut Arc::make_mut(config).spec);
        }
    }

    pub fn with_repair(mut self, policy: RepairPolicy) -> Self {
        self.repair = policy;
        self
    }

    pub fn repair_once(self) -> Self {
        self.with_repair(RepairPolicy::OneAttempt)
    }

    pub fn repair_policy(&self) -> RepairPolicy {
        self.repair
    }

    /// Install a local deterministic text repair hook (for example
    /// [`strip_markdown_code_fences`]) attempted when raw model text fails JSON parsing,
    /// before failing or invoking an LLM repair step.
    ///
    /// Repaired output still undergoes strict JSON parsing, local schema validation, and
    /// typed decoding.
    pub fn with_repair_text(
        mut self,
        repair: impl Fn(&str) -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        self.repair_text = Some(Arc::new(repair));
        self
    }

    /// Emit unvalidated, attempt-scoped JSON previews as the model streams.
    pub fn with_provisional_preview(mut self, enabled: bool) -> Self {
        self.provisional_preview = enabled;
        self
    }

    /// Enable previews and require this many new UTF-8 bytes before each scan,
    /// including the first. The default is zero. Both configured thresholds must pass.
    pub fn with_provisional_preview_min_bytes(mut self, min_bytes: usize) -> Self {
        self.preview_min_bytes = min_bytes;
        self.with_provisional_preview(true)
    }

    /// Enable previews and space scans by at least this interval after the first scan.
    /// By default there is no delay. Neither threshold delays the final validated value.
    pub fn with_provisional_preview_min_interval(mut self, min_interval: Duration) -> Self {
        self.preview_min_interval = Some(min_interval);
        self.with_provisional_preview(true)
    }

    pub(crate) fn preview_due(&self, new_bytes: usize, last_scan: Option<Instant>) -> bool {
        self.provisional_preview
            && new_bytes >= self.preview_min_bytes
            && last_scan
                .zip(self.preview_min_interval)
                .is_none_or(|(last, interval)| last.elapsed() >= interval)
    }

    pub(crate) fn validate(&self) -> Result<(), Error> {
        self.structured.as_ref().map(|_| ()).map_err(|error| {
            Error::invalid_input("invalid structured output configuration")
                .with_source(Arc::clone(error))
        })
    }

    pub(crate) fn set_request_spec(&mut self, spec: StructuredOutputSpec) -> Result<(), Error> {
        if self.spec().is_some() {
            return Err(Error::configuration(
                "request structured output conflicts with the configured Output",
            ));
        }
        self.structured = Ok(Some(compile_schema(spec, None)?));
        self.mode = OutputMode::Json;
        Ok(())
    }

    pub(crate) fn prepare_wire(
        &self,
        request: &mut LanguageRequest,
        rules: StructuredOutputSchemaRules,
    ) -> Result<Option<PreparedWireSchema>, Error> {
        let Some(config) = self.structured.as_ref().ok().and_then(Option::as_ref) else {
            return Ok(None);
        };
        let prepared = PreparedWireSchema::prepare(rules, &config.spec.schema, config.wrapper_key)
            .map_err(|err| {
                Error::unsupported("structured output schema is incompatible with model rules")
                    .with_source(err)
            })?;
        request.structured_output = Some(StructuredOutputSpec {
            schema: prepared.schema().clone(),
            ..config.spec.clone()
        });
        Ok(Some(prepared))
    }

    pub(crate) fn try_map<U>(
        self,
        map: impl Fn(T) -> Result<U, Error> + Send + Sync + 'static,
    ) -> Output<U>
    where
        T: 'static,
    {
        let decoder = self.decoder;
        Output {
            mode: self.mode,
            structured: self.structured,
            repair: self.repair,
            repair_text: self.repair_text,
            provisional_preview: self.provisional_preview,
            preview_min_bytes: self.preview_min_bytes,
            preview_min_interval: self.preview_min_interval,
            decoder: Arc::new(move |value| decoder(value).and_then(&map)),
        }
    }

    pub(crate) fn decode_text(&self, text: String) -> Result<T, Error> {
        (self.decoder)(Value::String(text))
    }

    pub(crate) fn decode_structured(
        &self,
        response: &LanguageResponse,
        prepared: &PreparedWireSchema,
        text: String,
        attempt: StructuredOutputAttemptKind,
    ) -> Result<(T, Value), StructuredOutputError> {
        if let Some((kind, message)) = classify_response(response) {
            return Err(StructuredOutputError::response_failure(
                kind,
                attempt,
                message,
                response.clone(),
            ));
        }
        if text.trim().is_empty() {
            return Err(StructuredOutputError::response_failure(
                StructuredOutputFailureKind::MissingOutput,
                attempt,
                "the final response contains no structured-output text",
                response.clone(),
            ));
        }
        let parsed = match serde_json::from_str(&text) {
            Ok(parsed) => parsed,
            Err(first_error) => {
                if let Some(repair_text) = &self.repair_text
                    && let Some(repaired) = repair_text(&text)
                    && !repaired.trim().is_empty()
                {
                    serde_json::from_str(&repaired).map_err(|source| {
                        StructuredOutputError::invalid_json(
                            attempt,
                            response.clone(),
                            text.clone(),
                            source,
                        )
                    })?
                } else {
                    return Err(StructuredOutputError::invalid_json(
                        attempt,
                        response.clone(),
                        text.clone(),
                        first_error,
                    ));
                }
            }
        };
        let json = prepared.unwrap_value(parsed).map_err(|err| {
            StructuredOutputError::response_failure(
                StructuredOutputFailureKind::SchemaMismatch,
                attempt,
                err.to_string(),
                response.clone(),
            )
        })?;
        if let Ok(Some(config)) = &self.structured {
            config
                .validator
                .validate(&config.spec.schema, &json)
                .map_err(|source| {
                    StructuredOutputError::schema_mismatch(
                        attempt,
                        response.clone(),
                        text.clone(),
                        json.clone(),
                        source,
                    )
                })?;
        }
        let value = (self.decoder)(json.clone()).map_err(|source| {
            StructuredOutputError::typed_decode_mismatch(
                attempt,
                response.clone(),
                text,
                json.clone(),
                source,
            )
        })?;
        Ok((value, json))
    }
}

fn decode_json<T: DeserializeOwned>(value: Value) -> Result<T, Error> {
    serde_json::from_value(value).map_err(|error| {
        Error::structured_output("structured output typed decode failed").with_source(error)
    })
}

fn check_schema_budget(schema: &Value) -> Result<(), Error> {
    if !schema.is_object() && !schema.is_boolean() {
        return Err(Error::invalid_input(
            "expected a JSON Schema object or boolean",
        ));
    }
    validate_schema_budget(schema).map_err(|error| {
        Error::invalid_input("structured output schema exceeds runtime limits").with_source(error)
    })
}

fn compile_schema(
    spec: StructuredOutputSpec,
    wrapper_key: Option<&'static str>,
) -> Result<Arc<StructuredConfig>, Error> {
    check_schema_budget(&spec.schema)?;
    #[cfg(feature = "json-schema")]
    {
        let validator = JsonSchemaValidator::new(&spec.schema).map_err(|error| {
            Error::invalid_input("invalid local output schema").with_source(error)
        })?;
        Ok(Arc::new(StructuredConfig {
            spec,
            validator: Arc::new(validator),
            wrapper_key,
        }))
    }
    #[cfg(not(feature = "json-schema"))]
    {
        let _ = wrapper_key;
        Err(Error::configuration(
            "schema-derived structured output requires the json-schema feature or a custom validator",
        ))
    }
}

fn sanitize_schema_name(name: &str) -> String {
    let name: String = name
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_') {
                character
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    if name.is_empty() {
        "output".to_owned()
    } else {
        name
    }
}

/// The rejected candidate and the repair prompt seeded from its assistant response.
#[derive(Debug)]
pub struct StructuredOutputRepair {
    initial_failure: StructuredOutputError,
}

impl StructuredOutputRepair {
    pub(crate) fn new(initial_failure: StructuredOutputError) -> Self {
        Self { initial_failure }
    }

    pub fn initial_failure(&self) -> &StructuredOutputError {
        &self.initial_failure
    }

    pub(crate) fn append_messages(&self, messages: &mut Vec<Message>) {
        if let Some(text) = self
            .initial_failure
            .response()
            .and_then(LanguageResponse::output_text)
        {
            messages.push(Message::assistant(text));
        }
        messages.push(Message::user(self.repair_instruction()));
    }

    /// Build the sanitized repair prompt, including value-free schema violation pointers
    /// or structural JSON parse coordinates when available.
    pub fn repair_instruction(&self) -> String {
        match self.initial_failure.details.source.as_ref() {
            Some(StructuredOutputErrorSource::Schema(schema_error))
                if !schema_error.violation_paths().is_empty() =>
            {
                format!(
                    "{REPAIR_INSTRUCTION}\nSchema violations: {}.",
                    schema_error.violation_paths().join(", ")
                )
            }
            Some(StructuredOutputErrorSource::Json(json_error)) => {
                format!(
                    "{REPAIR_INSTRUCTION}\nJSON parse error ({:?}) at line {}, column {}.",
                    json_error.classify(),
                    json_error.line(),
                    json_error.column()
                )
            }
            _ => REPAIR_INSTRUCTION.to_owned(),
        }
    }
}

fn has_refusal_part(response: &LanguageResponse) -> bool {
    response
        .content()
        .iter()
        .any(|part| matches!(part, ContentPart::Refusal { .. }))
}

pub(crate) fn permits_local_tools(response: &LanguageResponse) -> bool {
    matches!(response.termination(), LanguageTermination::Completed(reason)
        if *reason != LanguageCompletionReason::Refusal)
        && !has_refusal_part(response)
}

pub(crate) fn classify_response(
    response: &LanguageResponse,
) -> Option<(StructuredOutputFailureKind, &'static str)> {
    if has_refusal_part(response) {
        return Some((
            StructuredOutputFailureKind::Refusal,
            "the model refused to produce structured output",
        ));
    }

    match response.termination() {
        LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter) => {
            return Some((
                StructuredOutputFailureKind::ContentFilter,
                "the response was blocked by content filtering",
            ));
        }
        LanguageTermination::Incomplete(_) => {
            return Some((
                StructuredOutputFailureKind::IncompleteOutput,
                "the provider ended the response before normal completion",
            ));
        }
        LanguageTermination::Completed(LanguageCompletionReason::Refusal) => {
            return Some((
                StructuredOutputFailureKind::Refusal,
                "the model refused to produce structured output",
            ));
        }
        LanguageTermination::Completed(LanguageCompletionReason::ToolCalls) => {
            return Some((
                StructuredOutputFailureKind::UnexpectedToolCall,
                "the model requested a tool instead of producing final structured output",
            ));
        }
        LanguageTermination::Completed(_) => {}
        _ => {
            return Some((
                StructuredOutputFailureKind::ProviderFailure,
                "the provider returned an unsupported response termination",
            ));
        }
    }

    if response
        .content()
        .iter()
        .any(|part| matches!(part, ContentPart::ToolCall(_)))
    {
        Some((
            StructuredOutputFailureKind::UnexpectedToolCall,
            "the final response contains an unresolved tool call",
        ))
    } else {
        None
    }
}
