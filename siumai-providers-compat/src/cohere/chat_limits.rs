use serde_json::Value;
use siumai_core::{Error, ErrorKind};

pub(super) const MAX_TOOL_PLAN_BYTES: usize = 32 * 1024;
pub(super) const MAX_SCHEMA_DEPTH: usize = 30;
pub(super) const MAX_OUTPUT_SCHEMA_BYTES: usize = 60 * 1024;

pub(super) const TOOL_PLAN_TOO_LARGE: &str = "Cohere Chat tool_plan exceeds its byte limit";

pub(super) fn validate_tool_plan(bytes: usize) -> Result<(), &'static str> {
    if bytes > MAX_TOOL_PLAN_BYTES {
        return Err(TOOL_PLAN_TOO_LARGE);
    }
    Ok(())
}

pub(super) fn validate_output_schema(schema: &Value) -> Result<(), &'static str> {
    if schema.get("type").and_then(Value::as_str) != Some("object") {
        return Err("Cohere Chat structured output requires an object schema");
    }
    let mut budget = JsonBudget::new(MAX_OUTPUT_SCHEMA_BYTES);
    budget.charge_value(schema, MAX_SCHEMA_DEPTH)
}

const MAX_CITATION_SOURCES: usize = 256;
const MAX_CITATION_BYTES: usize = 1024 * 1024;

pub(super) struct CitationBudget {
    remaining_sources: usize,
    bytes: JsonBudget,
}

impl Default for CitationBudget {
    fn default() -> Self {
        Self {
            remaining_sources: MAX_CITATION_SOURCES,
            bytes: JsonBudget::new(MAX_CITATION_BYTES),
        }
    }
}

impl CitationBudget {
    pub(super) fn reserve_sources(&mut self, count: usize) -> Result<(), Error> {
        self.remaining_sources = self.remaining_sources.checked_sub(count).ok_or_else(|| {
            Error::new(
                ErrorKind::ResponseLimit,
                "Cohere Chat returned too many citation sources",
            )
        })?;
        Ok(())
    }

    pub(super) fn reserve_bytes<'a>(
        &mut self,
        source: &Value,
        projected_strings: impl IntoIterator<Item = Option<&'a str>>,
    ) -> Result<(), Error> {
        self.charge_projection(source, projected_strings)
            .map_err(|_| {
                Error::new(
                    ErrorKind::ResponseLimit,
                    "Cohere Chat citations exceed their byte limit",
                )
            })
    }

    fn charge_projection<'a>(
        &mut self,
        source: &Value,
        projected_strings: impl IntoIterator<Item = Option<&'a str>>,
    ) -> Result<(), &'static str> {
        // Cover the fixed fields and their numeric/null values in each projected citation.
        self.bytes.charge(256)?;
        self.bytes.charge_value(source, 128)?;
        for text in projected_strings.into_iter().flatten() {
            self.bytes.charge_string(text)?;
        }
        Ok(())
    }
}

/// Conservative compact JSON size, checked without allocating or serializing the value.
pub(super) struct JsonBudget(usize);

impl JsonBudget {
    pub(super) const fn new(bytes: usize) -> Self {
        Self(bytes)
    }

    fn charge(&mut self, bytes: usize) -> Result<(), &'static str> {
        self.0 = self
            .0
            .checked_sub(bytes)
            .ok_or("Cohere Chat JSON exceeds its byte limit")?;
        Ok(())
    }

    fn charge_string(&mut self, value: &str) -> Result<(), &'static str> {
        self.charge(value.len().saturating_add(2))?;
        for byte in value.bytes() {
            match byte {
                b'"' | b'\\' | b'\n' | b'\r' | b'\t' | 8 | 12 => self.charge(1)?,
                0..=31 => self.charge(5)?,
                _ => {}
            }
        }
        Ok(())
    }

    pub(super) fn charge_value(&mut self, value: &Value, depth: usize) -> Result<(), &'static str> {
        let child_depth = depth
            .checked_sub(1)
            .ok_or("Cohere Chat JSON exceeds its nesting limit")?;
        match value {
            Value::Null => self.charge(4),
            Value::Bool(value) => self.charge(if *value { 4 } else { 5 }),
            // A compact JSON encoding of an i64, u64, or finite f64 fits in 32 bytes.
            Value::Number(_) => self.charge(32),
            Value::String(value) => self.charge_string(value),
            Value::Array(values) => {
                self.charge(2usize.saturating_add(values.len().saturating_sub(1)))?;
                for value in values {
                    self.charge_value(value, child_depth)?;
                }
                Ok(())
            }
            Value::Object(values) => {
                self.charge(2usize.saturating_add(values.len().saturating_mul(2)))?;
                for (key, value) in values {
                    self.charge_string(key)?;
                    self.charge_value(value, child_depth)?;
                }
                Ok(())
            }
        }
    }
}
