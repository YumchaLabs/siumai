//! Runtime-level `LanguageModelMiddleware` helpers.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;
use siumai_core::{
    CallOptions, Error, LanguageModelMiddleware, LanguageRequest, MAX_TOOL_INPUT_EXAMPLES,
    ModelDescriptor, ToolSpec,
};

const DEFAULT_EXAMPLES_PREFIX: &str = "Input Examples:";
const DEFAULT_MAX_EXAMPLE_BYTES_PER_TOOL: usize = 8 * 1024;

type ExampleFormatter = Arc<dyn Fn(&Value, usize) -> String + Send + Sync>;

/// Middleware that embeds [`ToolSpec::input_examples`] into each tool's description.
///
/// Useful for providers and dialects that do not natively transmit `input_examples`
/// on the wire. By default, formatted JSON examples are appended under an
/// `"Input Examples:"` heading (bounded per tool) and cleared from `ToolSpec::input_examples`.
#[derive(Clone)]
pub struct AddToolInputExamplesMiddleware {
    prefix: String,
    remove_from_spec: bool,
    max_examples: usize,
    max_bytes_per_tool: usize,
    formatter: Option<ExampleFormatter>,
}

impl Default for AddToolInputExamplesMiddleware {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for AddToolInputExamplesMiddleware {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AddToolInputExamplesMiddleware")
            .field("prefix_bytes", &self.prefix.len())
            .field("remove_from_spec", &self.remove_from_spec)
            .field("max_examples", &self.max_examples)
            .field("max_bytes_per_tool", &self.max_bytes_per_tool)
            .field("has_custom_formatter", &self.formatter.is_some())
            .finish()
    }
}

impl AddToolInputExamplesMiddleware {
    /// Construct the middleware with default formatting and bounded byte limits.
    pub fn new() -> Self {
        Self {
            prefix: DEFAULT_EXAMPLES_PREFIX.to_owned(),
            remove_from_spec: true,
            max_examples: MAX_TOOL_INPUT_EXAMPLES,
            max_bytes_per_tool: DEFAULT_MAX_EXAMPLE_BYTES_PER_TOOL,
            formatter: None,
        }
    }

    /// Set the heading inserted before the formatted examples.
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Control whether `ToolSpec::input_examples` is cleared after embedding into the description.
    ///
    /// Defaults to `true`.
    pub const fn with_remove(mut self, remove: bool) -> Self {
        self.remove_from_spec = remove;
        self
    }

    /// Cap the maximum number of examples appended for each tool.
    pub fn with_max_examples(mut self, max_examples: usize) -> Self {
        self.max_examples = max_examples.min(MAX_TOOL_INPUT_EXAMPLES);
        self
    }

    /// Cap the maximum UTF-8 bytes of formatted examples appended to one tool description.
    pub const fn with_max_bytes_per_tool(mut self, max_bytes: usize) -> Self {
        self.max_bytes_per_tool = max_bytes;
        self
    }

    /// Supply a custom formatter for each example value and its zero-based index.
    pub fn with_formatter(
        mut self,
        formatter: impl Fn(&Value, usize) -> String + Send + Sync + 'static,
    ) -> Self {
        self.formatter = Some(Arc::new(formatter));
        self
    }

    fn format_examples(&self, examples: &[Value]) -> Option<String> {
        if examples.is_empty() || self.max_examples == 0 || self.max_bytes_per_tool == 0 {
            return None;
        }
        let mut lines = String::new();
        for (index, example) in examples.iter().take(self.max_examples).enumerate() {
            let formatted = match &self.formatter {
                Some(formatter) => formatter(example, index),
                None => match serde_json::to_string(example) {
                    Ok(json) => json,
                    Err(_) => continue,
                },
            };
            let separator = usize::from(!lines.is_empty());
            let remaining = self
                .max_bytes_per_tool
                .saturating_sub(lines.len().saturating_add(separator));
            if remaining == 0 {
                break;
            }
            if formatted.len() <= remaining {
                if separator == 1 {
                    lines.push('\n');
                }
                lines.push_str(&formatted);
            } else if lines.is_empty() {
                let truncated = truncate_utf8(&formatted, remaining);
                if !truncated.is_empty() {
                    lines.push_str(&truncated);
                }
                break;
            } else {
                break;
            }
        }
        if lines.is_empty() {
            return None;
        }
        if self.prefix.is_empty() {
            Some(lines)
        } else {
            Some(format!("{}\n{lines}", self.prefix))
        }
    }

    fn transform_tool(&self, spec: ToolSpec) -> Result<ToolSpec, Error> {
        if spec.input_examples().is_empty() {
            return Ok(spec);
        }
        let section = self.format_examples(spec.input_examples());
        let mut parts = spec.into_parts();
        if let Some(section) = section {
            parts.description = Some(match parts.description {
                Some(existing) if !existing.trim().is_empty() => format!("{existing}\n\n{section}"),
                _ => section,
            });
        }
        if self.remove_from_spec {
            parts.input_examples.clear();
        }
        ToolSpec::from_parts(parts)
            .map_err(|error| Error::invalid_input("invalid tool definition").with_source(error))
    }
}

fn truncate_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    const ELLIPSIS: &str = "...";
    if max_bytes <= ELLIPSIS.len() {
        let end = text.floor_char_boundary(max_bytes);
        return text[..end].to_owned();
    }
    let body_limit = text.floor_char_boundary(max_bytes - ELLIPSIS.len());
    format!("{}{ELLIPSIS}", &text[..body_limit])
}

#[async_trait]
impl LanguageModelMiddleware for AddToolInputExamplesMiddleware {
    fn transform_request(
        &self,
        mut request: LanguageRequest,
        options: CallOptions,
        _model: &ModelDescriptor,
    ) -> Result<(LanguageRequest, CallOptions), Error> {
        if request.tools.is_empty() {
            return Ok((request, options));
        }
        request.tools = request
            .tools
            .into_iter()
            .map(|spec| self.transform_tool(spec))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((request, options))
    }
}
