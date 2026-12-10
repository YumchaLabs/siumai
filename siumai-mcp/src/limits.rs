use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::McpError;

/// Resource limits enforced by one MCP session.
#[derive(Debug, Clone)]
pub struct McpLimits {
    max_pages: NonZeroUsize,
    max_tools: NonZeroUsize,
    max_resources: NonZeroUsize,
    max_prompts: NonZeroUsize,
    max_message_bytes: NonZeroUsize,
    max_schema_bytes: NonZeroUsize,
    max_result_bytes: NonZeroUsize,
    max_resource_bytes: NonZeroUsize,
    progress_queue_capacity: NonZeroUsize,
    close_timeout: Duration,
}

impl Default for McpLimits {
    fn default() -> Self {
        Self {
            max_pages: NonZeroUsize::new(32).unwrap(),
            max_tools: NonZeroUsize::new(256).unwrap(),
            max_resources: NonZeroUsize::new(256).unwrap(),
            max_prompts: NonZeroUsize::new(128).unwrap(),
            max_message_bytes: NonZeroUsize::new(8 * 1024 * 1024).unwrap(),
            max_schema_bytes: NonZeroUsize::new(256 * 1024).unwrap(),
            max_result_bytes: NonZeroUsize::new(2 * 1024 * 1024).unwrap(),
            max_resource_bytes: NonZeroUsize::new(2 * 1024 * 1024).unwrap(),
            progress_queue_capacity: NonZeroUsize::new(128).unwrap(),
            close_timeout: Duration::from_secs(5),
        }
    }
}

impl McpLimits {
    /// Set the maximum number of pages per discovery operation.
    pub fn with_max_pages(mut self, value: usize) -> Result<Self, McpError> {
        self.max_pages = non_zero("max_pages", value)?;
        Ok(self)
    }

    pub fn with_max_tools(mut self, value: usize) -> Result<Self, McpError> {
        self.max_tools = non_zero("max_tools", value)?;
        Ok(self)
    }

    /// Set the entry limit for each resource or resource template listing.
    pub fn with_max_resources(mut self, value: usize) -> Result<Self, McpError> {
        self.max_resources = non_zero("max_resources", value)?;
        Ok(self)
    }

    pub fn with_max_prompts(mut self, value: usize) -> Result<Self, McpError> {
        self.max_prompts = non_zero("max_prompts", value)?;
        Ok(self)
    }

    /// Bound a JSON-RPC message, HTTP body, SSE event, or aggregate listing.
    pub fn with_max_message_bytes(mut self, value: usize) -> Result<Self, McpError> {
        self.max_message_bytes = non_zero("max_message_bytes", value)?;
        Ok(self)
    }

    /// Bound one encoded tool definition, including its input schema and metadata.
    pub fn with_max_schema_bytes(mut self, value: usize) -> Result<Self, McpError> {
        self.max_schema_bytes = non_zero("max_schema_bytes", value)?;
        Ok(self)
    }

    /// Bound one encoded tool, prompt, or elicitation result.
    pub fn with_max_result_bytes(mut self, value: usize) -> Result<Self, McpError> {
        self.max_result_bytes = non_zero("max_result_bytes", value)?;
        Ok(self)
    }

    /// Bound the encoded result of `resources/read`, including all content blocks.
    pub fn with_max_resource_bytes(mut self, value: usize) -> Result<Self, McpError> {
        self.max_resource_bytes = non_zero("max_resource_bytes", value)?;
        Ok(self)
    }

    pub fn with_progress_queue_capacity(mut self, value: usize) -> Result<Self, McpError> {
        // Tokio rounds broadcast capacities up to a power of two.
        if value > (usize::MAX >> 1) {
            return Err(McpError::InvalidLimit {
                name: "progress_queue_capacity",
            });
        }
        self.progress_queue_capacity = non_zero("progress_queue_capacity", value)?;
        Ok(self)
    }

    pub fn with_close_timeout(mut self, value: Duration) -> Result<Self, McpError> {
        self.close_timeout = checked_timeout("close_timeout", value)?;
        Ok(self)
    }

    pub(crate) fn max_pages(&self) -> usize {
        self.max_pages.get()
    }

    pub(crate) fn max_tools(&self) -> usize {
        self.max_tools.get()
    }

    pub(crate) fn max_resources(&self) -> usize {
        self.max_resources.get()
    }

    pub(crate) fn max_prompts(&self) -> usize {
        self.max_prompts.get()
    }

    pub(crate) fn max_message_bytes(&self) -> usize {
        self.max_message_bytes.get()
    }

    pub(crate) fn max_schema_bytes(&self) -> usize {
        self.max_schema_bytes.get()
    }

    pub(crate) fn max_result_bytes(&self) -> usize {
        self.max_result_bytes.get()
    }

    pub(crate) fn max_resource_bytes(&self) -> usize {
        self.max_resource_bytes.get()
    }

    pub(crate) fn progress_queue_capacity(&self) -> usize {
        self.progress_queue_capacity.get()
    }

    pub(crate) fn close_timeout(&self) -> Duration {
        self.close_timeout
    }
}

fn non_zero(name: &'static str, value: usize) -> Result<NonZeroUsize, McpError> {
    NonZeroUsize::new(value).ok_or(McpError::InvalidLimit { name })
}

pub(crate) fn checked_timeout(name: &'static str, value: Duration) -> Result<Duration, McpError> {
    if value.is_zero() || Instant::now().checked_add(value).is_none() {
        return Err(McpError::InvalidLimit { name });
    }
    Ok(value)
}

pub(crate) fn fits_json(value: &impl Serialize, maximum: usize) -> bool {
    JsonBudget::new(maximum).charge(value)
}

pub(crate) struct JsonBudget(usize);

impl JsonBudget {
    pub(crate) fn new(maximum: usize) -> Self {
        Self(maximum)
    }

    pub(crate) fn charge(&mut self, value: &impl Serialize) -> bool {
        serde_json::to_writer(self, value).is_ok()
    }
}

impl Write for JsonBudget {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self.0.checked_sub(bytes.len()).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "MCP value exceeded its byte limit",
            )
        })?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
