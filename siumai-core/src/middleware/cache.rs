use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::io::{self, Write};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use async_trait::async_trait;
use futures::StreamExt;
use serde_json::Value;

use crate::stream::{established_stream, replay_response_events};
use crate::{
    CallOptions, ContentPart, Error, ErrorKind, LanguageCallError, LanguageCompletionReason,
    LanguageRequest, LanguageResponse, LanguageStream, LanguageStreamEvent, LanguageTermination,
    MediaData, MessagePart, ModelDescriptor, StreamTerminal, ToolOutcome,
};

use super::{LanguageModelMiddleware, NextGenerate, NextStream, requires_uncached_response};

const MAX_CACHE_KEY_BYTES: usize = 64 * 1024;
const MAX_INLINE_MEDIA_BYTES: usize = 8 * 1024;
const MAX_CACHE_JSON_DEPTH: usize = 64;

/// Storage for replayable language responses. Keys and responses can contain
/// application data and should be handled with the same care as model inputs.
pub trait ResponseCache: Send + Sync {
    fn get(&self, key: &str) -> Option<LanguageResponse>;
    fn insert(&self, key: String, response: LanguageResponse);
}

#[derive(Default)]
struct Entries {
    responses: HashMap<Arc<str>, Arc<LanguageResponse>>,
    insertion_order: VecDeque<Arc<str>>,
}

/// An in-memory response cache with FIFO eviction. Replacing an existing key
/// retains its original position in the queue.
pub struct InMemoryResponseCache {
    max_entries: usize,
    entries: Mutex<Entries>,
}

impl InMemoryResponseCache {
    /// Create a cache with room for at least one entry.
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: Mutex::default(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries().responses.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        *self.entries() = Entries::default();
    }

    fn entries(&self) -> MutexGuard<'_, Entries> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl fmt::Debug for InMemoryResponseCache {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("InMemoryResponseCache")
            .field("max_entries", &self.max_entries)
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

impl ResponseCache for InMemoryResponseCache {
    fn get(&self, key: &str) -> Option<LanguageResponse> {
        let response = self.entries().responses.get(key).cloned()?;
        Some(response.as_ref().clone())
    }

    fn insert(&self, key: String, response: LanguageResponse) {
        let response = Arc::new(response);
        let mut entries = self.entries();
        if let Some(existing) = entries.responses.get_mut(key.as_str()) {
            *existing = response;
            return;
        }
        if entries.responses.len() == self.max_entries
            && let Some(oldest) = entries.insertion_order.pop_front()
        {
            entries.responses.remove(oldest.as_ref());
        }
        let key: Arc<str> = key.into();
        entries.insertion_order.push_back(Arc::clone(&key));
        entries.responses.insert(key, response);
    }
}

/// Cache successful `Stop` responses and replay them across both call modes.
/// Responses with refusals, tool calls or results, or opaque provider state are
/// forwarded without caching.
///
/// Keys use exact, versioned JSON with sorted object keys. They include the
/// provider's technical scope (including API mode), model ID, request, and
/// `tools_disabled`. Scope a backend to one application trust boundary and to
/// compatible provider configurations. Use one cache per tenant when needed.
///
/// Calls bypass the cache for explicit positive temperature by default. An
/// unspecified temperature is eligible. Provider options or annotations,
/// opaque input, URL media, inline media larger than 8 KiB, invalid requests,
/// nested request JSON deeper than 64 levels, and keys larger than 64 KiB also
/// bypass the cache.
///
/// Register request transformations and guardrails before the cache to apply
/// them to every call and retain cache hits. A cache before a guardrail forwards
/// calls through that policy without caching.
#[derive(Clone)]
pub struct CacheMiddleware {
    cache: Arc<dyn ResponseCache>,
    cache_non_deterministic: bool,
}

impl CacheMiddleware {
    pub fn new(cache: Arc<dyn ResponseCache>) -> Self {
        Self {
            cache,
            cache_non_deterministic: false,
        }
    }

    pub fn in_memory(max_entries: usize) -> Self {
        Self::new(Arc::new(InMemoryResponseCache::new(max_entries)))
    }

    /// Allow replay for requests that explicitly set a positive temperature.
    pub fn cache_non_deterministic(mut self, enabled: bool) -> Self {
        self.cache_non_deterministic = enabled;
        self
    }

    fn key(
        &self,
        model: &ModelDescriptor,
        request: &LanguageRequest,
        options: &CallOptions,
    ) -> Option<String> {
        let mut json_nodes_left = MAX_CACHE_KEY_BYTES;
        if options.has_provider_options()
            || (!self.cache_non_deterministic
                && request
                    .generation
                    .temperature
                    .is_some_and(|temperature| temperature > 0.0))
            || request.structured_output.as_ref().is_some_and(|output| {
                !bounded_json(&output.schema, MAX_CACHE_JSON_DEPTH, &mut json_nodes_left)
            })
            || request.tools.iter().any(|tool| {
                !tool.annotations().is_empty()
                    || !bounded_json(
                        tool.input_schema(),
                        MAX_CACHE_JSON_DEPTH,
                        &mut json_nodes_left,
                    )
            })
            || request.messages.iter().any(|message| {
                !message.annotations().is_empty()
                    || message
                        .content()
                        .iter()
                        .any(|part| !cacheable_part(part, &mut json_nodes_left))
            })
        {
            return None;
        }

        let value = (
            "siumai.language.v1",
            model.scope(),
            model.model(),
            request,
            options.tools_disabled(),
        );
        // Bound serialization before allocating a JSON tree. Build the tree
        // directly from typed values to preserve floating-point distinctions.
        serde_json::to_writer(&mut KeyBudget(MAX_CACHE_KEY_BYTES), &value).ok()?;
        request.validate().ok()?;
        let mut value = serde_json::to_value(value).ok()?;
        value.sort_all_objects();
        let key = serde_json::to_string(&value).ok()?;
        (key.len() <= MAX_CACHE_KEY_BYTES).then_some(key)
    }
}

impl fmt::Debug for CacheMiddleware {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CacheMiddleware")
            .field("cache_non_deterministic", &self.cache_non_deterministic)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl LanguageModelMiddleware for CacheMiddleware {
    async fn wrap_generate<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextGenerate<'a>,
    ) -> Result<LanguageResponse, LanguageCallError> {
        if requires_uncached_response(next.model, next.rest) {
            return next.run(request, options).await;
        }
        let options = options.resolve_deadline().map_err(Error::from)?;
        ensure_active(&options)?;
        let Some(key) = self.key(next.descriptor(), &request, &options) else {
            return next.run(request, options).await;
        };
        if let Some(response) = self.cache.get(&key).filter(cacheable) {
            ensure_active(&options)?;
            return Ok(response);
        }

        let response = next.run(request, options.clone()).await?;
        if cacheable(&response) && ensure_active(&options).is_ok() {
            self.cache.insert(key, response.clone());
        }
        Ok(response)
    }

    async fn wrap_stream<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextStream<'a>,
    ) -> Result<LanguageStream, Error> {
        if requires_uncached_response(next.model, next.rest) {
            return next.run(request, options).await;
        }
        let options = options.resolve_deadline().map_err(Error::from)?;
        ensure_active(&options)?;
        let Some(key) = self.key(next.descriptor(), &request, &options) else {
            return next.run(request, options).await;
        };
        if let Some(response) = self.cache.get(&key).filter(cacheable) {
            ensure_active(&options)?;
            return Ok(established_stream(
                options.cancellation().clone(),
                move |_| {
                    replay_response_events(response, None, false).map(move |event| {
                        ensure_active(&options)?;
                        event
                    })
                },
            ));
        }

        let upstream = next.run(request, options.clone()).await?;
        let cache = Arc::clone(&self.cache);
        let mut key = Some(key);
        Ok(upstream.map_events(move |event| {
            if let LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) = &event
                && cacheable(response)
                && ensure_active(&options).is_ok()
                && let Some(key) = key.take()
            {
                cache.insert(key, response.as_ref().clone());
            }
            event
        }))
    }
}

fn cacheable_part(part: &MessagePart, json_nodes_left: &mut usize) -> bool {
    if !part.annotations().is_empty() {
        return false;
    }
    match part.content() {
        ContentPart::Media(media) => match &media.data {
            MediaData::Url(_) => false,
            MediaData::Bytes(bytes) => bytes.len() <= MAX_INLINE_MEDIA_BYTES,
        },
        ContentPart::ToolCall(call) => {
            bounded_json(call.arguments(), MAX_CACHE_JSON_DEPTH, json_nodes_left)
        }
        ContentPart::ToolResult(result) => match &result.outcome {
            ToolOutcome::Success { value }
            | ToolOutcome::ExecutionFailed {
                details: Some(value),
                ..
            } => bounded_json(value, MAX_CACHE_JSON_DEPTH, json_nodes_left),
            _ => true,
        },
        ContentPart::ProviderOpaque(_) | ContentPart::Citation(_) | ContentPart::Refusal { .. } => {
            false
        }
        ContentPart::Text { .. } | ContentPart::Reasoning { .. } => true,
    }
}

fn bounded_json(value: &Value, depth_left: usize, nodes_left: &mut usize) -> bool {
    let Some(remaining) = nodes_left.checked_sub(1) else {
        return false;
    };
    *nodes_left = remaining;
    match value {
        Value::Array(values) => {
            depth_left > 0
                && values
                    .iter()
                    .all(|value| bounded_json(value, depth_left - 1, nodes_left))
        }
        Value::Object(values) => {
            depth_left > 0
                && values
                    .values()
                    .all(|value| bounded_json(value, depth_left - 1, nodes_left))
        }
        _ => true,
    }
}

fn cacheable(response: &LanguageResponse) -> bool {
    matches!(
        response.termination(),
        LanguageTermination::Completed(LanguageCompletionReason::Stop)
    ) && !response.content().iter().any(|part| {
        matches!(
            part,
            ContentPart::ToolCall(_)
                | ContentPart::ToolResult(_)
                | ContentPart::Refusal { .. }
                | ContentPart::ProviderOpaque(_)
        )
    })
}

fn ensure_active(options: &CallOptions) -> Result<(), Error> {
    if options.cancellation().is_cancelled() {
        return Err(Error::cancelled("language call cancelled"));
    }
    if options
        .deadline()
        .is_some_and(|deadline| deadline <= Instant::now())
    {
        return Err(Error::new(
            ErrorKind::Timeout,
            "language call deadline elapsed",
        ));
    }
    Ok(())
}

struct KeyBudget(usize);

impl Write for KeyBudget {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self
            .0
            .checked_sub(bytes.len())
            .ok_or_else(|| io::Error::other("cache key exceeded its byte limit"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
