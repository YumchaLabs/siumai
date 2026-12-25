use std::collections::{HashMap, VecDeque, hash_map::RandomState};
use std::fmt;
use std::hash::BuildHasher;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use async_trait::async_trait;
use futures::StreamExt;
use serde_json::Value;

use crate::json_budget::{BoundedWriter, encoded_size};
use crate::stream::{established_stream, replay_response_events};
use crate::{
    CallOptions, ContentPart, Error, ErrorKind, LanguageCompletionReason, LanguageModel,
    LanguageRequest, LanguageResponse, LanguageStream, LanguageStreamEvent, LanguageTermination,
    MediaData, MessagePart, StreamTerminal, ToolOutcome, Usage,
};

use super::{LanguageModelMiddleware, NextGenerate, NextStream, requires_uncached_response};

const MAX_CACHE_KEY_BYTES: usize = 64 * 1024;
const MAX_INLINE_MEDIA_BYTES: usize = 8 * 1024;
const MAX_CACHE_JSON_DEPTH: usize = 64;
const DEFAULT_MAX_ENTRY_BYTES: usize = 1024 * 1024;
const DEFAULT_MAX_TOTAL_BYTES: usize = 16 * 1024 * 1024;

// Configured-instance ordinals are unique within one process. Shared backends
// may outlive that process or serve several processes at once.
static PROCESS_CACHE_SCOPE: LazyLock<[u64; 2]> = LazyLock::new(|| {
    let state = RandomState::new();
    [state.hash_one(0_u8), state.hash_one(1_u8)]
});

/// Storage for replayable language responses. Middleware supplies namespaced
/// digest keys. Responses may contain private application data.
pub trait ResponseCache: Send + Sync {
    /// Look up a cached language response by its digest key.
    fn get(&self, key: &str) -> Option<LanguageResponse>;
    /// Store a language response under the given digest key.
    fn insert(&self, key: String, response: LanguageResponse);

    /// Maximum key bytes plus encoded response bytes accepted from middleware.
    fn max_entry_bytes(&self) -> usize {
        DEFAULT_MAX_ENTRY_BYTES
    }
}

struct CachedResponse {
    response: Arc<LanguageResponse>,
    bytes: usize,
}

#[derive(Default)]
struct Entries {
    responses: HashMap<Arc<str>, CachedResponse>,
    insertion_order: VecDeque<Arc<str>>,
    retained_bytes: usize,
}

/// An in-memory response cache with FIFO eviction and byte budgets measured
/// as key bytes plus JSON-encoded response bytes. The default budgets are
/// 1 MiB per entry and 16 MiB total. Replacements keep their queue position.
pub struct InMemoryResponseCache {
    max_entries: usize,
    max_entry_bytes: usize,
    max_total_bytes: usize,
    entries: Mutex<Entries>,
}

impl InMemoryResponseCache {
    /// Create a cache with room for at least one entry.
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            entries: Mutex::default(),
        }
    }

    /// Set the total encoded byte budget and evict oldest entries as needed.
    pub fn with_max_total_bytes(mut self, maximum: usize) -> Self {
        self.max_total_bytes = maximum;
        let mut entries = self.entries();
        while entries.retained_bytes > maximum {
            entries.evict_oldest();
        }
        drop(entries);
        self
    }

    /// Set the maximum encoded size of one entry, including its key.
    pub fn with_max_entry_bytes(mut self, maximum: usize) -> Self {
        self.max_entry_bytes = maximum;
        let mut entries = self.entries();
        entries.responses.retain(|_, entry| entry.bytes <= maximum);
        let Entries {
            responses,
            insertion_order,
            retained_bytes,
        } = &mut *entries;
        insertion_order.retain(|key| responses.contains_key(key));
        *retained_bytes = responses.values().map(|entry| entry.bytes).sum();
        drop(entries);
        self
    }

    /// Return the number of cached responses currently retained.
    pub fn len(&self) -> usize {
        self.entries().responses.len()
    }

    /// Return `true` when the cache contains no entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Remove all cached entries and reset retained byte accounting.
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
            .field("max_entry_bytes", &self.max_entry_bytes)
            .field("max_total_bytes", &self.max_total_bytes)
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

impl ResponseCache for InMemoryResponseCache {
    fn get(&self, key: &str) -> Option<LanguageResponse> {
        let response = Arc::clone(&self.entries().responses.get(key)?.response);
        Some(response.as_ref().clone())
    }

    fn insert(&self, key: String, response: LanguageResponse) {
        let Some(bytes) = response_entry_size(&key, &response, self.max_entry_bytes()) else {
            return;
        };
        let entry = CachedResponse {
            response: Arc::new(response),
            bytes,
        };
        let mut entries = self.entries();
        let existing = entries
            .responses
            .remove_entry(key.as_str())
            .map(|(key, old)| {
                entries.retained_bytes -= old.bytes;
                key
            });
        let mut keep_front = false;
        while entries.responses.len() >= self.max_entries
            || entries.retained_bytes > self.max_total_bytes - bytes
        {
            if entries
                .insertion_order
                .front()
                .is_some_and(|oldest| oldest.as_ref() == key)
            {
                // Make room by evicting other entries while keeping a replacement's position.
                entries.insertion_order.pop_front();
                keep_front = true;
            } else {
                entries.evict_oldest();
            }
        }
        let key = match existing {
            Some(existing) => {
                if keep_front {
                    entries.insertion_order.push_front(existing.clone());
                }
                existing
            }
            None => {
                let key: Arc<str> = key.into();
                entries.insertion_order.push_back(key.clone());
                key
            }
        };
        entries.retained_bytes += bytes;
        entries.responses.insert(key, entry);
    }

    fn max_entry_bytes(&self) -> usize {
        self.max_entry_bytes.min(self.max_total_bytes)
    }
}

impl Entries {
    fn evict_oldest(&mut self) {
        if let Some(oldest) = self.insertion_order.pop_front()
            && let Some(entry) = self.responses.remove(oldest.as_ref())
        {
            self.retained_bytes -= entry.bytes;
        }
    }
}

/// Cache successful `Stop` responses and replay them across both call modes.
/// Streams are cached only when their emitted text matches the terminal text
/// and the events carry only text, usage, and the call lifecycle. Responses
/// with refusals, tools, or opaque provider state bypass storage.
///
/// Keys are SHA-256 digests of the ordered request, tool suppression flag,
/// provider scope, model, route, and configured instance. Use a dedicated
/// namespace for each middleware configuration that shares a cache.
///
/// Requests with `structured_output` bypass the cache by default so retries
/// after schema validation failures reach the model. Use
/// [`Self::cache_structured_output`] to opt into replaying raw responses.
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
    cache_structured_output: bool,
    namespace: Arc<str>,
    key_salt: Arc<[u8]>,
}

impl CacheMiddleware {
    /// Create a cache middleware backed by the given [`ResponseCache`] implementation.
    pub fn new(cache: Arc<dyn ResponseCache>) -> Self {
        Self {
            cache,
            cache_non_deterministic: false,
            cache_structured_output: false,
            namespace: "default".into(),
            key_salt: Arc::from([]),
        }
    }

    /// Create a cache middleware backed by a new [`InMemoryResponseCache`] with `max_entries`.
    pub fn in_memory(max_entries: usize) -> Self {
        Self::new(Arc::new(InMemoryResponseCache::new(max_entries)))
    }

    /// Include a caller-chosen, non-secret namespace label in cache keys.
    pub fn with_namespace(mut self, namespace: impl Into<String>) -> Self {
        self.namespace = namespace.into().into();
        self
    }

    /// Key request digests with HMAC-SHA-256 to resist offline guessing.
    /// An empty salt selects unkeyed SHA-256.
    pub fn with_key_salt(mut self, salt: impl Into<Vec<u8>>) -> Self {
        self.key_salt = salt.into().into();
        self
    }

    /// Allow replay for requests that explicitly set a positive temperature.
    pub fn cache_non_deterministic(mut self, enabled: bool) -> Self {
        self.cache_non_deterministic = enabled;
        self
    }

    /// Allow raw response caching for requests with `structured_output`.
    ///
    /// Both generation and streaming bypass the cache by default so retries
    /// after schema validation failures reach the model. Enabling this stores
    /// eligible responses before validation and can replay malformed JSON.
    /// Schema depth and cache key size limits still apply.
    pub fn cache_structured_output(mut self, enabled: bool) -> Self {
        self.cache_structured_output = enabled;
        self
    }

    fn key(
        &self,
        model: &dyn LanguageModel,
        request: &LanguageRequest,
        options: &CallOptions,
    ) -> Option<String> {
        let mut json_nodes_left = MAX_CACHE_KEY_BYTES;
        if options.has_provider_options()
            || !options.headers().is_empty()
            || (!self.cache_structured_output && request.structured_output.is_some())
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
                    || tool.input_examples().iter().any(|example| {
                        !bounded_json(example, MAX_CACHE_JSON_DEPTH, &mut json_nodes_left)
                    })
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

        let descriptor = model.descriptor();
        let value = (
            "siumai.language.v1",
            &*PROCESS_CACHE_SCOPE,
            &self.namespace,
            descriptor.scope(),
            descriptor.model(),
            options.selected_route(model),
            descriptor.instance_id().cache_ordinal(),
            request,
            options.tools_disabled(),
        );
        // Serialize directly to preserve schema property order and numeric types.
        let mut encoded = Vec::new();
        serde_json::to_writer(
            BoundedWriter::new(&mut encoded, MAX_CACHE_KEY_BYTES),
            &value,
        )
        .ok()?;
        request.validate().ok()?;
        let digest = key_digest(&self.key_salt, &encoded);
        Some(format!(
            "siumai:v1:{}:{}",
            self.namespace,
            hex_digest(digest)
        ))
    }
}

impl fmt::Debug for CacheMiddleware {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CacheMiddleware")
            .field("cache_non_deterministic", &self.cache_non_deterministic)
            .field("cache_structured_output", &self.cache_structured_output)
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
    ) -> Result<LanguageResponse, Error> {
        if next.force_uncached || requires_uncached_response(next.model, next.rest) {
            return next.run(request, options).await;
        }
        let options = options.resolve_deadline().map_err(Error::from)?;
        ensure_active(&options)?;
        let Some(key) = self.key(next.model, &request, &options) else {
            return next.run(request, options).await;
        };
        if let Some(response) = self.cache.get(&key).filter(cacheable) {
            ensure_active(&options)?;
            return Ok(response);
        }

        let response = next.run(request, options.clone()).await?;
        if ensure_active(&options).is_ok() {
            store_response(self.cache.as_ref(), key, &response, None);
        }
        Ok(response)
    }

    async fn wrap_stream<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextStream<'a>,
    ) -> Result<LanguageStream, Error> {
        if next.force_uncached || requires_uncached_response(next.model, next.rest) {
            return next.run(request, options).await;
        }
        let options = options.resolve_deadline().map_err(Error::from)?;
        ensure_active(&options)?;
        let Some(key) = self.key(next.model, &request, &options) else {
            return next.run(request, options).await;
        };
        if let Some(response) = self.cache.get(&key).filter(cacheable) {
            ensure_active(&options)?;
            let executed_descriptor = response.executed_descriptor().cloned();
            let executed_route = response.executed_route().cloned();
            return Ok(
                established_stream(options.cancellation().clone(), move |_| {
                    replay_response_events(response, None, false).map(move |event| {
                        ensure_active(&options)?;
                        event
                    })
                })
                .inherit_execution_identity(executed_descriptor, executed_route),
            );
        }

        let upstream = next.run(request, options.clone()).await?;
        let cache = Arc::clone(&self.cache);
        let max_text_bytes = cache.max_entry_bytes().saturating_sub(key.len());
        let mut observation = Some((key, String::new(), None));
        Ok(upstream.map_events(move |event| {
            let Some((_, text, usage)) = observation.as_mut() else {
                return event;
            };
            match &event {
                LanguageStreamEvent::TextDelta { delta, .. }
                    if delta.len() <= max_text_bytes.saturating_sub(text.len()) =>
                {
                    text.push_str(delta)
                }
                LanguageStreamEvent::Usage(update) => {
                    update.merge_token_counts(usage.get_or_insert_with(Usage::default));
                }
                LanguageStreamEvent::Started { .. }
                | LanguageStreamEvent::TextStart { .. }
                | LanguageStreamEvent::TextEnd { .. } => {}
                LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })
                    if text_matches(response, text) && ensure_active(&options).is_ok() =>
                {
                    if let Some((key, _, usage)) = observation.take() {
                        store_response(cache.as_ref(), key, response, usage.as_ref());
                    }
                }
                _ => observation = None,
            }
            event
        }))
    }
}

fn text_matches(response: &LanguageResponse, observed: &str) -> bool {
    response.text_parts().try_fold(observed, str::strip_prefix) == Some("")
}

fn response_entry_size(key: &str, response: &LanguageResponse, maximum: usize) -> Option<usize> {
    let available = maximum.checked_sub(key.len())?;
    Some(key.len() + encoded_size(response, available)?)
}

fn store_response(
    cache: &dyn ResponseCache,
    key: String,
    response: &LanguageResponse,
    observed_usage: Option<&Usage>,
) {
    let maximum = cache.max_entry_bytes();
    if !cacheable(response) || response_entry_size(&key, response, maximum).is_none() {
        return;
    }
    let mut cached = response.clone();
    if let Some(usage) = observed_usage {
        cached.usage_mut().reconcile_token_snapshot(usage);
        if response_entry_size(&key, &cached, maximum).is_none() {
            return;
        }
    }
    cache.insert(key, cached);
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
            ToolOutcome::Parts { parts } => parts.iter().all(|part| match part {
                crate::ToolResultPart::Text { .. } => true,
                crate::ToolResultPart::Media(media) => match &media.data {
                    MediaData::Url(_) => false,
                    MediaData::Bytes(bytes) => bytes.len() <= MAX_INLINE_MEDIA_BYTES,
                },
                crate::ToolResultPart::Json { value } => {
                    bounded_json(value, MAX_CACHE_JSON_DEPTH, json_nodes_left)
                }
            }),
            ToolOutcome::Denied { .. }
            | ToolOutcome::ExecutionFailed { details: None, .. }
            | ToolOutcome::Cancelled { .. } => true,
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

fn key_digest(salt: &[u8], encoded: &[u8]) -> [u8; 32] {
    if salt.is_empty() {
        return sha256(&[encoded]);
    }
    // RFC 2104 HMAC with the SHA-256 block size.
    let mut key = [0_u8; 64];
    if salt.len() > key.len() {
        key[..32].copy_from_slice(&sha256(&[salt]));
    } else {
        key[..salt.len()].copy_from_slice(salt);
    }
    let inner = sha256(&[&key.map(|byte| byte ^ 0x36), encoded]);
    sha256(&[&key.map(|byte| byte ^ 0x5c), &inner])
}

fn hex_digest(digest: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(64);
    for byte in digest {
        encoded.push(char::from(HEX[usize::from(byte >> 4)]));
        encoded.push(char::from(HEX[usize::from(byte & 0xf)]));
    }
    encoded
}

// FIPS 180-4 SHA-256. Hash separate byte slices as a single, uninterrupted message.
fn sha256(parts: &[&[u8]]) -> [u8; 32] {
    let mut state = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut length = 0_u64;
    let mut block = [0_u8; 64];
    let mut filled = 0;
    for &part in parts {
        length = length.wrapping_add(part.len() as u64);
        let mut input = part;
        if filled != 0 {
            let taken = input.len().min(64 - filled);
            block[filled..filled + taken].copy_from_slice(&input[..taken]);
            filled += taken;
            input = &input[taken..];
            if filled != 64 {
                continue;
            }
            compress_sha256(&mut state, &block);
        }
        let (blocks, tail) = input.as_chunks::<64>();
        for block in blocks {
            compress_sha256(&mut state, block);
        }
        block[..tail.len()].copy_from_slice(tail);
        filled = tail.len();
    }

    block[filled..].fill(0);
    block[filled] = 0x80;
    if filled >= 56 {
        compress_sha256(&mut state, &block);
        block.fill(0);
    }
    block[56..].copy_from_slice(&length.wrapping_mul(8).to_be_bytes());
    compress_sha256(&mut state, &block);

    let mut digest = [0; 32];
    for (word, output) in state.iter().zip(digest.as_chunks_mut::<4>().0) {
        *output = word.to_be_bytes();
    }
    digest
}

fn compress_sha256(state: &mut [u32; 8], block: &[u8; 64]) {
    const ROUND: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut words = [0_u32; 64];
    for (word, bytes) in words.iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32::from_be_bytes(*bytes);
    }
    for index in 16..64 {
        let lower = words[index - 15];
        let upper = words[index - 2];
        let sigma0 = lower.rotate_right(7) ^ lower.rotate_right(18) ^ (lower >> 3);
        let sigma1 = upper.rotate_right(17) ^ upper.rotate_right(19) ^ (upper >> 10);
        words[index] = words[index - 16]
            .wrapping_add(sigma0)
            .wrapping_add(words[index - 7])
            .wrapping_add(sigma1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for (word, constant) in words.into_iter().zip(ROUND) {
        let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let choose = (e & f) ^ (!e & g);
        let first = h
            .wrapping_add(sum1)
            .wrapping_add(choose)
            .wrapping_add(constant)
            .wrapping_add(word);
        let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let majority = (a & b) ^ (a & c) ^ (b & c);
        let second = sum0.wrapping_add(majority);
        [a, b, c, d, e, f, g, h] = [
            first.wrapping_add(second),
            a,
            b,
            c,
            d.wrapping_add(first),
            e,
            f,
            g,
        ];
    }
    for (hash, word) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *hash = hash.wrapping_add(word);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_standard_vectors_and_split_blocks() {
        let long_message = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        for (message, expected) in [
            (
                b"".as_slice(),
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                b"abc".as_slice(),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                long_message.as_slice(),
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                [b'a'; 128].as_slice(),
                "6836cf13bac400e9105071cd6af47084dfacad4e5e302c94bfed24e013afb73e",
            ),
        ] {
            let (first, second) = message.split_at(message.len() / 3);
            assert_eq!(hex_digest(sha256(&[message])), expected);
            assert_eq!(hex_digest(sha256(&[first, second])), expected);
        }
    }

    #[test]
    fn hmac_sha256_matches_rfc_4231_vectors() {
        assert_eq!(
            hex_digest(key_digest(&[0x0b; 20], b"Hi There")),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        assert_eq!(
            hex_digest(key_digest(
                &[0xaa; 131],
                b"Test Using Larger Than Block-Size Key - Hash Key First"
            )),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn cache_key_bypasses_custom_headers_and_url_media_tool_parts() {
        struct DummyModel(crate::ModelDescriptor);

        impl crate::Model for DummyModel {
            fn descriptor(&self) -> &crate::ModelDescriptor {
                &self.0
            }
        }

        #[async_trait]
        impl LanguageModel for DummyModel {
            async fn generate(
                &self,
                _request: LanguageRequest,
                _options: CallOptions,
            ) -> Result<LanguageResponse, Error> {
                unreachable!()
            }

            async fn stream(
                &self,
                _request: LanguageRequest,
                _options: CallOptions,
            ) -> Result<LanguageStream, Error> {
                unreachable!()
            }
        }

        let model = DummyModel(crate::ModelDescriptor::from_scope(
            crate::ProviderScope::new(crate::ProviderId::new("openai").unwrap())
                .with_platform(crate::PlatformId::new("openai-api").unwrap())
                .with_protocol(crate::ProtocolId::new("openai").unwrap())
                .with_api_mode(crate::ApiModeId::new("chat-completions").unwrap()),
            crate::ModelId::new("gpt-5.4").unwrap(),
            crate::ModelFamily::Language,
            crate::ProviderInstanceId::new(),
        ));
        let middleware = CacheMiddleware::new(Arc::new(InMemoryResponseCache::new(8)));
        let request = LanguageRequest::new(vec![crate::Message::user("hello")]);
        let with_header = CallOptions::default()
            .with_header("x-tenant-id", "tenant-a")
            .unwrap();
        assert!(middleware.key(&model, &request, &with_header).is_none());
        assert!(
            middleware
                .key(&model, &request, &CallOptions::default())
                .is_some()
        );

        let url_part_request = LanguageRequest::new(vec![crate::Message::new(
            crate::MessageRole::Tool,
            [crate::ContentPart::ToolResult(crate::ToolResult {
                call_id: "call-1".to_owned(),
                name: "fetch".to_owned(),
                outcome: crate::ToolOutcome::Parts {
                    parts: vec![crate::ToolResultPart::media(crate::MediaPart::url(
                        "image/png",
                        "https://example.com/private.png",
                    ))],
                },
            })],
        )]);
        assert!(
            middleware
                .key(&model, &url_part_request, &CallOptions::default())
                .is_none()
        );
    }
}
