use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};
use siumai_core::{
    Citation, ContentPart, Error, ErrorKind, LanguageRequest, LanguageResponse,
    LanguageStreamDecoder, LanguageStreamEvent, ModelId, ProviderOptionError, ProviderScope,
    ResponseDiagnostics, StreamTerminal,
};
use siumai_protocol_openai::chat_completions::{
    ChatCompletionsDialect, ChatCompletionsStreamDecoder, decode_response,
};
use siumai_transport::{RequestHeaders, ResponseHeaders};
use url::Url;

use crate::extension::v1::{ChatCodecPolicy, CompatibleStreamDecoder, PreparedChatCall};

use super::super::chat::{apply_raw_chat_options, decode_options, encode_options};
use super::options::{PerplexityOptions, validate_effort};

pub(super) const MAX_CITATIONS: usize = 128;
pub(super) const MAX_CITATION_URL_BYTES: usize = 2048;
pub(super) const MAX_CITATION_TITLE_BYTES: usize = 4096;
pub(super) const MAX_CITATION_BYTES: usize = 128 * 1024;

pub(super) struct PerplexityChatCodec;

impl ChatCodecPolicy for PerplexityChatCodec {
    fn name(&self) -> &'static str {
        "perplexity"
    }

    fn prepare(
        &self,
        _model: &ModelId,
        request: LanguageRequest,
        dialect: ChatCompletionsDialect,
        extra: BTreeMap<String, Value>,
    ) -> Result<PreparedChatCall, Error> {
        let options = decode_options::<PerplexityOptions>(extra)?;
        validate_effort(options.reasoning_effort.or(request.generation.reasoning)).map_err(
            |source| {
                Error::invalid_input("Perplexity reasoning effort is invalid").with_source(source)
            },
        )?;
        Ok(PreparedChatCall {
            request,
            dialect: dialect.with_stream_usage(false),
            extra: encode_options(&options)?,
            headers: RequestHeaders::new(),
            prompt_cache_resolver: None,
            warnings: Vec::new(),
        })
    }

    fn apply_raw_body_overlay(
        &self,
        body: &mut Value,
        raw: Option<&Map<String, Value>>,
    ) -> Result<(), ProviderOptionError> {
        apply_raw_chat_options(body, raw)
    }

    fn decode_response(
        &self,
        scope: &ProviderScope,
        model: &ModelId,
        _headers: &ResponseHeaders,
        body: &[u8],
        dialect: &ChatCompletionsDialect,
    ) -> Result<LanguageResponse, Error> {
        let response = decode_response(scope, model, body, dialect)?;
        Ok(annotate_response(&response)?.unwrap_or(response))
    }

    fn stream_decoder(
        &self,
        scope: ProviderScope,
        model: ModelId,
        dialect: ChatCompletionsDialect,
    ) -> CompatibleStreamDecoder {
        Box::new(SonarStreamDecoder::new(ChatCompletionsStreamDecoder::new(
            scope, model, dialect,
        )))
    }
}

struct SonarStreamDecoder {
    inner: ChatCompletionsStreamDecoder,
    emitted_urls: BTreeSet<String>,
    emitted_bytes: usize,
    known_titles: BTreeMap<String, String>,
    known_titles_bytes: usize,
    collected_citations: Vec<Citation>,
}

impl SonarStreamDecoder {
    fn new(inner: ChatCompletionsStreamDecoder) -> Self {
        Self {
            inner,
            emitted_urls: BTreeSet::new(),
            emitted_bytes: 0,
            known_titles: BTreeMap::new(),
            known_titles_bytes: 0,
            collected_citations: Vec::new(),
        }
    }

    fn extract_streaming_citations(&mut self, frame: &str) -> Result<Vec<Citation>, Error> {
        let trimmed = frame.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return Ok(Vec::new());
        }
        let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
            return Ok(Vec::new());
        };
        if value.get("error").is_some_and(|error| !error.is_null())
            || value.get("type").and_then(Value::as_str) == Some("error")
        {
            return Ok(Vec::new());
        }
        if let Some(results) = value.get("search_results").and_then(Value::as_array) {
            for result in results {
                if let (Some(url), Some(title)) = (
                    result.get("url").and_then(Value::as_str),
                    result.get("title").and_then(Value::as_str),
                ) && url.len() <= MAX_CITATION_URL_BYTES
                    && title.len() <= MAX_CITATION_TITLE_BYTES
                    && !title.chars().any(char::is_control)
                    && !self.known_titles.contains_key(url)
                    && self.known_titles.len() < MAX_CITATIONS * 4
                {
                    let entry_bytes = url.len().saturating_add(title.len());
                    if self.known_titles_bytes.saturating_add(entry_bytes) <= MAX_CITATION_BYTES {
                        self.known_titles_bytes += entry_bytes;
                        self.known_titles.insert(url.to_owned(), title.to_owned());
                    }
                }
            }
        }
        let Some(urls) = value.get("citations").and_then(Value::as_array) else {
            return Ok(Vec::new());
        };
        if urls.len() > MAX_CITATIONS {
            return Err(citation_limit());
        }
        let mut emitted = Vec::new();
        for (index, raw_url) in urls.iter().enumerate() {
            let Some(url) = raw_url.as_str().filter(|url| !url.is_empty()) else {
                continue;
            };
            if self.emitted_urls.contains(url) {
                continue;
            }
            if self.emitted_urls.len() >= MAX_CITATIONS {
                return Err(citation_limit());
            }
            let title = self.known_titles.get(url).cloned();
            if url.len() > MAX_CITATION_URL_BYTES
                || title
                    .as_deref()
                    .is_some_and(|title| title.len() > MAX_CITATION_TITLE_BYTES)
            {
                return Err(citation_limit());
            }
            if !valid_citation_url(url) {
                return Err(Error::new(
                    ErrorKind::Protocol,
                    "Perplexity returned an invalid citation URL",
                ));
            }
            self.emitted_bytes = self
                .emitted_bytes
                .saturating_add(128 + url.len() + title.as_deref().map_or(0, str::len));
            if self.emitted_bytes > MAX_CITATION_BYTES {
                return Err(citation_limit());
            }
            self.emitted_urls.insert(url.to_owned());
            let citation = Citation {
                source_id: (index + 1).to_string(),
                title,
                url: Some(url.to_owned()),
                start: None,
                end: None,
                provider: BTreeMap::new(),
            };
            self.collected_citations.push(citation.clone());
            emitted.push(citation);
        }
        Ok(emitted)
    }

    fn reconcile_terminal(
        &self,
        events: Vec<LanguageStreamEvent>,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let mut events = annotate_terminal(events)?;
        if self.collected_citations.is_empty() {
            return Ok(events);
        }
        for event in &mut events {
            if let LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) = event {
                let present_urls: BTreeSet<&str> = response
                    .content()
                    .iter()
                    .filter_map(|part| match part {
                        ContentPart::Citation(citation) => citation.url.as_deref(),
                        _ => None,
                    })
                    .collect();
                let missing: Vec<ContentPart> = self
                    .collected_citations
                    .iter()
                    .filter(|citation| {
                        citation
                            .url
                            .as_deref()
                            .is_some_and(|url| !present_urls.contains(url))
                    })
                    .cloned()
                    .map(ContentPart::Citation)
                    .collect();
                if !missing.is_empty() {
                    let mut content = response.content().to_vec();
                    content.extend(missing);
                    let mut merged = LanguageResponse::new(
                        response.termination().clone(),
                        content,
                        response.usage().clone(),
                    )
                    .map_err(|source| {
                        Error::protocol_violation(
                            "Perplexity stream produced an invalid reconciled response",
                        )
                        .with_source(source)
                    })?
                    .with_provider_metadata(response.provider_metadata().clone())
                    .with_warnings(response.warnings().to_vec());
                    if let Some(id) = response.id() {
                        merged = merged.with_id(id);
                    }
                    if let Some(model) = response.model() {
                        merged = merged.with_model(model.clone());
                    }
                    **response = merged;
                }
            }
        }
        Ok(events)
    }
}

impl LanguageStreamDecoder for SonarStreamDecoder {
    type ProtocolFrame = str;

    fn set_response_diagnostics(&mut self, diagnostics: ResponseDiagnostics) {
        self.inner.set_response_diagnostics(diagnostics);
    }

    fn decode(&mut self, frame: &str) -> Result<Vec<LanguageStreamEvent>, Error> {
        let inner_events = self.inner.decode(frame)?;
        let citations = self.extract_streaming_citations(frame)?;
        let mut events = self.reconcile_terminal(inner_events)?;
        if !citations.is_empty() {
            let insert_at = events
                .iter()
                .position(|event| event.terminal().is_some())
                .unwrap_or(events.len());
            let citation_events = citations.into_iter().map(LanguageStreamEvent::Citation);
            events.splice(insert_at..insert_at, citation_events);
        }
        Ok(events)
    }

    fn finish(&mut self) -> Result<Vec<LanguageStreamEvent>, Error> {
        let inner_events = self.inner.finish()?;
        self.reconcile_terminal(inner_events)
    }

    fn terminal_seen(&self) -> bool {
        self.inner.terminal_seen()
    }
}

fn annotate_terminal(
    mut events: Vec<LanguageStreamEvent>,
) -> Result<Vec<LanguageStreamEvent>, Error> {
    for event in &mut events {
        if let LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) = event
            && let Some(annotated) = annotate_response(response)?
        {
            **response = annotated;
        }
    }
    Ok(events)
}

fn annotate_response(response: &LanguageResponse) -> Result<Option<LanguageResponse>, Error> {
    let Some(extensions) = response.provider_metadata().get("openai") else {
        return Ok(None);
    };
    let citations = extensions.get("citations").and_then(Value::as_array);
    let results = extensions.get("search_results").and_then(Value::as_array);
    if citations.is_none() && results.is_none() {
        return Ok(None);
    }
    let parts = project_citations(
        citations.map_or(&[], Vec::as_slice),
        results.map_or(&[], Vec::as_slice),
    )?;
    let sonar = ["citations", "search_results"]
        .into_iter()
        .filter_map(|key| {
            extensions
                .get(key)
                .filter(|value| value.is_array())
                .map(|value| (key.to_owned(), value.clone()))
        })
        .collect::<Map<_, _>>();
    let mut metadata = response.provider_metadata().clone();
    metadata.insert("perplexity".to_owned(), Value::Object(sonar));
    let mut content = response.content().to_vec();
    content.extend(parts);
    let mut annotated = LanguageResponse::new(
        response.termination().clone(),
        content,
        response.usage().clone(),
    )
    .map_err(|source| {
        Error::protocol_violation("Perplexity returned an invalid annotated response")
            .with_source(source)
    })?
    .with_provider_metadata(metadata)
    .with_warnings(response.warnings().to_vec());
    if let Some(id) = response.id() {
        annotated = annotated.with_id(id);
    }
    if let Some(model) = response.model() {
        annotated = annotated.with_model(model.clone());
    }
    Ok(Some(annotated))
}

fn project_citations(urls: &[Value], results: &[Value]) -> Result<Vec<ContentPart>, Error> {
    if urls.len() > MAX_CITATIONS {
        return Err(citation_limit());
    }
    if urls.is_empty() {
        return Ok(Vec::new());
    }
    let titles = results
        .iter()
        .filter_map(|result| Some((result.get("url")?.as_str()?, result.get("title")?.as_str()?)))
        .collect::<BTreeMap<_, _>>();
    let mut bytes = 0usize;
    let mut validated = Vec::new();
    for (index, url) in urls.iter().enumerate() {
        let Some(url) = url.as_str().filter(|url| !url.is_empty()) else {
            continue;
        };
        let title = titles.get(url).copied();
        if url.len() > MAX_CITATION_URL_BYTES
            || title.is_some_and(|title| title.len() > MAX_CITATION_TITLE_BYTES)
        {
            return Err(citation_limit());
        }
        if !valid_citation_url(url) {
            return Err(Error::new(
                ErrorKind::Protocol,
                "Perplexity returned an invalid citation URL",
            ));
        }
        let title = title.filter(|title| !title.chars().any(char::is_control));
        // Include the ID and fixed fields of each projected item as well as its strings.
        bytes = bytes.saturating_add(128 + url.len() + title.map_or(0, str::len));
        if bytes > MAX_CITATION_BYTES {
            return Err(citation_limit());
        }
        validated.push((index + 1, url, title));
    }
    Ok(validated
        .into_iter()
        .map(|(index, url, title)| {
            ContentPart::Citation(Citation {
                source_id: index.to_string(),
                title: title.map(str::to_owned),
                url: Some(url.to_owned()),
                start: None,
                end: None,
                provider: BTreeMap::new(),
            })
        })
        .collect())
}

pub(super) fn valid_citation_url(raw: &str) -> bool {
    let Some((_, authority_and_path)) = raw.split_once("://") else {
        return false;
    };
    let authority = authority_and_path
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    // The URL parser may normalize empty userinfo or repair missing slashes.
    if authority.is_empty()
        || authority.contains('@')
        || raw
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace() || ch == '\\')
    {
        return false;
    }
    Url::parse(raw).is_ok_and(|url| {
        matches!(url.scheme(), "http" | "https")
            && url.has_host()
            && url.username().is_empty()
            && url.password().is_none()
    })
}

pub(super) fn citation_limit() -> Error {
    Error::new(
        ErrorKind::ResponseLimit,
        "Perplexity citations exceed their count or byte limit",
    )
}
