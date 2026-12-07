use std::collections::BTreeMap;

use serde_json::{Map, Value};
use siumai_core::{
    Citation, ContentPart, Error, LanguageRequest, LanguageResponse, LanguageStreamDecoder,
    LanguageStreamEvent, ModelId, ProviderOptionError, ProviderScope, ResponseDiagnostics,
    StreamTerminal,
};
use siumai_protocol_openai::chat_completions::{
    ChatCompletionsDialect, ChatCompletionsStreamDecoder, decode_response,
};
use siumai_transport::{RequestHeaders, ResponseHeaders};

use crate::extension::v1::{ChatCodecPolicy, CompatibleStreamDecoder, PreparedChatCall};

use super::super::chat::{apply_raw_chat_options, decode_options, encode_options};
use super::options::{PerplexityOptions, validate_effort};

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
        annotate_response(decode_response(scope, model, body, dialect)?)
    }

    fn stream_decoder(
        &self,
        scope: ProviderScope,
        model: ModelId,
        dialect: ChatCompletionsDialect,
    ) -> CompatibleStreamDecoder {
        Box::new(SonarStreamDecoder(ChatCompletionsStreamDecoder::new(
            scope, model, dialect,
        )))
    }
}

struct SonarStreamDecoder(ChatCompletionsStreamDecoder);

impl LanguageStreamDecoder for SonarStreamDecoder {
    type ProtocolFrame = str;

    fn set_response_diagnostics(&mut self, diagnostics: ResponseDiagnostics) {
        self.0.set_response_diagnostics(diagnostics);
    }

    fn decode(&mut self, frame: &str) -> Result<Vec<LanguageStreamEvent>, Error> {
        annotate_terminal(self.0.decode(frame)?)
    }

    fn finish(&mut self) -> Result<Vec<LanguageStreamEvent>, Error> {
        annotate_terminal(self.0.finish()?)
    }

    fn terminal_seen(&self) -> bool {
        self.0.terminal_seen()
    }
}

fn annotate_terminal(
    mut events: Vec<LanguageStreamEvent>,
) -> Result<Vec<LanguageStreamEvent>, Error> {
    for event in &mut events {
        if let LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) = event {
            **response = annotate_response(response.as_ref().clone())?;
        }
    }
    Ok(events)
}

fn annotate_response(response: LanguageResponse) -> Result<LanguageResponse, Error> {
    let Some(extensions) = response.provider_metadata().get("openai") else {
        return Ok(response);
    };
    let sonar = ["citations", "search_results"]
        .into_iter()
        .filter_map(|key| {
            extensions
                .get(key)
                .filter(|value| value.is_array())
                .map(|value| (key.to_owned(), value.clone()))
        })
        .collect::<Map<_, _>>();
    if sonar.is_empty() {
        return Ok(response);
    }
    let citations = sonar.get("citations").and_then(Value::as_array);
    let results = sonar.get("search_results").and_then(Value::as_array);
    let titles = results
        .into_iter()
        .flatten()
        .filter_map(|result| Some((result.get("url")?.as_str()?, result.get("title")?.as_str()?)))
        .collect::<BTreeMap<_, _>>();
    let parts = citations
        .into_iter()
        .flatten()
        .enumerate()
        .filter_map(|(index, citation)| {
            let url = citation.as_str().filter(|url| !url.is_empty())?;
            Some(ContentPart::Citation(Citation {
                source_id: (index + 1).to_string(),
                title: titles.get(url).map(|title| (*title).to_owned()),
                url: Some(url.to_owned()),
                start: None,
                end: None,
                provider: BTreeMap::new(),
            }))
        })
        .collect::<Vec<_>>();
    let mut metadata = response.provider_metadata().clone();
    metadata.insert("perplexity".to_owned(), Value::Object(sonar));
    if parts.is_empty() {
        return Ok(response.with_provider_metadata(metadata));
    }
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
    Ok(annotated)
}
