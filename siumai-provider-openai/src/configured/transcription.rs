//! OpenAI portable final-result audio transcription model.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::sync::Arc;

use async_trait::async_trait;
use http::Method;
use http::header::{ACCEPT, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{
    CallOptions, Error, ErrorContext, ErrorKind, Model, ModelDescriptor, ModelFamily, ModelId,
    ModelOperation, ProviderOptionError, ProviderOptionSelection, ProviderOptions, ProviderScope,
    TranscriptionLimits, TranscriptionModel, TranscriptionRequest, TranscriptionResponse,
    TypedProviderOptions,
};
use siumai_protocol_openai::transcription::{
    API_MODE_ID, TARGET, TranscriptionConfig, TranscriptionExtras, TranscriptionFormField,
    TranscriptionResponseFormat, TranscriptionTimestampGranularity, decode_transcription_response,
    encode_known_speaker_fields, encode_transcription_fields_with_extras,
};
pub use siumai_protocol_openai::transcription::{
    TranscriptionChunkingStrategy as OpenAiTranscriptionChunkingStrategy,
    TranscriptionInclude as OpenAiTranscriptionInclude,
    TranscriptionSpeakerReference as OpenAiTranscriptionSpeakerReference,
};
use siumai_transport::{
    MultipartBody, MultipartPart, ReplaySafety, RequestBody, RequestHeaders, RequestPlan,
    RequestTarget,
};

use super::http_error::{request_build_error, response_error};
use super::provider::OpenAiRuntime;

pub const WHISPER_1: &str = "whisper-1";
pub const GPT_4O_MINI_TRANSCRIBE: &str = "gpt-4o-mini-transcribe";
pub const GPT_4O_MINI_TRANSCRIBE_2025_03_20: &str = "gpt-4o-mini-transcribe-2025-03-20";
pub const GPT_4O_MINI_TRANSCRIBE_2025_12_15: &str = "gpt-4o-mini-transcribe-2025-12-15";
pub const GPT_4O_TRANSCRIBE: &str = "gpt-4o-transcribe";
pub const GPT_4O_TRANSCRIBE_DIARIZE: &str = "gpt-4o-transcribe-diarize";
pub const GPT_TRANSCRIBE: &str = "gpt-transcribe";

const MAX_AUDIO_BYTES: usize = 25 * 1024 * 1024;
const MAX_LANGUAGE_BYTES: usize = 128;
const MAX_PROMPT_BYTES: usize = 16 * 1024;
const MAX_KNOWN_SPEAKERS: usize = 4;
const MAX_SPEAKER_REFERENCE_BYTES: usize = 4 * 1024 * 1024;

/// JSON response representation requested from OpenAI transcription.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum OpenAiTranscriptionResponseFormat {
    Json,
    VerboseJson,
    DiarizedJson,
}

/// Timestamp units requested in verbose transcription responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum OpenAiTranscriptionTimestampGranularity {
    Segment,
    Word,
}

/// Provider-owned controls for final-result OpenAI transcription.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiTranscriptionOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<OpenAiTranscriptionResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub timestamp_granularities: Vec<OpenAiTranscriptionTimestampGranularity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include: Option<OpenAiTranscriptionInclude>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunking_strategy: Option<OpenAiTranscriptionChunkingStrategy>,
    /// An empty list clears configured speaker references for this call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub known_speakers: Option<Vec<OpenAiTranscriptionSpeakerReference>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keywords: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub languages: Vec<String>,
}

impl std::fmt::Debug for OpenAiTranscriptionOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OpenAiTranscriptionOptions")
            .field("response_format", &self.response_format)
            .field("include", &self.include)
            .field("chunking_strategy", &self.chunking_strategy)
            .field(
                "known_speaker_count",
                &self.known_speakers.as_deref().map(<[_]>::len),
            )
            .finish_non_exhaustive()
    }
}

impl OpenAiTranscriptionOptions {
    pub const fn new() -> Self {
        Self {
            response_format: None,
            temperature: None,
            timestamp_granularities: Vec::new(),
            include: None,
            chunking_strategy: None,
            known_speakers: None,
            keywords: Vec::new(),
            languages: Vec::new(),
        }
    }

    pub const fn with_response_format(
        mut self,
        response_format: OpenAiTranscriptionResponseFormat,
    ) -> Self {
        self.response_format = Some(response_format);
        self
    }

    pub fn with_temperature(mut self, temperature: f32) -> Result<Self, ProviderOptionError> {
        self.temperature = Some(temperature);
        self.validate()?;
        Ok(self)
    }

    pub fn with_timestamp_granularities(
        mut self,
        granularities: impl IntoIterator<Item = OpenAiTranscriptionTimestampGranularity>,
    ) -> Result<Self, ProviderOptionError> {
        self.timestamp_granularities = granularities.into_iter().collect();
        self.validate()?;
        Ok(self)
    }

    pub const fn with_include(mut self, include: OpenAiTranscriptionInclude) -> Self {
        self.include = Some(include);
        self
    }

    pub fn with_chunking_strategy(
        mut self,
        strategy: OpenAiTranscriptionChunkingStrategy,
    ) -> Result<Self, ProviderOptionError> {
        self.chunking_strategy = Some(strategy);
        self.validate()?;
        Ok(self)
    }

    /// Supply up to four speaker labels with base64 data URLs for 2–10 second clips.
    /// Pass an empty iterator to clear provider defaults.
    /// OpenAI checks the duration and media contents when it decodes the clips.
    /// Set large references via [`super::OpenAiProviderBuilder::with_transcription_defaults`]
    /// when their encoded size exceeds the per-entry `CallOptions` limit.
    pub fn with_known_speakers(
        mut self,
        speakers: impl IntoIterator<Item = OpenAiTranscriptionSpeakerReference>,
    ) -> Result<Self, ProviderOptionError> {
        self.known_speakers = Some(speakers.into_iter().take(MAX_KNOWN_SPEAKERS + 1).collect());
        self.validate()?;
        Ok(self)
    }

    /// Supply keyword hints for GPT-Transcribe.
    pub fn with_keywords(mut self, keywords: Vec<String>) -> Result<Self, ProviderOptionError> {
        self.keywords = keywords;
        self.validate()?;
        Ok(self)
    }

    /// Supply the expected languages as two-letter ISO 639-1 codes for GPT-Transcribe.
    pub fn with_languages(mut self, languages: Vec<String>) -> Result<Self, ProviderOptionError> {
        self.languages = languages;
        self.validate()?;
        Ok(self)
    }
}

impl TypedProviderOptions for OpenAiTranscriptionOptions {
    const NAMESPACE: &'static str = "openai";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Transcription;
    const API_MODE: Option<&'static str> = Some(API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self.include.is_some()
            && self
                .response_format
                .is_some_and(|format| format != OpenAiTranscriptionResponseFormat::Json)
        {
            return Err(rejected(
                "include",
                "logprobs requires response_format=json",
            ));
        }
        if let Some(OpenAiTranscriptionChunkingStrategy::ServerVad {
            threshold: Some(threshold),
            ..
        }) = self.chunking_strategy
            && !(0.0..=1.0).contains(&threshold)
        {
            return Err(rejected(
                "chunking_strategy.threshold",
                "must be finite and between 0 and 1",
            ));
        }
        let speakers = self.known_speakers.as_deref().unwrap_or_default();
        if speakers.len() > MAX_KNOWN_SPEAKERS {
            return Err(rejected(
                "known_speakers",
                "at most four known speakers are supported",
            ));
        }
        let mut names = BTreeSet::new();
        for speaker in speakers {
            if !valid_hint(&speaker.name, 128) || !names.insert(speaker.name.as_str()) {
                return Err(rejected(
                    "known_speaker_names",
                    "speaker names must be short, non-empty, and unique",
                ));
            }
            if !valid_speaker_reference(&speaker.audio_data_url) {
                return Err(rejected(
                    "known_speaker_references",
                    "each reference must be a bounded base64 data URL in a supported input format",
                ));
            }
        }
        if self
            .keywords
            .iter()
            .any(|keyword| !valid_hint(keyword, MAX_PROMPT_BYTES) || keyword.contains(['<', '>']))
            || self.keywords.iter().map(String::len).sum::<usize>() > MAX_PROMPT_BYTES
        {
            return Err(rejected(
                "keywords",
                "keyword hints must be non-empty, contain no angle brackets or control characters, and total at most 16 KiB",
            ));
        }
        if self.languages.len() > 26 * 26
            || self
                .languages
                .iter()
                .any(|language| !is_iso_639_1(language))
        {
            return Err(rejected(
                "languages",
                "language hints must use two-letter ISO 639-1 codes",
            ));
        }
        if self
            .temperature
            .is_some_and(|value| !value.is_finite() || !(0.0..=1.0).contains(&value))
        {
            return Err(rejected(
                "temperature",
                "must be finite and between 0 and 1",
            ));
        }
        if self.timestamp_granularities.len() > 2
            || self
                .timestamp_granularities
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .len()
                != self.timestamp_granularities.len()
        {
            return Err(rejected(
                "timestamp_granularities",
                "must contain unique segment and/or word values",
            ));
        }
        if !self.timestamp_granularities.is_empty()
            && self.response_format != Some(OpenAiTranscriptionResponseFormat::VerboseJson)
        {
            return Err(rejected(
                "timestamp_granularities",
                "requires response_format=verbose_json",
            ));
        }
        Ok(())
    }
}

/// Validated defaults with shared multipart payloads for large reference clips.
pub(crate) struct TranscriptionDefaults {
    options: OpenAiTranscriptionOptions,
    speaker_parts: Vec<MultipartPart>,
}

impl TranscriptionDefaults {
    pub(crate) fn new(mut options: OpenAiTranscriptionOptions) -> Result<Self, Error> {
        let speakers = options.known_speakers.take().unwrap_or_default();
        let speaker_parts = encode_known_speaker_fields(&speakers)
            .map(multipart_field)
            .collect::<Result<_, _>>()?;
        Ok(Self {
            options,
            speaker_parts,
        })
    }
}

/// Lightweight OpenAI final-result transcription handle.
#[derive(Clone)]
pub struct OpenAiTranscriptionModel {
    runtime: Arc<OpenAiRuntime>,
    descriptor: ModelDescriptor,
    defaults: Arc<TranscriptionDefaults>,
}

impl OpenAiTranscriptionModel {
    pub(crate) fn new(
        runtime: Arc<OpenAiRuntime>,
        scope: Arc<ProviderScope>,
        model: ModelId,
        defaults: Arc<TranscriptionDefaults>,
    ) -> Self {
        let instance_id = runtime.instance_id.clone();
        Self {
            runtime,
            descriptor: ModelDescriptor::from_scope(
                scope,
                model,
                ModelFamily::Transcription,
                instance_id,
            ),
            defaults,
        }
    }

    fn options(&self, call: &CallOptions) -> Result<Cow<'_, OpenAiTranscriptionOptions>, Error> {
        let selection = call.provider_options_for(self).map_err(option_error)?;
        merge_options(&self.defaults.options, &selection).map_err(option_error)
    }

    fn plan(
        &self,
        request: &TranscriptionRequest,
        options: &OpenAiTranscriptionOptions,
    ) -> Result<RequestPlan, Error> {
        validate_portable_fields(request)?;
        if request.language().is_some() && !options.languages.is_empty() {
            return Err(Error::invalid_input(
                "portable language conflicts with OpenAI languages",
            ));
        }
        if self.model_id().as_str() == GPT_TRANSCRIBE
            && request
                .language()
                .is_some_and(|language| !is_iso_639_1(language))
        {
            return Err(Error::invalid_input(
                "OpenAI transcription language must be an ISO 639-1 code",
            ));
        }
        let speakers = options.known_speakers.as_deref();
        let has_known_speakers = speakers.map_or_else(
            || !self.defaults.speaker_parts.is_empty(),
            |speakers| !speakers.is_empty(),
        );
        validate_known_model_request(
            self.descriptor.scope(),
            self.model_id(),
            request,
            options,
            has_known_speakers,
        )?;
        let content_type = HeaderValue::from_str(request.media_type()).map_err(|source| {
            Error::new(
                ErrorKind::InvalidInput,
                "OpenAI transcription media type cannot be encoded",
            )
            .with_source(source)
        })?;
        let mut parts = vec![
            MultipartPart::file(
                "file",
                audio_file_name(request.media_type())?,
                content_type,
                request.audio().clone(),
            )
            .map_err(request_plan_error)?,
        ];
        let config = TranscriptionConfig {
            response_format: options
                .response_format
                .map(protocol_response_format)
                .unwrap_or_default(),
            temperature: options.temperature,
            timestamp_granularities: options
                .timestamp_granularities
                .iter()
                .copied()
                .map(protocol_timestamp_granularity)
                .collect(),
        };
        let extras = TranscriptionExtras {
            include: options.include.as_slice(),
            chunking_strategy: options.chunking_strategy,
            known_speakers: speakers.unwrap_or_default(),
            keywords: &options.keywords,
            languages: &options.languages,
        };
        for field in
            encode_transcription_fields_with_extras(request, self.model_id(), &config, extras)?
        {
            parts.push(multipart_field(field)?);
        }
        if speakers.is_none() {
            parts.extend(self.defaults.speaker_parts.iter().cloned());
        }
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
            .map_err(request_plan_error)?;
        RequestPlan::new(
            Method::POST,
            RequestTarget::new(TARGET).map_err(request_plan_error)?,
        )
        .with_headers(headers)
        .with_body(RequestBody::multipart(MultipartBody::new(parts)))
        .with_replay_safety(ReplaySafety::Never)
        .map_err(request_plan_error)
    }

    fn contextualize(&self, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: Some(ModelOperation::Transcribe),
            provider: Some(self.provider_id().clone()),
            route: None,
            model: Some(self.model_id().clone()),
        })
    }
}

impl std::fmt::Debug for OpenAiTranscriptionModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OpenAiTranscriptionModel")
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl Model for OpenAiTranscriptionModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl TranscriptionModel for OpenAiTranscriptionModel {
    fn limits(&self) -> TranscriptionLimits {
        TranscriptionLimits {
            max_audio_bytes: Some(
                MAX_AUDIO_BYTES.min(self.runtime.transport.limits().max_request_bytes),
            ),
            max_duration_seconds: None,
        }
    }

    async fn transcribe(
        &self,
        request: TranscriptionRequest,
        call: CallOptions,
    ) -> Result<TranscriptionResponse, Error> {
        let call = call
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(error))?;
        self.limits()
            .validate(&request)
            .map_err(|error| self.contextualize(error))?;
        let options = self
            .options(&call)
            .map_err(|error| self.contextualize(error))?;
        let plan = self
            .plan(&request, &options)
            .map_err(|error| self.contextualize(error))?;
        let response = self
            .runtime
            .transport
            .execute(plan, call)
            .await
            .map_err(|error| self.contextualize(error))?;
        if !response.status().is_success() {
            return Err(self.contextualize(response_error(
                "OpenAI rejected the transcription request",
                response,
            )));
        }
        let (_, headers, body) = response.into_parts();
        let mut decoded = decode_transcription_response(&body, self.model_id())
            .map_err(|error| self.contextualize(error))?;
        decoded.metadata.request_id = response_request_id(&headers);
        Ok(decoded)
    }
}

fn merge_options<'a>(
    defaults: &'a OpenAiTranscriptionOptions,
    selection: &ProviderOptionSelection<'_>,
) -> Result<Cow<'a, OpenAiTranscriptionOptions>, ProviderOptionError> {
    if selection.raw_override().is_some() {
        return Err(rejected(
            "$",
            "OpenAI transcription only accepts typed provider options",
        ));
    }
    if selection.typed().len() == 0 {
        return Ok(Cow::Borrowed(defaults));
    }
    let mut merged = defaults.clone();
    for options in selection.typed() {
        let layer = decode_options(options)?;
        layer.validate()?;
        merged.response_format = layer.response_format.or(merged.response_format);
        merged.temperature = layer.temperature.or(merged.temperature);
        merged.include = layer.include.or(merged.include);
        merged.chunking_strategy = layer.chunking_strategy.or(merged.chunking_strategy);
        merged.known_speakers = layer.known_speakers.or(merged.known_speakers);
        if !layer.timestamp_granularities.is_empty() {
            merged.timestamp_granularities = layer.timestamp_granularities;
        }
        if !layer.keywords.is_empty() {
            merged.keywords = layer.keywords;
        }
        if !layer.languages.is_empty() {
            merged.languages = layer.languages;
        }
    }
    merged.validate()?;
    Ok(Cow::Owned(merged))
}

fn decode_options(
    options: &ProviderOptions,
) -> Result<OpenAiTranscriptionOptions, ProviderOptionError> {
    serde_json::from_value(Value::Object(options.value().clone())).map_err(|_| {
        ProviderOptionError::Rejected {
            path: "openai".to_string(),
            reason: "options do not match the OpenAI transcription schema".to_string(),
        }
    })
}

fn validate_portable_fields(request: &TranscriptionRequest) -> Result<(), Error> {
    if let Some(language) = request.language()
        && (language.len() > MAX_LANGUAGE_BYTES || language.chars().any(char::is_control))
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "OpenAI transcription language is invalid",
        ));
    }
    if let Some(prompt) = request.prompt()
        && prompt.len() > MAX_PROMPT_BYTES
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "OpenAI transcription prompt exceeds the portable adapter limit",
        ));
    }
    Ok(())
}

fn validate_known_model_request(
    scope: &ProviderScope,
    model: &ModelId,
    request: &TranscriptionRequest,
    options: &OpenAiTranscriptionOptions,
    has_known_speakers: bool,
) -> Result<(), Error> {
    if scope.platform().map(|value| value.as_str()) != Some("openai-api") {
        return Ok(());
    }
    let id = model.as_str();
    let gpt_4o = matches!(
        id,
        GPT_4O_TRANSCRIBE
            | GPT_4O_MINI_TRANSCRIBE
            | GPT_4O_MINI_TRANSCRIBE_2025_03_20
            | GPT_4O_MINI_TRANSCRIBE_2025_12_15
    );
    if (gpt_4o || matches!(id, GPT_TRANSCRIBE | GPT_4O_TRANSCRIBE_DIARIZE | WHISPER_1))
        && id != GPT_4O_TRANSCRIBE_DIARIZE
        && has_known_speakers
    {
        return Err(invalid_known_model_request(
            "known speaker references require diarized transcription",
        ));
    }
    if (gpt_4o || matches!(id, GPT_4O_TRANSCRIBE_DIARIZE | WHISPER_1))
        && (!options.keywords.is_empty() || !options.languages.is_empty())
    {
        return Err(invalid_known_model_request(
            "keyword and language lists require gpt-transcribe",
        ));
    }
    if options.include.is_some()
        && matches!(
            id,
            GPT_TRANSCRIBE
                | GPT_4O_TRANSCRIBE_DIARIZE
                | WHISPER_1
                | GPT_4O_MINI_TRANSCRIBE_2025_03_20
        )
    {
        return Err(invalid_known_model_request(
            "the selected OpenAI model does not return transcription logprobs",
        ));
    }
    match model.as_str() {
        GPT_4O_MINI_TRANSCRIBE
        | GPT_4O_MINI_TRANSCRIBE_2025_03_20
        | GPT_4O_MINI_TRANSCRIBE_2025_12_15
        | GPT_4O_TRANSCRIBE => {
            if options
                .response_format
                .is_some_and(|format| format != OpenAiTranscriptionResponseFormat::Json)
            {
                return Err(invalid_known_model_request(
                    "OpenAI GPT-4o transcription models support only JSON response format",
                ));
            }
        }
        GPT_4O_TRANSCRIBE_DIARIZE => {
            if request.prompt().is_some() {
                return Err(invalid_known_model_request(
                    "OpenAI diarized transcription does not support prompt",
                ));
            }
            if !options.timestamp_granularities.is_empty() {
                return Err(invalid_known_model_request(
                    "OpenAI diarized transcription does not support timestamp granularities",
                ));
            }
            if options.response_format == Some(OpenAiTranscriptionResponseFormat::VerboseJson) {
                return Err(invalid_known_model_request(
                    "OpenAI diarized transcription does not support verbose_json",
                ));
            }
        }
        WHISPER_1
            if options.response_format == Some(OpenAiTranscriptionResponseFormat::DiarizedJson) =>
        {
            return Err(invalid_known_model_request(
                "OpenAI whisper-1 does not support diarized_json",
            ));
        }
        _ => {}
    }
    Ok(())
}

// ISO 639-1 alpha-2 assignments, https://iso639-3.sil.org/code_tables/639/data.
fn is_iso_639_1(language: &str) -> bool {
    const CODES: &str = "aa ab ae af ak am an ar as av ay az ba be bg bh bi bm bn bo br bs \
        ca ce ch co cr cs cu cv cy da de dv dz ee el en eo es et eu fa ff fi fj fo fr fy \
        ga gd gl gn gu gv ha he hi ho hr ht hu hy hz ia id ie ig ii ik io is it iu ja jv \
        ka kg ki kj kk kl km kn ko kr ks ku kv kw ky la lb lg li ln lo lt lu lv mg mh mi \
        mk ml mn mr ms mt my na nb nd ne ng nl nn no nr nv ny oc oj om or os pa pi pl ps \
        pt qu rm rn ro ru rw sa sc sd se sg si sk sl sm sn so sq sr ss st su sv sw ta te \
        tg th ti tk tl tn to tr ts tt tw ty ug uk ur uz ve vi vo wa wo xh yi yo za zh zu";
    language.len() == 2 && CODES.split_ascii_whitespace().any(|code| code == language)
}

fn multipart_field(field: TranscriptionFormField) -> Result<MultipartPart, Error> {
    let (name, value) = field.into_parts();
    MultipartPart::field(name, value.into_bytes()).map_err(request_plan_error)
}

fn valid_hint(value: &str, maximum_bytes: usize) -> bool {
    !value.trim().is_empty() && value.len() <= maximum_bytes && !value.chars().any(char::is_control)
}

fn valid_speaker_reference(value: &str) -> bool {
    if value.len() > MAX_SPEAKER_REFERENCE_BYTES {
        return false;
    }
    let Some((media_type, data)) = value
        .strip_prefix("data:")
        .and_then(|value| value.split_once(";base64,"))
    else {
        return false;
    };
    let encoded = data.trim_end_matches('=');
    audio_file_name(media_type).is_ok()
        && !encoded.is_empty()
        && data.len().is_multiple_of(4)
        && data.len() - encoded.len() <= 2
        && encoded
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/'))
}

fn invalid_known_model_request(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

fn audio_file_name(media_type: &str) -> Result<&'static str, Error> {
    match media_type.to_ascii_lowercase().as_str() {
        "audio/flac" => Ok("audio.flac"),
        "audio/mpeg" | "audio/mp3" | "audio/mpga" => Ok("audio.mp3"),
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" => Ok("audio.m4a"),
        "video/mp4" => Ok("audio.mp4"),
        "audio/ogg" | "application/ogg" => Ok("audio.ogg"),
        "audio/wav" | "audio/x-wav" => Ok("audio.wav"),
        "audio/webm" | "video/webm" => Ok("audio.webm"),
        _ => Err(Error::new(
            ErrorKind::Unsupported,
            "OpenAI transcription does not support this portable audio media type",
        )),
    }
}

fn protocol_response_format(
    value: OpenAiTranscriptionResponseFormat,
) -> TranscriptionResponseFormat {
    match value {
        OpenAiTranscriptionResponseFormat::Json => TranscriptionResponseFormat::Json,
        OpenAiTranscriptionResponseFormat::VerboseJson => TranscriptionResponseFormat::VerboseJson,
        OpenAiTranscriptionResponseFormat::DiarizedJson => {
            TranscriptionResponseFormat::DiarizedJson
        }
    }
}

fn protocol_timestamp_granularity(
    value: OpenAiTranscriptionTimestampGranularity,
) -> TranscriptionTimestampGranularity {
    match value {
        OpenAiTranscriptionTimestampGranularity::Segment => {
            TranscriptionTimestampGranularity::Segment
        }
        OpenAiTranscriptionTimestampGranularity::Word => TranscriptionTimestampGranularity::Word,
    }
}

fn rejected(path: &str, reason: &str) -> ProviderOptionError {
    ProviderOptionError::Rejected {
        path: path.to_string(),
        reason: reason.to_string(),
    }
}

fn option_error(source: ProviderOptionError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "provider options are invalid for OpenAI transcription",
    )
    .with_source(source)
}

fn request_plan_error(source: siumai_transport::RequestBuildError) -> Error {
    request_build_error(
        "OpenAI transcription request violates the transport contract",
        source,
    )
}

fn response_request_id(headers: &siumai_transport::ResponseHeaders) -> Option<String> {
    ["x-request-id", "request-id"].into_iter().find_map(|name| {
        headers
            .get(&HeaderName::from_static(name))
            .and_then(|value| value.to_str().ok())
            .filter(|value| {
                !value.is_empty()
                    && value.len() <= 256
                    && value.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':')
                    })
            })
            .map(str::to_owned)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::configured::profile::OpenAiProfile;
    use crate::configured::{OpenAiCredential, OpenAiProvider};

    #[test]
    fn options_require_verbose_json_for_timestamps() {
        let invalid = OpenAiTranscriptionOptions::new()
            .with_timestamp_granularities([OpenAiTranscriptionTimestampGranularity::Word]);
        assert!(invalid.is_err());

        let valid = OpenAiTranscriptionOptions::new()
            .with_response_format(OpenAiTranscriptionResponseFormat::VerboseJson)
            .with_timestamp_granularities([OpenAiTranscriptionTimestampGranularity::Word]);
        assert!(valid.is_ok());
    }

    #[test]
    fn supported_media_types_map_to_safe_static_file_names() {
        assert_eq!(audio_file_name("audio/wav").unwrap(), "audio.wav");
        assert!(audio_file_name("application/octet-stream").is_err());
    }

    #[test]
    fn official_known_models_reject_unsupported_transcription_controls() {
        let profile = OpenAiProfile::current().unwrap();
        let scope = profile
            .family_provider_scope(ModelFamily::Transcription)
            .unwrap();
        let request = TranscriptionRequest::new(vec![1_u8], "audio/wav").unwrap();
        let prompted = request.clone().with_prompt("speaker context").unwrap();

        assert!(
            validate_known_model_request(
                scope,
                &ModelId::new(GPT_4O_TRANSCRIBE).unwrap(),
                &request,
                &OpenAiTranscriptionOptions::new()
                    .with_response_format(OpenAiTranscriptionResponseFormat::VerboseJson),
                false,
            )
            .is_err()
        );
        assert!(
            validate_known_model_request(
                scope,
                &ModelId::new(GPT_4O_TRANSCRIBE_DIARIZE).unwrap(),
                &prompted,
                &OpenAiTranscriptionOptions::default(),
                false,
            )
            .is_err()
        );
        assert!(
            validate_known_model_request(
                scope,
                &ModelId::new(WHISPER_1).unwrap(),
                &request,
                &OpenAiTranscriptionOptions::new()
                    .with_response_format(OpenAiTranscriptionResponseFormat::DiarizedJson),
                false,
            )
            .is_err()
        );
    }

    #[test]
    fn custom_transcription_endpoints_keep_open_model_baseline_behavior() {
        let profile = OpenAiProfile::custom(siumai_core::ReplayDomain::custom(
            siumai_core::ReplayDomainId::new("custom-transcription-fixture").unwrap(),
        ))
        .unwrap();
        let scope = profile
            .family_provider_scope(ModelFamily::Transcription)
            .unwrap();
        let request = TranscriptionRequest::new(vec![1_u8], "audio/wav")
            .unwrap()
            .with_prompt("speaker context")
            .unwrap();

        assert!(
            validate_known_model_request(
                scope,
                &ModelId::new(GPT_4O_TRANSCRIBE_DIARIZE).unwrap(),
                &request,
                &OpenAiTranscriptionOptions::new()
                    .with_response_format(OpenAiTranscriptionResponseFormat::VerboseJson),
                false,
            )
            .is_ok()
        );
    }

    #[tokio::test]
    async fn native_transcription_hints_reach_the_multipart_request_and_response() {
        use serde_json::json;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "text": "Siumai", "languages": [{"code": "en"}]
            })))
            .expect(2)
            .mount(&server)
            .await;
        let defaults = OpenAiTranscriptionOptions::new()
            .with_keywords(vec!["Siumai".into()])
            .unwrap();
        let provider = OpenAiProvider::builder(OpenAiCredential::unauthenticated())
            .with_endpoint(
                siumai_transport::EndpointConfig::local_explicit(format!("{}/v1", server.uri()))
                    .unwrap(),
            )
            .with_replay_domain(siumai_core::ReplayDomain::custom(
                siumai_core::ReplayDomainId::new("transcription-wire-test").unwrap(),
            ))
            .with_transcription_defaults(defaults)
            .build()
            .unwrap();
        let model = provider.transcription(GPT_TRANSCRIBE).unwrap();
        let typed = OpenAiTranscriptionOptions::new()
            .with_languages(vec!["en".into(), "ja".into()])
            .unwrap();
        let call = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap();
        let request = TranscriptionRequest::new(vec![1_u8], "audio/wav").unwrap();
        let conflict = model
            .transcribe(request.clone().with_language("en").unwrap(), call.clone())
            .await
            .unwrap_err();
        assert_eq!(conflict.kind(), ErrorKind::InvalidInput);
        assert!(conflict.message().contains("conflicts"));
        let response = model.transcribe(request.clone(), call).await.unwrap();
        model
            .transcribe(request.with_language("en").unwrap(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.language.as_deref(), Some("en"));
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 2);
        let portable = std::str::from_utf8(&requests[1].body).unwrap();
        assert_eq!(
            portable
                .matches("name=\"languages[]\"\r\n\r\nen\r\n")
                .count(),
            1
        );
        assert!(!portable.contains("name=\"language\""));
        let body = std::str::from_utf8(&requests[0].body).unwrap();
        for (field, value) in [
            ("keywords[]", "Siumai"),
            ("languages[]", "en"),
            ("languages[]", "ja"),
        ] {
            assert!(
                body.contains(&format!("name=\"{field}\"\r\n\r\n{value}\r\n")),
                "{field}"
            );
        }
    }

    #[test]
    fn transcription_options_validate_combinations_after_defaults_merge() {
        let defaults = OpenAiTranscriptionOptions::new()
            .with_response_format(OpenAiTranscriptionResponseFormat::VerboseJson);
        let provider = OpenAiProvider::builder(OpenAiCredential::api_key("test-api-key"))
            .with_transcription_defaults(defaults)
            .build()
            .unwrap();
        let model = provider.transcription(WHISPER_1).unwrap();
        let include =
            OpenAiTranscriptionOptions::new().with_include(OpenAiTranscriptionInclude::Logprobs);
        let call = CallOptions::default()
            .with_provider_options_for(&model, &include)
            .unwrap();
        assert_eq!(
            model.options(&call).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );

        let request = TranscriptionRequest::new(vec![1_u8], "audio/wav").unwrap();
        let gpt_transcribe = provider.transcription(GPT_TRANSCRIBE).unwrap();
        assert_eq!(
            gpt_transcribe.plan(&request, &include).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        let vad = OpenAiTranscriptionChunkingStrategy::ServerVad {
            prefix_padding_ms: None,
            silence_duration_ms: None,
            threshold: Some(f64::NAN),
        };
        assert!(
            OpenAiTranscriptionOptions::new()
                .with_chunking_strategy(vad)
                .is_err()
        );
        assert!(
            OpenAiTranscriptionOptions::new()
                .with_languages(vec!["english".into()])
                .is_err()
        );
        assert!(
            OpenAiTranscriptionOptions::new()
                .with_keywords(vec!["".into()])
                .is_err()
        );
    }

    #[test]
    fn known_speaker_references_are_paired_bounded_and_redacted() {
        let speaker = OpenAiTranscriptionSpeakerReference {
            name: "fixture-speaker".into(),
            audio_data_url: "data:audio/wav;base64,QUJDRA==".into(),
        };
        let typed = OpenAiTranscriptionOptions::new()
            .with_response_format(OpenAiTranscriptionResponseFormat::DiarizedJson)
            .with_chunking_strategy(OpenAiTranscriptionChunkingStrategy::Auto)
            .unwrap()
            .with_known_speakers([speaker.clone()])
            .unwrap();
        let diagnostic = format!("{typed:?}");
        assert!(!diagnostic.contains("fixture-speaker"));
        assert!(!diagnostic.contains("QUJDRA=="));
        assert!(
            OpenAiTranscriptionOptions::new()
                .with_known_speakers([speaker.clone(), speaker.clone()])
                .is_err()
        );
        let invalid = OpenAiTranscriptionSpeakerReference {
            audio_data_url: "https://example.com/clip.wav".into(),
            ..speaker
        };
        assert!(
            OpenAiTranscriptionOptions::new()
                .with_known_speakers([invalid])
                .is_err()
        );

        let request = TranscriptionRequest::new(vec![1_u8], "audio/wav").unwrap();
        let provider = OpenAiProvider::builder(OpenAiCredential::api_key("test-api-key"))
            .with_transcription_defaults(typed)
            .build()
            .unwrap();
        let diarize = provider.transcription(GPT_4O_TRANSCRIBE_DIARIZE).unwrap();
        let plan = diarize
            .plan(&request, &diarize.options(&CallOptions::default()).unwrap())
            .unwrap();
        let RequestBody::Multipart(body) = plan.body() else {
            panic!("expected multipart diarization request");
        };
        assert_eq!(body.parts().len(), 6);
    }

    #[tokio::test]
    async fn explicit_empty_speaker_list_clears_both_multipart_parts() {
        use serde_json::json;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"text": "hello"})))
            .expect(2)
            .mount(&server)
            .await;
        let defaults = OpenAiTranscriptionOptions::new()
            .with_known_speakers([OpenAiTranscriptionSpeakerReference {
                name: "default-speaker".into(),
                audio_data_url: "data:audio/wav;base64,QUJDRA==".into(),
            }])
            .unwrap();
        let provider = OpenAiProvider::builder(OpenAiCredential::unauthenticated())
            .with_endpoint(
                siumai_transport::EndpointConfig::local_explicit(format!("{}/v1", server.uri()))
                    .unwrap(),
            )
            .with_replay_domain(siumai_core::ReplayDomain::custom(
                siumai_core::ReplayDomainId::new("speaker-override").unwrap(),
            ))
            .with_transcription_defaults(defaults)
            .build()
            .unwrap();
        let model = provider.transcription(GPT_4O_TRANSCRIBE_DIARIZE).unwrap();
        let other_handle = provider.transcription(GPT_4O_TRANSCRIBE_DIARIZE).unwrap();
        assert!(Arc::ptr_eq(&model.defaults, &other_handle.defaults));
        assert!(matches!(
            model.options(&CallOptions::default()).unwrap(),
            Cow::Borrowed(_)
        ));

        let request = TranscriptionRequest::new(vec![1_u8], "audio/wav").unwrap();
        let temperature = OpenAiTranscriptionOptions::new()
            .with_temperature(0.5)
            .unwrap();
        let call = CallOptions::default()
            .with_provider_options_for(&model, &temperature)
            .unwrap();
        model.transcribe(request.clone(), call).await.unwrap();
        let cleared = OpenAiTranscriptionOptions::new()
            .with_known_speakers([])
            .unwrap();
        assert_eq!(
            serde_json::to_value(&cleared).unwrap(),
            json!({"known_speakers": []})
        );
        assert_eq!(
            serde_json::from_value::<OpenAiTranscriptionOptions>(json!({}))
                .unwrap()
                .known_speakers,
            None
        );
        let call = CallOptions::default()
            .with_provider_options_for(&model, &cleared)
            .unwrap();
        model.transcribe(request, call).await.unwrap();
        let requests = server.received_requests().await.unwrap();
        let inherited = std::str::from_utf8(&requests[0].body).unwrap();
        let cleared = std::str::from_utf8(&requests[1].body).unwrap();
        for value in [
            "known_speaker_names[]",
            "known_speaker_references[]",
            "default-speaker",
            "QUJDRA==",
        ] {
            assert!(inherited.contains(value));
            assert!(!cleared.contains(value));
        }
    }

    #[test]
    fn transcription_rejects_invalid_hint_values_without_echoing_them() {
        for value in ["private<keyword", "private>keyword"] {
            let error = OpenAiTranscriptionOptions::new()
                .with_keywords(vec![value.into()])
                .unwrap_err();
            assert!(
                matches!(&error, ProviderOptionError::Rejected { path, .. } if path == "keywords")
            );
            assert!(!error.to_string().contains(value));
        }
        for value in ["zz", "EN", "en-US"] {
            let error = OpenAiTranscriptionOptions::new()
                .with_languages(vec![value.into()])
                .unwrap_err();
            assert!(
                matches!(&error, ProviderOptionError::Rejected { path, .. } if path == "languages")
            );
            assert!(!error.to_string().contains(value));
        }
        assert!(
            OpenAiTranscriptionOptions::new()
                .with_languages(vec!["en".into(), "zh".into(), "ja".into()])
                .is_ok()
        );
    }

    #[test]
    fn transcription_logprobs_are_available_on_the_december_mini_snapshot() {
        let provider = OpenAiProvider::builder(OpenAiCredential::api_key("test-api-key"))
            .build()
            .unwrap();
        let request = TranscriptionRequest::new(vec![1_u8], "audio/wav").unwrap();
        let options =
            OpenAiTranscriptionOptions::new().with_include(OpenAiTranscriptionInclude::Logprobs);
        let march = provider
            .transcription(GPT_4O_MINI_TRANSCRIBE_2025_03_20)
            .unwrap();
        let december = provider
            .transcription(GPT_4O_MINI_TRANSCRIBE_2025_12_15)
            .unwrap();
        assert_eq!(
            march.plan(&request, &options).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        let plan = december.plan(&request, &options).unwrap();
        let RequestBody::Multipart(body) = plan.body() else {
            panic!("expected multipart request")
        };
        assert_eq!(body.parts().len(), 4);
    }

    #[test]
    fn current_and_future_models_reach_the_final_result_request_plan() {
        let provider = OpenAiProvider::builder(OpenAiCredential::unauthenticated())
            .with_endpoint(
                siumai_transport::EndpointConfig::local_explicit("http://127.0.0.1:43191/v1")
                    .unwrap(),
            )
            .with_replay_domain(siumai_core::ReplayDomain::custom(
                siumai_core::ReplayDomainId::new("custom-transcription-fixture").unwrap(),
            ))
            .build()
            .unwrap();
        let request = TranscriptionRequest::new(vec![1_u8], "audio/wav").unwrap();

        for model_id in [GPT_TRANSCRIBE, "gpt-realtime-whisper-future"] {
            let model = provider.transcription(model_id).unwrap();
            let plan = model
                .plan(&request, &OpenAiTranscriptionOptions::default())
                .unwrap();
            let RequestBody::Multipart(body) = plan.body() else {
                panic!("expected multipart transcription request");
            };

            assert_eq!(plan.target().as_str(), TARGET);
            assert_eq!(body.parts().len(), 3);
        }
    }
}
