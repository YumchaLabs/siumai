use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use siumai_core::{
    CallOptions, Error, ErrorContext, ErrorKind, Model, ModelDescriptor, ModelFamily, ModelId,
    ModelOperation, ProviderOptionError, ResponseMetadata, TranscriptSegment, TranscriptionLimits,
    TranscriptionModel, TranscriptionRequest, TranscriptionResponse, TypedProviderOptions, Usage,
};
use siumai_transport::{MultipartPart, RequestBuildError, RequestPlan};

use siumai_compat_core::http::decode_json;
use siumai_compat_core::media::{
    accept_headers, contextualize, execute, multipart_content_type, multipart_text, post_multipart,
};

use super::model::{option_error, provider_status_error, response_request_id};
use super::models::transcription::{
    TRANSCRIBE_2, TRANSCRIBE_2_NANO, TRANSCRIBE_ARABIC_JULY_2026, TRANSCRIBE_MARCH_2026,
};
use super::options::transcription_options;
use super::provider::CohereRuntime;

const MAX_AUDIO_BYTES: usize = 25_000_000;
const MAX_LANGUAGE_BYTES: usize = 64;
const REQUEST_BUILD_ERROR: &str = "Cohere audio transcription request could not be encoded";

/// One bounded request for Cohere's model-less v2 audio transcription resource.
#[derive(Clone, PartialEq)]
pub struct CohereTranscriptionRequest {
    audio: Bytes,
    media_type: String,
    language: String,
    temperature: Option<f32>,
}

impl CohereTranscriptionRequest {
    /// Create a transcription request with Cohere's required language field.
    pub fn new(
        audio: impl Into<Bytes>,
        media_type: impl Into<String>,
        language: impl Into<String>,
    ) -> Result<Self, Error> {
        let request = Self {
            audio: audio.into(),
            media_type: media_type.into(),
            language: language.into(),
            temperature: None,
        };
        request.validate()?;
        Ok(request)
    }

    /// Set Cohere's documented transcription sampling temperature.
    pub fn with_temperature(mut self, temperature: f32) -> Result<Self, Error> {
        self.temperature = Some(temperature);
        self.validate()?;
        Ok(self)
    }

    pub fn audio(&self) -> &Bytes {
        &self.audio
    }

    pub fn media_type(&self) -> &str {
        &self.media_type
    }

    pub fn language(&self) -> &str {
        &self.language
    }

    pub const fn temperature(&self) -> Option<f32> {
        self.temperature
    }

    fn validate(&self) -> Result<&'static str, Error> {
        if self.audio.is_empty() {
            return Err(invalid_input(
                "Cohere transcription audio must not be empty",
            ));
        }
        if self.audio.len() > MAX_AUDIO_BYTES {
            return Err(Error::limit_exceeded(
                siumai_core::ResourceKind::TranscriptionAudioBytes,
                self.audio.len() as u64,
                MAX_AUDIO_BYTES as u64,
            ));
        }
        let file_name = audio_file_name(&self.media_type).ok_or_else(|| {
            invalid_input(
                "Cohere transcription media type must be MP3, WAV, FLAC, AAC, M4A, or OGG",
            )
        })?;
        if !valid_language(&self.language) {
            return Err(invalid_input(
                "Cohere transcription language must be non-empty and within the local field budget",
            ));
        }
        if !valid_temperature(self.temperature) {
            return Err(invalid_input(
                "Cohere transcription temperature must be between 0 and 1",
            ));
        }
        Ok(file_name)
    }
}

impl TryFrom<TranscriptionRequest> for CohereTranscriptionRequest {
    type Error = Error;

    fn try_from(request: TranscriptionRequest) -> Result<Self, Self::Error> {
        if request.prompt().is_some() {
            return Err(invalid_input(
                "Cohere audio transcription does not expose a prompt field",
            ));
        }
        let language = request.language().ok_or_else(|| {
            invalid_input("Cohere audio transcription requires an explicit language")
        })?;
        Self::new(request.audio().clone(), request.media_type(), language)
    }
}

impl fmt::Debug for CohereTranscriptionRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CohereTranscriptionRequest")
            .field("audio_bytes", &self.audio.len())
            .field("media_type_bytes", &self.media_type.len())
            .field("language_bytes", &self.language.len())
            .field("temperature", &self.temperature)
            .finish()
    }
}

/// Provider-owned access to Cohere's v2 audio transcription operation.
#[derive(Clone)]
pub struct CohereTranscriptions {
    runtime: Arc<CohereRuntime>,
}

impl CohereTranscriptions {
    pub(crate) fn new(runtime: Arc<CohereRuntime>) -> Self {
        Self { runtime }
    }

    /// Transcribe one complete audio file.
    pub async fn create(
        &self,
        request: CohereTranscriptionRequest,
        options: CallOptions,
    ) -> Result<TranscriptionResponse, Error> {
        execute_transcription(&self.runtime, &request, None, false, options)
            .await
            .map_err(|error| self.contextualize(error))
    }

    fn contextualize(&self, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: Some(ModelOperation::Transcribe),
            provider: Some(self.runtime.scope.provider_id().clone()),
            route: None,
            model: None,
        })
    }
}

impl fmt::Debug for CohereTranscriptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CohereTranscriptions")
            .field("scope", &self.runtime.scope)
            .field("transport", &"shared")
            .finish()
    }
}

/// Options for modeled Cohere transcription requests.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct CohereTranscriptionOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Request word times in [`TranscriptionResponse::segments`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub word_timestamps: Option<bool>,
}

impl CohereTranscriptionOptions {
    pub fn new() -> Self {
        Self::default()
    }

    /// Select an ISO language code, or `auto` on Transcribe 2 models.
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    pub const fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    pub const fn with_word_timestamps(mut self, enabled: bool) -> Self {
        self.word_timestamps = Some(enabled);
        self
    }
}

impl TypedProviderOptions for CohereTranscriptionOptions {
    const NAMESPACE: &'static str = "cohere";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Transcription;
    const API_MODE: Option<&'static str> = Some(super::profile::TRANSCRIPTION_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self
            .language
            .as_deref()
            .is_some_and(|language| !valid_language(language))
        {
            return Err(ProviderOptionError::Rejected {
                path: "language".to_string(),
                reason: "must be a non-empty, bounded language code".to_string(),
            });
        }
        if !valid_temperature(self.temperature) {
            return Err(ProviderOptionError::Rejected {
                path: "temperature".to_string(),
                reason: "must be between 0 and 1".to_string(),
            });
        }
        Ok(())
    }
}

/// A named model on Cohere's v2 audio transcription endpoint.
#[derive(Clone)]
pub struct CohereTranscriptionModel {
    runtime: Arc<CohereRuntime>,
    descriptor: ModelDescriptor,
}

impl CohereTranscriptionModel {
    pub(crate) fn new(runtime: Arc<CohereRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.transcription_scope.clone(),
            model,
            ModelFamily::Transcription,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }
}

siumai_compat_core::media::impl_model_descriptor!(CohereTranscriptionModel);

#[async_trait]
impl TranscriptionModel for CohereTranscriptionModel {
    fn limits(&self) -> TranscriptionLimits {
        TranscriptionLimits {
            max_audio_bytes: Some(MAX_AUDIO_BYTES),
            max_duration_seconds: None,
        }
    }

    async fn transcribe(
        &self,
        request: TranscriptionRequest,
        options: CallOptions,
    ) -> Result<TranscriptionResponse, Error> {
        let with_context =
            |error| contextualize(error, ModelOperation::Transcribe, &self.descriptor);
        let settings = transcription_options(&options, self)
            .map_err(option_error)
            .map_err(with_context)?;
        let model = self.model_id();
        let request = modeled_request(
            request,
            settings.language.as_deref(),
            settings.temperature,
            model,
        )
        .map_err(with_context)?;
        if settings.word_timestamps == Some(true)
            && matches!(
                model.as_str(),
                TRANSCRIBE_MARCH_2026 | TRANSCRIBE_ARABIC_JULY_2026
            )
        {
            return Err(with_context(Error::unsupported(
                "the selected Cohere model cannot return word timestamps",
            )));
        }
        execute_transcription(
            &self.runtime,
            &request,
            Some(model),
            settings.word_timestamps == Some(true),
            options,
        )
        .await
        .map_err(with_context)
    }
}

fn modeled_request(
    request: TranscriptionRequest,
    option_language: Option<&str>,
    temperature: Option<f32>,
    model: &ModelId,
) -> Result<CohereTranscriptionRequest, Error> {
    if request.prompt().is_some() {
        return Err(invalid_input(
            "Cohere audio transcription does not expose a prompt field",
        ));
    }
    if let (Some(requested), Some(option)) = (request.language(), option_language)
        && requested != option
    {
        return Err(invalid_input(
            "Cohere language option conflicts with the transcription request",
        ));
    }
    let language = request
        .language()
        .or(option_language)
        .or(match model.as_str() {
            TRANSCRIBE_2 | TRANSCRIBE_2_NANO => Some("auto"),
            _ => None,
        })
        .ok_or_else(|| {
            invalid_input("the selected Cohere transcription model requires a language")
        })?;
    if language == "auto"
        && matches!(
            model.as_str(),
            TRANSCRIBE_MARCH_2026 | TRANSCRIBE_ARABIC_JULY_2026
        )
    {
        return Err(invalid_input(
            "the selected Cohere transcription model requires an explicit language code",
        ));
    }
    Ok(CohereTranscriptionRequest {
        audio: request.audio().clone(),
        media_type: request.media_type().to_string(),
        language: language.to_string(),
        temperature,
    })
}

async fn execute_transcription(
    runtime: &CohereRuntime,
    request: &CohereTranscriptionRequest,
    model: Option<&ModelId>,
    word_timestamps: bool,
    options: CallOptions,
) -> Result<TranscriptionResponse, Error> {
    let options = options.resolve_deadline().map_err(Error::from)?;
    let plan = transcription_plan(
        runtime.routes.transcriptions,
        request,
        request.validate()?,
        model,
        word_timestamps,
    )?;
    let response = execute(&runtime.transport, plan, options, provider_status_error).await?;
    let decoded: TranscriptionWireResponse = decode_json(
        response.body(),
        "Cohere returned an invalid audio transcription response",
    )?;
    if decoded
        .language
        .as_deref()
        .is_some_and(|language| !valid_language(language))
    {
        return Err(Error::protocol_violation(
            "Cohere returned an invalid transcription language",
        ));
    }
    let result = TranscriptionResponse {
        text: decoded.text,
        language: decoded.language.filter(|language| language != "auto"),
        confidence: None,
        duration_seconds: decoded.duration,
        segments: decoded
            .words
            .unwrap_or_default()
            .into_iter()
            .map(|word| TranscriptSegment {
                start_seconds: word.start,
                end_seconds: word.end,
                text: word.word,
                confidence: None,
            })
            .collect(),
        metadata: ResponseMetadata {
            response_id: None,
            request_id: response_request_id(response.headers()),
            model: model.cloned(),
        },
        usage: Usage::default(),
        warnings: Vec::new(),
        provider: Default::default(),
    };
    result.validate()?;
    Ok(result)
}

fn valid_language(language: &str) -> bool {
    !language.trim().is_empty()
        && language.len() <= MAX_LANGUAGE_BYTES
        && !language.chars().any(char::is_control)
}

fn valid_temperature(value: Option<f32>) -> bool {
    value.is_none_or(|value| value.is_finite() && (0.0..=1.0).contains(&value))
}

#[derive(Deserialize)]
struct TranscriptionWireResponse {
    text: String,
    language: Option<String>,
    duration: Option<f64>,
    words: Option<Vec<TranscriptionWordWire>>,
}

#[derive(Deserialize)]
struct TranscriptionWordWire {
    word: String,
    start: f64,
    end: f64,
}

fn transcription_plan(
    target: &str,
    request: &CohereTranscriptionRequest,
    file_name: &str,
    model: Option<&ModelId>,
    word_timestamps: bool,
) -> Result<RequestPlan, Error> {
    let content_type = multipart_content_type(
        request.media_type(),
        "Cohere transcription media type cannot be encoded as multipart metadata",
    )?;
    let mut parts = vec![multipart_text(
        "language",
        request.language(),
        REQUEST_BUILD_ERROR,
    )?];
    if let Some(model) = model {
        parts.push(multipart_text(
            "model",
            model.as_str(),
            REQUEST_BUILD_ERROR,
        )?);
    }
    if word_timestamps {
        parts.push(multipart_text(
            "response_format",
            "verbose_json",
            REQUEST_BUILD_ERROR,
        )?);
        parts.push(multipart_text(
            "timestamp_granularities[]",
            "word",
            REQUEST_BUILD_ERROR,
        )?);
    }
    if let Some(temperature) = request.temperature() {
        parts.push(
            MultipartPart::field("temperature", temperature.to_string())
                .map_err(request_build_error)?,
        );
    }
    parts.push(
        MultipartPart::file("file", file_name, content_type, request.audio().clone())
            .map_err(request_build_error)?,
    );
    let headers = accept_headers("application/json").map_err(request_build_error)?;
    post_multipart(target, headers, parts).map_err(request_build_error)
}

fn audio_file_name(media_type: &str) -> Option<&'static str> {
    match media_type.to_ascii_lowercase().as_str() {
        "audio/mpeg" | "audio/mp3" => Some("audio.mp3"),
        "audio/wav" | "audio/x-wav" => Some("audio.wav"),
        "audio/flac" | "audio/x-flac" => Some("audio.flac"),
        "audio/aac" => Some("audio.aac"),
        "audio/mp4" | "audio/x-m4a" => Some("audio.m4a"),
        "audio/ogg" => Some("audio.ogg"),
        _ => None,
    }
}

fn invalid_input(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(ErrorKind::InvalidInput, REQUEST_BUILD_ERROR).with_source(source)
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_core::ErrorKind;

    #[test]
    fn request_validation_is_bounded_and_debug_is_redacted() {
        let request = CohereTranscriptionRequest::new(
            Bytes::from_static(b"canary-audio"),
            "audio/wav",
            "secret-language",
        )
        .unwrap()
        .with_temperature(0.25)
        .unwrap();
        let debug = format!("{request:?}");
        assert!(!debug.contains("canary-audio"));
        assert!(!debug.contains("secret-language"));
        assert!(debug.contains("audio_bytes"));

        assert_eq!(
            CohereTranscriptionRequest::new(vec![1_u8], "video/mp4", "en")
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            CohereTranscriptionRequest::new(vec![1_u8], "audio/wav", "en")
                .unwrap()
                .with_temperature(1.1)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    #[test]
    fn portable_request_conversion_requires_language_and_rejects_prompt() {
        let missing_language = TranscriptionRequest::new(vec![1_u8], "audio/wav").unwrap();
        assert_eq!(
            CohereTranscriptionRequest::try_from(missing_language)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );

        let prompt = TranscriptionRequest::new(vec![1_u8], "audio/wav")
            .unwrap()
            .with_language("en")
            .unwrap()
            .with_prompt("speaker names")
            .unwrap();
        assert_eq!(
            CohereTranscriptionRequest::try_from(prompt)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
}
