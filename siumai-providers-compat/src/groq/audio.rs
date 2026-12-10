//! Provider-owned Groq URL-audio transcription and translation operations.

use std::collections::BTreeMap;
use std::fmt;

use serde::Deserialize;
use serde_json::{Map, Value};
use siumai_core::{CallOptions, Error, ErrorKind, ModelId, ResponseMetadata, Usage};
use siumai_transport::{
    ProviderTransport, ReplaySafety, RequestBuildError, RequestPlan, TransportResponse,
};

use crate::internal::media::{is_https_without_credentials, validate_text};
use siumai_compat_core::http::decode_json;
use siumai_compat_core::media::{
    accept_headers, execute, extended_status_error_kind, post_json, response_request_id,
    status_response_error,
};

const TRANSCRIPTIONS_TARGET: &str = "audio/transcriptions";
const TRANSLATIONS_TARGET: &str = "audio/translations";
const MAX_URL_BYTES: usize = 4 * 1024;
const MAX_PROMPT_BYTES: usize = 8 * 1024;

/// Typed request for provider-fetched audio.
#[derive(Clone, PartialEq)]
pub struct GroqUrlAudioRequest {
    model: ModelId,
    url: String,
    language: Option<String>,
    prompt: Option<String>,
    temperature: Option<f64>,
}

impl GroqUrlAudioRequest {
    pub fn new(model: impl Into<String>, url: impl Into<String>) -> Result<Self, Error> {
        let model = ModelId::new(model.into()).map_err(|source| {
            Error::new(ErrorKind::InvalidInput, "Groq audio model ID is invalid")
                .with_source(source)
        })?;
        let url = url.into();
        validate_remote_url(&url)?;
        Ok(Self {
            model,
            url,
            language: None,
            prompt: None,
            temperature: None,
        })
    }

    pub fn with_language(mut self, language: impl Into<String>) -> Result<Self, Error> {
        let language = language.into();
        validate_text(&language, 64, "Groq audio language is invalid or too long")?;
        self.language = Some(language);
        Ok(self)
    }

    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Result<Self, Error> {
        let prompt = prompt.into();
        validate_text(
            &prompt,
            MAX_PROMPT_BYTES,
            "Groq audio prompt is invalid or too long",
        )?;
        self.prompt = Some(prompt);
        Ok(self)
    }

    pub fn with_temperature(mut self, temperature: f64) -> Result<Self, Error> {
        if !temperature.is_finite() || !(0.0..=1.0).contains(&temperature) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Groq audio temperature must be between zero and one",
            ));
        }
        self.temperature = Some(temperature);
        Ok(self)
    }

    pub fn model(&self) -> &ModelId {
        &self.model
    }

    pub fn url(&self) -> &str {
        &self.url
    }
}

impl fmt::Debug for GroqUrlAudioRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GroqUrlAudioRequest")
            .field("model", &self.model)
            .field("url", &"[REDACTED]")
            .field("language", &self.language)
            .field("prompt_bytes", &self.prompt.as_ref().map(String::len))
            .field("temperature", &self.temperature)
            .finish()
    }
}

/// Typed result shared by Groq URL transcription and audio translation.
#[derive(Debug, Clone, PartialEq)]
pub struct GroqAudioResponse {
    pub text: String,
    pub language: Option<String>,
    pub duration_seconds: Option<f64>,
    pub metadata: ResponseMetadata,
    pub usage: Usage,
    pub provider: BTreeMap<String, Value>,
}

/// Provider-owned Groq audio resource for URL input and translation semantics.
#[derive(Clone)]
pub struct GroqAudio {
    transport: ProviderTransport,
}

impl GroqAudio {
    pub(crate) fn new(transport: ProviderTransport) -> Self {
        Self { transport }
    }

    pub async fn transcribe_url(
        &self,
        request: GroqUrlAudioRequest,
        call: CallOptions,
    ) -> Result<GroqAudioResponse, Error> {
        self.execute(GroqAudioOperation::Transcribe, request, call)
            .await
    }

    pub async fn translate_url(
        &self,
        request: GroqUrlAudioRequest,
        call: CallOptions,
    ) -> Result<GroqAudioResponse, Error> {
        self.execute(GroqAudioOperation::Translate, request, call)
            .await
    }

    async fn execute(
        &self,
        operation: GroqAudioOperation,
        request: GroqUrlAudioRequest,
        call: CallOptions,
    ) -> Result<GroqAudioResponse, Error> {
        if operation == GroqAudioOperation::Translate && request.language.is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Groq translation detects the source language and does not accept language",
            ));
        }
        let plan = operation.plan(&request)?;
        let response = execute(&self.transport, plan, call, |response| {
            status_response_error(
                response,
                operation.error_message(),
                extended_status_error_kind,
            )
        })
        .await?;
        decode_response(operation, request.model, response)
    }
}

impl fmt::Debug for GroqAudio {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GroqAudio")
            .field("transport", &"shared")
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroqAudioOperation {
    Transcribe,
    Translate,
}

impl GroqAudioOperation {
    fn target(self) -> &'static str {
        match self {
            Self::Transcribe => TRANSCRIPTIONS_TARGET,
            Self::Translate => TRANSLATIONS_TARGET,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Transcribe => "URL transcription",
            Self::Translate => "audio translation",
        }
    }

    fn error_message(self) -> &'static str {
        match self {
            Self::Transcribe => "Groq URL transcription request failed",
            Self::Translate => "Groq audio translation request failed",
        }
    }

    fn plan(self, request: &GroqUrlAudioRequest) -> Result<RequestPlan, Error> {
        let mut body = Map::new();
        body.insert("url".to_string(), Value::String(request.url.clone()));
        body.insert(
            "model".to_string(),
            Value::String(request.model.to_string()),
        );
        body.insert(
            "response_format".to_string(),
            Value::String("verbose_json".to_string()),
        );
        if let Some(language) = &request.language {
            body.insert("language".to_string(), Value::String(language.clone()));
        }
        if let Some(prompt) = &request.prompt {
            body.insert("prompt".to_string(), Value::String(prompt.clone()));
        }
        if let Some(temperature) = request.temperature {
            body.insert("temperature".to_string(), Value::from(temperature));
        }
        let headers = accept_headers("application/json").map_err(request_build_error)?;
        post_json(
            self.target(),
            headers,
            &Value::Object(body),
            ReplaySafety::Never,
        )
        .map_err(request_build_error)
    }
}

#[derive(Debug, Deserialize)]
struct GroqAudioResponseWire {
    text: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    duration: Option<f64>,
    #[serde(default)]
    segments: Option<Value>,
    #[serde(default)]
    words: Option<Value>,
    #[serde(default)]
    x_groq: Option<Value>,
}

fn decode_response(
    operation: GroqAudioOperation,
    model: ModelId,
    response: TransportResponse,
) -> Result<GroqAudioResponse, Error> {
    let attempts = response.attempts();
    let (_, headers, body) = response.into_parts();
    let wire: GroqAudioResponseWire = decode_json(&body, "Groq returned malformed URL-audio JSON")?;
    if wire.text.trim().is_empty()
        || wire
            .duration
            .is_some_and(|duration| !duration.is_finite() || duration < 0.0)
    {
        return Err(Error::protocol_violation(
            "Groq URL-audio response contains invalid text or duration",
        ));
    }
    let request_id = response_request_id(&headers);
    let mut provider = BTreeMap::new();
    provider.insert(
        "operation".to_string(),
        Value::String(operation.label().to_string()),
    );
    provider.insert("transport_attempts".to_string(), Value::from(attempts));
    if let Some(segments) = wire.segments {
        provider.insert("segments".to_string(), segments);
    }
    if let Some(words) = wire.words {
        provider.insert("words".to_string(), words);
    }
    if let Some(x_groq) = wire.x_groq {
        provider.insert("x_groq".to_string(), x_groq);
    }
    Ok(GroqAudioResponse {
        text: wire.text,
        language: wire.language,
        duration_seconds: wire.duration,
        metadata: ResponseMetadata {
            response_id: None,
            request_id,
            model: Some(model),
        },
        usage: Usage::default(),
        provider,
    })
}

fn validate_remote_url(value: &str) -> Result<(), Error> {
    if value.len() > MAX_URL_BYTES || value.chars().any(char::is_control) {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Groq audio URL is invalid or too long",
        ));
    }
    let url = url::Url::parse(value).map_err(|source| {
        Error::new(
            ErrorKind::InvalidInput,
            "Groq audio URL must be an absolute HTTPS URL",
        )
        .with_source(source)
    })?;
    if !is_https_without_credentials(&url) {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Groq audio URL must use HTTPS without embedded credentials",
        ));
    }
    Ok(())
}

fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Groq URL-audio request violates the transport contract",
    )
    .with_source(source)
}

#[cfg(test)]
mod tests {
    use siumai_core::{ReplayDomain, ReplayDomainId, UsageValue};
    use siumai_transport::EndpointConfig;
    use wiremock::matchers::{body_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::groq::{GroqCredential, GroqProvider, models};

    #[tokio::test]
    async fn translates_provider_fetched_audio_with_unknown_usage() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/openai/v1/audio/translations"))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .and(body_json(serde_json::json!({
                "url": "https://cdn.example.com/audio.wav",
                "model": models::transcription::WHISPER_LARGE_V3,
                "response_format": "verbose_json",
                "prompt": "product names"
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-request-id", "request-translation")
                    .set_body_json(serde_json::json!({
                    "text": "translated text",
                    "language": "english",
                    "duration": 1.25
                    })),
            )
            .expect(1)
            .mount(&server)
            .await;
        let provider = GroqProvider::builder(GroqCredential::unauthenticated())
            .with_endpoint(
                EndpointConfig::local_explicit(format!("{}/openai/v1", server.uri())).unwrap(),
            )
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("test-groq-audio").unwrap(),
            ))
            .build()
            .unwrap();
        let request = GroqUrlAudioRequest::new(
            models::transcription::WHISPER_LARGE_V3,
            "https://cdn.example.com/audio.wav",
        )
        .unwrap()
        .with_prompt("product names")
        .unwrap();
        let response = provider
            .audio()
            .translate_url(request, CallOptions::default())
            .await
            .unwrap();

        server.verify().await;
        assert_eq!(response.text, "translated text");
        assert_eq!(
            response.metadata.request_id.as_deref(),
            Some("request-translation")
        );
        assert_eq!(response.usage.input_tokens, UsageValue::Unknown);
        assert_eq!(response.usage.output_tokens, UsageValue::Unknown);
    }

    #[test]
    fn translation_keeps_model_ids_open_and_rejects_unsafe_urls() {
        let provider = GroqProvider::builder(GroqCredential::api_key("secret"))
            .build()
            .unwrap();
        let request = GroqUrlAudioRequest::new(
            models::transcription::WHISPER_LARGE_V3_TURBO,
            "https://cdn.example.com/audio.wav",
        )
        .unwrap();
        assert_eq!(
            request.model().as_str(),
            models::transcription::WHISPER_LARGE_V3_TURBO
        );
        assert!(GroqUrlAudioRequest::new("future-model", "http://127.0.0.1/audio.wav").is_err());
        assert!(!format!("{:?}", provider.audio()).contains("secret"));
    }
}
