//! Portable buffered text-to-speech over Groq Orpheus.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;
use siumai_core::{
    CallOptions, Error, ErrorKind, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation,
    SpeechLimits, SpeechModel, SpeechRequest, SpeechResponse,
};
use siumai_transport::{ReplaySafety, RequestBuildError, RequestPlan};

use siumai_compat_core::media::{
    MediaRuntime, accept_headers, buffered_speech_response, contextualize, execute, post_json,
    response_request_id, status_error_kind, status_response_error,
};

pub const SPEECH_PROTOCOL_ID: &str = "groq-orpheus";
pub const SPEECH_API_MODE_ID: &str = "audio-speech";
pub const SPEECH_SOURCE: &str = "https://console.groq.com/docs/text-to-speech";

const SPEECH_TARGET: &str = "audio/speech";
const MAX_TEXT_CHARACTERS: usize = 200;

/// Lightweight buffered speech model over Groq's Orpheus API.
#[derive(Clone)]
pub struct GroqSpeechModel {
    pub(crate) runtime: Arc<MediaRuntime>,
    descriptor: ModelDescriptor,
}

impl GroqSpeechModel {
    pub(crate) fn new(runtime: Arc<MediaRuntime>, model: ModelId) -> Self {
        let descriptor = runtime.descriptor(model, ModelFamily::Speech);
        Self {
            runtime,
            descriptor,
        }
    }

    fn plan(&self, request: &SpeechRequest) -> Result<RequestPlan, Error> {
        let voice = request.voice().ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidInput,
                "Groq Orpheus speech synthesis requires an explicit voice",
            )
        })?;
        if voice.len() > 128 || voice.chars().any(char::is_control) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Groq speech voice is invalid",
            ));
        }
        if request.language().is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Groq Orpheus model IDs select the language; request language is not portable",
            ));
        }
        if request.speed().is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Groq Orpheus does not expose portable speech speed control",
            ));
        }
        if request.instructions().is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Groq Orpheus does not support portable speech synthesis instructions",
            ));
        }
        let format = request.format().unwrap_or("wav");
        if !format.eq_ignore_ascii_case("wav") {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Groq Orpheus portable speech supports WAV output only",
            ));
        }
        let headers = accept_headers("audio/wav").map_err(request_build_error)?;
        let body = serde_json::json!({
            "model": self.model_id().as_str(),
            "input": request.text(),
            "voice": voice,
            "response_format": "wav"
        });
        post_json(SPEECH_TARGET, headers, &body, ReplaySafety::Never).map_err(request_build_error)
    }
}

siumai_compat_core::media::impl_model_descriptor!(GroqSpeechModel);

#[async_trait]
impl SpeechModel for GroqSpeechModel {
    fn limits(&self) -> SpeechLimits {
        SpeechLimits {
            max_text_bytes: None,
            max_text_chars: Some(MAX_TEXT_CHARACTERS),
        }
    }

    async fn synthesize(
        &self,
        request: SpeechRequest,
        call: CallOptions,
    ) -> Result<SpeechResponse, Error> {
        let call = call.resolve_deadline().map_err(Error::from)?;
        let context =
            |error| contextualize(error, ModelOperation::SynthesizeSpeech, &self.descriptor);
        self.limits().validate(&request).map_err(context)?;
        let voice = request.voice().map(str::to_owned);
        let plan = self.plan(&request).map_err(context)?;
        let response = execute(&self.runtime.transport, plan, call, |response| {
            status_response_error(response, "Groq speech request failed", status_error_kind)
        })
        .await
        .map_err(context)?;
        let mut provider = BTreeMap::new();
        provider.insert(
            "model".to_string(),
            Value::String(self.model_id().to_string()),
        );
        provider.insert("format".to_string(), Value::String("wav".to_string()));
        if let Some(voice) = voice {
            provider.insert("voice".to_string(), Value::String(voice));
        }
        buffered_speech_response(
            response,
            self.model_id(),
            "audio/wav",
            None,
            response_request_id,
            provider,
        )
        .map_err(context)
    }
}

fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Groq speech request violates the transport contract",
    )
    .with_source(source)
}

#[cfg(test)]
mod tests {
    use siumai_core::{SpeechRequest, UsageValue};
    use siumai_transport::EndpointConfig;
    use wiremock::matchers::{body_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::groq::{GroqCredential, GroqProvider};

    #[tokio::test]
    async fn synthesizes_orpheus_wav_and_preserves_unknown_usage() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/openai/v1/audio/speech"))
            .and(|request: &wiremock::Request| request.url.query().is_none())
            .and(header("accept", "audio/wav"))
            .and(body_json(serde_json::json!({
                "model": crate::groq::models::speech::ORPHEUS_V1_ENGLISH,
                "input": "hello",
                "voice": "autumn",
                "response_format": "wav"
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-request-id", "request-1")
                    .set_body_raw(*b"RIFF", "audio/wav"),
            )
            .expect(1)
            .mount(&server)
            .await;
        let provider = GroqProvider::builder(GroqCredential::unauthenticated())
            .with_endpoint(
                EndpointConfig::local_explicit(format!("{}/openai/v1", server.uri())).unwrap(),
            )
            .with_replay_domain(siumai_core::ReplayDomain::custom(
                siumai_core::ReplayDomainId::new("test-groq").unwrap(),
            ))
            .build()
            .unwrap();
        let response = provider
            .default_speech_model()
            .unwrap()
            .synthesize(
                SpeechRequest::new("hello")
                    .unwrap()
                    .with_voice("autumn")
                    .unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap();

        server.verify().await;
        assert_eq!(response.media_type, "audio/wav");
        assert_eq!(response.audio.as_ref(), b"RIFF");
        assert_eq!(response.metadata.request_id.as_deref(), Some("request-1"));
        assert_eq!(response.usage.input_tokens, UsageValue::Unknown);
        assert_eq!(response.usage.output_tokens, UsageValue::Unknown);
    }

    #[test]
    fn rejects_non_wav_and_missing_voice_before_transport() {
        let provider = GroqProvider::builder(GroqCredential::api_key("secret"))
            .build()
            .unwrap();
        let model = provider.default_speech_model().unwrap();
        assert!(model.plan(&SpeechRequest::new("hello").unwrap()).is_err());
        assert!(
            model
                .plan(
                    &SpeechRequest::new("hello")
                        .unwrap()
                        .with_voice("autumn")
                        .unwrap()
                        .with_format("mp3")
                        .unwrap()
                )
                .is_err()
        );
        assert!(!format!("{model:?}").contains("secret"));
    }
}
