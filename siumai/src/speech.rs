//! Provider-neutral speech synthesis facade.

use std::sync::Arc;

use crate::call::{
    CallState, FluentCall, check_deadline, define_call_wrapper, impl_fluent_call,
    impl_model_sources,
};
use crate::{CallOptions, Error, ErrorKind, SpeechModel, SpeechRequest, SpeechResponse};

define_call_wrapper!(
    /// A single-use speech call bound to one live model handle.
    SpeechCall,
    SpeechModel,
    SpeechRequest
);

impl<'a, M> SpeechCall<'a, M>
where
    M: SpeechModel + ?Sized,
{
    fn preflight(&self) -> Result<CallOptions, Error> {
        let mut options = self
            .state
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.state.contextualize_error(error))?;
        self.state
            .model()
            .limits()
            .validate(self.state.request())
            .map_err(|error| self.state.contextualize_error(error))?;
        self.state
            .validate_provider_options(&mut options)
            .map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "provider options do not match the selected speech model",
                )
                .with_source(source)
            })
            .map_err(|error| self.state.contextualize_error(error))?;
        check_deadline(&options).map_err(|error| self.state.contextualize_error(error))?;
        Ok(options)
    }

    /// Synthesize one complete buffered speech response.
    pub async fn synthesize(self) -> Result<SpeechResponse, Error> {
        let options = self.preflight()?;
        let (model, request) = self.state.into_target();
        model.synthesize(request, options).await
    }
}

/// Bind one complete speech request to the selected live model.
pub fn call<M>(model: &M, request: SpeechRequest) -> SpeechCall<'_, M>
where
    M: SpeechModel + ?Sized,
{
    SpeechCall::new(model, request)
}

/// Synthesize one complete buffered response with default call options.
pub async fn synthesize<M>(model: &M, request: SpeechRequest) -> Result<SpeechResponse, Error>
where
    M: SpeechModel + ?Sized,
{
    call(model, request).synthesize().await
}

/// Source of a shared [`SpeechModel`] for [`generate_speech`].
pub trait SpeechModelSource: Send + 'static {
    /// Resolve this source into a shared speech synthesis model handle.
    fn resolve_speech_model(self) -> Result<Arc<dyn SpeechModel>, Error>;
}

impl_model_sources!(
    SpeechModelSource,
    resolve_speech_model,
    SpeechSelector,
    SpeechModel
);

/// Build one speech synthesis request from a lazy selector or a configured model.
pub fn generate_speech<M: SpeechModelSource>(model: M) -> GenerateSpeechCall {
    GenerateSpeechCall {
        call: FluentCall::new(move || model.resolve_speech_model()),
        text: String::new(),
        voice: None,
        format: None,
        speed: None,
    }
}

/// Owned speech synthesis request. Await it directly or execute it with [`Self::send`].
#[must_use = "speech synthesis calls must be awaited or sent"]
pub struct GenerateSpeechCall {
    call: FluentCall<dyn SpeechModel>,
    text: String,
    voice: Option<String>,
    format: Option<String>,
    speed: Option<f32>,
}

impl GenerateSpeechCall {
    /// Set the text to synthesize.
    pub fn text(mut self, text: impl Into<String>) -> Self {
        self.text = text.into();
        self
    }

    /// Select a provider-supported voice.
    pub fn voice(mut self, voice: impl Into<String>) -> Self {
        self.voice = Some(voice.into());
        self
    }

    /// Select a provider-supported audio format.
    pub fn format(mut self, format: impl Into<String>) -> Self {
        self.format = Some(format.into());
        self
    }

    /// Set the playback speed as a positive multiplier.
    pub fn speed(mut self, speed: f32) -> Self {
        self.speed = Some(speed);
        self
    }

    async fn execute(self) -> Result<SpeechResponse, Error> {
        let call = self.call.anchor_deadline();
        let mut request = SpeechRequest::new(self.text)?;
        if let Some(voice) = self.voice {
            request = request.with_voice(voice)?;
        }
        if let Some(format) = self.format {
            request = request.with_format(format)?;
        }
        if let Some(speed) = self.speed {
            request = request.with_speed(speed)?;
        }

        let (model, options) = call.resolve()?;
        let state = CallState::with_base_options(model.as_ref(), request, options);
        SpeechCall { state }.synthesize().await
    }
}

impl_fluent_call!(GenerateSpeechCall, SpeechResponse);
