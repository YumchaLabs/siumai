//! Provider-neutral transcription facade.

use std::sync::Arc;
#[cfg(feature = "transport")]
use std::sync::LazyLock;

#[cfg(feature = "transport")]
use siumai_transport::{
    DownloadedResource, ResourceDownloadOptions, ResourceDownloader, ResourceUrl,
    TransportConfigError,
};

use crate::call::{
    CallState, FluentCall, define_call_wrapper, impl_fluent_call, impl_model_sources,
};
use crate::{
    CallOptions, Error, ErrorKind, MediaData, MediaPart, TranscriptionModel, TranscriptionRequest,
    TranscriptionResponse,
};

define_call_wrapper!(
    /// A single-use transcription call bound to one live model handle.
    TranscriptionCall,
    TranscriptionModel,
    TranscriptionRequest
);

impl<'a, M> TranscriptionCall<'a, M>
where
    M: TranscriptionModel + ?Sized,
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
                    "provider options do not match the selected transcription model",
                )
                .with_source(source)
            })
            .map_err(|error| self.state.contextualize_error(error))?;
        Ok(options)
    }

    /// Transcribe one complete audio request.
    pub async fn transcribe(self) -> Result<TranscriptionResponse, Error> {
        let options = self.preflight()?;
        let (model, request) = self.state.into_target();
        model.transcribe(request, options).await
    }
}

/// Bind one complete transcription request to the selected live model.
pub fn call<M>(model: &M, request: TranscriptionRequest) -> TranscriptionCall<'_, M>
where
    M: TranscriptionModel + ?Sized,
{
    TranscriptionCall::new(model, request)
}

/// Transcribe one complete audio request with default call options.
pub async fn transcribe<M>(
    model: &M,
    request: TranscriptionRequest,
) -> Result<TranscriptionResponse, Error>
where
    M: TranscriptionModel + ?Sized,
{
    call(model, request).transcribe().await
}

/// Source of a shared [`TranscriptionModel`] for [`crate::transcribe`].
pub trait TranscriptionModelSource: Send + 'static {
    fn resolve_transcription_model(self) -> Result<Arc<dyn TranscriptionModel>, Error>;
}

impl_model_sources!(
    TranscriptionModelSource,
    resolve_transcription_model,
    TranscriptionSelector,
    TranscriptionModel,
    TranscriptionClient,
    MockTranscriptionModel
);

pub(crate) mod fluent {
    use super::{TranscribeCall, TranscriptionModelSource};
    use crate::call::FluentCall;

    /// Build one transcription request from a lazy selector or a configured model.
    pub fn transcribe<M: TranscriptionModelSource>(model: M) -> TranscribeCall {
        TranscribeCall {
            call: FluentCall::new(move || model.resolve_transcription_model()),
            audio: None,
            language: None,
            prompt: None,
        }
    }
}

/// Owned transcription request. Await it directly or execute it with [`Self::send`].
#[must_use = "transcription calls must be awaited or sent"]
pub struct TranscribeCall {
    call: FluentCall<dyn TranscriptionModel>,
    audio: Option<MediaPart>,
    language: Option<String>,
    prompt: Option<String>,
}

impl TranscribeCall {
    /// Set the inline audio and its MIME media type.
    pub fn audio_bytes(self, media_type: impl Into<String>, bytes: impl Into<Vec<u8>>) -> Self {
        self.audio(MediaPart::bytes(media_type, bytes.into()))
    }

    /// Set a public HTTPS or inline `data:` audio URL.
    ///
    /// With the `transport` feature, the call downloads the audio within the call's timeout
    /// and cancellation scope. Without `transport`, URL input returns [`ErrorKind::Unsupported`].
    pub fn audio_url(self, media_type: impl Into<String>, url: impl Into<String>) -> Self {
        self.audio(MediaPart::url(media_type, url))
    }

    /// Use an existing audio part and its MIME media type. URLs use the same rules as
    /// [`Self::audio_url`].
    pub fn audio(mut self, audio: MediaPart) -> Self {
        self.audio = Some(audio);
        self
    }

    /// Set the input language hint.
    pub fn language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Set a provider-supported transcription prompt.
    pub fn prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt = Some(prompt.into());
        self
    }

    async fn execute(self) -> Result<TranscriptionResponse, Error> {
        let audio = self
            .audio
            .ok_or_else(|| Error::invalid_input("transcription audio is required"))?;
        let (model, options) = self.call.resolve()?;
        let (mut request, options) = match audio.data {
            MediaData::Bytes(bytes) => {
                (TranscriptionRequest::new(bytes, audio.media_type)?, options)
            }
            #[cfg(feature = "transport")]
            MediaData::Url(url) => {
                let options = options.resolve_deadline()?;
                options
                    .provider_options_for(model.as_ref())
                    .map_err(|source| {
                        Error::invalid_input(
                            "provider options do not match the selected transcription model",
                        )
                        .with_source(source)
                    })?;
                let downloaded = download_audio(url, &options).await?;
                (
                    TranscriptionRequest::new(downloaded.data().clone(), audio.media_type)?,
                    options,
                )
            }
            #[cfg(not(feature = "transport"))]
            MediaData::Url(_) => {
                return Err(Error::unsupported(
                    "transcription URL input requires the transport feature",
                ));
            }
            _ => return Err(Error::unsupported("unsupported transcription media data")),
        };
        if let Some(language) = self.language {
            request = request.with_language(language)?;
        }
        if let Some(prompt) = self.prompt {
            request = request.with_prompt(prompt)?;
        }

        let state = CallState::with_base_options(model.as_ref(), request, options);
        TranscriptionCall { state }.transcribe().await
    }
}

impl_fluent_call!(TranscribeCall, TranscriptionResponse);

#[cfg(feature = "transport")]
async fn download_audio(url: String, options: &CallOptions) -> Result<DownloadedResource, Error> {
    static DOWNLOADER: LazyLock<Result<ResourceDownloader, TransportConfigError>> =
        LazyLock::new(|| ResourceDownloader::builder().build());

    let url = ResourceUrl::public(url).map_err(|source| {
        Error::invalid_input("invalid transcription audio URL").with_source(source)
    })?;
    let downloader = DOWNLOADER.as_ref().map_err(|source| {
        Error::configuration("failed to configure the audio downloader").with_source(source)
    })?;
    let mut download_options =
        ResourceDownloadOptions::default().with_cancellation(options.cancellation().clone());
    if let Some(deadline) = options.deadline() {
        download_options = download_options.with_deadline(deadline);
    }
    downloader.download(url, download_options).await
}
