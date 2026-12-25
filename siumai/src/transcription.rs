//! Provider-neutral transcription facade.

use std::sync::Arc;
#[cfg(feature = "transport")]
use std::sync::LazyLock;

#[cfg(feature = "transport")]
use siumai_transport::{
    DownloadedResource, ResourceDownloadOptions, ResourceDownloader, TransportConfigError,
};

use crate::call::{
    CallState, FluentCall, check_deadline, contextualize_error, define_call_wrapper,
    impl_fluent_call, impl_model_sources,
};
use crate::{
    CallOptions, Error, MediaData, MediaPart, ProviderOptionError, TranscriptionModel,
    TranscriptionRequest, TranscriptionResponse,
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
            .map_err(invalid_provider_options)
            .map_err(|error| self.state.contextualize_error(error))?;
        check_deadline(&options).map_err(|error| self.state.contextualize_error(error))?;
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
    /// Resolve this source into a shared audio transcription model handle.
    fn resolve_transcription_model(self) -> Result<Arc<dyn TranscriptionModel>, Error>;
}

impl_model_sources!(
    TranscriptionModelSource,
    resolve_transcription_model,
    TranscriptionSelector,
    TranscriptionModel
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
    /// and cancellation scope. An explicit MIME type on a `data:` URL must match `media_type`,
    /// except for the generic `application/octet-stream`. Without `transport`, URL input returns
    /// [`ErrorKind::Unsupported`](crate::ErrorKind::Unsupported).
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
        let call = self.call.anchor_deadline();
        let audio = self
            .audio
            .ok_or_else(|| Error::invalid_input("transcription audio is required"))?;
        #[cfg(not(feature = "transport"))]
        if matches!(&audio.data, MediaData::Url(_)) {
            return Err(Error::unsupported(
                "transcription URL input requires the transport feature",
            ));
        }

        let (model, options) = call.resolve()?;
        let request = async {
            let bytes = match audio.data {
                MediaData::Bytes(bytes) => bytes,
                #[cfg(feature = "transport")]
                MediaData::Url(url) => {
                    // Validate the request fields before fetching the actual audio.
                    with_transcription_hints(
                        TranscriptionRequest::new(b"x".as_slice(), audio.media_type.as_str())?,
                        self.language.clone(),
                        self.prompt.clone(),
                    )?;
                    options
                        .provider_options_for(model.as_ref())
                        .map_err(invalid_provider_options)?;
                    let downloaded =
                        download_audio(url, &options, model.limits().max_audio_bytes).await?;
                    validate_download_media_type(
                        &audio.media_type,
                        downloaded.declared_media_type(),
                        downloaded.provenance().network_url().is_some(),
                    )?;
                    downloaded.data().clone()
                }
                _ => return Err(Error::unsupported("unsupported transcription media data")),
            };
            with_transcription_hints(
                TranscriptionRequest::new(bytes, audio.media_type)?,
                self.language,
                self.prompt,
            )
        }
        .await
        .map_err(|error| contextualize_error(model.as_ref(), error))?;

        let state = CallState::with_base_options(model.as_ref(), request, options);
        TranscriptionCall { state }.transcribe().await
    }
}

impl_fluent_call!(TranscribeCall, TranscriptionResponse);

fn with_transcription_hints(
    mut request: TranscriptionRequest,
    language: Option<String>,
    prompt: Option<String>,
) -> Result<TranscriptionRequest, Error> {
    if let Some(language) = language {
        request = request.with_language(language)?;
    }
    if let Some(prompt) = prompt {
        request = request.with_prompt(prompt)?;
    }
    Ok(request)
}

fn invalid_provider_options(source: ProviderOptionError) -> Error {
    Error::invalid_input("provider options do not match the selected transcription model")
        .with_source(source)
}

#[cfg(feature = "transport")]
fn media_type_essence(media_type: &str) -> &str {
    media_type.split(';').next().unwrap_or_default().trim()
}

#[cfg(feature = "transport")]
fn validate_download_media_type(
    requested: &str,
    declared: Option<&str>,
    from_network: bool,
) -> Result<(), Error> {
    let declared = media_type_essence(declared.unwrap_or_default());
    let is_generic =
        declared.is_empty() || declared.eq_ignore_ascii_case("application/octet-stream");
    let matches_request = declared.eq_ignore_ascii_case(media_type_essence(requested));
    let is_network_audio = from_network
        && declared.split_once('/').is_some_and(|(kind, subtype)| {
            kind.eq_ignore_ascii_case("audio") && !subtype.is_empty()
        });
    if is_generic || matches_request || is_network_audio {
        return Ok(());
    }
    Err(Error::invalid_input(
        "downloaded audio media type does not match the transcription request",
    ))
}

#[cfg(feature = "transport")]
async fn download_audio(
    url: String,
    options: &CallOptions,
    max_bytes: Option<usize>,
) -> Result<DownloadedResource, Error> {
    static DOWNLOADER: LazyLock<Result<ResourceDownloader, TransportConfigError>> =
        LazyLock::new(|| ResourceDownloader::builder().build());

    if options.cancellation().is_cancelled() {
        return Err(Error::cancelled("resource download was cancelled"));
    }
    check_deadline(options)?;
    let downloader = DOWNLOADER.as_ref().map_err(|source| {
        Error::configuration("failed to configure the audio downloader").with_source(source)
    })?;
    let mut download_options =
        ResourceDownloadOptions::default().with_cancellation(options.cancellation().clone());
    if let Some(deadline) = options.deadline() {
        download_options = download_options.with_deadline(deadline);
    }
    if let Some(max_bytes) = max_bytes {
        download_options = download_options.with_max_bytes(max_bytes);
    }
    let model_limit_tighter = max_bytes.is_some_and(|limit| {
        limit <= siumai_transport::TransportLimits::default().max_response_bytes
    });
    downloader
        .download_public_url(url, download_options)
        .await
        .map_err(|error| {
            if model_limit_tighter && error.kind() == crate::ErrorKind::ResponseLimit {
                Error::new(
                    crate::ErrorKind::LimitExceeded,
                    "transcription audio exceeds model byte limit",
                )
                .with_source(error)
            } else {
                error
            }
        })
}

#[cfg(all(test, feature = "transport"))]
mod tests {
    use super::validate_download_media_type;
    use crate::ErrorKind;

    #[test]
    fn network_audio_accepts_audio_and_generic_types_and_rejects_non_audio_mismatches() {
        for declared in [
            None,
            Some(" "),
            Some(" Audio/X-WAV ; rate=8000 "),
            Some(" Application/Octet-Stream ; charset=binary "),
        ] {
            validate_download_media_type("audio/wav", declared, true).unwrap();
        }
        validate_download_media_type(" Video/WebM ; codecs=opus", Some("video/webm"), true)
            .unwrap();
        let error = validate_download_media_type("audio/wav", Some("text/html"), true).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
}
