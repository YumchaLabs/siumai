use async_trait::async_trait;
use siumai_core::{
    CallOptions, Error, ErrorKind, ImageModel, ImageRequest, ImageResponse, Model, ModelDescriptor,
    ModelFamily, ModelId, ModelOperation, SpeechLimits, SpeechModel, SpeechRequest, SpeechResponse,
    TranscriptionLimits, TranscriptionModel, TranscriptionRequest, TranscriptionResponse,
};
use siumai_protocol_openai::{image, speech, transcription};
use siumai_transport::{MultipartBody, MultipartPart, RequestBody};

use crate::extension::v2::{DirectResponse, PreparedJsonBody};
use siumai_compat_core::http::model_error_context;

use super::super::native::{NativeModel, audio_file, request_error, response_request_id};
use super::AzureOpenAiProvider;

/// Buffered image generation bound to an Azure OpenAI deployment.
#[derive(Clone, Debug)]
pub struct AzureOpenAiImageModel {
    inner: NativeModel,
    deployment_in_path: bool,
}

impl AzureOpenAiImageModel {
    pub(super) fn new(provider: &AzureOpenAiProvider, model: ModelId) -> Self {
        Self {
            inner: NativeModel::new(
                &provider.inner,
                &provider.image_scope,
                model,
                ModelFamily::Image,
            ),
            deployment_in_path: provider.fixed_deployment.is_some(),
        }
    }
}

impl Model for AzureOpenAiImageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.inner.descriptor()
    }
}

#[async_trait]
impl ImageModel for AzureOpenAiImageModel {
    async fn generate_image(
        &self,
        request: ImageRequest,
        call: CallOptions,
    ) -> Result<ImageResponse, Error> {
        let operation = ModelOperation::GenerateImage;
        let context = model_error_context(operation, self.descriptor());
        async {
            let call = call.resolve_deadline().map_err(Error::from)?;
            self.inner.require_no_options(&call)?;
            let mut body = image::encode_image_request(
                &request,
                self.model_id(),
                &image::ImageGenerationConfig::default(),
            )?;
            if self.deployment_in_path
                && let Some(body) = body.as_object_mut()
            {
                body.shift_remove("model");
            }
            let body =
                PreparedJsonBody::new(&self.inner.transport, &body).map_err(request_error)?;
            let model = self.model_id().clone();
            self.inner
                .post_json(
                    image::TARGET,
                    operation,
                    body,
                    call,
                    move |response: DirectResponse<'_>| {
                        let mut decoded =
                            image::decode_image_response(response.body(), &request, &model, None)?;
                        decoded.metadata.request_id = response_request_id(response.headers());
                        Ok(decoded)
                    },
                )
                .await
        }
        .await
        .map_err(|error| error.with_context(context))
    }
}

/// Buffered text-to-speech bound to an Azure OpenAI deployment.
#[derive(Clone, Debug)]
pub struct AzureOpenAiSpeechModel {
    inner: NativeModel,
    deployment_in_path: bool,
}

impl AzureOpenAiSpeechModel {
    pub(super) fn new(provider: &AzureOpenAiProvider, model: ModelId) -> Self {
        Self {
            inner: NativeModel::new(
                &provider.inner,
                &provider.speech_scope,
                model,
                ModelFamily::Speech,
            ),
            deployment_in_path: provider.fixed_deployment.is_some(),
        }
    }
}

impl Model for AzureOpenAiSpeechModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.inner.descriptor()
    }
}

#[async_trait]
impl SpeechModel for AzureOpenAiSpeechModel {
    fn limits(&self) -> SpeechLimits {
        SpeechLimits {
            max_text_bytes: Some(self.inner.transport.limits().max_request_bytes),
            max_text_chars: Some(4096),
        }
    }

    async fn synthesize(
        &self,
        request: SpeechRequest,
        call: CallOptions,
    ) -> Result<SpeechResponse, Error> {
        let context = model_error_context(ModelOperation::SynthesizeSpeech, self.descriptor());
        async {
            let call = call.resolve_deadline().map_err(Error::from)?;
            self.inner.require_no_options(&call)?;
            self.limits().validate(&request)?;
            if request.language().is_some() {
                return Err(Error::unsupported(
                    "Azure OpenAI speech has no language override",
                ));
            }
            let voice = request
                .voice()
                .ok_or_else(|| Error::invalid_input("Azure OpenAI speech requires a voice"))?;
            if voice.trim() != voice || voice.chars().any(char::is_control) {
                return Err(Error::invalid_input("Azure OpenAI speech voice is invalid"));
            }
            if request
                .speed()
                .is_some_and(|speed| !(0.25..=4.0).contains(&speed))
            {
                return Err(Error::invalid_input(
                    "Azure OpenAI speech speed must be between 0.25 and 4.0",
                ));
            }
            use speech::SpeechFormat;
            let format = match request.format() {
                None | Some("mp3") => SpeechFormat::Mp3,
                Some("opus") => SpeechFormat::Opus,
                Some("aac") => SpeechFormat::Aac,
                Some("flac") => SpeechFormat::Flac,
                Some("wav") => SpeechFormat::Wav,
                Some("pcm") => SpeechFormat::Pcm,
                Some(_) => {
                    return Err(Error::unsupported(
                        "Azure OpenAI speech format is unsupported",
                    ));
                }
            };
            let mut body = speech::encode_speech_request(
                self.model_id(),
                request.text(),
                &speech::SpeechConfig {
                    voice: voice.to_owned(),
                    format,
                    speed: request.speed(),
                    instructions: request.instructions().map(str::to_owned),
                },
            )?;
            if self.deployment_in_path
                && let Some(body) = body.as_object_mut()
            {
                body.shift_remove("model");
            }
            let response = self
                .inner
                .post(
                    speech::TARGET,
                    "audio/*",
                    RequestBody::json(&body).map_err(request_error)?,
                    call,
                )
                .await?;
            let (_, headers, body) = response.into_parts();
            let media_type = match headers.get(&http::header::CONTENT_TYPE) {
                None => format.media_type().to_owned(),
                Some(value) => {
                    let essence = value
                        .to_str()
                        .ok()
                        .map(super::super::native::mime_essence)
                        .map(str::to_ascii_lowercase);
                    match essence.as_deref() {
                        Some("application/octet-stream") => format.media_type().to_owned(),
                        Some(value)
                            if value
                                .strip_prefix("audio/")
                                .is_some_and(|subtype| !subtype.is_empty()) =>
                        {
                            value.to_owned()
                        }
                        _ => {
                            return Err(Error::new(
                                ErrorKind::Protocol,
                                "Azure OpenAI speech returned a non-audio Content-Type",
                            ));
                        }
                    }
                }
            };
            let mut decoded = speech::decode_speech_response(body, self.model_id(), &media_type)?;
            decoded.metadata.request_id = response_request_id(&headers);
            Ok::<_, Error>(decoded)
        }
        .await
        .map_err(|error| error.with_context(context))
    }
}

/// Final-result audio transcription bound to an Azure OpenAI deployment.
#[derive(Clone, Debug)]
pub struct AzureOpenAiTranscriptionModel {
    inner: NativeModel,
    deployment_in_path: bool,
}

impl AzureOpenAiTranscriptionModel {
    pub(super) fn new(provider: &AzureOpenAiProvider, model: ModelId) -> Self {
        Self {
            inner: NativeModel::new(
                &provider.inner,
                &provider.transcription_scope,
                model,
                ModelFamily::Transcription,
            ),
            deployment_in_path: provider.fixed_deployment.is_some(),
        }
    }
}

impl Model for AzureOpenAiTranscriptionModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.inner.descriptor()
    }
}

#[async_trait]
impl TranscriptionModel for AzureOpenAiTranscriptionModel {
    fn limits(&self) -> TranscriptionLimits {
        TranscriptionLimits {
            max_audio_bytes: Some(self.inner.transport.limits().max_request_bytes),
            max_duration_seconds: None,
        }
    }

    async fn transcribe(
        &self,
        request: TranscriptionRequest,
        call: CallOptions,
    ) -> Result<TranscriptionResponse, Error> {
        let context = model_error_context(ModelOperation::Transcribe, self.descriptor());
        async {
            let call = call.resolve_deadline().map_err(Error::from)?;
            self.inner.require_no_options(&call)?;
            self.limits().validate(&request)?;
            let fields = transcription::encode_transcription_fields(
                &request,
                self.model_id(),
                &transcription::TranscriptionConfig::default(),
            );
            let mut parts = vec![audio_file(&request)?];
            for field in fields
                .into_iter()
                .filter(|field| !self.deployment_in_path || field.name() != "model")
            {
                parts.push(
                    MultipartPart::field(field.name(), field.value().as_bytes().to_vec())
                        .map_err(request_error)?,
                );
            }
            let response = self
                .inner
                .post(
                    transcription::TARGET,
                    "application/json",
                    RequestBody::multipart(MultipartBody::new(parts)),
                    call,
                )
                .await?;
            let mut decoded =
                transcription::decode_transcription_response(response.body(), self.model_id())?;
            decoded.metadata.request_id = response_request_id(response.headers());
            Ok::<_, Error>(decoded)
        }
        .await
        .map_err(|error| error.with_context(context))
    }
}
