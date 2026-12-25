use std::fmt;

use async_trait::async_trait;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use http::Method;
use http::header::{ACCEPT, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use siumai_core::{
    CallOptions, Error, ErrorKind, ImageArtifact, ImageLimits, ImageModel, ImageRequest,
    ImageResponse, MediaData, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation,
    ProviderOptionError, ProviderOptionSelection, ResponseMetadata, TypedProviderOptions, Usage,
};
use siumai_protocol_gemini::generate_content::decode_usage_metadata;
use siumai_transport::{ReplaySafety, RequestBody, RequestBuildError, RequestHeaders, RequestPlan};

use crate::http::{response_error, response_request_id};
use crate::options::{GeminiImageAspectRatio, GeminiImageSize};

use super::endpoint::model_target;
use super::predict::{PredictModel, PredictRequest};
use super::profile::VERTEX_GEMINI_PROVIDER_ID;

/// Person-generation policy for Vertex Gemini image generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum VertexGeminiPersonGeneration {
    DontAllow,
    AllowAdult,
    AllowAll,
}

impl VertexGeminiPersonGeneration {
    const fn as_wire_str(self) -> &'static str {
        match self {
            Self::DontAllow => "dont_allow",
            Self::AllowAdult => "allow_adult",
            Self::AllowAll => "allow_all",
        }
    }
}

/// Typed image generation options for Gemini image models on Vertex AI (`:generateContent`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VertexGeminiImageOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<GeminiImageAspectRatio>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_size: Option<GeminiImageSize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub person_generation: Option<VertexGeminiPersonGeneration>,
}

impl VertexGeminiImageOptions {
    pub const fn new() -> Self {
        Self {
            aspect_ratio: None,
            image_size: None,
            person_generation: None,
        }
    }

    pub const fn with_aspect_ratio(mut self, aspect_ratio: GeminiImageAspectRatio) -> Self {
        self.aspect_ratio = Some(aspect_ratio);
        self
    }

    pub const fn with_image_size(mut self, image_size: GeminiImageSize) -> Self {
        self.image_size = Some(image_size);
        self
    }

    pub const fn with_person_generation(
        mut self,
        person_generation: VertexGeminiPersonGeneration,
    ) -> Self {
        self.person_generation = Some(person_generation);
        self
    }
}

impl TypedProviderOptions for VertexGeminiImageOptions {
    const NAMESPACE: &'static str = VERTEX_GEMINI_PROVIDER_ID;
    const MODEL_FAMILY: ModelFamily = ModelFamily::Image;
    const API_MODE: Option<&'static str> = None;
}

/// Lightweight image generation handle for Gemini (`:generateContent`) and Imagen (`:predict`) on Vertex AI.
#[derive(Clone)]
pub struct VertexGeminiImageModel(pub(super) PredictModel);

impl VertexGeminiImageModel {
    fn is_gemini_model(&self) -> bool {
        self.model_id().as_str().starts_with("gemini-")
    }

    async fn generate(
        &self,
        request: ImageRequest,
        options: CallOptions,
    ) -> Result<ImageResponse, Error> {
        if self.is_gemini_model() {
            self.generate_via_generate_content(request, options).await
        } else {
            self.generate_via_predict(request, options).await
        }
    }

    async fn generate_via_generate_content(
        &self,
        request: ImageRequest,
        options: CallOptions,
    ) -> Result<ImageResponse, Error> {
        let options = options.resolve_deadline()?;
        self.limits().validate(&request)?;
        if request.size().is_some() {
            return Err(Error::unsupported(
                "Vertex Gemini image models use aspect_ratio and image_size instead of exact pixel dimensions",
            ));
        }
        let selection = options.provider_options_for(self).map_err(option_error)?;
        let typed = merge_image_options(&selection).map_err(option_error)?;

        let aspect_ratio = resolve_aspect_ratio(request.aspect_ratio(), typed.aspect_ratio)?;
        let mime_type = request
            .format()
            .map(requested_gemini_media_type)
            .transpose()?;
        let seed = request
            .seed()
            .map(|seed| {
                if seed > i32::MAX as u64 {
                    Err(Error::invalid_input(
                        "Vertex Gemini image seed exceeds the signed 32-bit integer range",
                    ))
                } else {
                    Ok(seed)
                }
            })
            .transpose()?;

        let mut image_config = Map::new();
        if let Some(aspect_ratio) = aspect_ratio {
            image_config.insert("aspectRatio".to_string(), Value::String(aspect_ratio));
        }
        if let Some(image_size) = typed.image_size {
            image_config.insert(
                "imageSize".to_string(),
                Value::String(image_size.as_wire_str().to_string()),
            );
        }
        if let Some(person_generation) = typed.person_generation {
            image_config.insert(
                "personGeneration".to_string(),
                Value::String(person_generation.as_wire_str().to_string()),
            );
        }
        if let Some(mime_type) = mime_type {
            image_config.insert(
                "outputMimeType".to_string(),
                Value::String(mime_type.to_string()),
            );
        }

        let mut generation_config = Map::new();
        generation_config.insert("responseModalities".to_string(), json!(["IMAGE"]));
        if !image_config.is_empty() {
            generation_config.insert("imageConfig".to_string(), Value::Object(image_config));
        }
        if let Some(seed) = seed {
            generation_config.insert("seed".to_string(), Value::from(seed));
        }

        let body = json!({
            "contents": [{
                "role": "user",
                "parts": [{"text": request.prompt()}],
            }],
            "generationConfig": Value::Object(generation_config),
        });
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
            .map_err(request_build_error)?;
        let target =
            model_target(self.model_id(), "generateContent").map_err(request_build_error)?;
        let plan = RequestPlan::new(Method::POST, target)
            .with_headers(headers)
            .with_body(RequestBody::json(&body).map_err(request_build_error)?)
            .with_replay_safety(ReplaySafety::Never)
            .map_err(request_build_error)?;
        let response = self.0.transport().execute(plan, options).await?;
        if !response.status().is_success() {
            return Err(response_error(
                response,
                "Vertex AI rejected the Gemini image generateContent request",
            ));
        }
        let (_, headers, body) = response.into_parts();
        let wire: Value = serde_json::from_slice(&body).map_err(|source| {
            Error::protocol_violation("Vertex AI returned malformed Gemini image JSON")
                .with_source(source)
        })?;
        let images = decode_generate_content_images(&wire, mime_type)?;
        let usage = wire
            .get("usageMetadata")
            .filter(|value| !value.is_null())
            .map(decode_usage_metadata)
            .transpose()?
            .unwrap_or_default();
        let response_model = wire
            .get("modelVersion")
            .and_then(Value::as_str)
            .and_then(|value| ModelId::new(value).ok())
            .unwrap_or_else(|| self.model_id().clone());
        let response_id = wire
            .get("responseId")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty() && value.len() <= 4096)
            .map(str::to_owned);
        let response = ImageResponse {
            images,
            metadata: ResponseMetadata {
                response_id,
                request_id: response_request_id(&headers),
                model: Some(response_model),
            },
            usage,
            warnings: Vec::new(),
            provider: Default::default(),
        };
        response.validate(&request)?;
        Ok(response)
    }

    async fn generate_via_predict(
        &self,
        request: ImageRequest,
        options: CallOptions,
    ) -> Result<ImageResponse, Error> {
        let options = options.resolve_deadline()?;
        self.limits().validate(&request)?;
        if request.size().is_some() {
            return Err(Error::unsupported(
                "Vertex Imagen does not accept exact pixel dimensions",
            ));
        }
        let mime_type = request.format().map(requested_media_type).transpose()?;
        let aspect_ratio = request
            .aspect_ratio()
            .map(validate_aspect_ratio)
            .transpose()?;
        let seed = request
            .seed()
            .map(|seed| {
                u32::try_from(seed).map_err(|_| {
                    Error::invalid_input(
                        "Vertex Imagen seed must fit in an unsigned 32-bit integer",
                    )
                })
            })
            .transpose()?;
        let body = PredictRequest {
            instances: [ImageInstance {
                prompt: request.prompt(),
            }],
            parameters: ImageParameters {
                sample_count: request.count(),
                output_options: mime_type.map(|mime_type| OutputOptions { mime_type }),
                aspect_ratio,
                seed,
            },
        };
        let (predictions, metadata) = self.0.predict::<ImagePrediction>(&body, options).await?;
        let mut images = Vec::new();
        for prediction in predictions {
            if let Some(image) = prediction.into_artifact(mime_type)? {
                images.push(image);
            }
        }
        let response = ImageResponse {
            images,
            metadata,
            usage: Usage::default(),
            warnings: Vec::new(),
            provider: Default::default(),
        };
        response.validate(&request)?;
        Ok(response)
    }
}

impl fmt::Debug for VertexGeminiImageModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VertexGeminiImageModel")
            .field("descriptor", self.descriptor())
            .finish()
    }
}

impl Model for VertexGeminiImageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.0.descriptor()
    }
}

#[async_trait]
impl ImageModel for VertexGeminiImageModel {
    fn limits(&self) -> ImageLimits {
        ImageLimits {
            max_outputs_per_call: Some(if self.is_gemini_model() { 1 } else { 4 }),
        }
    }

    async fn generate_image(
        &self,
        request: ImageRequest,
        options: CallOptions,
    ) -> Result<ImageResponse, Error> {
        self.generate(request, options)
            .await
            .map_err(|error| self.0.contextualize(ModelOperation::GenerateImage, error))
    }
}

fn merge_image_options(
    selection: &ProviderOptionSelection<'_>,
) -> Result<VertexGeminiImageOptions, ProviderOptionError> {
    if selection.raw_override().is_some() {
        return Err(ProviderOptionError::Rejected {
            path: "$".to_string(),
            reason: "Vertex Gemini image generation only accepts typed provider options"
                .to_string(),
        });
    }
    let mut merged = VertexGeminiImageOptions::new();
    for options in selection.typed() {
        let value: VertexGeminiImageOptions =
            serde_json::from_value(Value::Object(options.value().clone())).map_err(|_| {
                ProviderOptionError::Rejected {
                    path: VERTEX_GEMINI_PROVIDER_ID.to_string(),
                    reason: "options do not match the Vertex Gemini image schema".to_string(),
                }
            })?;
        value.validate()?;
        if value.aspect_ratio.is_some() {
            merged.aspect_ratio = value.aspect_ratio;
        }
        if value.image_size.is_some() {
            merged.image_size = value.image_size;
        }
        if value.person_generation.is_some() {
            merged.person_generation = value.person_generation;
        }
    }
    Ok(merged)
}

fn option_error(source: ProviderOptionError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "provider options are invalid for Vertex Gemini image generation",
    )
    .with_source(source)
}

fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Vertex Gemini image request violates the transport contract",
    )
    .with_source(source)
}

fn validate_aspect_ratio(value: &str) -> Result<String, Error> {
    let valid = value.len() <= 16
        && value.split_once(':').is_some_and(|(w, h)| {
            !w.is_empty()
                && !h.is_empty()
                && w.bytes().all(|b| b.is_ascii_digit())
                && h.bytes().all(|b| b.is_ascii_digit())
                && w.parse::<u32>().is_ok_and(|n| n > 0)
                && h.parse::<u32>().is_ok_and(|n| n > 0)
        });
    if !valid {
        return Err(Error::invalid_input(
            "Vertex image aspect ratio must be a positive width:height ratio such as 16:9",
        ));
    }
    Ok(value.to_string())
}

fn resolve_aspect_ratio(
    portable: Option<&str>,
    typed: Option<GeminiImageAspectRatio>,
) -> Result<Option<String>, Error> {
    match (portable, typed) {
        (Some(portable), Some(typed)) => {
            let portable = validate_aspect_ratio(portable)?;
            if portable != typed.as_wire_str() {
                return Err(Error::invalid_input(
                    "Vertex Gemini image aspect_ratio conflicts with typed provider options",
                ));
            }
            Ok(Some(portable))
        }
        (Some(portable), None) => Ok(Some(validate_aspect_ratio(portable)?)),
        (None, Some(typed)) => Ok(Some(typed.as_wire_str().to_string())),
        (None, None) => Ok(None),
    }
}

fn decode_generate_content_images(
    wire: &Value,
    requested_type: Option<&str>,
) -> Result<Vec<ImageArtifact>, Error> {
    let candidates = wire
        .get("candidates")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            Error::protocol_violation("Vertex Gemini image response omitted its candidates")
        })?;
    let mut images = Vec::new();
    for candidate in candidates {
        let Some(parts) = candidate
            .get("content")
            .and_then(|content| content.get("parts"))
            .and_then(Value::as_array)
        else {
            continue;
        };
        for part in parts {
            if part.get("thought").and_then(Value::as_bool) == Some(true) {
                continue;
            }
            let Some(inline) = part.get("inlineData").and_then(Value::as_object) else {
                continue;
            };
            let media_type = inline
                .get("mimeType")
                .and_then(Value::as_str)
                .filter(|value| value.starts_with("image/"))
                .ok_or_else(|| {
                    Error::protocol_violation(
                        "Vertex Gemini image response omitted a valid image MIME type",
                    )
                })?;
            if requested_type.is_some_and(|expected| expected != media_type) {
                return Err(Error::protocol_violation(
                    "Vertex Gemini image response returned an unexpected image MIME type",
                ));
            }
            let encoded = inline
                .get("data")
                .and_then(Value::as_str)
                .filter(|data| !data.is_empty())
                .ok_or_else(|| {
                    Error::protocol_violation(
                        "Vertex Gemini image response omitted inline image bytes",
                    )
                })?;
            let bytes = STANDARD.decode(encoded).map_err(|source| {
                Error::protocol_violation("Vertex Gemini image response contained invalid base64")
                    .with_source(source)
            })?;
            images.push(ImageArtifact {
                media_type: media_type.to_string(),
                data: MediaData::Bytes(bytes.into()),
                revised_prompt: None,
            });
        }
    }
    if images.is_empty() {
        return Err(Error::protocol_violation(
            "Vertex Gemini image response contained no generated image parts",
        ));
    }
    Ok(images)
}

fn requested_gemini_media_type(format: &str) -> Result<&'static str, Error> {
    match format.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" | "image/jpeg" => Ok("image/jpeg"),
        "png" | "image/png" => Ok("image/png"),
        "webp" | "image/webp" => Ok("image/webp"),
        _ => Err(Error::unsupported(
            "Vertex Gemini image generation accepts PNG, JPEG, or WebP output",
        )),
    }
}

fn requested_media_type(format: &str) -> Result<&'static str, Error> {
    match format.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" | "image/jpeg" => Ok("image/jpeg"),
        "png" | "image/png" => Ok("image/png"),
        _ => Err(Error::unsupported(
            "Vertex Imagen accepts PNG or JPEG image output",
        )),
    }
}

#[derive(Serialize)]
struct ImageInstance<'a> {
    prompt: &'a str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ImageParameters {
    sample_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_options: Option<OutputOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    aspect_ratio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u32>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct OutputOptions {
    mime_type: &'static str,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ImagePrediction {
    bytes_base64_encoded: Option<String>,
    mime_type: Option<String>,
    prompt: Option<String>,
    rai_filtered_reason: Option<String>,
}

impl ImagePrediction {
    fn into_artifact(self, requested_type: Option<&str>) -> Result<Option<ImageArtifact>, Error> {
        let Some(encoded) = self.bytes_base64_encoded else {
            if self.rai_filtered_reason.is_some() {
                return Ok(None);
            }
            return Err(Error::protocol_violation(
                "Vertex Imagen prediction omitted its image bytes",
            ));
        };
        let media_type = self
            .mime_type
            .filter(|value| value.starts_with("image/"))
            .ok_or_else(|| {
                Error::protocol_violation("Vertex Imagen prediction omitted its image media type")
            })?;
        if requested_type.is_some_and(|expected| expected != media_type) {
            return Err(Error::protocol_violation(
                "Vertex Imagen returned an unexpected image media type",
            ));
        }
        let bytes = STANDARD.decode(encoded).map_err(|source| {
            Error::protocol_violation("Vertex Imagen returned invalid base64 image bytes")
                .with_source(source)
        })?;
        Ok(Some(ImageArtifact {
            media_type,
            data: MediaData::Bytes(bytes.into()),
            revised_prompt: self.prompt,
        }))
    }
}
