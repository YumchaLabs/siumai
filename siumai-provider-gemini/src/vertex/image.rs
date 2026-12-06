use std::fmt;

use async_trait::async_trait;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use siumai_core::{
    CallOptions, Error, ImageArtifact, ImageLimits, ImageModel, ImageRequest, ImageResponse,
    MediaData, Model, ModelDescriptor, ModelOperation, Usage,
};
use siumai_transport::ReplaySafety;

use super::predict::{PredictModel, PredictRequest};

/// Lightweight image generation handle for Imagen on the Vertex AI `predict` API.
#[derive(Clone)]
pub struct VertexGeminiImageModel(pub(super) PredictModel);

impl VertexGeminiImageModel {
    async fn generate(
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
        let body = PredictRequest {
            instances: [ImageInstance {
                prompt: request.prompt(),
            }],
            parameters: ImageParameters {
                sample_count: request.count(),
                output_options: mime_type.map(|mime_type| OutputOptions { mime_type }),
            },
        };
        let (predictions, metadata) = self
            .0
            .predict::<ImagePrediction>(&body, options, ReplaySafety::Never)
            .await?;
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
            max_outputs_per_call: Some(4),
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
