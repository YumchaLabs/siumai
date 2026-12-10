use std::fmt;

use async_trait::async_trait;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use siumai_core::{
    CallOptions, Error, ImageEditInput, ImageEditModel, ImageEditRequest, ImageLimits,
    ImageRequest, ImageResponse, MaskSemantics, MediaData, Model, ModelDescriptor, ModelFamily,
    ModelOperation, ProviderOptionBindingRequirement, ProviderOptionError, TypedProviderOptions,
};
use siumai_transport::ProviderTransport;

use crate::image::{
    BedrockImageQuality, MAX_IMAGE_BYTES, PNG, generation_config, invoke_image, valid_prompt,
    validate_options,
};
use crate::models::{AMAZON_TITAN_IMAGE_GENERATOR_V2, base_model};
use crate::options::{rejected, typed_options};
use crate::{BEDROCK_INVOKE_API_MODE_ID, BEDROCK_PROVIDER_ID, http, image_mask};

/// How Bedrock composites the preserved region in an `OUTPAINTING` task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum BedrockOutpaintingMode {
    /// Permit changes near the edge of the preserved region to blend the result.
    Default,
    /// Preserve all pixels in the retained region.
    Precise,
}

/// Typed settings for Bedrock image editing. Setting `outpainting_mode` selects `OUTPAINTING`.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct BedrockImageEditOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outpainting_mode: Option<BedrockOutpaintingMode>,
    /// Describe the region to mask. May be used in place of the request's PNG mask.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask_prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub negative_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<BedrockImageQuality>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cfg_scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u32>,
}

impl fmt::Debug for BedrockImageEditOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BedrockImageEditOptions")
            .finish_non_exhaustive()
    }
}

impl BedrockImageEditOptions {
    pub fn with_outpainting_mode(mut self, mode: BedrockOutpaintingMode) -> Self {
        self.outpainting_mode = Some(mode);
        self
    }

    pub fn with_mask_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.mask_prompt = Some(prompt.into());
        self
    }
}

impl TypedProviderOptions for BedrockImageEditOptions {
    const NAMESPACE: &'static str = BEDROCK_PROVIDER_ID;
    const MODEL_FAMILY: ModelFamily = ModelFamily::ImageEdit;
    const API_MODE: Option<&'static str> = Some(BEDROCK_INVOKE_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_options(self.cfg_scale, self.seed, self.negative_text.as_deref())?;
        if self
            .mask_prompt
            .as_deref()
            .is_some_and(|prompt| !valid_prompt(prompt, 1024))
        {
            return Err(rejected(
                "mask_prompt",
                "expected a nonempty mask prompt up to 1024 characters",
            ));
        }
        Ok(())
    }

    fn binding_requirement(&self) -> ProviderOptionBindingRequirement {
        if self.mask_prompt.is_some() || self.negative_text.is_some() {
            ProviderOptionBindingRequirement::ConfiguredInstance
        } else {
            ProviderOptionBindingRequirement::Reusable
        }
    }
}

/// A native Nova Canvas or Titan Image edit model using `InvokeModel`.
///
/// Source images use PNG or JPEG bytes. The output PNG inherits the source dimensions.
/// Supply a binary grayscale or indexed PNG with white editable pixels, or use a mask prompt.
/// The adapter converts white editable pixels to Bedrock's black editable pixels before upload.
/// If no mask is supplied, `mask_prompt` defaults to the edit prompt.
#[derive(Debug, Clone)]
pub struct BedrockImageEditModel {
    transport: ProviderTransport,
    descriptor: ModelDescriptor,
}

impl BedrockImageEditModel {
    pub(crate) fn new(transport: ProviderTransport, descriptor: ModelDescriptor) -> Self {
        Self {
            transport,
            descriptor,
        }
    }
}

impl Model for BedrockImageEditModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl ImageEditModel for BedrockImageEditModel {
    fn limits(&self) -> ImageLimits {
        ImageLimits {
            max_outputs_per_call: Some(5),
        }
    }

    fn supported_mask_semantics(&self) -> Option<MaskSemantics> {
        Some(MaskSemantics::WhiteIsEditable)
    }

    async fn edit_image(
        &self,
        request: ImageEditRequest,
        options: CallOptions,
    ) -> Result<ImageResponse, Error> {
        async {
            let options = options.resolve_deadline()?;
            let image_request = ImageRequest::new(request.prompt())?.with_count(request.count())?;
            self.limits().validate(&image_request)?;
            let native: BedrockImageEditOptions = typed_options(&options, self)?;
            let body = encode(self.model_id().as_str(), &request, native)?;
            invoke_image(&self.transport, self, &image_request, &body, options).await
        }
        .await
        .map_err(|error| http::with_context(error, self, ModelOperation::EditImage))
    }
}

fn encode(
    model: &str,
    request: &ImageEditRequest,
    options: BedrockImageEditOptions,
) -> Result<Value, Error> {
    let [image] = request.images() else {
        return Err(Error::invalid_input(
            "Bedrock image edits require exactly one source image",
        ));
    };
    if request.size().is_some() {
        return Err(Error::unsupported(
            "Bedrock image edit dimensions are determined by the source image",
        ));
    }
    if request.format().is_some_and(|format| {
        !format.eq_ignore_ascii_case("png") && !format.eq_ignore_ascii_case(PNG)
    }) {
        return Err(Error::unsupported("Bedrock image edit output uses PNG"));
    }
    let limit = if base_model(model) == AMAZON_TITAN_IMAGE_GENERATOR_V2 {
        512
    } else {
        1024
    };
    if !valid_prompt(request.prompt(), limit)
        || [
            options.negative_text.as_deref(),
            options.mask_prompt.as_deref(),
        ]
        .into_iter()
        .flatten()
        .any(|text| !valid_prompt(text, limit))
    {
        return Err(Error::invalid_input(
            "Bedrock image edit text exceeds the model's text constraints",
        ));
    }
    if !image.media_type.eq_ignore_ascii_case(PNG)
        && !image.media_type.eq_ignore_ascii_case("image/jpeg")
    {
        return Err(Error::invalid_input(
            "Bedrock image edits require PNG or JPEG source images",
        ));
    }
    let image = input_bytes(image)?;
    let mut params = json!({"text": request.prompt()});
    if let Some(mask) = request.mask() {
        if mask.semantics != MaskSemantics::WhiteIsEditable {
            return Err(Error::invalid_input(
                "Bedrock image edits require white-is-editable mask semantics",
            ));
        }
        if options.mask_prompt.is_some() {
            return Err(Error::invalid_input(
                "Bedrock image edits accept either a PNG mask or a mask prompt",
            ));
        }
        if !mask.input.media_type.eq_ignore_ascii_case(PNG) {
            return Err(Error::invalid_input(
                "Bedrock image edit masks must use image/png",
            ));
        }
        params["maskImage"] =
            json!(STANDARD.encode(image_mask::to_bedrock_mask(input_bytes(&mask.input)?)?));
    } else {
        params["maskPrompt"] = json!(
            options
                .mask_prompt
                .as_deref()
                .unwrap_or_else(|| request.prompt())
        );
    }
    params["image"] = json!(STANDARD.encode(image));
    if let Some(negative_text) = options.negative_text {
        params["negativeText"] = json!(negative_text);
    }
    let config = generation_config(
        request.count(),
        options.quality,
        options.cfg_scale,
        options.seed,
    );
    Ok(if let Some(mode) = options.outpainting_mode {
        params["outPaintingMode"] = json!(mode);
        json!({"taskType": "OUTPAINTING", "outPaintingParams": params, "imageGenerationConfig": config})
    } else {
        json!({"taskType": "INPAINTING", "inPaintingParams": params, "imageGenerationConfig": config})
    })
}

fn input_bytes(input: &ImageEditInput) -> Result<&[u8], Error> {
    let MediaData::Bytes(bytes) = &input.data else {
        return Err(Error::invalid_input(
            "Bedrock image edits require image and mask bytes",
        ));
    };
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        return Err(Error::invalid_input(
            "Bedrock image edit input is empty or too large",
        ));
    }
    Ok(bytes)
}
