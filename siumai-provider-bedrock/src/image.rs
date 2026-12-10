use std::fmt;

use async_trait::async_trait;
use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use siumai_core::{
    CallOptions, Error, ErrorKind, ImageArtifact, ImageLimits, ImageModel, ImageRequest,
    ImageResponse, MediaData, Model, ModelDescriptor, ModelFamily, ModelOperation,
    ProviderOptionBindingRequirement, ProviderOptionError, TypedProviderOptions, Usage,
};
use siumai_transport::{ProviderTransport, ReplaySafety};

use crate::{
    BEDROCK_PROVIDER_ID, http,
    models::{AMAZON_NOVA_CANVAS, AMAZON_TITAN_IMAGE_GENERATOR_V2, base_model},
    options::{rejected, typed_options},
};

pub(crate) const PNG: &str = "image/png";
pub(crate) const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
pub(crate) const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const MAX_SEED: u32 = 2_147_483_646;
// Historical Titan Image Generator G1 TEXT_IMAGE resolutions from AWS.
const TITAN_IMAGE_SIZES: &[(u32, u32)] = &[
    (1024, 1024),
    (768, 768),
    (512, 512),
    (768, 1152),
    (384, 576),
    (1152, 768),
    (576, 384),
    (768, 1280),
    (384, 640),
    (1280, 768),
    (640, 384),
    (896, 1152),
    (448, 576),
    (1152, 896),
    (576, 448),
    (768, 1408),
    (384, 704),
    (1408, 768),
    (704, 384),
    (640, 1408),
    (320, 704),
    (1408, 640),
    (704, 320),
    (1152, 640),
    (1173, 640),
];

/// TEXT_IMAGE settings shared by Nova Canvas and Titan Image Generator.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct BedrockImageOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<BedrockImageQuality>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cfg_scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub negative_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub style: Option<BedrockImageStyle>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u32>,
}

impl fmt::Debug for BedrockImageOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BedrockImageOptions")
            .finish_non_exhaustive()
    }
}

impl TypedProviderOptions for BedrockImageOptions {
    const NAMESPACE: &'static str = BEDROCK_PROVIDER_ID;
    const MODEL_FAMILY: ModelFamily = ModelFamily::Image;

    fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_options(self.cfg_scale, self.seed, self.negative_text.as_deref())
    }

    fn binding_requirement(&self) -> ProviderOptionBindingRequirement {
        if self.negative_text.is_none() {
            ProviderOptionBindingRequirement::Reusable
        } else {
            ProviderOptionBindingRequirement::ConfiguredInstance
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BedrockImageQuality {
    Standard,
    Premium,
}

/// Visual styles from the Nova Canvas TEXT_IMAGE contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum BedrockImageStyle {
    #[serde(rename = "3D_ANIMATED_FAMILY_FILM")]
    AnimatedFamilyFilm3d,
    DesignSketch,
    FlatVectorIllustration,
    GraphicNovelIllustration,
    Maximalism,
    MidcenturyRetro,
    Photorealism,
    SoftDigitalPainting,
}

/// A native Bedrock TEXT_IMAGE model.
#[derive(Debug, Clone)]
pub struct BedrockImageModel {
    transport: ProviderTransport,
    descriptor: ModelDescriptor,
}

impl BedrockImageModel {
    pub(crate) fn new(transport: ProviderTransport, descriptor: ModelDescriptor) -> Self {
        Self {
            transport,
            descriptor,
        }
    }

    async fn invoke(
        &self,
        request: ImageRequest,
        options: CallOptions,
    ) -> Result<ImageResponse, Error> {
        let options = options.resolve_deadline().map_err(Error::from)?;
        self.limits().validate(&request)?;
        let native: BedrockImageOptions = typed_options(&options, self)?;
        let body = encode(self.model_id().as_str(), &request, native)?;
        invoke_image(&self.transport, self, &request, &body, options).await
    }
}

impl Model for BedrockImageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl ImageModel for BedrockImageModel {
    fn limits(&self) -> ImageLimits {
        ImageLimits {
            max_outputs_per_call: Some(5),
        }
    }

    async fn generate_image(
        &self,
        request: ImageRequest,
        options: CallOptions,
    ) -> Result<ImageResponse, Error> {
        self.invoke(request, options)
            .await
            .map_err(|error| http::with_context(error, self, ModelOperation::GenerateImage))
    }
}

pub(crate) async fn invoke_image(
    transport: &ProviderTransport,
    model: &impl Model,
    request: &ImageRequest,
    body: &Value,
    options: CallOptions,
) -> Result<ImageResponse, Error> {
    let plan = http::plan(
        model,
        "invoke",
        "application/json",
        body,
        ReplaySafety::Never,
    )?;
    let (status, headers, bytes) = transport.execute(plan, options).await?.into_parts();
    if !status.is_success() {
        return Err(http::response_error(status, &headers, &bytes));
    }
    let wire: ImageOutput = http::decode_json(&bytes)?;
    if wire.images.len() > request.count() as usize {
        return Err(Error::protocol_violation(
            "Bedrock returned more images than requested",
        ));
    }
    if wire.error.is_some() {
        if wire.images.is_empty() {
            return Err(Error::new(
                ErrorKind::Provider,
                "Bedrock image generation reported an in-band failure",
            ));
        }
        if wire.images.len() == request.count() as usize {
            return Err(Error::protocol_violation(
                "Bedrock reported an image generation error alongside all requested images",
            ));
        }
    }
    let images = wire
        .images
        .into_iter()
        .map(decode_image)
        .collect::<Result<_, _>>()?;
    let response = ImageResponse {
        images,
        metadata: http::metadata(model, &headers),
        usage: Usage::default(),
        warnings: Vec::new(),
        provider: Default::default(),
    };
    response.validate(request)?;
    Ok(response)
}

pub(crate) fn valid_prompt(text: &str, limit: usize) -> bool {
    !text.trim().is_empty() && text.chars().take(limit + 1).count() <= limit
}

pub(crate) fn validate_options(
    cfg_scale: Option<f64>,
    seed: Option<u32>,
    negative_text: Option<&str>,
) -> Result<(), ProviderOptionError> {
    if cfg_scale.is_some_and(|scale| !(1.1..=10.0).contains(&scale)) {
        return Err(rejected(
            "cfg_scale",
            "expected a finite value between 1.1 and 10",
        ));
    }
    if seed.is_some_and(|seed| seed > MAX_SEED) {
        return Err(rejected(
            "seed",
            "the seed exceeds the Bedrock image model range",
        ));
    }
    if negative_text.is_some_and(|text| !valid_prompt(text, 1024)) {
        return Err(rejected(
            "negative_text",
            "expected nonempty negative text up to 1024 characters",
        ));
    }
    Ok(())
}

fn encode(
    model: &str,
    request: &ImageRequest,
    options: BedrockImageOptions,
) -> Result<Value, Error> {
    if request.format().is_some_and(|format| {
        !format.eq_ignore_ascii_case("png") && !format.eq_ignore_ascii_case(PNG)
    }) {
        return Err(Error::unsupported("Bedrock TEXT_IMAGE output uses PNG"));
    }
    let model = base_model(model);
    let titan = model.starts_with("amazon.titan-image-generator-v");
    let limit = if titan { 512 } else { 1024 };
    if !valid_prompt(request.prompt(), limit)
        || options
            .negative_text
            .as_ref()
            .is_some_and(|text| !valid_prompt(text, limit))
    {
        return Err(Error::invalid_input(
            "Bedrock image prompt exceeds the model's text constraints",
        ));
    }
    let mut params = json!({"text": request.prompt()});
    if let Some(negative) = options.negative_text {
        params["negativeText"] = json!(negative);
    }
    if let Some(style) = options.style {
        if titan {
            return Err(Error::unsupported(
                "Titan Image Generator does not accept Nova Canvas visual styles",
            ));
        }
        params["style"] = json!(style);
    }
    let mut config = generation_config(
        request.count(),
        options.quality,
        options.cfg_scale,
        options.seed,
    );
    if let Some(size) = request.size() {
        let (width, height) = (size.width(), size.height());
        if model == AMAZON_NOVA_CANVAS {
            let [short, long] = [width.min(height), width.max(height)];
            if short < 320
                || long > 4096
                || width % 16 != 0
                || height % 16 != 0
                || long > short * 4
                || width * height >= 4_194_304
            {
                return Err(Error::unsupported(
                    "image dimensions are outside Nova Canvas's supported resolutions",
                ));
            }
        } else if model == AMAZON_TITAN_IMAGE_GENERATOR_V2
            && !TITAN_IMAGE_SIZES.contains(&(width, height))
        {
            return Err(Error::unsupported(
                "image dimensions are outside Titan Image Generator v2's supported resolutions",
            ));
        }
        config["width"] = json!(width);
        config["height"] = json!(height);
    }
    Ok(
        json!({"taskType": "TEXT_IMAGE", "textToImageParams": params, "imageGenerationConfig": config}),
    )
}

pub(crate) fn generation_config(
    count: u32,
    quality: Option<BedrockImageQuality>,
    cfg_scale: Option<f64>,
    seed: Option<u32>,
) -> Value {
    let mut config = json!({"numberOfImages": count});
    if let Some(quality) = quality {
        config["quality"] = json!(quality);
    }
    if let Some(cfg_scale) = cfg_scale {
        config["cfgScale"] = json!(cfg_scale);
    }
    if let Some(seed) = seed {
        config["seed"] = json!(seed);
    }
    config
}

fn decode_image(encoded: String) -> Result<ImageArtifact, Error> {
    let too_large = || {
        Error::new(
            ErrorKind::ResponseLimit,
            "Bedrock image exceeds the decoded size limit",
        )
    };
    if encoded.len() > base64::encoded_len(MAX_IMAGE_BYTES, true).unwrap_or(0) {
        return Err(too_large());
    }
    let bytes = STANDARD.decode(encoded).map_err(|source| {
        Error::protocol_violation("invalid base64 in a Bedrock image").with_source(source)
    })?;
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(too_large());
    }
    if !bytes.starts_with(PNG_SIGNATURE) || bytes.len() <= PNG_SIGNATURE.len() {
        return Err(Error::protocol_violation(
            "Bedrock returned an invalid PNG artifact",
        ));
    }
    Ok(ImageArtifact {
        media_type: PNG.to_owned(),
        data: MediaData::Bytes(bytes.into()),
        revised_prompt: None,
    })
}

#[derive(Deserialize)]
struct ImageOutput {
    #[serde(default)]
    images: Vec<String>,
    error: Option<serde::de::IgnoredAny>,
}
