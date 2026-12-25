//! OpenAI portable non-streaming image generation model.

use std::sync::Arc;

use async_trait::async_trait;
use http::Method;
use http::header::{ACCEPT, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{
    CallOptions, Error, ErrorContext, ErrorKind, ImageLimits, ImageModel, ImageRequest,
    ImageResponse, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation,
    ProviderOptionError, ProviderOptionSelection, ProviderOptions, ProviderScope,
    TypedProviderOptions,
};
use siumai_protocol_openai::image::{
    API_MODE_ID, ImageBackground, ImageGenerationConfig, ImageGenerationExtras, ImageModeration,
    ImageOutputFormat, ImageQuality, ImageResponseFormat, ImageStyle, ImageSvgConfig,
    ImageSvgReasoning, TARGET, decode_image_response, encode_image_request_with_extras,
};
use siumai_transport::{ReplaySafety, RequestBody, RequestHeaders, RequestPlan, RequestTarget};

use super::http_error::{request_build_error, response_error};
use super::options::validate_safety_identifier;
use super::provider::OpenAiRuntime;
use super::tools::{
    OpenAiImageBackground, OpenAiImageComplexity, OpenAiImageModeration, OpenAiImageOutputFormat,
    OpenAiImageSvgOptions, validate_image_background, validate_image_gif_controls,
};

pub const GPT_IMAGE_1: &str = "gpt-image-1";
pub const GPT_IMAGE_1_MINI: &str = "gpt-image-1-mini";
pub const GPT_IMAGE_1_5: &str = "gpt-image-1.5";
pub const GPT_IMAGE_2: &str = "gpt-image-2";
pub const GPT_IMAGE_1_5_2025_12_16: &str = "gpt-image-1.5-2025-12-16";
pub const GPT_IMAGE_2_2026_04_21: &str = "gpt-image-2-2026-04-21";
pub const GPT_IMAGE_2_5_SUNBURST: &str = "gpt-image-2.5-sunburst";
pub const GPT_IMAGE_2_5_SUNBURST_2026_09_08: &str = "gpt-image-2.5-sunburst-2026-09-08";
pub const GPT_IMAGE_2_5_FLARE: &str = "gpt-image-2.5-flare";
pub const GPT_IMAGE_2_5_FLARE_2026_09_08: &str = "gpt-image-2.5-flare-2026-09-08";
pub const GPT_IMAGE_2_6_SUNBURST: &str = "gpt-image-2.6-sunburst";
pub const GPT_IMAGE_2_6_FLARE: &str = "gpt-image-2.6-flare";
pub const CHATGPT_IMAGE_LATEST: &str = "chatgpt-image-latest";
pub const DALL_E_2: &str = "dall-e-2";
pub const DALL_E_3: &str = "dall-e-3";

const MAX_IMAGES_PER_CALL: u32 = 10;
const MAX_USER_BYTES: usize = 2_048;

/// Quality values spanning GPT Image and legacy DALL-E generation APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum OpenAiImageGenerationQuality {
    Auto,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
    Standard,
    Hd,
}

/// Legacy Images API response representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum OpenAiImageResponseFormat {
    B64Json,
    Url,
}

/// DALL-E 3 image style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum OpenAiImageStyle {
    Natural,
    Vivid,
}

/// Provider-owned controls for non-streaming OpenAI image generation.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiImageOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<OpenAiImageGenerationQuality>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<OpenAiImageBackground>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moderation: Option<OpenAiImageModeration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_format: Option<OpenAiImageOutputFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_compression: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<OpenAiImageResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub style: Option<OpenAiImageStyle>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safety_identifier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub complexity: Option<OpenAiImageComplexity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_count: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_duration_ms: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub svg: Option<OpenAiImageSvgOptions>,
}

impl std::fmt::Debug for OpenAiImageOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OpenAiImageOptions")
            .field("quality", &self.quality)
            .field("output_format", &self.output_format)
            .field("complexity", &self.complexity)
            .finish_non_exhaustive()
    }
}

impl OpenAiImageOptions {
    pub const fn new() -> Self {
        Self {
            quality: None,
            background: None,
            moderation: None,
            output_format: None,
            output_compression: None,
            response_format: None,
            style: None,
            user: None,
            safety_identifier: None,
            complexity: None,
            frame_count: None,
            frame_duration_ms: None,
            svg: None,
        }
    }

    pub const fn with_quality(mut self, quality: OpenAiImageGenerationQuality) -> Self {
        self.quality = Some(quality);
        self
    }

    pub const fn with_background(mut self, background: OpenAiImageBackground) -> Self {
        self.background = Some(background);
        self
    }

    pub const fn with_moderation(mut self, moderation: OpenAiImageModeration) -> Self {
        self.moderation = Some(moderation);
        self
    }

    pub const fn with_output_format(mut self, format: OpenAiImageOutputFormat) -> Self {
        self.output_format = Some(format);
        self
    }

    pub fn with_output_compression(mut self, compression: u8) -> Result<Self, ProviderOptionError> {
        self.output_compression = Some(compression);
        self.validate()?;
        Ok(self)
    }

    pub const fn with_response_format(mut self, format: OpenAiImageResponseFormat) -> Self {
        self.response_format = Some(format);
        self
    }

    pub const fn with_style(mut self, style: OpenAiImageStyle) -> Self {
        self.style = Some(style);
        self
    }

    pub fn with_user(mut self, user: impl Into<String>) -> Result<Self, ProviderOptionError> {
        self.user = Some(user.into());
        self.validate()?;
        Ok(self)
    }

    pub fn with_safety_identifier(
        mut self,
        identifier: impl Into<String>,
    ) -> Result<Self, ProviderOptionError> {
        self.safety_identifier = Some(identifier.into());
        self.validate()?;
        Ok(self)
    }

    pub const fn with_complexity(mut self, complexity: OpenAiImageComplexity) -> Self {
        self.complexity = Some(complexity);
        self
    }

    pub fn with_gif_frames(
        mut self,
        count: u8,
        duration_ms: u32,
    ) -> Result<Self, ProviderOptionError> {
        self.output_format = Some(OpenAiImageOutputFormat::Gif);
        self.frame_count = Some(count);
        self.frame_duration_ms = Some(duration_ms);
        self.validate()?;
        Ok(self)
    }

    pub fn with_svg_author(
        mut self,
        svg: OpenAiImageSvgOptions,
    ) -> Result<Self, ProviderOptionError> {
        self.output_format = Some(OpenAiImageOutputFormat::Svg);
        self.svg = Some(svg);
        self.validate()?;
        Ok(self)
    }

    fn validate_output(&self, format: OpenAiImageOutputFormat) -> Result<(), ProviderOptionError> {
        validate_image_background(format, self.background)?;
        if self.output_compression.is_some()
            && !matches!(
                format,
                OpenAiImageOutputFormat::Jpeg | OpenAiImageOutputFormat::Webp
            )
        {
            return Err(rejected(
                "output_compression",
                "compression is supported only for jpeg or webp output",
            ));
        }
        validate_image_gif_controls(format, self.frame_count, self.frame_duration_ms)?;
        if let Some(svg) = &self.svg {
            svg.validate(format)?;
        }
        Ok(())
    }
}

impl TypedProviderOptions for OpenAiImageOptions {
    const NAMESPACE: &'static str = "openai";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Image;
    const API_MODE: Option<&'static str> = Some(API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_safety_identifier(
            self.safety_identifier
                .as_deref()
                .filter(|id| !id.is_empty()),
        )?;
        if self.output_compression.is_some_and(|value| value > 100) {
            return Err(rejected("output_compression", "must be between 0 and 100"));
        }
        if self.response_format.is_some() && self.output_format.is_some() {
            return Err(rejected(
                "response_format",
                "legacy response_format and GPT Image output_format cannot be combined",
            ));
        }
        if let Some(format) = self.output_format {
            self.validate_output(format)?;
        }
        if self.svg.as_ref().is_some_and(|svg| svg.model.is_none()) {
            return Err(rejected(
                "svg.model",
                "the Images API requires an explicit model in svg settings",
            ));
        }
        if let Some(user) = self.user.as_deref()
            && (user.trim().is_empty()
                || user.len() > MAX_USER_BYTES
                || user.chars().any(char::is_control))
        {
            return Err(rejected(
                "user",
                "must be non-empty, contain no control characters, and be at most 2048 bytes",
            ));
        }
        Ok(())
    }
}

/// Lightweight OpenAI image generation handle.
#[derive(Clone)]
pub struct OpenAiImageModel {
    runtime: Arc<OpenAiRuntime>,
    descriptor: ModelDescriptor,
    defaults: OpenAiImageOptions,
}

impl OpenAiImageModel {
    pub(crate) fn new(
        runtime: Arc<OpenAiRuntime>,
        scope: Arc<ProviderScope>,
        model: ModelId,
        defaults: OpenAiImageOptions,
    ) -> Self {
        let instance_id = runtime.instance_id.clone();
        Self {
            runtime,
            descriptor: ModelDescriptor::from_scope(scope, model, ModelFamily::Image, instance_id),
            defaults,
        }
    }

    fn options(
        &self,
        request: &ImageRequest,
        call: &CallOptions,
    ) -> Result<OpenAiImageOptions, Error> {
        let selection = call.provider_options_for(self).map_err(option_error)?;
        let portable_format = request.format().map(parse_portable_format).transpose()?;
        merge_options(&self.defaults, portable_format, &selection).map_err(option_error)
    }

    fn plan(
        &self,
        request: &ImageRequest,
        options: &OpenAiImageOptions,
    ) -> Result<(RequestPlan, Option<ImageOutputFormat>), Error> {
        let portable_format = request.format().map(parse_portable_format).transpose()?;
        let typed_format = options.output_format;
        if portable_format.is_some() && typed_format.is_some() && portable_format != typed_format {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "portable image format conflicts with OpenAI output_format",
            ));
        }
        let format = portable_format.or(typed_format);
        if request.format().is_some() && options.response_format.is_some() {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "portable image format cannot be combined with legacy OpenAI response_format",
            ));
        }
        options
            .validate_output(format.unwrap_or(OpenAiImageOutputFormat::Png))
            .map_err(option_error)?;
        if format == Some(OpenAiImageOutputFormat::Svg) && request.count() != 1 {
            return Err(invalid_known_request(
                "OpenAI SVG generation requires exactly one image",
            ));
        }
        let output_format = format.map(protocol_output_format);
        validate_known_request(
            self.descriptor.scope(),
            self.model_id(),
            request,
            options,
            output_format,
        )?;
        let config = ImageGenerationConfig {
            quality: options.quality.map(protocol_quality),
            background: options.background.map(protocol_background),
            moderation: options.moderation.map(protocol_moderation),
            output_format,
            output_compression: options.output_compression,
            response_format: options.response_format.map(protocol_response_format),
            style: options.style.map(protocol_style),
            user: options.user.clone(),
        };
        let svg = options.svg.as_ref().and_then(|svg| {
            Some(ImageSvgConfig {
                model: svg.model.as_deref()?,
                reasoning: svg.reasoning.map(|reasoning| ImageSvgReasoning {
                    effort: reasoning.effort.as_wire(),
                }),
            })
        });
        let body = encode_image_request_with_extras(
            request,
            self.model_id(),
            &config,
            ImageGenerationExtras {
                safety_identifier: options.safety_identifier.as_deref(),
                complexity: options.complexity,
                frame_count: options.frame_count,
                frame_duration_ms: options.frame_duration_ms,
                svg,
            },
        )?;
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
            .map_err(request_plan_error)?;
        let plan = RequestPlan::new(
            Method::POST,
            RequestTarget::new(TARGET).map_err(request_plan_error)?,
        )
        .with_headers(headers)
        .with_body(RequestBody::json(&body).map_err(request_plan_error)?)
        .with_replay_safety(ReplaySafety::Never)
        .map_err(request_plan_error)?;
        Ok((plan, output_format))
    }

    fn contextualize(&self, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: Some(ModelOperation::GenerateImage),
            provider: Some(self.provider_id().clone()),
            route: None,
            model: Some(self.model_id().clone()),
        })
    }
}

impl std::fmt::Debug for OpenAiImageModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OpenAiImageModel")
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl Model for OpenAiImageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl ImageModel for OpenAiImageModel {
    fn limits(&self) -> ImageLimits {
        ImageLimits {
            max_outputs_per_call: Some(
                if known_official_image_model(self.descriptor.scope(), self.model_id())
                    == Some(KnownImageModel::DallE3)
                {
                    1
                } else {
                    MAX_IMAGES_PER_CALL
                },
            ),
        }
    }

    async fn generate_image(
        &self,
        request: ImageRequest,
        call: CallOptions,
    ) -> Result<ImageResponse, Error> {
        let call = call
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(error))?;
        self.limits()
            .validate(&request)
            .map_err(|error| self.contextualize(error))?;
        let options = self
            .options(&request, &call)
            .map_err(|error| self.contextualize(error))?;
        let (plan, output_format) = self
            .plan(&request, &options)
            .map_err(|error| self.contextualize(error))?;
        let response = self
            .runtime
            .transport
            .execute(plan, call)
            .await
            .map_err(|error| self.contextualize(error))?;
        if !response.status().is_success() {
            return Err(self.contextualize(response_error(
                "OpenAI rejected the image generation request",
                response,
            )));
        }
        let (_, headers, body) = response.into_parts();
        let mut decoded = decode_image_response(&body, &request, self.model_id(), output_format)
            .map_err(|error| self.contextualize(error))?;
        decoded.metadata.request_id = response_request_id(&headers);
        Ok(decoded)
    }
}

fn merge_options(
    defaults: &OpenAiImageOptions,
    portable_format: Option<OpenAiImageOutputFormat>,
    selection: &ProviderOptionSelection<'_>,
) -> Result<OpenAiImageOptions, ProviderOptionError> {
    let mut merged = serde_json::to_value(defaults)
        .map_err(|error| ProviderOptionError::Serialization(error.to_string()))?
        .as_object()
        .cloned()
        .unwrap_or_default();
    if let Some(format) = portable_format {
        clear_inherited_output_controls(&mut merged, format);
        merged.shift_remove("output_format");
    }
    for options in selection.typed() {
        let layer = decode_options(options)?;
        layer.validate()?;
        if let Some(format) = layer.output_format {
            clear_inherited_output_controls(&mut merged, format);
        }
        merged.extend(options.value().clone());
    }
    if selection.raw_override().is_some() {
        return Err(ProviderOptionError::Rejected {
            path: "$".to_string(),
            reason: "OpenAI image generation only accepts typed provider options".to_string(),
        });
    }
    let output = serde_json::from_value::<OpenAiImageOptions>(Value::Object(merged))
        .map_err(|error| ProviderOptionError::Serialization(error.to_string()))?;
    output.validate()?;
    Ok(output)
}

fn clear_inherited_output_controls(
    options: &mut serde_json::Map<String, Value>,
    format: OpenAiImageOutputFormat,
) {
    if format != OpenAiImageOutputFormat::Gif {
        options.shift_remove("frame_count");
        options.shift_remove("frame_duration_ms");
    }
    if format != OpenAiImageOutputFormat::Svg {
        options.shift_remove("svg");
    }
    if !matches!(
        format,
        OpenAiImageOutputFormat::Jpeg | OpenAiImageOutputFormat::Webp
    ) {
        options.shift_remove("output_compression");
    }
}

fn decode_options(options: &ProviderOptions) -> Result<OpenAiImageOptions, ProviderOptionError> {
    serde_json::from_value(Value::Object(options.value().clone())).map_err(|_| {
        ProviderOptionError::Rejected {
            path: "openai".to_string(),
            reason: "options do not match the OpenAI image-generation schema".to_string(),
        }
    })
}

fn parse_portable_format(format: &str) -> Result<OpenAiImageOutputFormat, Error> {
    match format.to_ascii_lowercase().as_str() {
        "png" | "image/png" => Ok(OpenAiImageOutputFormat::Png),
        "jpeg" | "jpg" | "image/jpeg" => Ok(OpenAiImageOutputFormat::Jpeg),
        "webp" | "image/webp" => Ok(OpenAiImageOutputFormat::Webp),
        "gif" | "image/gif" => Ok(OpenAiImageOutputFormat::Gif),
        "svg" | "image/svg+xml" => Ok(OpenAiImageOutputFormat::Svg),
        _ => Err(Error::new(
            ErrorKind::Unsupported,
            "OpenAI portable image generation supports png, jpeg, webp, gif, or svg output",
        )),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum KnownImageModel {
    GptImage,
    GptImage2,
    GptImage25,
    GptImage26,
    DallE2,
    DallE3,
}

fn known_image_model(model: &str) -> Option<KnownImageModel> {
    match model {
        GPT_IMAGE_1
        | GPT_IMAGE_1_MINI
        | GPT_IMAGE_1_5
        | GPT_IMAGE_1_5_2025_12_16
        | CHATGPT_IMAGE_LATEST => Some(KnownImageModel::GptImage),
        GPT_IMAGE_2 | GPT_IMAGE_2_2026_04_21 => Some(KnownImageModel::GptImage2),
        GPT_IMAGE_2_5_SUNBURST
        | GPT_IMAGE_2_5_SUNBURST_2026_09_08
        | GPT_IMAGE_2_5_FLARE
        | GPT_IMAGE_2_5_FLARE_2026_09_08 => Some(KnownImageModel::GptImage25),
        GPT_IMAGE_2_6_SUNBURST | GPT_IMAGE_2_6_FLARE => Some(KnownImageModel::GptImage26),
        DALL_E_2 => Some(KnownImageModel::DallE2),
        DALL_E_3 => Some(KnownImageModel::DallE3),
        _ => None,
    }
}

pub(super) fn known_official_image_model(
    scope: &ProviderScope,
    model: &ModelId,
) -> Option<KnownImageModel> {
    if scope.platform().map(|value| value.as_str()) != Some(super::profile::PLATFORM_ID) {
        return None;
    }
    known_image_model(model.as_str())
}

fn validate_known_request(
    scope: &ProviderScope,
    model: &ModelId,
    request: &ImageRequest,
    options: &OpenAiImageOptions,
    output_format: Option<ImageOutputFormat>,
) -> Result<(), Error> {
    let Some(model_kind) = known_official_image_model(scope, model) else {
        return Ok(());
    };
    if let Some(format) = output_format {
        validate_known_output_format(
            model.as_str(),
            match format {
                ImageOutputFormat::Png => OpenAiImageOutputFormat::Png,
                ImageOutputFormat::Jpeg => OpenAiImageOutputFormat::Jpeg,
                ImageOutputFormat::Webp => OpenAiImageOutputFormat::Webp,
                ImageOutputFormat::Gif => OpenAiImageOutputFormat::Gif,
                ImageOutputFormat::Svg => OpenAiImageOutputFormat::Svg,
            },
        )?;
    }
    let prompt_chars = request.prompt().chars().count();
    let maximum = match model_kind {
        KnownImageModel::DallE2 => 1_000,
        KnownImageModel::DallE3 => 4_000,
        KnownImageModel::GptImage
        | KnownImageModel::GptImage2
        | KnownImageModel::GptImage25
        | KnownImageModel::GptImage26 => 32_000,
    };
    if prompt_chars > maximum {
        return Err(invalid_known_request(
            "OpenAI image prompt exceeds the verified model limit",
        ));
    }
    if let Some(size) = request.size() {
        let valid = match model_kind {
            KnownImageModel::GptImage => matches!(
                (size.width(), size.height()),
                (1024, 1024) | (1536, 1024) | (1024, 1536)
            ),
            KnownImageModel::GptImage2 => valid_gpt_image_2_size(size.width(), size.height()),
            KnownImageModel::GptImage25 | KnownImageModel::GptImage26 => {
                valid_gpt_image_2_series_size(size.width(), size.height(), output_format)
            }
            KnownImageModel::DallE2 => matches!(
                (size.width(), size.height()),
                (256, 256) | (512, 512) | (1024, 1024)
            ),
            KnownImageModel::DallE3 => matches!(
                (size.width(), size.height()),
                (1024, 1024) | (1792, 1024) | (1024, 1792)
            ),
        };
        if !valid {
            return Err(invalid_known_request(
                "OpenAI image size is not supported by the selected model",
            ));
        }
    }
    if let Some(quality) = options.quality {
        let valid = match model_kind {
            KnownImageModel::GptImage
            | KnownImageModel::GptImage2
            | KnownImageModel::GptImage25
            | KnownImageModel::GptImage26 => {
                matches!(
                    quality,
                    OpenAiImageGenerationQuality::Auto
                        | OpenAiImageGenerationQuality::Low
                        | OpenAiImageGenerationQuality::Medium
                        | OpenAiImageGenerationQuality::High
                ) || (matches!(
                    model_kind,
                    KnownImageModel::GptImage25 | KnownImageModel::GptImage26
                ) && matches!(
                    quality,
                    OpenAiImageGenerationQuality::Xhigh | OpenAiImageGenerationQuality::Max
                ))
            }
            KnownImageModel::DallE2 => matches!(
                quality,
                OpenAiImageGenerationQuality::Auto | OpenAiImageGenerationQuality::Standard
            ),
            KnownImageModel::DallE3 => matches!(
                quality,
                OpenAiImageGenerationQuality::Auto
                    | OpenAiImageGenerationQuality::Standard
                    | OpenAiImageGenerationQuality::Hd
            ),
        };
        if !valid {
            return Err(invalid_known_request(
                "OpenAI image quality is not supported by the selected model",
            ));
        }
    }
    match model_kind {
        KnownImageModel::GptImage
        | KnownImageModel::GptImage2
        | KnownImageModel::GptImage25
        | KnownImageModel::GptImage26 => {
            if options.response_format.is_some() {
                return Err(invalid_known_request(
                    "OpenAI GPT Image models do not support response_format",
                ));
            }
            if options.style.is_some() {
                return Err(invalid_known_request(
                    "OpenAI GPT Image models do not support DALL-E style",
                ));
            }
            if model_kind != KnownImageModel::GptImage26 && options.complexity.is_some() {
                return Err(invalid_known_request(
                    "the selected OpenAI image model does not support complexity controls",
                ));
            }
        }
        KnownImageModel::DallE2 | KnownImageModel::DallE3 => {
            if options.background.is_some()
                || options.moderation.is_some()
                || options.output_compression.is_some()
                || options.complexity.is_some()
            {
                return Err(invalid_known_request(
                    "OpenAI DALL-E models do not support GPT Image output controls",
                ));
            }
            if model_kind == KnownImageModel::DallE2 && options.style.is_some() {
                return Err(invalid_known_request(
                    "OpenAI dall-e-2 does not support style",
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_known_output_format(
    model: &str,
    format: OpenAiImageOutputFormat,
) -> Result<(), Error> {
    match known_image_model(model) {
        Some(KnownImageModel::DallE2 | KnownImageModel::DallE3) => Err(invalid_known_request(
            "OpenAI DALL-E models do not support GPT Image output controls",
        )),
        Some(
            KnownImageModel::GptImage | KnownImageModel::GptImage2 | KnownImageModel::GptImage25,
        ) if matches!(
            format,
            OpenAiImageOutputFormat::Gif | OpenAiImageOutputFormat::Svg
        ) =>
        {
            Err(invalid_known_request(
                "the selected OpenAI image model does not support GIF or SVG output",
            ))
        }
        _ => Ok(()),
    }
}

fn valid_gpt_image_2_size(width: u32, height: u32) -> bool {
    let shorter = u64::from(width.min(height));
    let longer = u64::from(width.max(height));
    let pixels = u64::from(width) * u64::from(height);

    width.is_multiple_of(16)
        && height.is_multiple_of(16)
        && shorter >= 512
        && longer <= 3_840
        && longer <= shorter * 3
        && pixels <= 3_840 * 2_160
}

fn invalid_known_request(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

fn valid_gpt_image_2_series_size(
    width: u32,
    height: u32,
    output_format: Option<ImageOutputFormat>,
) -> bool {
    if !width.is_multiple_of(16) || !height.is_multiple_of(16) {
        return false;
    }
    // GIF sizes are per frame and the API checks the animation's total pixel budget.
    if output_format == Some(ImageOutputFormat::Gif) {
        return true;
    }
    let shorter = u64::from(width.min(height));
    let longer = u64::from(width.max(height));
    let pixels = shorter * longer;
    longer <= 3_840 && longer <= shorter * 3 && (655_360..=8_294_400).contains(&pixels)
}

fn protocol_quality(value: OpenAiImageGenerationQuality) -> ImageQuality {
    match value {
        OpenAiImageGenerationQuality::Auto => ImageQuality::Auto,
        OpenAiImageGenerationQuality::Low => ImageQuality::Low,
        OpenAiImageGenerationQuality::Medium => ImageQuality::Medium,
        OpenAiImageGenerationQuality::High => ImageQuality::High,
        OpenAiImageGenerationQuality::Xhigh => ImageQuality::Xhigh,
        OpenAiImageGenerationQuality::Max => ImageQuality::Max,
        OpenAiImageGenerationQuality::Standard => ImageQuality::Standard,
        OpenAiImageGenerationQuality::Hd => ImageQuality::Hd,
    }
}

fn protocol_background(value: OpenAiImageBackground) -> ImageBackground {
    match value {
        OpenAiImageBackground::Auto => ImageBackground::Auto,
        OpenAiImageBackground::Opaque => ImageBackground::Opaque,
        OpenAiImageBackground::Transparent => ImageBackground::Transparent,
    }
}

fn protocol_moderation(value: OpenAiImageModeration) -> ImageModeration {
    match value {
        OpenAiImageModeration::Auto => ImageModeration::Auto,
        OpenAiImageModeration::Low => ImageModeration::Low,
    }
}

pub(super) fn protocol_output_format(value: OpenAiImageOutputFormat) -> ImageOutputFormat {
    match value {
        OpenAiImageOutputFormat::Png => ImageOutputFormat::Png,
        OpenAiImageOutputFormat::Jpeg => ImageOutputFormat::Jpeg,
        OpenAiImageOutputFormat::Webp => ImageOutputFormat::Webp,
        OpenAiImageOutputFormat::Gif => ImageOutputFormat::Gif,
        OpenAiImageOutputFormat::Svg => ImageOutputFormat::Svg,
    }
}

fn protocol_response_format(value: OpenAiImageResponseFormat) -> ImageResponseFormat {
    match value {
        OpenAiImageResponseFormat::B64Json => ImageResponseFormat::Base64Json,
        OpenAiImageResponseFormat::Url => ImageResponseFormat::Url,
    }
}

fn protocol_style(value: OpenAiImageStyle) -> ImageStyle {
    match value {
        OpenAiImageStyle::Natural => ImageStyle::Natural,
        OpenAiImageStyle::Vivid => ImageStyle::Vivid,
    }
}

fn rejected(path: &str, reason: &str) -> ProviderOptionError {
    ProviderOptionError::Rejected {
        path: path.to_string(),
        reason: reason.to_string(),
    }
}

fn option_error(source: ProviderOptionError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "provider options are invalid for OpenAI image generation",
    )
    .with_source(source)
}

fn request_plan_error(source: siumai_transport::RequestBuildError) -> Error {
    request_build_error(
        "OpenAI image request violates the transport contract",
        source,
    )
}

pub(super) fn response_request_id(headers: &siumai_transport::ResponseHeaders) -> Option<String> {
    ["x-request-id", "request-id"].into_iter().find_map(|name| {
        headers
            .get(&HeaderName::from_static(name))
            .and_then(|value| value.to_str().ok())
            .filter(|value| {
                !value.is_empty()
                    && value.len() <= 256
                    && value.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':')
                    })
            })
            .map(str::to_owned)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::configured::profile::OpenAiProfile;

    #[test]
    fn options_reject_incompatible_output_controls() {
        let options = OpenAiImageOptions::new()
            .with_background(OpenAiImageBackground::Transparent)
            .with_output_format(OpenAiImageOutputFormat::Jpeg);
        assert!(options.validate().is_err());

        let options = OpenAiImageOptions::new()
            .with_output_format(OpenAiImageOutputFormat::Png)
            .with_response_format(OpenAiImageResponseFormat::Url);
        assert!(options.validate().is_err());
    }

    #[test]
    fn official_known_models_reject_invalid_size_and_option_combinations() {
        let profile = OpenAiProfile::current().unwrap();
        let scope = profile.family_provider_scope(ModelFamily::Image).unwrap();

        let tiny = ImageRequest::new("image")
            .unwrap()
            .with_size(16, 16)
            .unwrap();
        assert!(
            validate_known_request(
                scope,
                &ModelId::new(GPT_IMAGE_2).unwrap(),
                &tiny,
                &OpenAiImageOptions::default(),
                None,
            )
            .is_err()
        );

        let standard = ImageRequest::new("image").unwrap();
        assert!(
            validate_known_request(
                scope,
                &ModelId::new(GPT_IMAGE_1).unwrap(),
                &standard,
                &OpenAiImageOptions::new().with_response_format(OpenAiImageResponseFormat::Url),
                None,
            )
            .is_err()
        );
        assert!(
            validate_known_request(
                scope,
                &ModelId::new(DALL_E_2).unwrap(),
                &standard,
                &OpenAiImageOptions::new().with_output_format(OpenAiImageOutputFormat::Png),
                Some(ImageOutputFormat::Png),
            )
            .is_err()
        );
        assert!(
            validate_known_request(
                scope,
                &ModelId::new(GPT_IMAGE_2).unwrap(),
                &standard,
                &OpenAiImageOptions::new()
                    .with_background(OpenAiImageBackground::Transparent)
                    .with_output_format(OpenAiImageOutputFormat::Png),
                Some(ImageOutputFormat::Png),
            )
            .is_ok()
        );
    }

    #[test]
    fn current_image_controls_reach_images_request_plans() {
        use crate::configured::{OpenAiCredential, OpenAiProvider, OpenAiReasoningEffort};
        use serde_json::json;

        let provider = OpenAiProvider::builder(OpenAiCredential::api_key("test-api-key"))
            .build()
            .unwrap();
        let model = provider.image(GPT_IMAGE_2_6_SUNBURST).unwrap();
        let request = ImageRequest::new("Draw a paper lantern").unwrap();
        let base = OpenAiImageOptions::new()
            .with_quality(OpenAiImageGenerationQuality::Max)
            .with_complexity(OpenAiImageComplexity::High)
            .with_safety_identifier("fixture-safety-id")
            .unwrap();
        assert!(!format!("{base:?}").contains("fixture-safety-id"));

        for (typed, expected) in [
            (
                base.clone().with_gif_frames(9, 200).unwrap(),
                json!({
                    "output_format": "gif", "frame_count": 9, "frame_duration_ms": 200
                }),
            ),
            (
                base.clone()
                    .with_svg_author(
                        OpenAiImageSvgOptions::new("gpt-6.2-sol")
                            .with_effort(OpenAiReasoningEffort::High),
                    )
                    .unwrap(),
                json!({
                    "output_format": "svg", "svg": {"model": "gpt-6.2-sol", "reasoning": {"effort": "high"}}
                }),
            ),
            (
                base.clone()
                    .with_output_format(OpenAiImageOutputFormat::Webp)
                    .with_background(OpenAiImageBackground::Transparent)
                    .with_moderation(OpenAiImageModeration::Auto)
                    .with_output_compression(80)
                    .unwrap(),
                json!({
                    "output_format": "webp", "background": "transparent", "moderation": "auto", "output_compression": 80
                }),
            ),
        ] {
            let call = CallOptions::default()
                .with_provider_options_for(&model, &typed)
                .unwrap();
            let (plan, _) = model
                .plan(&request, &model.options(&request, &call).unwrap())
                .unwrap();
            let RequestBody::Bytes { data, .. } = plan.body() else {
                panic!("expected JSON image-generation request");
            };
            let mut expected = expected.as_object().unwrap().clone();
            expected.extend(
                json!({
                    "model": "gpt-image-2.6-sunburst", "prompt": "Draw a paper lantern", "n": 1,
                    "quality": "max", "complexity": "high", "safety_identifier": "fixture-safety-id"
                })
                .as_object()
                .unwrap()
                .clone(),
            );
            assert_eq!(
                serde_json::from_slice::<Value>(data).unwrap(),
                Value::Object(expected)
            );
        }
    }

    #[test]
    fn image_options_reject_invalid_native_combinations() {
        use crate::configured::{OpenAiCredential, OpenAiProvider};

        for (frames, duration) in [(1, 200), (17, 200), (2, 19)] {
            assert!(
                OpenAiImageOptions::new()
                    .with_gif_frames(frames, duration)
                    .is_err()
            );
        }
        assert!(
            OpenAiImageOptions::new()
                .with_svg_author(OpenAiImageSvgOptions::default())
                .is_err()
        );
        assert!(
            OpenAiImageOptions::new()
                .with_safety_identifier("x".repeat(129))
                .is_err()
        );
        assert!(OpenAiImageOptions::new().with_safety_identifier("").is_ok());
        let provider = OpenAiProvider::builder(OpenAiCredential::api_key("test-api-key"))
            .build()
            .unwrap();
        let model = provider.image(GPT_IMAGE_2_6_FLARE).unwrap();
        let options = OpenAiImageOptions::new().with_output_format(OpenAiImageOutputFormat::Svg);
        let multiple = ImageRequest::new("Draw icons")
            .unwrap()
            .with_count(2)
            .unwrap();
        let conflicting = ImageRequest::new("Draw icons")
            .unwrap()
            .with_format("image/png")
            .unwrap();
        for request in [multiple, conflicting] {
            assert_eq!(
                model.plan(&request, &options).unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
    }

    #[test]
    fn per_call_png_clears_lower_precedence_gif_and_svg_controls() {
        use crate::configured::{OpenAiCredential, OpenAiProvider};

        for defaults in [
            OpenAiImageOptions::new().with_gif_frames(4, 100).unwrap(),
            OpenAiImageOptions::new()
                .with_svg_author(OpenAiImageSvgOptions::new("gpt-6.2-sol"))
                .unwrap(),
        ] {
            let provider = OpenAiProvider::builder(OpenAiCredential::api_key("test-api-key"))
                .with_image_defaults(defaults.clone())
                .build()
                .unwrap();
            let model = provider.image(GPT_IMAGE_2_6_SUNBURST).unwrap();
            let request = ImageRequest::new("Draw a lantern").unwrap();
            let png = OpenAiImageOptions::new().with_output_format(OpenAiImageOutputFormat::Png);
            let call = CallOptions::default()
                .with_provider_options_for(&model, &png)
                .unwrap();
            for (request, call) in [
                (request.clone(), call),
                (request.with_format("png").unwrap(), CallOptions::default()),
            ] {
                let options = model.options(&request, &call).unwrap();
                let (plan, _) = model.plan(&request, &options).unwrap();
                let RequestBody::Bytes { data, .. } = plan.body() else {
                    panic!("expected JSON image request")
                };
                let body: Value = serde_json::from_slice(data).unwrap();
                assert_eq!(body["output_format"], "png");
                for field in ["frame_count", "frame_duration_ms", "svg"] {
                    assert!(body.get(field).is_none(), "{field}");
                }
            }
            let conflicting = defaults.with_output_format(OpenAiImageOutputFormat::Png);
            assert!(
                CallOptions::default()
                    .with_provider_options_for(&model, &conflicting)
                    .is_err()
            );
        }
    }

    #[test]
    fn direct_images_reject_gpt_image_2_gif_and_accept_it_on_gpt_image_2_6() {
        use crate::configured::{OpenAiCredential, OpenAiProvider};

        let provider = OpenAiProvider::builder(OpenAiCredential::api_key("test-api-key"))
            .build()
            .unwrap();
        let request = ImageRequest::new("Draw a lantern").unwrap();
        let options = OpenAiImageOptions::new().with_output_format(OpenAiImageOutputFormat::Gif);
        let error = provider
            .image(GPT_IMAGE_2)
            .unwrap()
            .plan(&request, &options)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(error.message().contains("GIF"));
        assert!(
            provider
                .image(GPT_IMAGE_2_6_SUNBURST)
                .unwrap()
                .plan(&request, &options)
                .is_ok()
        );
    }

    #[test]
    fn custom_endpoints_keep_open_model_baseline_behavior() {
        let profile = OpenAiProfile::custom(siumai_core::ReplayDomain::custom(
            siumai_core::ReplayDomainId::new("custom-image-fixture").unwrap(),
        ))
        .unwrap();
        let scope = profile.family_provider_scope(ModelFamily::Image).unwrap();
        let request = ImageRequest::new("image")
            .unwrap()
            .with_size(16, 16)
            .unwrap();
        let options =
            OpenAiImageOptions::new().with_response_format(OpenAiImageResponseFormat::Url);

        assert!(
            validate_known_request(
                scope,
                &ModelId::new(GPT_IMAGE_2).unwrap(),
                &request,
                &options,
                None,
            )
            .is_ok()
        );
    }

    #[test]
    fn rejects_unsupported_portable_aspect_ratio_and_seed() {
        use crate::configured::{OpenAiCredential, OpenAiProvider};

        let provider = OpenAiProvider::builder(OpenAiCredential::api_key("test-api-key"))
            .build()
            .unwrap();
        let model = provider.image(GPT_IMAGE_2).unwrap();
        let with_ratio = ImageRequest::new("Draw a bridge")
            .unwrap()
            .with_aspect_ratio("16:9")
            .unwrap();
        let ratio_err = model
            .plan(&with_ratio, &OpenAiImageOptions::new())
            .unwrap_err();
        assert_eq!(ratio_err.kind(), ErrorKind::Unsupported);

        let with_seed = ImageRequest::new("Draw a bridge").unwrap().with_seed(42);
        let seed_err = model
            .plan(&with_seed, &OpenAiImageOptions::new())
            .unwrap_err();
        assert_eq!(seed_err.kind(), ErrorKind::Unsupported);
    }
}
