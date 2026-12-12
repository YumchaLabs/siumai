use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{Error, ProviderOptionError};

pub use siumai_protocol_openai::image::ImageComplexity as OpenAiImageComplexity;

use super::super::image::validate_known_output_format;
use super::super::options::OpenAiReasoningEffort;
use super::MAX_RAW_TOOL_BYTES;
use super::validation::{MAX_ID_CHARS, rejected, validate_text};

/// Image-generation hosted tool controls.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OpenAiImageGenerationTool {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action: Option<OpenAiImageAction>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<OpenAiImageBackground>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub complexity: Option<OpenAiImageComplexity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_count: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_duration_ms: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_fidelity: Option<OpenAiImageInputFidelity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_image_mask: Option<OpenAiImageInputMask>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moderation: Option<OpenAiImageModeration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_compression: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_format: Option<OpenAiImageOutputFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub partial_images: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<OpenAiImageQuality>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<OpenAiImageSize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub svg: Option<OpenAiImageSvgOptions>,
}

impl OpenAiImageGenerationTool {
    pub(super) fn validate(&self) -> Result<(), ProviderOptionError> {
        if self.output_compression.is_some_and(|value| value > 100) {
            return Err(rejected(
                "tools.output_compression",
                "image output compression must be between 0 and 100",
            ));
        }
        if self.partial_images.is_some_and(|value| value > 3) {
            return Err(rejected(
                "tools.partial_images",
                "image partial_images must be between 0 and 3",
            ));
        }
        let format = self.output_format.unwrap_or(OpenAiImageOutputFormat::Png);
        validate_image_background(format, self.background)?;
        validate_image_gif_controls(format, self.frame_count, self.frame_duration_ms)?;
        if self.frame_duration_ms.is_some_and(|value| value > 2_000) {
            return Err(rejected(
                "tools.frame_duration_ms",
                "GIF frames must be at most 2000 milliseconds in Responses",
            ));
        }
        if format == OpenAiImageOutputFormat::Gif
            && (self.input_image_mask.is_some() || self.partial_images.unwrap_or(0) > 0)
        {
            return Err(rejected(
                "tools.output_format",
                "GIF output does not support masks or partial images",
            ));
        }
        if let Some(svg) = &self.svg {
            svg.validate(format)?;
        }
        if self.output_compression.is_some()
            && matches!(
                format,
                OpenAiImageOutputFormat::Gif | OpenAiImageOutputFormat::Svg
            )
        {
            return Err(rejected(
                "tools.output_compression",
                "GIF and SVG output do not support custom compression",
            ));
        }
        if let Some(model) = &self.model {
            validate_text("tools.model", model, MAX_ID_CHARS)?;
        }
        if let Some(mask) = &self.input_image_mask {
            match (&mask.file_id, &mask.image_url) {
                (Some(file_id), None) => {
                    validate_text("tools.input_image_mask.file_id", file_id, MAX_ID_CHARS)?;
                }
                (None, Some(image_url)) => {
                    validate_text(
                        "tools.input_image_mask.image_url",
                        image_url,
                        MAX_RAW_TOOL_BYTES,
                    )?;
                }
                _ => {
                    return Err(rejected(
                        "tools.input_image_mask",
                        "image input_image_mask requires exactly one file_id or image_url",
                    ));
                }
            }
        }
        if let Some(size) = &self.size {
            OpenAiImageSize::new(size.as_str())?;
        }
        Ok(())
    }
}

// Called on the final Responses tool list, after suppression and platform selection.
pub(crate) fn validate_hosted_image_format(tool: &Value) -> Result<(), Error> {
    if tool.get("type").and_then(Value::as_str) != Some("image_generation") {
        return Ok(());
    }
    if let (Some(model), Some(format)) = (
        tool.get("model").and_then(Value::as_str),
        tool.get("output_format").and_then(Value::as_str),
    ) {
        let format = match format {
            "png" => OpenAiImageOutputFormat::Png,
            "jpeg" => OpenAiImageOutputFormat::Jpeg,
            "webp" => OpenAiImageOutputFormat::Webp,
            "gif" => OpenAiImageOutputFormat::Gif,
            "svg" => OpenAiImageOutputFormat::Svg,
            _ => return Ok(()),
        };
        validate_known_output_format(model, format)?;
    }
    Ok(())
}

/// Image generation background mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiImageBackground {
    Auto,
    Opaque,
    Transparent,
}

/// Image-generation operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiImageAction {
    Generate,
    Edit,
    Auto,
}

/// Image input fidelity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiImageInputFidelity {
    Low,
    High,
}

/// Image input mask.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OpenAiImageInputMask {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_url: Option<String>,
}

impl fmt::Debug for OpenAiImageInputMask {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiImageInputMask")
            .field("file_id", &self.file_id)
            .field("image_url", &self.image_url.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

/// Image moderation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiImageModeration {
    Auto,
    Low,
}

/// Image output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiImageOutputFormat {
    Png,
    Jpeg,
    Webp,
    Gif,
    Svg,
}

/// Image generation quality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiImageQuality {
    Auto,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

/// Optional SVG author selection, independent of the reference image model.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiImageSvgOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<OpenAiImageSvgReasoning>,
}

/// Reasoning effort override for SVG authoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiImageSvgReasoning {
    pub effort: OpenAiReasoningEffort,
}

impl OpenAiImageSvgOptions {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: Some(model.into()),
            reasoning: None,
        }
    }

    pub const fn with_effort(mut self, effort: OpenAiReasoningEffort) -> Self {
        self.reasoning = Some(OpenAiImageSvgReasoning { effort });
        self
    }

    pub(crate) fn validate(
        &self,
        format: OpenAiImageOutputFormat,
    ) -> Result<(), ProviderOptionError> {
        if format != OpenAiImageOutputFormat::Svg {
            return Err(rejected(
                "svg",
                "SVG author controls require output_format=svg",
            ));
        }
        if let Some(model) = &self.model {
            validate_text("svg.model", model, MAX_ID_CHARS)?;
        }
        Ok(())
    }
}

pub(crate) fn validate_image_background(
    format: OpenAiImageOutputFormat,
    background: Option<OpenAiImageBackground>,
) -> Result<(), ProviderOptionError> {
    if background == Some(OpenAiImageBackground::Transparent)
        && !matches!(
            format,
            OpenAiImageOutputFormat::Png | OpenAiImageOutputFormat::Webp
        )
    {
        return Err(rejected(
            "background",
            "transparent output requires png or webp",
        ));
    }
    Ok(())
}

pub(crate) fn validate_image_gif_controls(
    format: OpenAiImageOutputFormat,
    frame_count: Option<u8>,
    frame_duration_ms: Option<u32>,
) -> Result<(), ProviderOptionError> {
    if (frame_count.is_some() || frame_duration_ms.is_some())
        && format != OpenAiImageOutputFormat::Gif
    {
        return Err(rejected(
            "output_format",
            "GIF frame controls require output_format=gif",
        ));
    }
    if frame_count.is_some_and(|value| !(2..=16).contains(&value)) {
        return Err(rejected("frame_count", "must be between 2 and 16"));
    }
    if frame_duration_ms.is_some_and(|value| value < 20) {
        return Err(rejected(
            "frame_duration_ms",
            "must be at least 20 milliseconds",
        ));
    }
    Ok(())
}

/// Image output size.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OpenAiImageSize(String);

impl OpenAiImageSize {
    pub const AUTO: &str = "auto";
    pub const SQUARE: &str = "1024x1024";
    pub const PORTRAIT: &str = "1024x1536";
    pub const LANDSCAPE: &str = "1536x1024";

    pub fn new(value: impl Into<String>) -> Result<Self, ProviderOptionError> {
        let value = value.into();
        validate_text("tools.size", &value, 64)?;
        if !value.eq_ignore_ascii_case(Self::AUTO) && !value.contains('x') {
            return Err(rejected(
                "tools.size",
                "image size must be auto or a provider-supported dimension",
            ));
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn auto() -> Self {
        Self(Self::AUTO.to_string())
    }

    pub fn square() -> Self {
        Self(Self::SQUARE.to_string())
    }

    pub fn portrait() -> Self {
        Self(Self::PORTRAIT.to_string())
    }

    pub fn landscape() -> Self {
        Self(Self::LANDSCAPE.to_string())
    }
}
