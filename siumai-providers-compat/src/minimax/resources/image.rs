use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
#[cfg(test)]
use siumai_core::ErrorKind;
use siumai_core::{CallOptions, Error};

#[cfg(test)]
use crate::minimax::models::image::IMAGE_01;
use crate::minimax::models::image::{IMAGE_01_LIVE, is_h3_image};

use super::common::{
    BaseResponse, NativeResponseEnvelope, NativeRuntime, json_body, native_responses, target,
};
use super::validation::{
    invalid_input, protocol_violation, validate_character_count, validate_non_empty,
};

const IMAGE_GENERATION_TARGET: &str = "v1/image_generation";
const H3_IMAGE_GENERATION_TARGET: &str = "v1/images/generations";
pub(in crate::minimax) const MAX_H3_IMAGE_COUNT: u8 = 10;
const MAX_H3_PROMPT_CHARACTERS: usize = 32_000;
const MAX_PROMPT_CHARACTERS: usize = 1_500;
pub(in crate::minimax) const MAX_IMAGE_COUNT: u8 = 9;

/// A MiniMax image aspect ratio with its documented output dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MinimaxImageAspectRatio {
    Square,
    Landscape16By9,
    Landscape4By3,
    Landscape3By2,
    Portrait2By3,
    Portrait3By4,
    Portrait9By16,
    Ultrawide21By9,
}

impl MinimaxImageAspectRatio {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Square => "1:1",
            Self::Landscape16By9 => "16:9",
            Self::Landscape4By3 => "4:3",
            Self::Landscape3By2 => "3:2",
            Self::Portrait2By3 => "2:3",
            Self::Portrait3By4 => "3:4",
            Self::Portrait9By16 => "9:16",
            Self::Ultrawide21By9 => "21:9",
        }
    }
}

/// Validated explicit dimensions for MiniMax image generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MinimaxImageDimensions {
    width: u16,
    height: u16,
}

impl MinimaxImageDimensions {
    /// Create dimensions in the documented inclusive `512..=2048` range.
    ///
    /// Both dimensions must be divisible by eight.
    pub fn new(width: u16, height: u16) -> Result<Self, Error> {
        validate_dimension(width)?;
        validate_dimension(height)?;
        Ok(Self { width, height })
    }

    /// Create exact H3 Image dimensions with the documented area and aspect-ratio bounds.
    pub fn new_h3(width: u16, height: u16) -> Result<Self, Error> {
        let width_px = u64::from(width);
        let height_px = u64::from(height);
        if !(655_360..=20_000_000).contains(&(width_px * height_px))
            || width_px > height_px * 3
            || height_px > width_px * 3
        {
            return Err(invalid_input(
                "MiniMax H3 Image requires 655360 to 20000000 pixels and an aspect ratio between 1:3 and 3:1",
            ));
        }
        Ok(Self { width, height })
    }

    pub const fn width(self) -> u16 {
        self.width
    }

    pub const fn height(self) -> u16 {
        self.height
    }
}

/// Image sizing mode. The enum prevents sending dimensions that MiniMax would
/// silently ignore in favor of an aspect ratio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MinimaxImageSize {
    AspectRatio(MinimaxImageAspectRatio),
    Dimensions(MinimaxImageDimensions),
}

/// Requested image representation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MinimaxImageResponseFormat {
    #[default]
    Url,
    Base64,
}

impl MinimaxImageResponseFormat {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Url => "url",
            Self::Base64 => "base64",
        }
    }
}

/// Target pixel area for MiniMax H3 Image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum MinimaxImageArea {
    #[serde(rename = "1K")]
    K1,
    #[serde(rename = "2K")]
    K2,
    #[serde(rename = "4K")]
    K4,
}

impl MinimaxImageArea {
    const fn pixels(self) -> u64 {
        match self {
            Self::K1 => 1024 * 1024,
            Self::K2 => 2048 * 2048,
            Self::K4 => 4096 * 4096,
        }
    }
}

/// Encoded image format for the H3 Image endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum MinimaxImageOutputFormat {
    Png,
    Jpeg,
    Webp,
}

/// A character reference for MiniMax image-to-image generation.
///
/// The reference may be a public image URL or a base64 data URL. Its value is
/// intentionally omitted from `Debug` because it may contain signed URLs or
/// large private image data.
#[derive(Clone, Serialize)]
pub struct MinimaxImageSubjectReference {
    #[serde(rename = "type")]
    subject_type: MinimaxImageSubjectType,
    image_file: String,
}

impl MinimaxImageSubjectReference {
    pub fn character(image_file: impl Into<String>) -> Result<Self, Error> {
        let image_file = image_file.into();
        validate_non_empty(
            &image_file,
            "MiniMax image subject reference must not be empty",
        )?;
        Ok(Self {
            subject_type: MinimaxImageSubjectType::Character,
            image_file,
        })
    }

    /// Explicitly expose the reference URL or data URL.
    pub fn image_file(&self) -> &str {
        &self.image_file
    }
}

impl fmt::Debug for MinimaxImageSubjectReference {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxImageSubjectReference")
            .field("subject_type", &self.subject_type)
            .field("image_file", &"redacted")
            .field("image_file_bytes", &self.image_file.len())
            .finish()
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum MinimaxImageSubjectType {
    Character,
}

/// Typed request for MiniMax's provider-native Image Generation API.
#[derive(Clone)]
pub struct MinimaxImageRequest {
    model: String,
    prompt: String,
    h3: bool,
    size: Option<MinimaxImageSize>,
    area: Option<MinimaxImageArea>,
    disable_prompt_enhanced: Option<bool>,
    output_format: Option<MinimaxImageOutputFormat>,
    output_compression: Option<u8>,
    response_format: MinimaxImageResponseFormat,
    seed: Option<i64>,
    count: u8,
    prompt_optimizer: bool,
    subject_references: Vec<MinimaxImageSubjectReference>,
}

impl MinimaxImageRequest {
    pub fn new(model: impl Into<String>, prompt: impl Into<String>) -> Result<Self, Error> {
        let model = model.into();
        let h3 = is_h3_image(&model);
        Self::for_api(model, prompt.into(), h3)
    }

    /// Select the H3 Image endpoint explicitly for a caller-supplied model identifier.
    pub fn new_h3(model: impl Into<String>, prompt: impl Into<String>) -> Result<Self, Error> {
        Self::for_api(model.into(), prompt.into(), true)
    }

    fn for_api(model: String, prompt: String, h3: bool) -> Result<Self, Error> {
        let request = Self {
            model,
            prompt,
            h3,
            size: None,
            area: None,
            disable_prompt_enhanced: None,
            output_format: None,
            output_compression: None,
            response_format: MinimaxImageResponseFormat::default(),
            seed: None,
            count: 1,
            prompt_optimizer: false,
            subject_references: Vec::new(),
        };
        request.validate_basics()?;
        Ok(request)
    }

    pub fn with_size(mut self, size: MinimaxImageSize) -> Result<Self, Error> {
        self.size = Some(size);
        Ok(self)
    }

    pub fn with_aspect_ratio(mut self, aspect_ratio: MinimaxImageAspectRatio) -> Self {
        self.size = Some(MinimaxImageSize::AspectRatio(aspect_ratio));
        self
    }

    pub fn with_dimensions(self, dimensions: MinimaxImageDimensions) -> Result<Self, Error> {
        self.with_size(MinimaxImageSize::Dimensions(dimensions))
    }

    pub const fn with_area(mut self, area: MinimaxImageArea) -> Self {
        self.area = Some(area);
        self
    }

    pub const fn with_disable_prompt_enhanced(mut self, disabled: bool) -> Self {
        self.disable_prompt_enhanced = Some(disabled);
        self
    }

    pub const fn with_output_format(mut self, format: MinimaxImageOutputFormat) -> Self {
        self.output_format = Some(format);
        self
    }

    /// Set the H3 Image compression value from 0 through 100. MiniMax ignores it for PNG.
    pub fn with_output_compression(mut self, compression: u8) -> Result<Self, Error> {
        if compression > 100 {
            return Err(invalid_input(
                "MiniMax image output compression must be between zero and 100",
            ));
        }
        self.output_compression = Some(compression);
        Ok(self)
    }

    pub fn with_response_format(mut self, response_format: MinimaxImageResponseFormat) -> Self {
        self.response_format = response_format;
        self
    }

    pub fn with_seed(mut self, seed: i64) -> Self {
        self.seed = Some(seed);
        self
    }

    pub fn with_count(mut self, count: u8) -> Result<Self, Error> {
        validate_count(count, self.h3)?;
        self.count = count;
        Ok(self)
    }

    pub fn with_prompt_optimizer(mut self, enabled: bool) -> Self {
        self.prompt_optimizer = enabled;
        self
    }

    pub fn with_subject_reference(mut self, reference: MinimaxImageSubjectReference) -> Self {
        self.subject_references.push(reference);
        self
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn prompt(&self) -> &str {
        &self.prompt
    }

    pub const fn size(&self) -> Option<MinimaxImageSize> {
        self.size
    }

    pub const fn response_format(&self) -> MinimaxImageResponseFormat {
        self.response_format
    }

    pub const fn seed(&self) -> Option<i64> {
        self.seed
    }

    pub const fn count(&self) -> u8 {
        self.count
    }

    pub const fn prompt_optimizer(&self) -> bool {
        self.prompt_optimizer
    }

    pub fn subject_references(&self) -> &[MinimaxImageSubjectReference] {
        &self.subject_references
    }

    fn validate(&self) -> Result<(), Error> {
        self.validate_basics()?;
        if self.h3 {
            return self.validate_h3();
        }
        if self.area.is_some()
            || self.disable_prompt_enhanced.is_some()
            || self.output_format.is_some()
            || self.output_compression.is_some()
        {
            return Err(invalid_input(
                "MiniMax H3 Image options require the H3 Image API",
            ));
        }
        if let Some(MinimaxImageSize::Dimensions(dimensions)) = self.size {
            MinimaxImageDimensions::new(dimensions.width(), dimensions.height())?;
        }
        if self.model == IMAGE_01_LIVE && self.subject_references.is_empty() {
            return Err(invalid_input(
                "MiniMax image-01-live requires a subject reference",
            ));
        }
        Ok(())
    }

    fn validate_basics(&self) -> Result<(), Error> {
        validate_non_empty(&self.model, "MiniMax image model must not be empty")?;
        if self.h3 {
            let message = "MiniMax H3 Image prompt must contain between 1 and 32000 characters";
            validate_non_empty(&self.prompt, message)?;
            validate_character_count(&self.prompt, 1..=MAX_H3_PROMPT_CHARACTERS, message)?;
        } else {
            validate_character_count(
                &self.prompt,
                1..=MAX_PROMPT_CHARACTERS,
                "MiniMax image prompt must contain between 1 and 1500 characters",
            )?;
        }
        validate_count(self.count, self.h3)
    }

    fn validate_h3(&self) -> Result<(), Error> {
        if self.seed.is_some() || self.prompt_optimizer || !self.subject_references.is_empty() {
            return Err(invalid_input(
                "MiniMax H3 text-to-image does not accept legacy seed, prompt_optimizer, or subject_reference",
            ));
        }
        if self.disable_prompt_enhanced == Some(true) && self.size.is_none() {
            return Err(invalid_input(
                "MiniMax H3 Image requires explicit dimensions or aspect ratio when prompt enhancement is disabled",
            ));
        }
        let pixels = match self.size {
            Some(MinimaxImageSize::Dimensions(dimensions)) => {
                if self.area.is_some() {
                    return Err(invalid_input(
                        "MiniMax H3 Image size and area are mutually exclusive",
                    ));
                }
                MinimaxImageDimensions::new_h3(dimensions.width(), dimensions.height())?;
                u64::from(dimensions.width()) * u64::from(dimensions.height())
            }
            _ => self.area.unwrap_or(MinimaxImageArea::K4).pixels(),
        };
        if self.response_format == MinimaxImageResponseFormat::Base64 {
            let limit = if self.output_format == Some(MinimaxImageOutputFormat::Png) {
                20_000_000
            } else {
                80_000_000
            };
            if pixels * u64::from(self.count) > limit {
                return Err(invalid_input(
                    "MiniMax H3 Image total base64 output area exceeds the format limit",
                ));
            }
        }
        Ok(())
    }

    fn h3_wire(&self) -> H3ImageRequestWire<'_> {
        let (aspect_ratio, size) = match self.size {
            Some(MinimaxImageSize::AspectRatio(ratio)) => (Some(ratio.as_str()), None),
            Some(MinimaxImageSize::Dimensions(dimensions)) => (
                None,
                Some(format!("{}x{}", dimensions.width(), dimensions.height())),
            ),
            None => (None, None),
        };
        H3ImageRequestWire {
            model: &self.model,
            prompt: &self.prompt,
            aspect_ratio,
            size,
            area: self.area,
            disable_prompt_enhanced: self.disable_prompt_enhanced,
            output_format: self.output_format,
            output_compression: self.output_compression,
            response_format: match self.response_format {
                MinimaxImageResponseFormat::Url => "url",
                MinimaxImageResponseFormat::Base64 => "b64_json",
            },
            count: self.count,
        }
    }

    fn wire(&self) -> ImageRequestWire<'_> {
        let (aspect_ratio, width, height) = match self.size {
            Some(MinimaxImageSize::AspectRatio(ratio)) => (Some(ratio.as_str()), None, None),
            Some(MinimaxImageSize::Dimensions(dimensions)) => {
                (None, Some(dimensions.width()), Some(dimensions.height()))
            }
            None => (None, None, None),
        };
        ImageRequestWire {
            model: &self.model,
            prompt: &self.prompt,
            subject_reference: &self.subject_references,
            aspect_ratio,
            width,
            height,
            response_format: self.response_format.as_str(),
            seed: self.seed,
            count: self.count,
            prompt_optimizer: self.prompt_optimizer,
        }
    }
}

impl fmt::Debug for MinimaxImageRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxImageRequest")
            .field("model", &self.model)
            .field("prompt_characters", &self.prompt.chars().count())
            .field("size", &self.size)
            .field("area", &self.area)
            .field("disable_prompt_enhanced", &self.disable_prompt_enhanced)
            .field("output_format", &self.output_format)
            .field("output_compression", &self.output_compression)
            .field("response_format", &self.response_format)
            .field("seed", &self.seed)
            .field("count", &self.count)
            .field("prompt_optimizer", &self.prompt_optimizer)
            .field("subject_reference_count", &self.subject_references.len())
            .finish()
    }
}

#[derive(Serialize)]
struct ImageRequestWire<'a> {
    model: &'a str,
    prompt: &'a str,
    #[serde(skip_serializing_if = "subject_references_are_empty")]
    subject_reference: &'a [MinimaxImageSubjectReference],
    #[serde(skip_serializing_if = "Option::is_none")]
    aspect_ratio: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    width: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    height: Option<u16>,
    response_format: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<i64>,
    #[serde(rename = "n")]
    count: u8,
    prompt_optimizer: bool,
}

#[derive(Serialize)]
struct H3ImageRequestWire<'a> {
    model: &'a str,
    prompt: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    aspect_ratio: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    area: Option<MinimaxImageArea>,
    #[serde(skip_serializing_if = "Option::is_none")]
    disable_prompt_enhanced: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_format: Option<MinimaxImageOutputFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_compression: Option<u8>,
    response_format: &'static str,
    #[serde(rename = "n")]
    count: u8,
}

/// Counts reported for a MiniMax image-generation response.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MinimaxImageMetadata {
    success_count: Option<u32>,
    failed_count: Option<u32>,
}

impl MinimaxImageMetadata {
    pub const fn success_count(self) -> Option<u32> {
        self.success_count
    }

    pub const fn failed_count(self) -> Option<u32> {
        self.failed_count
    }
}

/// A completed MiniMax image-generation response.
#[derive(Clone)]
pub struct MinimaxImageGeneration {
    id: Option<String>,
    urls: Vec<String>,
    base64_images: Vec<String>,
    metadata: MinimaxImageMetadata,
    extra: BTreeMap<String, Value>,
    data_extra: BTreeMap<String, Value>,
}

impl MinimaxImageGeneration {
    pub fn id(&self) -> Option<&str> {
        self.id.as_deref()
    }

    /// Explicitly expose generated URLs. MiniMax URLs may expire after 24
    /// hours and may contain signed query parameters.
    pub fn urls(&self) -> &[String] {
        &self.urls
    }

    /// Explicitly expose base64-encoded images.
    pub fn base64_images(&self) -> &[String] {
        &self.base64_images
    }

    pub const fn metadata(&self) -> MinimaxImageMetadata {
        self.metadata
    }

    pub fn extra(&self) -> &BTreeMap<String, Value> {
        &self.extra
    }

    /// Additional response data. H3 Image stores per-item metadata (including errors)
    /// under `items` in original response order, without duplicating image payloads.
    pub fn data_extra(&self) -> &BTreeMap<String, Value> {
        &self.data_extra
    }

    pub fn into_urls(self) -> Vec<String> {
        self.urls
    }

    pub fn into_base64_images(self) -> Vec<String> {
        self.base64_images
    }
}

impl fmt::Debug for MinimaxImageGeneration {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxImageGeneration")
            .field("has_id", &self.id.is_some())
            .field("url_count", &self.urls.len())
            .field("base64_image_count", &self.base64_images.len())
            .field("metadata", &self.metadata)
            .field("extra_field_count", &self.extra.len())
            .field("data_extra_field_count", &self.data_extra.len())
            .finish()
    }
}

/// Shared, lightweight handle for MiniMax's provider-native Image API.
#[derive(Clone)]
pub struct MinimaxImages {
    runtime: Arc<NativeRuntime>,
}

impl MinimaxImages {
    pub(crate) fn new(runtime: Arc<NativeRuntime>) -> Self {
        Self { runtime }
    }

    pub async fn generate(
        &self,
        request: MinimaxImageRequest,
    ) -> Result<MinimaxImageGeneration, Error> {
        self.generate_with_options(request, CallOptions::default())
            .await
    }

    pub async fn generate_with_options(
        &self,
        request: MinimaxImageRequest,
        options: CallOptions,
    ) -> Result<MinimaxImageGeneration, Error> {
        request.validate()?;
        let expected_format = request.response_format;
        if request.h3 {
            let body = json_body(&request.h3_wire(), "MiniMax H3 Image request is invalid")?;
            let response: H3ImageResponseEnvelope = self
                .runtime
                .post_json(target(H3_IMAGE_GENERATION_TARGET)?, body, options)
                .await?;
            return response.into_generation(expected_format, request.count);
        }
        let body = json_body(&request.wire(), "MiniMax image request is invalid")?;
        let response: ImageResponseEnvelope = self
            .runtime
            .post_json(target(IMAGE_GENERATION_TARGET)?, body, options)
            .await?;
        response.into_generation(expected_format)
    }
}

impl fmt::Debug for MinimaxImages {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxImages")
            .field("runtime", &"shared")
            .finish()
    }
}

#[derive(Deserialize)]
struct H3ImageResponseEnvelope {
    data: Option<Vec<H3ImageDataWire>>,
    request_id: Option<String>,
    base_resp: Option<BaseResponse>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

native_responses!(false; H3ImageResponseEnvelope);

#[derive(Deserialize)]
struct H3ImageDataWire {
    url: Option<String>,
    b64_json: Option<String>,
    error: Option<serde_json::Map<String, Value>>,
    #[serde(flatten)]
    extra: serde_json::Map<String, Value>,
}

impl H3ImageResponseEnvelope {
    fn into_generation(
        self,
        format: MinimaxImageResponseFormat,
        requested_count: u8,
    ) -> Result<MinimaxImageGeneration, Error> {
        let data = self
            .data
            .ok_or_else(|| protocol_violation("MiniMax H3 Image response omitted data"))?;
        if data.len() != usize::from(requested_count) {
            return Err(protocol_violation(
                "MiniMax H3 Image response count did not match the request",
            ));
        }
        let mut urls = Vec::new();
        let mut base64_images = Vec::new();
        let mut items = Vec::with_capacity(data.len());
        let mut failed_count = 0;
        for item in data {
            let H3ImageDataWire {
                url,
                b64_json,
                error,
                mut extra,
            } = item;
            match (error, url, b64_json) {
                (Some(error), None, None) => {
                    failed_count += 1;
                    extra.insert("error".to_string(), Value::Object(error));
                }
                (None, Some(url), None)
                    if format == MinimaxImageResponseFormat::Url && !url.trim().is_empty() =>
                {
                    urls.push(url)
                }
                (None, None, Some(image))
                    if format == MinimaxImageResponseFormat::Base64 && !image.is_empty() =>
                {
                    base64_images.push(image)
                }
                _ => {
                    return Err(protocol_violation(
                        "MiniMax H3 Image returned an invalid image or unexpected representation",
                    ));
                }
            }
            items.push(Value::Object(extra));
        }
        if failed_count == u32::from(requested_count) {
            return Err(protocol_violation(
                "MiniMax H3 Image returned HTTP success without any successful images",
            ));
        }
        Ok(MinimaxImageGeneration {
            id: self.request_id,
            urls,
            base64_images,
            metadata: MinimaxImageMetadata {
                success_count: Some(u32::from(requested_count) - failed_count),
                failed_count: Some(failed_count),
            },
            extra: self.extra,
            data_extra: BTreeMap::from([("items".to_string(), Value::Array(items))]),
        })
    }
}

#[derive(Deserialize)]
struct ImageResponseEnvelope {
    #[serde(default)]
    data: Option<ImageDataWire>,
    #[serde(default)]
    metadata: Option<ImageMetadataWire>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    base_resp: Option<BaseResponse>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

impl ImageResponseEnvelope {
    fn into_generation(
        self,
        expected_format: MinimaxImageResponseFormat,
    ) -> Result<MinimaxImageGeneration, Error> {
        let data = self
            .data
            .ok_or_else(|| protocol_violation("MiniMax image response omitted generation data"))?;
        let metadata = self
            .metadata
            .map_or_else(MinimaxImageMetadata::default, |metadata| {
                MinimaxImageMetadata {
                    success_count: metadata.success_count,
                    failed_count: metadata.failed_count,
                }
            });
        let (expected, unexpected) = match expected_format {
            MinimaxImageResponseFormat::Url => (&data.image_urls, &data.image_base64),
            MinimaxImageResponseFormat::Base64 => (&data.image_base64, &data.image_urls),
        };
        if !unexpected.is_empty() {
            return Err(protocol_violation(
                "MiniMax image response returned an unexpected representation",
            ));
        }
        if metadata
            .success_count
            .is_some_and(|reported| reported as usize != expected.len())
        {
            return Err(protocol_violation(
                "MiniMax image response success count did not match its output",
            ));
        }
        Ok(MinimaxImageGeneration {
            id: self.id,
            urls: data.image_urls,
            base64_images: data.image_base64,
            metadata,
            extra: self.extra,
            data_extra: data.extra,
        })
    }
}

native_responses!(true; ImageResponseEnvelope);

#[derive(Deserialize)]
struct ImageDataWire {
    #[serde(default)]
    image_urls: Vec<String>,
    #[serde(default)]
    image_base64: Vec<String>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct ImageMetadataWire {
    #[serde(default, deserialize_with = "deserialize_optional_u32")]
    success_count: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_optional_u32")]
    failed_count: Option<u32>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum WireU32 {
    Number(u32),
    Decimal(String),
}

fn deserialize_optional_u32<'de, D>(deserializer: D) -> Result<Option<u32>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<WireU32>::deserialize(deserializer)?;
    value
        .map(|value| match value {
            WireU32::Number(value) => Ok(value),
            WireU32::Decimal(value) => value.parse::<u32>().map_err(serde::de::Error::custom),
        })
        .transpose()
}

fn validate_dimension(value: u16) -> Result<(), Error> {
    if !(512..=2048).contains(&value) || !value.is_multiple_of(8) {
        return Err(invalid_input(
            "MiniMax image dimensions must be between 512 and 2048 and divisible by 8",
        ));
    }
    Ok(())
}

fn validate_count(count: u8, h3: bool) -> Result<(), Error> {
    let maximum = if h3 {
        MAX_H3_IMAGE_COUNT
    } else {
        MAX_IMAGE_COUNT
    };
    if !(1..=maximum).contains(&count) {
        return Err(invalid_input(if h3 {
            "MiniMax H3 Image count must be between 1 and 10"
        } else {
            "MiniMax image count must be between 1 and 9"
        }));
    }
    Ok(())
}

fn subject_references_are_empty(value: &&[MinimaxImageSubjectReference]) -> bool {
    value.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::minimax::resources::common::validate_base_response;

    #[test]
    fn image_request_encodes_the_native_wire_contract() {
        let request = MinimaxImageRequest::new(IMAGE_01, "private image prompt")
            .expect("request should be valid")
            .with_dimensions(
                MinimaxImageDimensions::new(1_024, 768).expect("dimensions should be valid"),
            )
            .expect("image-01 should support dimensions")
            .with_response_format(MinimaxImageResponseFormat::Base64)
            .with_seed(-42)
            .with_count(2)
            .expect("count should be valid")
            .with_prompt_optimizer(true)
            .with_subject_reference(
                MinimaxImageSubjectReference::character(
                    "https://example.invalid/private.png?token=secret",
                )
                .expect("reference should be valid"),
            );

        assert_eq!(
            serde_json::to_value(request.wire()).expect("request should serialize"),
            serde_json::json!({
                "model": "image-01",
                "prompt": "private image prompt",
                "subject_reference": [{
                    "type": "character",
                    "image_file": "https://example.invalid/private.png?token=secret"
                }],
                "width": 1024,
                "height": 768,
                "response_format": "base64",
                "seed": -42,
                "n": 2,
                "prompt_optimizer": true
            })
        );
    }

    #[test]
    fn image_validation_keeps_operation_invariants_without_closing_future_models() {
        let live = MinimaxImageRequest::new(IMAGE_01_LIVE, "animate this portrait")
            .expect("a staged request should be constructible");
        assert_eq!(
            live.validate()
                .expect_err("live model must require a subject")
                .kind(),
            ErrorKind::InvalidInput
        );

        let live = live.with_subject_reference(
            MinimaxImageSubjectReference::character("data:image/png;base64,cHJpdmF0ZQ==")
                .expect("reference should be valid"),
        );
        live.validate()
            .expect("live request with a subject should be valid");

        let future = MinimaxImageRequest::new("image-future", "future baseline request")
            .expect("future model ids should remain open");
        let future = future
            .with_dimensions(
                MinimaxImageDimensions::new(512, 512).expect("dimensions should be valid"),
            )
            .expect("future models should preserve explicit dimension intent");
        let wire = serde_json::to_value(future.wire()).expect("request should serialize");
        assert_eq!(wire["width"], 512);
        assert_eq!(wire["height"], 512);

        assert_eq!(
            MinimaxImageRequest::new(IMAGE_01, "valid prompt")
                .expect("request should be valid")
                .with_count(0)
                .expect_err("zero images must fail")
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    #[test]
    fn image_response_decodes_counts_and_preserves_unknown_fields() {
        let response: ImageResponseEnvelope = serde_json::from_value(serde_json::json!({
            "id": "private-trace-id",
            "data": {
                "image_urls": ["https://example.invalid/generated.png?token=secret"],
                "future_data": {"nested": true}
            },
            "metadata": {
                "success_count": "1",
                "failed_count": 0
            },
            "future_response": [1, 2, 3],
            "base_resp": {"status_code": 0, "status_msg": "success"}
        }))
        .expect("response should decode");
        validate_base_response(response.base_response()).expect("base response should succeed");

        let generation = response
            .into_generation(MinimaxImageResponseFormat::Url)
            .expect("generation should decode");
        assert_eq!(generation.id(), Some("private-trace-id"));
        assert_eq!(generation.urls().len(), 1);
        assert_eq!(generation.metadata().success_count(), Some(1));
        assert_eq!(generation.metadata().failed_count(), Some(0));
        assert!(generation.extra().contains_key("future_response"));
        assert!(generation.data_extra().contains_key("future_data"));
    }

    #[test]
    fn image_response_rejects_the_wrong_representation() {
        let response: ImageResponseEnvelope = serde_json::from_value(serde_json::json!({
            "data": {"image_base64": ["cHJpdmF0ZQ=="]},
            "metadata": {"success_count": 1},
            "base_resp": {"status_code": 0, "status_msg": "success"}
        }))
        .expect("response should decode");

        assert_eq!(
            response
                .into_generation(MinimaxImageResponseFormat::Url)
                .expect_err("unexpected representation must fail")
                .kind(),
            ErrorKind::ProtocolViolation
        );
    }

    #[test]
    fn image_debug_output_redacts_prompts_references_and_generated_content() {
        let request = MinimaxImageRequest::new(IMAGE_01, "SUPER_SECRET_IMAGE_PROMPT")
            .expect("request should be valid")
            .with_subject_reference(
                MinimaxImageSubjectReference::character(
                    "https://example.invalid/private.png?token=SUPER_SECRET_TOKEN",
                )
                .expect("reference should be valid"),
            );
        let request_debug = format!("{request:?}");
        assert!(!request_debug.contains("SUPER_SECRET_IMAGE_PROMPT"));
        assert!(!request_debug.contains("SUPER_SECRET_TOKEN"));

        let response: ImageResponseEnvelope = serde_json::from_value(serde_json::json!({
            "id": "SUPER_SECRET_TRACE",
            "data": {
                "image_urls": [
                    "https://example.invalid/generated.png?token=SUPER_SECRET_OUTPUT"
                ]
            },
            "metadata": {"success_count": 1},
            "future_secret": "SUPER_SECRET_EXTRA",
            "base_resp": {"status_code": 0, "status_msg": "success"}
        }))
        .expect("response should decode");
        let generation = response
            .into_generation(MinimaxImageResponseFormat::Url)
            .expect("generation should decode");
        let response_debug = format!("{generation:?}");
        assert!(!response_debug.contains("SUPER_SECRET_TRACE"));
        assert!(!response_debug.contains("SUPER_SECRET_OUTPUT"));
        assert!(!response_debug.contains("SUPER_SECRET_EXTRA"));
    }
}
