//! OpenAI portable `/v1/images/edits` implementation.

use std::{fmt, sync::Arc};

use async_trait::async_trait;
use http::Method;
use http::header::{ACCEPT, CONTENT_TYPE, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use siumai_core::{
    CallOptions, Error, ErrorContext, ErrorKind, ImageEditInput, ImageEditModel, ImageEditRequest,
    ImageLimits, ImageRequest, ImageResponse, MaskSemantics, MediaData, Model, ModelDescriptor,
    ModelFamily, ModelId, ModelOperation, ProviderOptionError, ProviderScope, TypedProviderOptions,
};
use siumai_protocol_openai::image::decode_image_response;
use siumai_transport::{
    MultipartBody, MultipartPart, ReplaySafety, RequestBody, RequestHeaders, RequestPlan,
    RequestTarget,
};

use super::http_error::{request_build_error, response_error};
use super::image::{
    KnownImageModel, known_official_image_model, protocol_output_format, response_request_id,
    validate_known_output_format,
};
use super::provider::OpenAiRuntime;
use super::tools::{
    OpenAiImageBackground, OpenAiImageComplexity, OpenAiImageInputFidelity,
    OpenAiImageOutputFormat, OpenAiImageSvgOptions, validate_image_background,
};

pub(crate) const API_MODE_ID: &str = "image-edits";
const TARGET: &str = "/images/edits";
const MAX_USER_BYTES: usize = 2_048;

/// Quality controls for OpenAI image edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum OpenAiImageEditQuality {
    Auto,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

/// Typed controls for OpenAI image-edit calls.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct OpenAiImageEditOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_fidelity: Option<OpenAiImageInputFidelity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<OpenAiImageBackground>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<OpenAiImageEditQuality>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_format: Option<OpenAiImageOutputFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_compression: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub complexity: Option<OpenAiImageComplexity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub svg: Option<OpenAiImageSvgOptions>,
}

impl fmt::Debug for OpenAiImageEditOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiImageEditOptions")
            .finish_non_exhaustive()
    }
}

impl OpenAiImageEditOptions {
    pub const fn with_input_fidelity(mut self, value: OpenAiImageInputFidelity) -> Self {
        self.input_fidelity = Some(value);
        self
    }

    pub const fn with_background(mut self, value: OpenAiImageBackground) -> Self {
        self.background = Some(value);
        self
    }

    pub const fn with_quality(mut self, value: OpenAiImageEditQuality) -> Self {
        self.quality = Some(value);
        self
    }

    pub const fn with_output_format(mut self, value: OpenAiImageOutputFormat) -> Self {
        self.output_format = Some(value);
        self
    }

    pub fn with_output_compression(mut self, value: u8) -> Result<Self, ProviderOptionError> {
        self.output_compression = Some(value);
        self.validate()?;
        Ok(self)
    }

    pub fn with_user(mut self, value: impl Into<String>) -> Result<Self, ProviderOptionError> {
        self.user = Some(value.into());
        self.validate()?;
        Ok(self)
    }

    pub const fn with_complexity(mut self, complexity: OpenAiImageComplexity) -> Self {
        self.complexity = Some(complexity);
        self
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
        if self.output_compression.is_some()
            && !matches!(
                format,
                OpenAiImageOutputFormat::Jpeg | OpenAiImageOutputFormat::Webp
            )
        {
            return Err(rejected(
                "output_compression",
                "compression requires jpeg or webp output",
            ));
        }
        validate_image_background(format, self.background)?;
        if let Some(svg) = &self.svg {
            svg.validate(format)?;
        }
        Ok(())
    }
}

impl TypedProviderOptions for OpenAiImageEditOptions {
    const NAMESPACE: &'static str = "openai";
    const MODEL_FAMILY: ModelFamily = ModelFamily::ImageEdit;
    const API_MODE: Option<&'static str> = Some(API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self.output_compression.is_some_and(|value| value > 100) {
            return Err(rejected("output_compression", "must be between 0 and 100"));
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
        if self.user.as_deref().is_some_and(|value| {
            value.trim().is_empty()
                || value.len() > MAX_USER_BYTES
                || value.chars().any(char::is_control)
        }) {
            return Err(rejected(
                "user",
                "must be non-empty, contain no control characters, and be at most 2048 bytes",
            ));
        }
        Ok(())
    }
}

/// A lightweight handle for the multipart Images edit endpoint.
#[derive(Clone)]
pub struct OpenAiImageEditModel {
    runtime: Arc<OpenAiRuntime>,
    descriptor: ModelDescriptor,
    defaults: OpenAiImageEditOptions,
}

impl OpenAiImageEditModel {
    pub(crate) fn new(
        runtime: Arc<OpenAiRuntime>,
        scope: Arc<ProviderScope>,
        model: ModelId,
        defaults: OpenAiImageEditOptions,
    ) -> Self {
        let instance_id = runtime.instance_id.clone();
        Self {
            runtime,
            descriptor: ModelDescriptor::from_scope(
                scope,
                model,
                ModelFamily::ImageEdit,
                instance_id,
            ),
            defaults,
        }
    }

    fn options(
        &self,
        request: &ImageEditRequest,
        call: &CallOptions,
    ) -> Result<OpenAiImageEditOptions, Error> {
        let selection = call.provider_options_for(self).map_err(option_error)?;
        if selection.raw_override().is_some() {
            return Err(Error::invalid_input(
                "OpenAI image edits accept only typed provider options",
            ));
        }
        let mut options = self.defaults.clone();
        for entry in selection.typed() {
            let layer: OpenAiImageEditOptions =
                serde_json::from_value(Value::Object(entry.value().clone()))
                    .map_err(|_| Error::invalid_input("OpenAI image edit options are invalid"))?;
            options.input_fidelity = layer.input_fidelity.or(options.input_fidelity);
            options.background = layer.background.or(options.background);
            options.quality = layer.quality.or(options.quality);
            options.output_format = layer.output_format.or(options.output_format);
            if let Some(format) = layer.output_format
                && format != OpenAiImageOutputFormat::Svg
            {
                options.svg = None;
            }
            options.output_compression = layer.output_compression.or(options.output_compression);
            options.user = layer.user.or(options.user);
            options.complexity = layer.complexity.or(options.complexity);
            options.svg = layer.svg.or(options.svg);
        }
        if let Some(format) = request.format().map(parse_output_format).transpose()? {
            if options.output_format.is_some_and(|native| native != format) {
                return Err(Error::invalid_input(
                    "portable image edit format conflicts with OpenAI output_format",
                ));
            }
            if format != OpenAiImageOutputFormat::Svg {
                options.svg = None;
            }
            options.output_format = Some(format);
        }
        options.validate().map_err(option_error)?;
        if options.output_format.is_none() {
            options
                .validate_output(OpenAiImageOutputFormat::Png)
                .map_err(option_error)?;
        }
        if options.output_format == Some(OpenAiImageOutputFormat::Svg) && request.count() != 1 {
            return Err(Error::invalid_input(
                "OpenAI SVG image edits require exactly one output image",
            ));
        }
        self.validate_known_model_options(&options)?;
        Ok(options)
    }

    fn validate_known_model_options(&self, options: &OpenAiImageEditOptions) -> Result<(), Error> {
        let Some(model_kind) = known_official_image_model(self.descriptor.scope(), self.model_id())
        else {
            return Ok(());
        };
        if let Some(format) = options.output_format {
            validate_known_output_format(self.model_id().as_str(), format)?;
        }
        if model_kind != KnownImageModel::GptImage26 && options.complexity.is_some() {
            return Err(Error::invalid_input(
                "the selected OpenAI image model does not support complexity controls",
            ));
        }
        if options.input_fidelity.is_some()
            && matches!(
                model_kind,
                KnownImageModel::GptImage2
                    | KnownImageModel::GptImage25
                    | KnownImageModel::GptImage26
                    | KnownImageModel::DallE2
                    | KnownImageModel::DallE3
            )
        {
            return Err(Error::invalid_input(
                "the selected OpenAI image model does not accept input_fidelity on image edits",
            ));
        }
        if matches!(
            options.quality,
            Some(OpenAiImageEditQuality::Xhigh | OpenAiImageEditQuality::Max)
        ) && !matches!(
            model_kind,
            KnownImageModel::GptImage25 | KnownImageModel::GptImage26
        ) {
            return Err(Error::invalid_input(
                "OpenAI image edit quality is not supported by the selected model",
            ));
        }
        Ok(())
    }

    fn plan(
        &self,
        request: &ImageEditRequest,
        options: &OpenAiImageEditOptions,
    ) -> Result<RequestPlan, Error> {
        if !(1..=16).contains(&request.images().len()) {
            return Err(Error::invalid_input(
                "OpenAI image edits require one to 16 input images",
            ));
        }
        if let Some(mask) = request.mask() {
            if mask.semantics != MaskSemantics::TransparentIsEditable {
                return Err(Error::invalid_input(
                    "OpenAI image edits require transparent-is-editable mask semantics",
                ));
            }
            if !mask.input.media_type.eq_ignore_ascii_case("image/png") {
                return Err(Error::invalid_input(
                    "OpenAI image edit masks must use image/png",
                ));
            }
        }
        let uses_url = request
            .images()
            .iter()
            .any(|image| matches!(image.data, MediaData::Url(_)))
            || request
                .mask()
                .is_some_and(|mask| matches!(mask.input.data, MediaData::Url(_)));
        if uses_url {
            return self.json_plan(request, options);
        }
        let mut parts = vec![
            multipart_text("model", self.model_id().as_str())?,
            multipart_text("prompt", request.prompt())?,
        ];
        let image_name = if request.images().len() > 1 {
            "image[]"
        } else {
            "image"
        };
        for image in request.images() {
            parts.push(image_part(
                image_name,
                image,
                default_filename(&image.media_type),
            )?);
        }
        if let Some(mask) = request.mask() {
            parts.push(image_part("mask", &mask.input, "mask.png")?);
        }
        let size = request
            .size()
            .map(|size| format!("{}x{}", size.width(), size.height()));
        if let Some(size) = size.as_deref() {
            parts.push(multipart_text("size", size)?);
        }
        if request.count() > 1 {
            parts.push(multipart_text("n", &request.count().to_string())?);
        }
        let fields = serde_json::to_value(options).map_err(serialize_error)?;
        for (name, value) in fields.as_object().into_iter().flatten() {
            match value {
                Value::String(value) => parts.push(multipart_text(name, value)?),
                Value::Number(value) => parts.push(multipart_text(name, &value.to_string())?),
                Value::Object(map) if name == "svg" => {
                    if let Some(model) = map.get("model").and_then(Value::as_str) {
                        parts.push(multipart_text("svg[model]", model)?);
                    }
                    if let Some(effort) = map
                        .get("reasoning")
                        .and_then(|value| value.get("effort"))
                        .and_then(Value::as_str)
                    {
                        parts.push(multipart_text("svg[reasoning][effort]", effort)?);
                    }
                }
                _ => {
                    return Err(Error::new(
                        ErrorKind::Internal,
                        "invalid OpenAI image edit form field",
                    ));
                }
            }
        }
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
            .map_err(request_plan_error)?;
        RequestPlan::new(
            Method::POST,
            RequestTarget::new(TARGET).map_err(request_plan_error)?,
        )
        .with_headers(headers)
        .with_body(RequestBody::multipart(MultipartBody::new(parts)))
        .with_replay_safety(ReplaySafety::Never)
        .map_err(request_plan_error)
    }

    fn json_plan(
        &self,
        request: &ImageEditRequest,
        options: &OpenAiImageEditOptions,
    ) -> Result<RequestPlan, Error> {
        let max_request_bytes = self.runtime.transport.limits().max_request_bytes;
        validate_json_request_budget(self.model_id().as_str(), request, max_request_bytes)?;
        let mut body = Map::new();
        body.insert(
            "model".to_owned(),
            Value::String(self.model_id().as_str().to_owned()),
        );
        body.insert(
            "prompt".to_owned(),
            Value::String(request.prompt().to_owned()),
        );
        let images = request
            .images()
            .iter()
            .map(|input| json_image_ref(input, None))
            .collect::<Result<Vec<_>, _>>()?;
        body.insert("images".to_owned(), Value::Array(images));
        if let Some(mask) = request.mask() {
            body.insert(
                "mask".to_owned(),
                json_image_ref(&mask.input, Some(mask.input.media_type.as_str()))?,
            );
        }
        if let Some(size) = request.size() {
            body.insert(
                "size".to_owned(),
                Value::String(format!("{}x{}", size.width(), size.height())),
            );
        }
        if request.count() > 1 {
            body.insert("n".to_owned(), Value::from(request.count()));
        }
        let fields = serde_json::to_value(options).map_err(serialize_error)?;
        for (name, value) in fields.as_object().into_iter().flatten() {
            body.insert(name.clone(), value.clone());
        }
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
            .and_then(|headers| {
                headers.try_insert(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            })
            .map_err(request_plan_error)?;
        let mut encoded = BoundedJsonWriter::new(max_request_bytes);
        serde_json::to_writer(&mut encoded, &Value::Object(body)).map_err(|error| {
            if encoded.exceeded {
                request_plan_error(siumai_transport::RequestBuildError::BodyTooLarge {
                    maximum: max_request_bytes,
                })
            } else {
                serialize_error(error)
            }
        })?;
        let body = RequestBody::bytes(encoded.into_bytes());
        RequestPlan::new(
            Method::POST,
            RequestTarget::new(TARGET).map_err(request_plan_error)?,
        )
        .with_headers(headers)
        .with_body(body)
        .with_replay_safety(ReplaySafety::Never)
        .map_err(request_plan_error)
    }

    fn contextualize(&self, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: Some(ModelOperation::EditImage),
            provider: Some(self.provider_id().clone()),
            model: Some(self.model_id().clone()),
            ..Default::default()
        })
    }
}

impl Model for OpenAiImageEditModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

impl fmt::Debug for OpenAiImageEditModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiImageEditModel")
            .field("descriptor", &self.descriptor)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl ImageEditModel for OpenAiImageEditModel {
    fn limits(&self) -> ImageLimits {
        ImageLimits {
            max_outputs_per_call: Some(10),
        }
    }

    fn supported_mask_semantics(&self) -> Option<MaskSemantics> {
        Some(MaskSemantics::TransparentIsEditable)
    }

    async fn edit_image(
        &self,
        request: ImageEditRequest,
        call: CallOptions,
    ) -> Result<ImageResponse, Error> {
        async {
            let call = call.resolve_deadline()?;
            let image_request = ImageRequest::new(request.prompt())?.with_count(request.count())?;
            self.limits().validate(&image_request)?;
            let options = self.options(&request, &call)?;
            let plan = self.plan(&request, &options)?;
            let response = self.runtime.transport.execute(plan, call).await?;
            if !response.status().is_success() {
                return Err(response_error(
                    "OpenAI rejected the image edit request",
                    response,
                ));
            }
            let (_, headers, body) = response.into_parts();
            let format = options.output_format.map(protocol_output_format);
            let mut decoded =
                decode_image_response(&body, &image_request, self.model_id(), format)?;
            decoded.metadata.request_id = response_request_id(&headers);
            Ok(decoded)
        }
        .await
        .map_err(|error| self.contextualize(error))
    }
}

fn multipart_text(name: &str, value: &str) -> Result<MultipartPart, Error> {
    MultipartPart::field(name, value.as_bytes().to_vec()).map_err(request_plan_error)
}

fn image_part(
    name: &str,
    input: &ImageEditInput,
    default_filename: &str,
) -> Result<MultipartPart, Error> {
    let MediaData::Bytes(bytes) = &input.data else {
        return Err(Error::invalid_input(
            "OpenAI image edits require image and mask bytes",
        ));
    };
    if bytes.is_empty() {
        return Err(Error::invalid_input(
            "OpenAI image edit files must not be empty",
        ));
    }
    let content_type = HeaderValue::from_str(&input.media_type).map_err(|source| {
        Error::invalid_input("OpenAI image media type is invalid").with_source(source)
    })?;
    MultipartPart::file(
        name,
        input.filename.as_deref().unwrap_or(default_filename),
        content_type,
        bytes.clone(),
    )
    .map_err(request_plan_error)
}

fn default_filename(media_type: &str) -> &'static str {
    match media_type.to_ascii_lowercase().as_str() {
        "image/jpeg" | "image/jpg" => "image.jpg",
        "image/webp" => "image.webp",
        _ => "image.png",
    }
}

fn validate_json_request_budget(
    model_id: &str,
    request: &ImageEditRequest,
    max_request_bytes: usize,
) -> Result<(), Error> {
    let mut minimum_bytes = model_id
        .len()
        .checked_add(request.prompt().len())
        .and_then(|total| total.checked_add(32));
    let mut add_input = |input: &ImageEditInput| {
        let contribution = match &input.data {
            MediaData::Url(url) => Some(url.len()),
            MediaData::Bytes(bytes) => bytes
                .len()
                .div_ceil(3)
                .checked_mul(4)
                .and_then(|b64| b64.checked_add(input.media_type.len()))
                .and_then(|len| len.checked_add("data:;base64,".len())),
            _ => Some(0),
        };
        minimum_bytes = minimum_bytes
            .zip(contribution)
            .and_then(|(total, extra)| total.checked_add(extra));
    };
    for image in request.images() {
        add_input(image);
    }
    if let Some(mask) = request.mask() {
        add_input(&mask.input);
    }
    if minimum_bytes.is_none_or(|total| total > max_request_bytes) {
        return Err(request_plan_error(
            siumai_transport::RequestBuildError::BodyTooLarge {
                maximum: max_request_bytes,
            },
        ));
    }
    Ok(())
}

struct BoundedJsonWriter {
    buffer: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl BoundedJsonWriter {
    fn new(limit: usize) -> Self {
        Self {
            buffer: Vec::new(),
            limit,
            exceeded: false,
        }
    }

    fn into_bytes(self) -> Vec<u8> {
        self.buffer
    }
}

impl std::io::Write for BoundedJsonWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.buffer.len().saturating_add(buf.len()) > self.limit {
            self.exceeded = true;
            return Err(std::io::Error::other("request body limit exceeded"));
        }
        self.buffer.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn json_image_ref(
    input: &ImageEditInput,
    expected_media_type: Option<&str>,
) -> Result<Value, Error> {
    let image_url = match &input.data {
        MediaData::Url(url) => {
            if !is_supported_image_edit_url(url, expected_media_type) {
                return Err(Error::invalid_input(
                    "OpenAI image edit URLs must use valid https:// URLs without credentials or valid data:image/ base64 URLs",
                ));
            }
            url.clone()
        }
        MediaData::Bytes(bytes) => {
            if bytes.is_empty() {
                return Err(Error::invalid_input(
                    "OpenAI image edit files must not be empty",
                ));
            }
            HeaderValue::from_str(&input.media_type).map_err(|source| {
                Error::invalid_input("OpenAI image media type is invalid").with_source(source)
            })?;
            format!("data:{};base64,{}", input.media_type, encode_base64(bytes))
        }
        _ => {
            return Err(Error::invalid_input(
                "OpenAI image edits accept image bytes or HTTPS/data URLs",
            ));
        }
    };
    Ok(json!({ "image_url": image_url }))
}

fn is_supported_image_edit_url(url: &str, expected_media_type: Option<&str>) -> bool {
    if url.is_empty()
        || url.chars().any(|ch| ch.is_control() || ch.is_whitespace())
        || url.contains('#')
    {
        return false;
    }
    if url
        .get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
    {
        let Ok(uri) = http::Uri::try_from(url) else {
            return false;
        };
        let Some(authority) = uri.authority() else {
            return false;
        };
        return uri
            .scheme_str()
            .is_some_and(|scheme| scheme.eq_ignore_ascii_case("https"))
            && !authority.as_str().contains('@')
            && !authority.host().is_empty();
    }
    let Some(rest) = url
        .get(..5)
        .filter(|prefix| prefix.eq_ignore_ascii_case("data:"))
        .map(|_| &url[5..])
    else {
        return false;
    };
    let Some((meta, payload)) = rest.split_once(',') else {
        return false;
    };
    let Some(mime) = meta.strip_suffix(";base64") else {
        return false;
    };
    if !is_valid_image_mime_type(mime) {
        return false;
    }
    if let Some(expected) = expected_media_type
        && !mime.eq_ignore_ascii_case(expected)
    {
        return false;
    }
    is_valid_non_empty_base64(payload)
}

fn is_valid_image_mime_type(mime: &str) -> bool {
    let Some(subtype) = mime
        .get(..6)
        .filter(|prefix| prefix.eq_ignore_ascii_case("image/"))
        .map(|_| &mime[6..])
    else {
        return false;
    };
    !subtype.is_empty()
        && subtype.len() <= 64
        && subtype
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'+' | b'_'))
}

fn is_valid_non_empty_base64(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return false;
    }
    fn decode_sextet(byte: u8) -> Option<u8> {
        match byte {
            b'A'..=b'Z' => Some(byte - b'A'),
            b'a'..=b'z' => Some(byte - b'a' + 26),
            b'0'..=b'9' => Some(byte - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let last_chunk_start = bytes.len() - 4;
    for (offset, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let is_last = offset * 4 == last_chunk_start;
        if decode_sextet(chunk[0]).is_none() {
            return false;
        }
        let Some(b) = decode_sextet(chunk[1]) else {
            return false;
        };
        match (chunk[2], chunk[3]) {
            (b'=', b'=') if is_last => {
                if b & 0x0f != 0 {
                    return false;
                }
            }
            (c, b'=') if is_last => {
                let Some(c) = decode_sextet(c) else {
                    return false;
                };
                if c & 0x03 != 0 {
                    return false;
                }
            }
            (c, d) => {
                if decode_sextet(c).is_none() || decode_sextet(d).is_none() {
                    return false;
                }
            }
        }
    }
    true
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let (chunks, remainder) = bytes.as_chunks::<3>();
    for chunk in chunks {
        let triple = ((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | (chunk[2] as u32);
        encoded.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        encoded.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        encoded.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        encoded.push(TABLE[(triple & 0x3f) as usize] as char);
    }
    match remainder {
        [a] => {
            let triple = (*a as u32) << 16;
            encoded.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
            encoded.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
            encoded.push('=');
            encoded.push('=');
        }
        [a, b] => {
            let triple = ((*a as u32) << 16) | ((*b as u32) << 8);
            encoded.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
            encoded.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
            encoded.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
            encoded.push('=');
        }
        _ => {}
    }
    encoded
}

fn parse_output_format(value: &str) -> Result<OpenAiImageOutputFormat, Error> {
    match value.to_ascii_lowercase().as_str() {
        "png" | "image/png" => Ok(OpenAiImageOutputFormat::Png),
        "jpeg" | "jpg" | "image/jpeg" => Ok(OpenAiImageOutputFormat::Jpeg),
        "webp" | "image/webp" => Ok(OpenAiImageOutputFormat::Webp),
        "gif" | "image/gif" => Ok(OpenAiImageOutputFormat::Gif),
        "svg" | "image/svg+xml" => Ok(OpenAiImageOutputFormat::Svg),
        _ => Err(Error::invalid_input(
            "OpenAI image edit output format must be png, jpeg, webp, gif, or svg",
        )),
    }
}

fn serialize_error(source: serde_json::Error) -> Error {
    Error::new(
        ErrorKind::Internal,
        "OpenAI image edit option could not be encoded",
    )
    .with_source(source)
}

fn request_plan_error(source: siumai_transport::RequestBuildError) -> Error {
    request_build_error(
        "OpenAI image edit request violates the transport contract",
        source,
    )
}

fn rejected(path: &str, reason: &str) -> ProviderOptionError {
    ProviderOptionError::Rejected {
        path: path.to_owned(),
        reason: reason.to_owned(),
    }
}

fn option_error(source: ProviderOptionError) -> Error {
    Error::invalid_input("provider options are invalid for OpenAI image edits").with_source(source)
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_core::{ImageEditMask, MaskSemantics};

    #[test]
    fn json_image_ref_rejects_userinfo_urls_bad_base64_and_mask_mime_mismatch() {
        let with_userinfo =
            ImageEditInput::from_url("image/png", "https://user:secret@example.com/a.png").unwrap();
        assert!(json_image_ref(&with_userinfo, None).is_err());

        let empty_b64 = ImageEditInput::from_url("image/png", "data:image/png;base64,").unwrap();
        assert!(json_image_ref(&empty_b64, None).is_err());

        let bad_b64 = ImageEditInput::from_url("image/png", "data:image/png;base64,!!!").unwrap();
        assert!(json_image_ref(&bad_b64, None).is_err());

        let wrong_mask_mime =
            ImageEditInput::from_url("image/png", "data:image/jpeg;base64,AAAA").unwrap();
        assert!(json_image_ref(&wrong_mask_mime, Some("image/png")).is_err());

        let valid_mask =
            ImageEditInput::from_url("image/png", "data:image/png;base64,AAAA").unwrap();
        assert!(json_image_ref(&valid_mask, Some("image/png")).is_ok());

        let valid_https =
            ImageEditInput::from_url("image/png", "https://example.com/image.png").unwrap();
        assert!(json_image_ref(&valid_https, None).is_ok());
    }

    #[test]
    fn json_request_budget_rejects_oversized_mixed_inputs_before_base64() {
        let url_image = ImageEditInput::from_url("image/png", "https://example.com/a.png").unwrap();
        let bytes_image = ImageEditInput::from_bytes("image/png", vec![1u8; 4096]).unwrap();
        let request = ImageEditRequest::new("edit", vec![url_image, bytes_image])
            .unwrap()
            .with_mask(ImageEditMask::new(
                ImageEditInput::from_url("image/png", "data:image/png;base64,AAAA").unwrap(),
                MaskSemantics::TransparentIsEditable,
            ));
        let error = validate_json_request_budget("gpt-image-1.5", &request, 1024).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    #[tokio::test]
    async fn svg_and_complexity_edit_options_encode_multipart_and_json_and_validate() {
        use crate::{OpenAiCredential, OpenAiProvider, OpenAiReasoningEffort};
        use siumai_core::{CallOptions, ImageEditModel, ReplayDomain, ReplayDomainId};
        use siumai_transport::EndpointConfig;
        use wiremock::matchers::{body_json, body_string_contains, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        let svg_response = json!({
            "data": [{"b64_json": "PHN2Zz48L3N2Zz4="}],
            "output_format": "svg",
            "svg_usage": {
                "model": "gpt-5.4-2026-03-05",
                "input_tokens": 100,
                "output_tokens": 200,
                "reasoning_tokens": 10,
                "total_tokens": 310
            }
        });
        Mock::given(method("POST"))
            .and(path("/images/edits"))
            .and(body_string_contains("name=\"output_format\"\r\n\r\nsvg"))
            .and(body_string_contains("name=\"complexity\"\r\n\r\nhigh"))
            .and(body_string_contains("name=\"svg[model]\"\r\n\r\ngpt-5.4"))
            .and(body_string_contains(
                "name=\"svg[reasoning][effort]\"\r\n\r\nlow",
            ))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_json(&svg_response),
            )
            .expect(1)
            .mount(&server)
            .await;

        let local_provider = OpenAiProvider::builder(OpenAiCredential::api_key("test-key"))
            .with_endpoint(EndpointConfig::local_explicit(server.uri()).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("openai-image-edit-svg-test").unwrap(),
            ))
            .build()
            .unwrap();
        let local_model = local_provider.image_edit("gpt-image-2.6-flare").unwrap();
        let edit_options = OpenAiImageEditOptions::default()
            .with_complexity(OpenAiImageComplexity::High)
            .with_svg_author(
                OpenAiImageSvgOptions::new("gpt-5.4").with_effort(OpenAiReasoningEffort::Low),
            )
            .unwrap();
        let call = CallOptions::default()
            .with_provider_options_for(&local_model, &edit_options)
            .unwrap();

        // Multipart bytes edit encodes svg[model] and svg[reasoning][effort] and decodes svg_usage.
        let bytes_req = ImageEditRequest::new(
            "Convert to flat vector art",
            vec![ImageEditInput::from_bytes("image/png", vec![1, 2, 3]).unwrap()],
        )
        .unwrap();
        let response = local_model
            .edit_image(bytes_req.clone(), call.clone())
            .await
            .unwrap();
        assert_eq!(response.images[0].media_type, "image/svg+xml");
        assert_eq!(
            response
                .provider
                .get("svg_usage")
                .and_then(|v| v.get("total_tokens")),
            Some(&json!(310))
        );

        // JSON URL edit encodes nested svg object.
        Mock::given(method("POST"))
            .and(path("/images/edits"))
            .and(body_json(json!({
                "model": "gpt-image-2.6-flare",
                "prompt": "Convert to vector",
                "images": [{"image_url": "https://example.com/a.png"}],
                "output_format": "svg",
                "complexity": "high",
                "svg": {"model": "gpt-5.4", "reasoning": {"effort": "low"}}
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_json(&svg_response),
            )
            .expect(1)
            .mount(&server)
            .await;

        let url_req = ImageEditRequest::new(
            "Convert to vector",
            vec![ImageEditInput::from_url("image/png", "https://example.com/a.png").unwrap()],
        )
        .unwrap();
        let response = local_model.edit_image(url_req.clone(), call).await.unwrap();
        assert_eq!(response.images[0].media_type, "image/svg+xml");
        server.verify().await;

        // Official model validation: SVG edits require count == 1 and non-2.6 rejects complexity.
        let official = OpenAiProvider::builder(OpenAiCredential::api_key("test-key"))
            .build()
            .unwrap();
        let model = official.image_edit("gpt-image-2.6-flare").unwrap();
        let official_call = CallOptions::default()
            .with_provider_options_for(&model, &edit_options)
            .unwrap();
        let multi = bytes_req.with_count(2).unwrap();
        assert_eq!(
            model.options(&multi, &official_call).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );

        let older = official.image_edit("gpt-image-2.5-flare").unwrap();
        let complexity_only =
            OpenAiImageEditOptions::default().with_complexity(OpenAiImageComplexity::Medium);
        let older_call = CallOptions::default()
            .with_provider_options_for(&older, &complexity_only)
            .unwrap();
        assert_eq!(
            older.options(&url_req, &older_call).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
}
