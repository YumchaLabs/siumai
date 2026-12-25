use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Map, Value};
use siumai_core::{
    ApiModeId, CallOptions, EmbeddingModel, EmbeddingRequest, EmbeddingResponse, Error, ErrorKind,
    ImageModel, ImageRequest, ImageResponse, Model, ModelDescriptor, ModelFamily, ModelId,
    ModelOperation, ProtocolId, ProviderOptionError, ProviderScope,
};
use siumai_protocol_openai::embedding::{
    self, API_MODE_ID as EMBEDDING_API_MODE_ID, EmbeddingConfig,
    PROTOCOL_ID as EMBEDDING_PROTOCOL_ID,
};
use siumai_protocol_openai::image::{
    self, API_MODE_ID as IMAGE_API_MODE_ID, ImageGenerationConfig, ImageOutputFormat,
    PROTOCOL_ID as IMAGE_PROTOCOL_ID,
};

use crate::http::openai::response_error;
use crate::media::{accept_headers, contextualize, execute, post_json, response_request_id};

use super::provider::ProviderRuntime;

const EMBEDDING_PROTECTED_FIELDS: &[&str] = &["model", "input", "encoding_format", "dimensions"];
const IMAGE_PROTECTED_FIELDS: &[&str] = &["model", "prompt", "n", "size"];

/// Lightweight OpenAI-compatible text-embedding handle sharing one configured provider runtime.
#[derive(Clone)]
pub struct OpenAiCompatibleEmbeddingModel {
    runtime: Arc<ProviderRuntime>,
    descriptor: ModelDescriptor,
}

impl OpenAiCompatibleEmbeddingModel {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>, model: ModelId) -> Self {
        let scope = embedding_scope(runtime.profile.recommended_scope());
        let descriptor = ModelDescriptor::from_scope(
            scope,
            model,
            ModelFamily::Embedding,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }
}

crate::impl_model_descriptor!(OpenAiCompatibleEmbeddingModel);

#[async_trait]
impl EmbeddingModel for OpenAiCompatibleEmbeddingModel {
    async fn embed(
        &self,
        request: EmbeddingRequest,
        options: CallOptions,
    ) -> Result<EmbeddingResponse, Error> {
        let operation = ModelOperation::Embed;
        async {
            let options = options.resolve_deadline().map_err(Error::from)?;
            let mut body = embedding::encode_embedding_request(
                &request,
                self.model_id(),
                &EmbeddingConfig::default(),
            )?;
            apply_media_options(
                self,
                &options,
                &mut body,
                EMBEDDING_PROTECTED_FIELDS,
                "provider options are invalid for OpenAI-compatible embeddings",
                "encoded OpenAI-compatible embedding body must be a JSON object",
            )?;
            let headers = accept_headers("application/json").map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "OpenAI-compatible embedding request violates the transport contract",
                )
                .with_source(source)
            })?;
            let plan = post_json(
                embedding::TARGET,
                headers,
                &body,
                self.runtime.replay_safety.clone(),
            )
            .map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "OpenAI-compatible embedding request violates the transport contract",
                )
                .with_source(source)
            })?;
            let response = execute(&self.runtime.transport, plan, options, |response| {
                response_error(response, "provider rejected the embedding request")
            })
            .await?;
            let mut decoded =
                embedding::decode_embedding_response(response.body(), &request, self.model_id())?;
            decoded.metadata.request_id = response_request_id(response.headers());
            Ok(decoded)
        }
        .await
        .map_err(|error| contextualize(error, operation, &self.descriptor))
    }
}

/// Lightweight OpenAI-compatible image-generation handle sharing one configured provider runtime.
#[derive(Clone)]
pub struct OpenAiCompatibleImageModel {
    runtime: Arc<ProviderRuntime>,
    descriptor: ModelDescriptor,
}

impl OpenAiCompatibleImageModel {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>, model: ModelId) -> Self {
        let scope = image_scope(runtime.profile.recommended_scope());
        let descriptor = ModelDescriptor::from_scope(
            scope,
            model,
            ModelFamily::Image,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }
}

crate::impl_model_descriptor!(OpenAiCompatibleImageModel);

#[async_trait]
impl ImageModel for OpenAiCompatibleImageModel {
    async fn generate_image(
        &self,
        request: ImageRequest,
        options: CallOptions,
    ) -> Result<ImageResponse, Error> {
        let operation = ModelOperation::GenerateImage;
        async {
            let options = options.resolve_deadline().map_err(Error::from)?;
            let mut config = ImageGenerationConfig::default();
            if let Some(format) = request.format() {
                let parsed = parse_output_format(format).ok_or_else(|| {
                    Error::unsupported(
                        "OpenAI-compatible image generation does not support this output format",
                    )
                })?;
                config.output_format = Some(parsed);
            }
            let mut body = image::encode_image_request(&request, self.model_id(), &config)?;
            apply_media_options(
                self,
                &options,
                &mut body,
                IMAGE_PROTECTED_FIELDS,
                "provider options are invalid for OpenAI-compatible image generation",
                "encoded OpenAI-compatible image body must be a JSON object",
            )?;
            let requested_output_format = body
                .get("output_format")
                .and_then(Value::as_str)
                .and_then(parse_output_format);
            let headers = accept_headers("application/json").map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "OpenAI-compatible image request violates the transport contract",
                )
                .with_source(source)
            })?;
            let plan = post_json(
                image::TARGET,
                headers,
                &body,
                self.runtime.replay_safety.clone(),
            )
            .map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "OpenAI-compatible image request violates the transport contract",
                )
                .with_source(source)
            })?;
            let response = execute(&self.runtime.transport, plan, options, |response| {
                response_error(response, "provider rejected the image generation request")
            })
            .await?;
            let mut decoded = image::decode_image_response(
                response.body(),
                &request,
                self.model_id(),
                requested_output_format,
            )?;
            decoded.metadata.request_id = response_request_id(response.headers());
            Ok(decoded)
        }
        .await
        .map_err(|error| contextualize(error, operation, &self.descriptor))
    }
}

pub(crate) fn embedding_scope(base: &ProviderScope) -> Arc<ProviderScope> {
    media_scope(base, EMBEDDING_PROTOCOL_ID, EMBEDDING_API_MODE_ID)
}

pub(crate) fn image_scope(base: &ProviderScope) -> Arc<ProviderScope> {
    media_scope(base, IMAGE_PROTOCOL_ID, IMAGE_API_MODE_ID)
}

fn media_scope(
    base: &ProviderScope,
    protocol: &'static str,
    api_mode: &'static str,
) -> Arc<ProviderScope> {
    let mut scope = ProviderScope::new(base.provider_id().clone())
        .with_protocol(ProtocolId::new(protocol).expect("static protocol id is valid"))
        .with_api_mode(ApiModeId::new(api_mode).expect("static api mode id is valid"));
    if let Some(platform) = base.platform() {
        scope = scope.with_platform(platform.clone());
    }
    if let Some(replay_domain) = base.replay_domain() {
        scope = scope.with_replay_domain(replay_domain.clone());
    }
    Arc::new(scope)
}

fn apply_media_options<M: Model + ?Sized>(
    model: &M,
    options: &CallOptions,
    body: &mut Value,
    protected_fields: &[&str],
    invalid_message: &'static str,
    body_message: &'static str,
) -> Result<(), Error> {
    let selection = options.provider_options_for(model).map_err(|source| {
        Error::new(ErrorKind::InvalidInput, invalid_message).with_source(source)
    })?;
    let Some(object) = body.as_object_mut() else {
        return Err(Error::new(ErrorKind::Internal, body_message));
    };
    for typed in selection.typed() {
        overlay_object(object, typed.value(), protected_fields, invalid_message)?;
    }
    if let Some(raw) = selection.raw_override() {
        overlay_object(object, raw.value(), protected_fields, invalid_message)?;
    }
    Ok(())
}

fn overlay_object(
    body: &mut Map<String, Value>,
    overlay: &Map<String, Value>,
    protected_fields: &[&str],
    invalid_message: &'static str,
) -> Result<(), Error> {
    for (field, value) in overlay {
        if protected_fields.contains(&field.as_str()) || is_protected_transport_field(field) {
            return Err(
                Error::new(ErrorKind::InvalidInput, invalid_message).with_source(
                    ProviderOptionError::Rejected {
                        path: field.clone(),
                        reason: "field is protected and cannot be overridden".to_string(),
                    },
                ),
            );
        }
        body.insert(field.clone(), value.clone());
    }
    Ok(())
}

fn is_protected_transport_field(field: &str) -> bool {
    let normalized: String = field
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|character| character.to_ascii_lowercase())
        .collect();
    matches!(
        normalized.as_str(),
        "apikey"
            | "authorization"
            | "auth"
            | "bearer"
            | "bearertoken"
            | "token"
            | "credential"
            | "credentials"
            | "secret"
            | "headers"
            | "extraheaders"
            | "endpoint"
            | "baseurl"
            | "url"
            | "uri"
            | "host"
            | "proxy"
    )
}

fn parse_output_format(value: &str) -> Option<ImageOutputFormat> {
    match value.to_ascii_lowercase().as_str() {
        "png" => Some(ImageOutputFormat::Png),
        "jpeg" | "jpg" => Some(ImageOutputFormat::Jpeg),
        "webp" => Some(ImageOutputFormat::Webp),
        "gif" => Some(ImageOutputFormat::Gif),
        "svg" => Some(ImageOutputFormat::Svg),
        _ => None,
    }
}
