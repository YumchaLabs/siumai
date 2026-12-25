use std::collections::BTreeMap;
use std::num::NonZeroU32;

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{
    CallOptions, EmbeddingModel, EmbeddingRequest, EmbeddingResponse, Error, Model,
    ModelDescriptor, ModelFamily, ModelId, ModelOperation, ResponseMetadata, TypedProviderOptions,
    Usage,
};

use crate::extension::v2::{DirectResponse, PreparedJsonBody};
use siumai_compat_core::http::model_error_context;

use super::super::native::{NativeModel, request_error, response_request_id};
use super::PerplexityProvider;

pub(super) const EMBEDDING_PROTOCOL_ID: &str = "perplexity.embeddings";
pub(super) const EMBEDDING_API_MODE_ID: &str = "embeddings";
const EMBEDDING_TARGET: &str = "v1/embeddings";
const MAX_EMBEDDINGS_PER_CALL: usize = 512;

/// Quantized wire encoding format returned by Perplexity's `/v1/embeddings` API.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PerplexityEmbeddingEncodingFormat {
    /// Base64-encoded signed 8-bit integers (`base64_int8`, Perplexity default).
    #[default]
    #[serde(rename = "base64_int8")]
    Base64Int8,
    /// Base64-encoded packed binary bytes (`base64_binary`).
    #[serde(rename = "base64_binary")]
    Base64Binary,
}

/// Per-call options for Perplexity quantized embeddings (`POST /v1/embeddings`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PerplexityEmbeddingOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<PerplexityEmbeddingEncodingFormat>,
}

impl TypedProviderOptions for PerplexityEmbeddingOptions {
    const NAMESPACE: &'static str = "perplexity";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Embedding;
    const API_MODE: Option<&'static str> = Some(EMBEDDING_API_MODE_ID);
}

/// Native Perplexity quantized text-embedding handle (`POST /v1/embeddings`).
#[derive(Clone, Debug)]
pub struct PerplexityEmbeddingModel(NativeModel);

impl PerplexityEmbeddingModel {
    pub(super) fn new(provider: &PerplexityProvider, model: ModelId) -> Self {
        Self(NativeModel::new(
            &provider.inner,
            &provider.embedding_scope,
            model,
            ModelFamily::Embedding,
        ))
    }
}

impl Model for PerplexityEmbeddingModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.0.descriptor()
    }
}

#[async_trait]
impl EmbeddingModel for PerplexityEmbeddingModel {
    async fn embed(
        &self,
        request: EmbeddingRequest,
        call: CallOptions,
    ) -> Result<EmbeddingResponse, Error> {
        let operation = ModelOperation::Embed;
        let context = model_error_context(operation, self.descriptor());
        async {
            let call = call.resolve_deadline().map_err(Error::from)?;
            if request.inputs().len() > MAX_EMBEDDINGS_PER_CALL {
                return Err(Error::invalid_input(
                    "Perplexity embeddings accept at most 512 inputs per call",
                ));
            }
            let options: PerplexityEmbeddingOptions = self.0.typed_options(&call)?;
            let encoding_format = options.encoding_format.unwrap_or_default();
            let body = PerplexityEmbeddingRequestWire {
                model: self.model_id().as_str(),
                input: request.inputs(),
                dimensions: request.dimensions(),
                encoding_format,
            };
            let body = PreparedJsonBody::new(&self.0.transport, &body).map_err(request_error)?;
            let model = self.model_id().clone();
            self.0
                .post_json(
                    EMBEDDING_TARGET,
                    operation,
                    body,
                    call,
                    move |response: DirectResponse<'_>| {
                        decode_embedding_response(response, &request, &model, encoding_format)
                    },
                )
                .await
        }
        .await
        .map_err(|error| error.with_context(context))
    }
}

#[derive(Serialize)]
struct PerplexityEmbeddingRequestWire<'a> {
    model: &'a str,
    input: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<NonZeroU32>,
    encoding_format: PerplexityEmbeddingEncodingFormat,
}

#[derive(Deserialize)]
struct PerplexityEmbeddingResponseWire {
    data: Vec<PerplexityEmbeddingItemWire>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    usage: Option<PerplexityEmbeddingUsageWire>,
}

#[derive(Deserialize)]
struct PerplexityEmbeddingItemWire {
    #[serde(default)]
    index: Option<usize>,
    embedding: String,
}

#[derive(Deserialize)]
struct PerplexityEmbeddingUsageWire {
    #[serde(default)]
    prompt_tokens: Option<u64>,
    #[serde(default)]
    total_tokens: Option<u64>,
    #[serde(default)]
    cost: Option<Value>,
}

fn decode_embedding_response(
    response: DirectResponse<'_>,
    request: &EmbeddingRequest,
    requested_model: &ModelId,
    encoding_format: PerplexityEmbeddingEncodingFormat,
) -> Result<EmbeddingResponse, Error> {
    let wire: PerplexityEmbeddingResponseWire =
        serde_json::from_slice(response.body()).map_err(|source| {
            Error::protocol_violation("Perplexity embedding response is not valid JSON")
                .with_source(source)
        })?;
    let expected = request.inputs().len();
    let mut ordered = vec![None; expected];
    for (position, item) in wire.data.into_iter().enumerate() {
        let index = item.index.unwrap_or(position);
        let slot = ordered.get_mut(index).ok_or_else(|| {
            Error::protocol_violation("Perplexity embedding response index is out of range")
        })?;
        let vector = decode_quantized_embedding(
            &item.embedding,
            encoding_format,
            request.dimensions().map(|dims| dims.get() as usize),
        )?;
        if slot.replace(vector).is_some() {
            return Err(Error::protocol_violation(
                "Perplexity embedding response contains a duplicate index",
            ));
        }
    }
    let embeddings = ordered
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
            Error::protocol_violation("Perplexity embedding response is missing an input index")
        })?;
    let model = match wire.model {
        Some(model) if !model.is_empty() => Some(ModelId::new(model).map_err(|source| {
            Error::protocol_violation("Perplexity embedding response contains an invalid model ID")
                .with_source(source)
        })?),
        _ => Some(requested_model.clone()),
    };
    let mut provider = BTreeMap::new();
    let mut usage = Usage::default();
    if let Some(wire_usage) = wire.usage {
        usage = usage
            .with_input_tokens(wire_usage.prompt_tokens)
            .with_total_tokens(wire_usage.total_tokens.or(wire_usage.prompt_tokens));
        if let Some(cost) = wire_usage.cost {
            provider.insert("perplexity".to_owned(), serde_json::json!({ "cost": cost }));
        }
    }
    let decoded = EmbeddingResponse {
        embeddings,
        metadata: ResponseMetadata {
            response_id: None,
            request_id: response_request_id(response.headers()),
            model,
        },
        usage,
        warnings: Vec::new(),
        provider,
    };
    decoded.validate(request)?;
    Ok(decoded)
}

fn decode_quantized_embedding(
    encoded: &str,
    encoding_format: PerplexityEmbeddingEncodingFormat,
    expected_dimensions: Option<usize>,
) -> Result<Vec<f32>, Error> {
    let bytes = STANDARD.decode(encoded).map_err(|source| {
        Error::protocol_violation("Perplexity embedding response contains invalid base64")
            .with_source(source)
    })?;
    match encoding_format {
        PerplexityEmbeddingEncodingFormat::Base64Int8 => Ok(bytes
            .into_iter()
            .map(|byte| f32::from(byte as i8))
            .collect()),
        PerplexityEmbeddingEncodingFormat::Base64Binary => {
            let total_bits = bytes.len().checked_mul(8).ok_or_else(|| {
                Error::protocol_violation("Perplexity binary embedding length overflowed")
            })?;
            let target_len = match expected_dimensions {
                Some(dims) if dims == total_bits => dims,
                Some(dims) if bytes.len() == dims.div_ceil(8) => dims,
                Some(_) => {
                    return Err(Error::protocol_violation(
                        "Perplexity binary embedding bit length does not match requested dimensions",
                    ));
                }
                None => total_bits,
            };
            let mut unpacked = Vec::with_capacity(target_len);
            for byte in bytes {
                for bit in (0..8).rev() {
                    if unpacked.len() == target_len {
                        break;
                    }
                    unpacked.push(if (byte >> bit) & 1 == 1 { 1.0 } else { 0.0 });
                }
            }
            Ok(unpacked)
        }
    }
}
