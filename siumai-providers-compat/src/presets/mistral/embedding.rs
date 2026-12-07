use std::num::NonZeroU32;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use siumai_core::{
    CallOptions, EmbeddingModel, EmbeddingRequest, EmbeddingResponse, Error, Model,
    ModelDescriptor, ModelFamily, ModelId, ModelOperation, ResponseMetadata, TypedProviderOptions,
    Usage,
};

use crate::extension::v2::{DirectResponse, PreparedJsonBody};
use crate::internal::http::language::model_error_context;

use super::super::native::{NativeModel, request_error, response_request_id};
use super::MistralProvider;

pub(super) const API_MODE_ID: &str = "embeddings";
const TARGET: &str = "embeddings";

/// Native precision selected for a Mistral embedding operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MistralEmbeddingDtype {
    Float,
    Int8,
    Uint8,
    Binary,
    Ubinary,
}

/// Mistral embedding controls. Use `EmbeddingRequest::with_dimensions` to set `output_dimension`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MistralEmbeddingOptions {
    /// Use an explicit dimension for bit-packed `Binary` or `Ubinary` vectors.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_dtype: Option<MistralEmbeddingDtype>,
}

impl TypedProviderOptions for MistralEmbeddingOptions {
    const NAMESPACE: &'static str = "mistral";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Embedding;
    const API_MODE: Option<&'static str> = Some(API_MODE_ID);
}

impl MistralEmbeddingDtype {
    fn packed(self) -> bool {
        matches!(self, Self::Binary | Self::Ubinary)
    }
}

/// Native Mistral text embeddings.
///
/// Integer embeddings preserve quantized values as `f32`. Bit-packed embeddings
/// are unpacked into one `-1.0` or `1.0` component per requested dimension.
#[derive(Clone, Debug)]
pub struct MistralEmbeddingModel(NativeModel);

impl MistralEmbeddingModel {
    pub(super) fn new(provider: &MistralProvider, model: ModelId) -> Self {
        Self(NativeModel::new(
            &provider.inner,
            &provider.embedding_scope,
            model,
            ModelFamily::Embedding,
        ))
    }
}

impl Model for MistralEmbeddingModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.0.descriptor()
    }
}

#[async_trait]
impl EmbeddingModel for MistralEmbeddingModel {
    async fn embed(
        &self,
        request: EmbeddingRequest,
        call: CallOptions,
    ) -> Result<EmbeddingResponse, Error> {
        let operation = ModelOperation::Embed;
        let context = model_error_context(operation, self.descriptor());
        async {
            let call = call.resolve_deadline().map_err(Error::from)?;
            let options: MistralEmbeddingOptions = self.0.typed_options(&call)?;
            if options
                .output_dtype
                .is_some_and(MistralEmbeddingDtype::packed)
                && request.dimensions().is_none()
            {
                return Err(Error::invalid_input(
                    "Mistral packed embeddings require an explicit output dimension",
                ));
            }
            let body = EmbeddingRequestWire {
                model: self.model_id().as_str(),
                input: request.inputs(),
                output_dimension: request.dimensions(),
                output_dtype: options.output_dtype,
            };
            let body = PreparedJsonBody::new(&self.0.transport, &body).map_err(request_error)?;
            let model = self.model_id().clone();
            self.0
                .post_json(
                    TARGET,
                    operation,
                    body,
                    call,
                    move |response: DirectResponse<'_>| {
                        decode_embedding(response, &request, &model, options.output_dtype)
                    },
                )
                .await
        }
        .await
        .map_err(|error| error.with_context(context))
    }
}

#[derive(Serialize)]
struct EmbeddingRequestWire<'a> {
    model: &'a str,
    input: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    output_dimension: Option<NonZeroU32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_dtype: Option<MistralEmbeddingDtype>,
}

#[derive(Deserialize)]
struct EmbeddingResponseWire<T> {
    id: Option<String>,
    model: Option<String>,
    data: Vec<EmbeddingItem<T>>,
    usage: Option<EmbeddingUsage>,
}

#[derive(Deserialize)]
struct EmbeddingItem<T> {
    index: usize,
    embedding: Vec<T>,
}

#[derive(Default, Deserialize)]
struct EmbeddingUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    total_tokens: Option<u64>,
}

fn decode_embedding(
    response: DirectResponse<'_>,
    request: &EmbeddingRequest,
    model: &ModelId,
    dtype: Option<MistralEmbeddingDtype>,
) -> Result<EmbeddingResponse, Error> {
    use MistralEmbeddingDtype::{Binary, Float, Int8, Ubinary, Uint8};
    match dtype {
        None | Some(Float) => decode_embedding_as::<f32>(response, request, model, Ok),
        Some(Int8) => decode_embedding_as::<i8>(response, request, model, |vector| {
            Ok(vector.into_iter().map(f32::from).collect())
        }),
        Some(Uint8) => decode_embedding_as::<u8>(response, request, model, |vector| {
            Ok(vector.into_iter().map(f32::from).collect())
        }),
        Some(Binary) => decode_embedding_as::<i8>(response, request, model, |vector| {
            decode_packed_vector(
                vector.into_iter().map(|byte| (byte as i16 + 128) as u8),
                request.dimensions(),
            )
        }),
        Some(Ubinary) => decode_embedding_as::<u8>(response, request, model, |vector| {
            decode_packed_vector(vector.into_iter(), request.dimensions())
        }),
    }
}

fn decode_embedding_as<T: serde::de::DeserializeOwned>(
    response: DirectResponse<'_>,
    request: &EmbeddingRequest,
    model: &ModelId,
    decode_vector: impl Fn(Vec<T>) -> Result<Vec<f32>, Error>,
) -> Result<EmbeddingResponse, Error> {
    let wire: EmbeddingResponseWire<T> =
        serde_json::from_slice(response.body()).map_err(|source| {
            Error::protocol_violation(
                "Mistral returned invalid embedding JSON for the selected dtype",
            )
            .with_source(source)
        })?;
    let mut ordered = vec![None; request.inputs().len()];
    for item in wire.data {
        let slot = ordered
            .get_mut(item.index)
            .ok_or_else(|| Error::protocol_violation("Mistral embedding index is out of range"))?;
        if slot.is_some() {
            return Err(Error::protocol_violation(
                "Mistral returned a duplicate embedding index",
            ));
        }
        *slot = Some(decode_vector(item.embedding)?);
    }
    let embeddings = ordered
        .into_iter()
        .collect::<Option<_>>()
        .ok_or_else(|| Error::protocol_violation("Mistral omitted an embedding index"))?;
    let usage = wire.usage.unwrap_or_default();
    let response = EmbeddingResponse {
        embeddings,
        metadata: ResponseMetadata {
            response_id: wire.id,
            request_id: response_request_id(response.headers()),
            model: Some(super::response_model_id(wire.model, model)?),
        },
        usage: Usage::default()
            .with_input_tokens(usage.prompt_tokens)
            .with_output_tokens(usage.completion_tokens)
            .with_total_tokens(usage.total_tokens),
        warnings: Vec::new(),
        provider: Default::default(),
    };
    response.validate(request)?;
    Ok(response)
}

fn decode_packed_vector(
    bytes: impl ExactSizeIterator<Item = u8>,
    dimensions: Option<NonZeroU32>,
) -> Result<Vec<f32>, Error> {
    let dimensions = dimensions
        .ok_or_else(|| {
            Error::invalid_input("Mistral packed embeddings require an explicit output dimension")
        })?
        .get() as usize;
    if bytes.len() != dimensions.div_ceil(8) {
        return Err(Error::protocol_violation(
            "Mistral returned an invalid packed embedding length",
        ));
    }
    // Both representations store the first dimension in the high bit.
    Ok(bytes
        .flat_map(|byte| {
            (0..8)
                .rev()
                .map(move |bit| if byte & (1 << bit) == 0 { -1.0 } else { 1.0 })
        })
        .take(dimensions)
        .collect())
}
