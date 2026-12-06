use std::collections::{BTreeMap, BTreeSet};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use siumai_core::{
    CallOptions, EmbeddingLimits, EmbeddingModel, EmbeddingRequest, EmbeddingResponse, Error,
    Model, ModelDescriptor, ModelFamily, ModelOperation, ProviderOptionBindingRequirement,
    ProviderOptionError, TypedProviderOptions, Usage,
};
use siumai_transport::{ProviderTransport, ReplaySafety};

use crate::{
    BEDROCK_PROVIDER_ID, http,
    models::{AMAZON_TITAN_EMBED_TEXT_V2, base_model},
    options::{rejected, typed_options},
};

/// Model-owned settings for Titan Text and Cohere text embeddings.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct BedrockEmbeddingOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub normalize: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_type: Option<BedrockEmbeddingInputType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncate: Option<BedrockEmbeddingTruncate>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub embedding_types: Vec<BedrockEmbeddingType>,
}

impl TypedProviderOptions for BedrockEmbeddingOptions {
    const NAMESPACE: &'static str = BEDROCK_PROVIDER_ID;
    const MODEL_FAMILY: ModelFamily = ModelFamily::Embedding;

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self.dimensions == Some(0) {
            return Err(rejected(
                "dimensions",
                "embedding dimensions must be positive",
            ));
        }
        let unique = self
            .embedding_types
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        if unique.len() != self.embedding_types.len() {
            return Err(rejected(
                "embedding_types",
                "embedding types must be unique",
            ));
        }
        if !unique.is_empty() && !unique.contains(&BedrockEmbeddingType::Float) {
            return Err(rejected(
                "embedding_types",
                "the embedding family requires a float vector",
            ));
        }
        Ok(())
    }

    fn binding_requirement(&self) -> ProviderOptionBindingRequirement {
        ProviderOptionBindingRequirement::Reusable
    }
}

/// Cohere's intended use for the returned vectors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BedrockEmbeddingInputType {
    #[default]
    SearchDocument,
    SearchQuery,
    Classification,
    Clustering,
}

/// How Cohere handles input exceeding the model context window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BedrockEmbeddingTruncate {
    None,
    Start,
    End,
}

impl BedrockEmbeddingTruncate {
    fn wire(self, v4: bool) -> &'static str {
        match (self, v4) {
            (Self::None, _) => "NONE",
            (Self::Start, true) => "LEFT",
            (Self::Start, false) => "START",
            (Self::End, true) => "RIGHT",
            (Self::End, false) => "END",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BedrockEmbeddingType {
    Float,
    Int8,
    Uint8,
    Binary,
    Ubinary,
}

/// A native Bedrock text embedding model.
#[derive(Debug, Clone)]
pub struct BedrockEmbeddingModel {
    transport: ProviderTransport,
    descriptor: ModelDescriptor,
    dialect: Dialect,
}

impl BedrockEmbeddingModel {
    pub(crate) fn new(transport: ProviderTransport, descriptor: ModelDescriptor) -> Self {
        let dialect = match base_model(descriptor.model().as_str()) {
            AMAZON_TITAN_EMBED_TEXT_V2 => Dialect::TitanV2,
            "cohere.embed-v4" | "cohere.embed-v4:0" => Dialect::Cohere { v4: true },
            model if model.starts_with("cohere.embed-") => Dialect::Cohere { v4: false },
            _ => Dialect::TitanBaseline,
        };
        Self {
            transport,
            descriptor,
            dialect,
        }
    }

    async fn invoke(
        &self,
        request: EmbeddingRequest,
        options: CallOptions,
    ) -> Result<EmbeddingResponse, Error> {
        let options = options.resolve_deadline().map_err(Error::from)?;
        if !matches!(self.dialect, Dialect::Cohere { .. }) && request.inputs().len() > 1 {
            return Err(Error::unsupported(
                "Bedrock Titan text embeddings accept one input per call",
            ));
        }
        self.limits().validate(&request)?;
        let native: BedrockEmbeddingOptions = typed_options(&options, self)?;
        let portable = request.dimensions().map(std::num::NonZeroU32::get);
        if let (Some(portable), Some(native)) = (portable, native.dimensions)
            && portable != native
        {
            return Err(Error::invalid_input(
                "portable embedding dimensions conflict with Bedrock options",
            ));
        }
        let dimensions = native.dimensions.or(portable);
        let body = self.dialect.encode(request.inputs(), dimensions, &native)?;
        let plan = http::plan(
            self,
            "invoke",
            "application/json",
            &body,
            ReplaySafety::SemanticallyIdempotent,
        )?;
        let (status, headers, bytes) = self.transport.execute(plan, options).await?.into_parts();
        if !status.is_success() {
            return Err(http::response_error(status, &headers, &bytes));
        }
        let decoded =
            self.dialect
                .decode(&bytes, &native.embedding_types, request.inputs().len())?;
        let provider = if decoded.extras.is_empty() {
            BTreeMap::new()
        } else {
            BTreeMap::from([("bedrock".to_owned(), json!({"embeddings": decoded.extras}))])
        };
        let response = EmbeddingResponse {
            embeddings: decoded.vectors,
            usage: decoded.usage,
            provider,
            metadata: http::metadata(self, &headers),
            warnings: Vec::new(),
        };
        response.validate(&request)?;
        let actual = response.embeddings.first().map_or(0, Vec::len);
        if dimensions.is_some_and(|expected| expected as usize != actual)
            || response
                .embeddings
                .iter()
                .any(|vector| vector.len() != actual)
        {
            return Err(Error::protocol_violation(
                "Bedrock returned inconsistent embedding dimensions",
            ));
        }
        Ok(response)
    }
}

impl Model for BedrockEmbeddingModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl EmbeddingModel for BedrockEmbeddingModel {
    fn limits(&self) -> EmbeddingLimits {
        EmbeddingLimits {
            max_inputs: Some(if matches!(self.dialect, Dialect::Cohere { .. }) {
                96
            } else {
                1
            }),
            max_input_tokens: None,
        }
    }

    async fn embed(
        &self,
        request: EmbeddingRequest,
        options: CallOptions,
    ) -> Result<EmbeddingResponse, Error> {
        self.invoke(request, options)
            .await
            .map_err(|error| http::with_context(error, self, ModelOperation::Embed))
    }
}

#[derive(Debug, Clone, Copy)]
enum Dialect {
    TitanBaseline,
    TitanV2,
    Cohere { v4: bool },
}

struct DecodedEmbedding {
    vectors: Vec<Vec<f32>>,
    usage: Usage,
    extras: Map<String, Value>,
}

impl Dialect {
    fn encode(
        self,
        inputs: &[String],
        dimensions: Option<u32>,
        options: &BedrockEmbeddingOptions,
    ) -> Result<Value, Error> {
        let mut payload = Map::new();
        match self {
            Self::TitanBaseline | Self::TitanV2 => {
                if options.input_type.is_some() || options.truncate.is_some() {
                    return Err(Error::unsupported(
                        "Cohere input type and truncation are unavailable for Titan embeddings",
                    ));
                }
                let input = inputs
                    .first()
                    .ok_or_else(|| Error::invalid_input("Bedrock embedding requires an input"))?;
                payload.insert("inputText".into(), json!(input));
                if matches!(self, Self::TitanV2) {
                    if let Some(dimensions) = dimensions {
                        if !matches!(dimensions, 256 | 512 | 1024) {
                            return Err(Error::invalid_input(
                                "Titan V2 embedding dimensions must be 256, 512, or 1024",
                            ));
                        }
                        payload.insert("dimensions".into(), json!(dimensions));
                    }
                    if let Some(normalize) = options.normalize {
                        payload.insert("normalize".into(), json!(normalize));
                    }
                    if !options.embedding_types.is_empty() {
                        if options.embedding_types.iter().any(|kind| {
                            !matches!(
                                kind,
                                BedrockEmbeddingType::Float | BedrockEmbeddingType::Binary
                            )
                        }) {
                            return Err(Error::unsupported(
                                "Titan V2 accepts float and binary embedding types",
                            ));
                        }
                        payload.insert("embeddingTypes".into(), json!(options.embedding_types));
                    }
                } else if dimensions.is_some()
                    || options.normalize.is_some()
                    || !options.embedding_types.is_empty()
                {
                    return Err(Error::unsupported(
                        "this Bedrock embedding model uses the single-input Titan baseline",
                    ));
                }
            }
            Self::Cohere { v4 } => {
                if options.normalize.is_some() {
                    return Err(Error::unsupported(
                        "Cohere Embed on Bedrock has no normalize parameter",
                    ));
                }
                payload.insert("texts".into(), json!(inputs));
                payload.insert(
                    "input_type".into(),
                    json!(options.input_type.unwrap_or_default()),
                );
                if let Some(truncate) = options.truncate {
                    payload.insert("truncate".into(), json!(truncate.wire(v4)));
                }
                if let Some(dimensions) = dimensions {
                    if !v4 {
                        return Err(Error::unsupported(
                            "Cohere custom embedding dimensions require Embed v4",
                        ));
                    }
                    if !matches!(dimensions, 256 | 512 | 1024 | 1536) {
                        return Err(Error::invalid_input(
                            "Cohere Embed v4 dimensions must be 256, 512, 1024, or 1536",
                        ));
                    }
                    payload.insert("output_dimension".into(), json!(dimensions));
                }
                if !options.embedding_types.is_empty() {
                    payload.insert("embedding_types".into(), json!(options.embedding_types));
                }
            }
        }
        Ok(Value::Object(payload))
    }

    fn decode(
        self,
        bytes: &[u8],
        types: &[BedrockEmbeddingType],
        count: usize,
    ) -> Result<DecodedEmbedding, Error> {
        let decoded = match self {
            Self::TitanBaseline | Self::TitanV2 => {
                let mut wire: TitanResponse = http::decode_json(bytes)?;
                let vector = if let Some(embedding) = wire.embedding {
                    embedding
                } else {
                    decode_vectors::<Vec<f32>>(
                        wire.embeddings_by_type
                            .remove("float")
                            .ok_or_else(missing_float)?,
                    )?
                };
                let mut extras = Map::new();
                if types.contains(&BedrockEmbeddingType::Binary) {
                    let binary = wire
                        .embeddings_by_type
                        .remove("binary")
                        .ok_or_else(missing_encoding)?;
                    let binary = decode_vectors::<Vec<i8>>(binary)?;
                    if binary.is_empty() {
                        return Err(missing_encoding());
                    }
                    extras.insert("binary".into(), json!([binary]));
                }
                DecodedEmbedding {
                    vectors: vec![vector],
                    usage: titan_usage(wire.input_text_token_count),
                    extras,
                }
            }
            Self::Cohere { .. } => {
                let CohereResponse { embeddings } = http::decode_json(bytes)?;
                let (vectors, values) = match embeddings {
                    CohereVectors::Float(vectors) => (vectors, Map::new()),
                    CohereVectors::Typed(mut values) => {
                        let vectors =
                            decode_vectors(values.remove("float").ok_or_else(missing_float)?)?;
                        (vectors, values)
                    }
                };
                let extras = supplement_encodings(values, types, count)?;
                DecodedEmbedding {
                    vectors,
                    usage: Usage::default(),
                    extras,
                }
            }
        };
        Ok(decoded)
    }
}

fn titan_usage(input_tokens: Option<u64>) -> Usage {
    Usage::default()
        .with_input_tokens(input_tokens)
        .with_no_cache_input_tokens(input_tokens)
        .with_total_tokens(input_tokens)
}

fn supplement_encodings(
    mut values: Map<String, Value>,
    types: &[BedrockEmbeddingType],
    count: usize,
) -> Result<Map<String, Value>, Error> {
    let mut extras = Map::new();
    for kind in types {
        let (key, signed) = match kind {
            BedrockEmbeddingType::Float => continue,
            BedrockEmbeddingType::Int8 => ("int8", true),
            BedrockEmbeddingType::Uint8 => ("uint8", false),
            BedrockEmbeddingType::Binary => ("binary", true),
            BedrockEmbeddingType::Ubinary => ("ubinary", false),
        };
        let value = values.remove(key).ok_or_else(missing_encoding)?;
        let value = if signed {
            checked_quantized::<i8>(value, count)?
        } else {
            checked_quantized::<u8>(value, count)?
        };
        extras.insert(key.into(), value);
    }
    Ok(extras)
}

fn checked_quantized<T: serde::de::DeserializeOwned + Serialize>(
    value: Value,
    count: usize,
) -> Result<Value, Error> {
    let vectors: Vec<Vec<T>> = decode_vectors(value)?;
    if vectors.len() != count || vectors.iter().any(Vec::is_empty) {
        return Err(Error::protocol_violation(
            "Bedrock returned invalid supplementary embedding vectors",
        ));
    }
    serde_json::to_value(vectors).map_err(|source| {
        Error::protocol_violation("could not retain Bedrock embedding vectors").with_source(source)
    })
}

fn decode_vectors<T: serde::de::DeserializeOwned>(value: Value) -> Result<T, Error> {
    serde_json::from_value(value).map_err(|source| {
        Error::protocol_violation("invalid Bedrock embedding vectors").with_source(source)
    })
}

fn missing_float() -> Error {
    Error::protocol_violation("Bedrock response has no float embeddings")
}

fn missing_encoding() -> Error {
    Error::protocol_violation("Bedrock response is missing a requested embedding encoding")
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TitanResponse {
    embedding: Option<Vec<f32>>,
    input_text_token_count: Option<u64>,
    #[serde(default)]
    embeddings_by_type: Map<String, Value>,
}

#[derive(Deserialize)]
struct CohereResponse {
    embeddings: CohereVectors,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum CohereVectors {
    Float(Vec<Vec<f32>>),
    Typed(Map<String, Value>),
}
