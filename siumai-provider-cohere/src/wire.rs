use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model::CohereEmbeddingVectors;

use crate::provider_options::{
    CohereEmbeddingInputType, CohereEmbeddingTruncate, CohereEmbeddingType,
};

#[derive(Serialize)]
pub(crate) struct EmbeddingWireRequest<'a> {
    pub(crate) model: &'a str,
    pub(crate) embedding_types: &'a [CohereEmbeddingType],
    #[serde(flatten)]
    pub(crate) inputs: EmbeddingWireInputs<'a>,
    pub(crate) input_type: CohereEmbeddingInputType,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) truncate: Option<CohereEmbeddingTruncate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) output_dimension: Option<u32>,
}

#[derive(Serialize)]
#[serde(untagged)]
pub(crate) enum EmbeddingWireInputs<'a> {
    Texts { texts: &'a [String] },
    Multimodal { inputs: Vec<EmbeddingWireInput<'a>> },
}

#[derive(Serialize)]
pub(crate) struct EmbeddingWireInput<'a> {
    pub(crate) content: Vec<EmbeddingWirePart<'a>>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum EmbeddingWirePart<'a> {
    Text {
        text: &'a str,
    },
    ImageUrl {
        image_url: EmbeddingWireImageUrl<'a>,
    },
}

#[derive(Serialize)]
pub(crate) struct EmbeddingWireImageUrl<'a> {
    pub(crate) url: &'a str,
}

#[derive(Deserialize)]
pub(crate) struct EmbeddingWireResponse {
    #[serde(default)]
    pub(crate) id: Option<String>,
    pub(crate) embeddings: CohereEmbeddingVectors,
    #[serde(default)]
    pub(crate) meta: Value,
}

#[derive(Serialize)]
pub(crate) struct RerankWireRequest<'a> {
    pub(crate) model: &'a str,
    pub(crate) query: &'a str,
    pub(crate) documents: Vec<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) top_n: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) max_tokens_per_doc: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) priority: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct RerankWireResponse {
    #[serde(default)]
    pub(crate) id: Option<String>,
    pub(crate) results: Vec<RerankWireResult>,
    #[serde(default)]
    pub(crate) meta: Value,
}

#[derive(Debug, Deserialize)]
pub(crate) struct RerankWireResult {
    pub(crate) index: usize,
    pub(crate) relevance_score: f64,
}
