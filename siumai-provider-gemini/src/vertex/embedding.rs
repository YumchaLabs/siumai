use std::fmt;
use std::num::NonZeroU32;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Number;
use siumai_core::{
    CallOptions, EmbeddingLimits, EmbeddingModel, EmbeddingRequest, EmbeddingResponse, Error,
    Model, ModelDescriptor, ModelOperation, Usage, UsageValue,
};
use siumai_transport::ReplaySafety;

use crate::GEMINI_EMBEDDING_001;

use super::predict::{PredictModel, PredictRequest};

/// Lightweight text embedding handle for the Vertex AI `predict` API.
#[derive(Clone)]
pub struct VertexGeminiEmbeddingModel(pub(super) PredictModel);

impl VertexGeminiEmbeddingModel {
    async fn embed_text(
        &self,
        request: EmbeddingRequest,
        options: CallOptions,
    ) -> Result<EmbeddingResponse, Error> {
        let options = options.resolve_deadline()?;
        self.limits().validate(&request)?;
        if request
            .dimensions()
            .is_some_and(|dimensions| dimensions.get() > i32::MAX as u32)
        {
            return Err(Error::invalid_input(
                "Vertex embedding dimensions exceed the prediction integer range",
            ));
        }
        let body = PredictRequest {
            instances: request
                .inputs()
                .iter()
                .map(|content| TextInstance { content })
                .collect::<Vec<_>>(),
            parameters: EmbeddingParameters {
                auto_truncate: false,
                output_dimensionality: request.dimensions(),
            },
        };
        let (predictions, metadata) = self
            .0
            .predict::<EmbeddingPrediction>(&body, options, ReplaySafety::SemanticallyIdempotent)
            .await?;
        let mut inputs = UsageValue::Known(0);
        let embeddings = predictions
            .into_iter()
            .map(|prediction| {
                if prediction
                    .embeddings
                    .statistics
                    .as_ref()
                    .is_some_and(|stats| stats.truncated == Some(true))
                {
                    return Err(Error::protocol_violation(
                        "Vertex returned a truncated embedding with autoTruncate disabled",
                    ));
                }
                inputs = inputs.checked_add(prediction.embeddings.input_tokens()?);
                Ok(prediction.embeddings.values)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let response = EmbeddingResponse {
            embeddings,
            metadata,
            usage: Usage::default().with_input_tokens(inputs),
            warnings: Vec::new(),
            provider: Default::default(),
        };
        response.validate(&request)?;
        Ok(response)
    }
}

impl fmt::Debug for VertexGeminiEmbeddingModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VertexGeminiEmbeddingModel")
            .field("descriptor", self.descriptor())
            .finish()
    }
}

impl Model for VertexGeminiEmbeddingModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.0.descriptor()
    }
}

#[async_trait]
impl EmbeddingModel for VertexGeminiEmbeddingModel {
    fn limits(&self) -> EmbeddingLimits {
        if self.model_id().as_str() == GEMINI_EMBEDDING_001 {
            return EmbeddingLimits {
                max_inputs: Some(1),
                max_input_tokens: Some(2048),
            };
        }
        EmbeddingLimits::default()
    }

    async fn embed(
        &self,
        request: EmbeddingRequest,
        options: CallOptions,
    ) -> Result<EmbeddingResponse, Error> {
        self.embed_text(request, options)
            .await
            .map_err(|error| self.0.contextualize(ModelOperation::Embed, error))
    }
}

#[derive(Serialize)]
struct TextInstance<'a> {
    content: &'a str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct EmbeddingParameters {
    auto_truncate: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_dimensionality: Option<NonZeroU32>,
}

#[derive(Deserialize)]
struct EmbeddingPrediction {
    embeddings: Embedding,
}

#[derive(Deserialize)]
struct Embedding {
    values: Vec<f32>,
    statistics: Option<EmbeddingStatistics>,
}

#[derive(Deserialize)]
struct EmbeddingStatistics {
    token_count: Option<Number>,
    truncated: Option<bool>,
}

impl Embedding {
    /// Vertex predict carries statistics as protobuf Value numbers.
    fn input_tokens(&self) -> Result<UsageValue, Error> {
        let Some(count) = self
            .statistics
            .as_ref()
            .and_then(|stats| stats.token_count.as_ref())
        else {
            return Ok(UsageValue::Unknown);
        };
        count
            .as_u64()
            .or_else(|| {
                count
                    .as_f64()
                    .filter(|value| value.fract() == 0.0 && (0.0..u64::MAX as f64).contains(value))
                    .map(|value| value as u64)
            })
            .map(UsageValue::Known)
            .ok_or_else(|| {
                Error::protocol_violation("Vertex embedding returned an invalid token count")
            })
    }
}
