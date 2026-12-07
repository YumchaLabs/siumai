use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use http::StatusCode;
use siumai_core::{
    CallOptions, EmbeddingLimits, EmbeddingModel, EmbeddingRequest, EmbeddingResponse, Error,
    ErrorKind, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation, ProviderOptionError,
    RerankLimits, RerankModel, RerankRequest, RerankResponse, RerankResult, ResponseMetadata,
    Usage, UsageValue,
};
use siumai_transport::{
    ReplaySafety, RequestBuildError, RequestPlan, ResponseHeaders, TransportResponse,
};

use crate::cohere::provider_options::CohereEmbeddingInputType;
use crate::cohere::provider_options::cohere::VALID_OUTPUT_DIMENSIONS;
use crate::internal::http::{decode_json, diagnostic_header, sensitive_response};
use crate::internal::media::{accept_headers, contextualize, execute, post_json};

pub(crate) use crate::internal::http::nonempty_request_id as response_request_id;

use super::options::{embedding_options, rerank_options};
use super::provider::CohereRuntime;
use super::wire::{
    EmbeddingWireRequest, EmbeddingWireResponse, RerankWireRequest, RerankWireResponse,
};

const EMBEDDING_TARGET: &str = "embed";
const RERANK_TARGET: &str = "rerank";
const MAX_EMBEDDING_INPUTS: usize = 96;
const MAX_RERANK_CANDIDATES: usize = 1000;
pub(super) const ERROR_CAPTURE_BYTES: usize = 64 * 1024;

/// Lightweight Cohere v2 embedding model handle.
#[derive(Clone)]
pub struct CohereEmbeddingModel {
    pub(crate) runtime: Arc<CohereRuntime>,
    descriptor: ModelDescriptor,
}

impl CohereEmbeddingModel {
    pub(crate) fn new(runtime: Arc<CohereRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.scope.clone(),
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

crate::internal::media::impl_model_descriptor!(CohereEmbeddingModel);

#[async_trait]
impl EmbeddingModel for CohereEmbeddingModel {
    fn limits(&self) -> EmbeddingLimits {
        EmbeddingLimits {
            max_inputs: Some(MAX_EMBEDDING_INPUTS),
            max_input_tokens: None,
        }
    }

    async fn embed(
        &self,
        request: EmbeddingRequest,
        options: CallOptions,
    ) -> Result<EmbeddingResponse, Error> {
        let options = options.resolve_deadline().map_err(Error::from)?;
        let with_context = |error| contextualize(error, ModelOperation::Embed, &self.descriptor);
        self.limits().validate(&request).map_err(with_context)?;
        let provider_options = embedding_options(&options, self)
            .map_err(option_error)
            .map_err(with_context)?;
        let dimensions = resolve_dimensions(&request, provider_options.output_dimension)
            .map_err(with_context)?;
        let wire = EmbeddingWireRequest {
            model: self.model_id().as_str(),
            embedding_types: ["float"],
            texts: request.inputs(),
            input_type: provider_options
                .input_type
                .unwrap_or(CohereEmbeddingInputType::SearchQuery),
            truncate: provider_options.truncate,
            output_dimension: dimensions,
        };
        let plan = json_plan(EMBEDDING_TARGET, &wire, self.runtime.replay_safety.clone())
            .map_err(with_context)?;
        let response = execute(
            &self.runtime.transport,
            plan,
            options,
            provider_status_error,
        )
        .await
        .map_err(with_context)?;
        let request_id = response_request_id(response.headers());
        let decoded: EmbeddingWireResponse = decode_json(
            response.body(),
            "Cohere returned an invalid embedding response",
        )
        .map_err(with_context)?;
        let result = EmbeddingResponse {
            embeddings: decoded.embeddings.float,
            metadata: ResponseMetadata {
                response_id: decoded.id,
                request_id,
                model: Some(self.model_id().clone()),
            },
            usage: embedding_usage(&decoded.meta),
            warnings: Vec::new(),
            provider: provider_metadata(&decoded.meta),
        };
        validate_embedding_response(&result, &request, dimensions).map_err(with_context)?;
        Ok(result)
    }
}

/// Lightweight Cohere v2 rerank model handle.
#[derive(Clone)]
pub struct CohereRerankModel {
    pub(crate) runtime: Arc<CohereRuntime>,
    descriptor: ModelDescriptor,
}

impl CohereRerankModel {
    pub(crate) fn new(runtime: Arc<CohereRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.scope.clone(),
            model,
            ModelFamily::Rerank,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }
}

crate::internal::media::impl_model_descriptor!(CohereRerankModel);

#[async_trait]
impl RerankModel for CohereRerankModel {
    fn limits(&self) -> RerankLimits {
        RerankLimits {
            max_candidates: Some(MAX_RERANK_CANDIDATES),
        }
    }

    async fn rerank(
        &self,
        request: RerankRequest,
        options: CallOptions,
    ) -> Result<RerankResponse, Error> {
        let options = options.resolve_deadline().map_err(Error::from)?;
        let with_context = |error| contextualize(error, ModelOperation::Rerank, &self.descriptor);
        self.limits().validate(&request).map_err(with_context)?;
        let provider_options = rerank_options(&options, self)
            .map_err(option_error)
            .map_err(with_context)?;
        let wire = RerankWireRequest {
            model: self.model_id().as_str(),
            query: request.query(),
            documents: request
                .candidates()
                .iter()
                .map(|candidate| candidate.text())
                .collect(),
            top_n: request.top_n(),
            max_tokens_per_doc: provider_options.max_tokens_per_doc,
            priority: provider_options.priority,
        };
        let plan = json_plan(RERANK_TARGET, &wire, self.runtime.replay_safety.clone())
            .map_err(with_context)?;
        let response = execute(
            &self.runtime.transport,
            plan,
            options,
            provider_status_error,
        )
        .await
        .map_err(with_context)?;
        let request_id = response_request_id(response.headers());
        let decoded: RerankWireResponse = decode_json(
            response.body(),
            "Cohere returned an invalid rerank response",
        )
        .map_err(with_context)?;
        let mut results = Vec::with_capacity(decoded.results.len());
        for result in decoded.results {
            let candidate_id = request
                .candidates()
                .get(result.index)
                .and_then(|candidate| candidate.id())
                .map(str::to_owned);
            results.push(
                RerankResult::new(result.index, result.relevance_score, candidate_id)
                    .map_err(with_context)?,
            );
        }
        let result = RerankResponse {
            results,
            metadata: ResponseMetadata {
                response_id: decoded.id,
                request_id,
                model: Some(self.model_id().clone()),
            },
            usage: rerank_usage(&decoded.meta),
            warnings: Vec::new(),
            provider: provider_metadata(&decoded.meta),
        };
        result.validate(&request).map_err(with_context)?;
        Ok(result)
    }
}

fn json_plan(
    target: &str,
    body: &impl serde::Serialize,
    replay_safety: ReplaySafety,
) -> Result<RequestPlan, Error> {
    let headers = accept_headers("application/json").map_err(request_build_error)?;
    post_json(target, headers, body, replay_safety).map_err(request_build_error)
}

fn resolve_dimensions(
    request: &EmbeddingRequest,
    option_dimensions: Option<u32>,
) -> Result<Option<u32>, Error> {
    let request_dimensions = request.dimensions().map(|value| value.get());
    if let (Some(requested), Some(option)) = (request_dimensions, option_dimensions)
        && requested != option
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Cohere output dimension conflicts with the canonical embedding request",
        ));
    }
    let dimensions = request_dimensions.or(option_dimensions);
    if let Some(dimensions) = dimensions
        && !VALID_OUTPUT_DIMENSIONS.contains(&dimensions)
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Cohere output dimension must be 256, 512, 768, 1024, 1536, or 2048",
        ));
    }
    Ok(dimensions)
}

fn validate_embedding_response(
    response: &EmbeddingResponse,
    request: &EmbeddingRequest,
    expected_dimensions: Option<u32>,
) -> Result<(), Error> {
    response.validate(request)?;
    if let Some(expected_dimensions) = expected_dimensions
        && response
            .embeddings
            .iter()
            .any(|embedding| embedding.len() != expected_dimensions as usize)
    {
        return Err(Error::protocol_violation(
            "Cohere embedding response does not match the requested output dimension",
        ));
    }
    Ok(())
}

fn embedding_usage(meta: &serde_json::Value) -> Usage {
    Usage::default().with_input_tokens(usage_value(
        meta.get("billed_units")
            .and_then(|units| units.get("input_tokens"))
            .and_then(serde_json::Value::as_u64),
    ))
}

fn rerank_usage(meta: &serde_json::Value) -> Usage {
    let mut usage = Usage::default();
    if let Some(search_units) = meta
        .get("billed_units")
        .and_then(|units| units.get("search_units"))
        .and_then(serde_json::Value::as_u64)
    {
        usage
            .provider
            .insert("search_units".to_string(), search_units.into());
    }
    usage
}

fn usage_value(value: Option<u64>) -> UsageValue {
    value.map_or(UsageValue::Unknown, UsageValue::Known)
}

fn provider_metadata(meta: &serde_json::Value) -> BTreeMap<String, serde_json::Value> {
    BTreeMap::from([("cohere".to_string(), meta.clone())])
}

pub(crate) fn provider_status_error(response: TransportResponse) -> Error {
    let (status, headers, body) = response.into_parts();
    provider_status_error_parts(
        status,
        &headers,
        &body[..body.len().min(ERROR_CAPTURE_BYTES + 1)],
    )
}

pub(super) fn provider_status_error_parts(
    status: StatusCode,
    headers: &ResponseHeaders,
    body: &[u8],
) -> Error {
    let kind = match status {
        StatusCode::UNAUTHORIZED => ErrorKind::Authentication,
        StatusCode::FORBIDDEN => ErrorKind::Authorization,
        StatusCode::TOO_MANY_REQUESTS => ErrorKind::RateLimited,
        _ => ErrorKind::Provider,
    };
    let mut diagnostics = headers
        .diagnostics()
        .with_status(status.as_u16())
        .with_body_truncated(body.len() > ERROR_CAPTURE_BYTES);
    if let Some(request_id) = diagnostic_header(headers, "x-request-id")
        .filter(|request_id| !request_id.as_str().is_empty())
    {
        diagnostics = diagnostics.with_request_id(request_id);
    }
    Error::new(kind, "Cohere rejected the provider request")
        .with_diagnostics(diagnostics)
        .with_sensitive_response(sensitive_response(headers, body, ERROR_CAPTURE_BYTES))
}

pub(super) fn option_error(source: ProviderOptionError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "provider options are invalid for the selected Cohere model family",
    )
    .with_source(source)
}

pub(super) fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Cohere request violates the transport contract",
    )
    .with_source(source)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_dimensions_use_the_stable_wire_value_domain() {
        let request = EmbeddingRequest::single("hello").expect("embedding request");

        assert_eq!(resolve_dimensions(&request, Some(512)).unwrap(), Some(512));
        assert_eq!(
            resolve_dimensions(&request, Some(2048)).unwrap(),
            Some(2048)
        );
        let error = resolve_dimensions(&request, Some(4096)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
}
