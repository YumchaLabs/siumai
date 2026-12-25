//! Provider-neutral embedding facade.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use futures::{StreamExt, stream};

use crate::call::{
    CallState, FluentCall, check_deadline, define_call_wrapper, impl_fluent_call,
    impl_model_sources,
};
use crate::{
    CallOptions, EmbeddingModel, EmbeddingRequest, EmbeddingResponse, Error, ErrorKind,
    ResponseMetadata, Usage, Warning,
};

pub use siumai_core::cosine_similarity;

define_call_wrapper!(
    /// A single-use embedding call bound to one live model handle.
    EmbeddingCall,
    EmbeddingModel,
    EmbeddingRequest
);

impl<'a, M> EmbeddingCall<'a, M>
where
    M: EmbeddingModel + ?Sized,
{
    fn preflight(&self) -> Result<CallOptions, Error> {
        let mut options = self
            .state
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.state.contextualize_error(error))?;
        self.state
            .model()
            .limits()
            .validate(self.state.request())
            .map_err(|error| self.state.contextualize_error(error))?;
        self.state
            .validate_provider_options(&mut options)
            .map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "provider options do not match the selected embedding model",
                )
                .with_source(source)
            })
            .map_err(|error| self.state.contextualize_error(error))?;
        check_deadline(&options).map_err(|error| self.state.contextualize_error(error))?;
        Ok(options)
    }

    /// Execute one embedding request and return the complete response.
    pub async fn embed(self) -> Result<EmbeddingResponse, Error> {
        let options = self.preflight()?;
        let (model, request) = self.state.into_target();
        model.embed(request, options).await
    }
}

/// Bind one complete embedding request to the selected live model.
pub fn call<M>(model: &M, request: EmbeddingRequest) -> EmbeddingCall<'_, M>
where
    M: EmbeddingModel + ?Sized,
{
    EmbeddingCall::new(model, request)
}

/// Execute one embedding request with default call options.
pub async fn embed<M>(model: &M, request: EmbeddingRequest) -> Result<EmbeddingResponse, Error>
where
    M: EmbeddingModel + ?Sized,
{
    call(model, request).embed().await
}

/// Source that resolves into a shared [`EmbeddingModel`] handle for [`embed_text`] and [`embed_many`].
pub trait EmbeddingModelSource: Send + 'static {
    /// Resolve this source into a shared embedding model handle.
    fn resolve_embedding_model(self) -> Result<Arc<dyn EmbeddingModel>, Error>;
}

impl_model_sources!(
    EmbeddingModelSource,
    resolve_embedding_model,
    EmbeddingSelector,
    EmbeddingModel
);

/// Result returned by [`embed_text`] for a single embedded text input.
#[derive(Clone, PartialEq)]
pub struct EmbedResult {
    /// Dense embedding vector for the input text.
    pub embedding: Vec<f32>,
    /// Token usage reported by the provider (with unknown counts preserved).
    pub usage: Usage,
    /// Provider response metadata such as model ID and request ID.
    pub metadata: ResponseMetadata,
    /// Non-fatal warnings emitted while encoding or decoding the request.
    pub warnings: Vec<Warning>,
}

impl fmt::Debug for EmbedResult {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EmbedResult")
            .field("dimensions", &self.embedding.len())
            .field("input_tokens", &self.usage.input_tokens)
            .field("total_tokens", &self.usage.total_tokens)
            .field("usage_provider_fields", &self.usage.provider.len())
            .field("warnings", &self.warnings.len())
            .finish_non_exhaustive()
    }
}

/// Build an embedding call for one text using a configured model or a lazy selector such as
/// `openai::embedding(...)`.
pub fn embed_text(model: impl EmbeddingModelSource, value: impl Into<String>) -> EmbedTextCall {
    EmbedTextCall {
        call: FluentCall::new(move || model.resolve_embedding_model()),
        value: value.into(),
        dimensions: None,
    }
}

/// Owned single-text embedding call. Await it directly or execute it with [`Self::send`].
#[must_use = "embedding calls must be awaited or sent"]
pub struct EmbedTextCall {
    call: FluentCall<dyn EmbeddingModel>,
    value: String,
    dimensions: Option<u32>,
}

impl EmbedTextCall {
    /// Request a provider-supported vector size.
    pub fn dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    async fn execute(self) -> Result<EmbedResult, Error> {
        let response = embed_values(self.call, [self.value], self.dimensions).await?;
        let mut embeddings = response.embeddings;
        let Some(embedding) = embeddings.pop().filter(|_| embeddings.is_empty()) else {
            return Err(Error::protocol_violation(
                "embedding model did not return exactly one vector for a single input",
            ));
        };
        Ok(EmbedResult {
            embedding,
            usage: response.usage,
            metadata: response.metadata,
            warnings: response.warnings,
        })
    }
}

impl_fluent_call!(EmbedTextCall, EmbedResult);

/// Build one embedding request for a batch of text values in input order.
///
/// When the batch exceeds the model's declared [`crate::EmbeddingLimits::max_inputs`] (or an
/// explicit [`EmbedManyCall::chunk_size`]), `embed_many` automatically splits the inputs
/// into ordered chunks and executes up to [`EmbedManyCall::max_parallel_calls`] chunks
/// concurrently, preserving input order and reconciling usage across chunks.
pub fn embed_many(
    model: impl EmbeddingModelSource,
    values: impl IntoIterator<Item = impl Into<String>>,
) -> EmbedManyCall {
    EmbedManyCall {
        call: FluentCall::new(move || model.resolve_embedding_model()),
        values: values.into_iter().map(Into::into).collect(),
        dimensions: None,
        max_parallel_calls: 1,
        chunk_size: None,
    }
}

/// Owned batch embedding call. Await it directly or execute it with [`Self::send`].
#[must_use = "embedding calls must be awaited or sent"]
pub struct EmbedManyCall {
    call: FluentCall<dyn EmbeddingModel>,
    values: Vec<String>,
    dimensions: Option<u32>,
    max_parallel_calls: usize,
    chunk_size: Option<usize>,
}

impl EmbedManyCall {
    /// Request a provider-supported vector size for every input.
    pub fn dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    /// Cap concurrent chunk requests when splitting a large batch (values below 1 clamp to 1;
    /// capped at 64 to keep concurrency bounded).
    pub fn max_parallel_calls(mut self, max_parallel_calls: usize) -> Self {
        self.max_parallel_calls = max_parallel_calls.clamp(1, 64);
        self
    }

    /// Override the maximum number of inputs per request chunk.
    ///
    /// When the model also declares [`crate::EmbeddingLimits::max_inputs`], the smaller positive cap
    /// is used so requests never exceed provider limits.
    pub fn chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = Some(chunk_size);
        self
    }

    async fn execute(self) -> Result<EmbeddingResponse, Error> {
        embed_many_chunked(
            self.call,
            self.values,
            self.dimensions,
            self.chunk_size,
            self.max_parallel_calls,
        )
        .await
    }
}

impl_fluent_call!(EmbedManyCall, EmbeddingResponse);

async fn embed_values(
    call: FluentCall<dyn EmbeddingModel>,
    values: impl IntoIterator<Item = String>,
    dimensions: Option<u32>,
) -> Result<EmbeddingResponse, Error> {
    let call = call.anchor_deadline();
    let mut request = EmbeddingRequest::new(values)?;
    if let Some(dimensions) = dimensions {
        request = request.with_dimensions(dimensions)?;
    }
    let (model, options) = call.resolve()?;
    let state = CallState::with_base_options(model.as_ref(), request, options);
    EmbeddingCall { state }.embed().await
}

async fn embed_many_chunked(
    call: FluentCall<dyn EmbeddingModel>,
    values: Vec<String>,
    dimensions: Option<u32>,
    requested_chunk_size: Option<usize>,
    max_parallel_calls: usize,
) -> Result<EmbeddingResponse, Error> {
    if values.is_empty() {
        return Err(Error::invalid_input(
            "embedding request requires at least one input",
        ));
    }
    if values.iter().any(|value| value.trim().is_empty()) {
        return Err(Error::invalid_input("embedding inputs must not be empty"));
    }
    if dimensions == Some(0) {
        return Err(Error::invalid_input(
            "embedding dimensions must be greater than zero",
        ));
    }
    if requested_chunk_size == Some(0) {
        return Err(Error::invalid_input(
            "embedding chunk_size must be greater than zero",
        ));
    }
    let (model, options) = call.resolve_for_dispatch()?;
    let model_max_inputs = model.limits().max_inputs;
    let effective_chunk_size = match (requested_chunk_size, model_max_inputs) {
        (Some(req), Some(limit)) => Some(req.min(limit)),
        (Some(req), None) => Some(req),
        (None, Some(limit)) => Some(limit),
        (None, None) => None,
    };

    if effective_chunk_size.is_none_or(|limit| values.len() <= limit) {
        let mut request = EmbeddingRequest::new(values)?;
        if let Some(dimensions) = dimensions {
            request = request.with_dimensions(dimensions)?;
        }
        let state = CallState::with_base_options(model.as_ref(), request, options);
        return EmbeddingCall { state }.embed().await;
    }

    let chunk_size = effective_chunk_size.unwrap().max(1);
    let mut chunks = Vec::new();
    let mut iter = values.into_iter();
    loop {
        let chunk: Vec<String> = iter.by_ref().take(chunk_size).collect();
        if chunk.is_empty() {
            break;
        }
        chunks.push(chunk);
    }

    let chunk_count = chunks.len();
    let mut ordered: Vec<Option<EmbeddingResponse>> = vec![None; chunk_count];
    let batch_cancellation = options.cancellation().child();
    let chunk_options = options.with_cancellation(batch_cancellation.clone());
    let mut tasks = stream::iter(chunks.into_iter().enumerate().map(|(index, chunk)| {
        let model = Arc::clone(&model);
        let options = chunk_options.clone();
        async move {
            let mut request = EmbeddingRequest::new(chunk)?;
            if let Some(dimensions) = dimensions {
                request = request.with_dimensions(dimensions)?;
            }
            let state = CallState::with_base_options(model.as_ref(), request, options);
            let response = EmbeddingCall { state }.embed().await?;
            Ok::<(usize, EmbeddingResponse), Error>((index, response))
        }
    }))
    .buffer_unordered(max_parallel_calls.max(1));

    while let Some(result) = tasks.next().await {
        match result {
            Ok((index, response)) => ordered[index] = Some(response),
            Err(error) => {
                batch_cancellation.cancel();
                return Err(error);
            }
        }
    }

    let mut embeddings = Vec::new();
    let mut warnings = Vec::new();
    let mut metadata = ResponseMetadata::default();
    let mut usage: Option<Usage> = None;
    let mut provider = BTreeMap::new();

    for response in ordered.into_iter().flatten() {
        embeddings.extend(response.embeddings);
        warnings.extend(response.warnings);
        if metadata.model.is_none() {
            metadata.model = response.metadata.model;
        }
        if metadata.response_id.is_none() {
            metadata.response_id = response.metadata.response_id;
        }
        if metadata.request_id.is_none() {
            metadata.request_id = response.metadata.request_id;
        }
        usage = Some(match usage {
            None => response.usage,
            Some(existing) => existing.checked_add(&response.usage),
        });
        if provider.is_empty() {
            provider = response.provider;
        }
    }

    Ok(EmbeddingResponse {
        embeddings,
        metadata,
        usage: usage.unwrap_or_default(),
        warnings,
        provider,
    })
}
