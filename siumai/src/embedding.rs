//! Provider-neutral embedding facade.

use std::fmt;
use std::sync::Arc;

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
    pub embedding: Vec<f32>,
    pub usage: Usage,
    pub metadata: ResponseMetadata,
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
pub fn embed_many(
    model: impl EmbeddingModelSource,
    values: impl IntoIterator<Item = impl Into<String>>,
) -> EmbedManyCall {
    EmbedManyCall {
        call: FluentCall::new(move || model.resolve_embedding_model()),
        values: values.into_iter().map(Into::into).collect(),
        dimensions: None,
    }
}

/// Owned batch embedding call. Await it directly or execute it with [`Self::send`].
#[must_use = "embedding calls must be awaited or sent"]
pub struct EmbedManyCall {
    call: FluentCall<dyn EmbeddingModel>,
    values: Vec<String>,
    dimensions: Option<u32>,
}

impl EmbedManyCall {
    /// Request a provider-supported vector size for every input.
    pub fn dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    async fn execute(self) -> Result<EmbeddingResponse, Error> {
        embed_values(self.call, self.values, self.dimensions).await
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
