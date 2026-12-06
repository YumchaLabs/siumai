//! Provider-neutral embedding facade.

use std::fmt;
use std::sync::Arc;

use crate::call::define_call_wrapper;
use crate::selectors::EmbeddingSelector;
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
pub trait EmbeddingModelSource {
    fn resolve_embedding_model(self) -> Result<Arc<dyn EmbeddingModel>, Error>;
}

impl EmbeddingModelSource for EmbeddingSelector {
    fn resolve_embedding_model(self) -> Result<Arc<dyn EmbeddingModel>, Error> {
        self.resolve()
    }
}

impl EmbeddingModelSource for Arc<dyn EmbeddingModel> {
    fn resolve_embedding_model(self) -> Result<Arc<dyn EmbeddingModel>, Error> {
        Ok(self)
    }
}

impl<M: EmbeddingModel + 'static> EmbeddingModelSource for Arc<M> {
    fn resolve_embedding_model(self) -> Result<Arc<dyn EmbeddingModel>, Error> {
        Ok(self)
    }
}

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

/// Embed a single text value using either a lazy selector (such as `openai_embedding(...)`)
/// or a concrete shared [`EmbeddingModel`] handle.
pub async fn embed_text<M: EmbeddingModelSource>(
    model: M,
    value: impl Into<String>,
) -> Result<EmbedResult, Error> {
    let model = model.resolve_embedding_model()?;
    let request = EmbeddingRequest::single(value)?;
    let response = embed(model.as_ref(), request).await?;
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

/// Embed a batch of text values in one provider request using either a lazy selector
/// or a concrete shared [`EmbeddingModel`] handle.
pub async fn embed_many<M, I, S>(model: M, values: I) -> Result<EmbeddingResponse, Error>
where
    M: EmbeddingModelSource,
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let model = model.resolve_embedding_model()?;
    let request = EmbeddingRequest::new(values)?;
    embed(model.as_ref(), request).await
}
