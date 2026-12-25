//! Provider-neutral reranking facade.

use std::sync::Arc;

use crate::call::{
    CallState, FluentCall, check_deadline, define_call_wrapper, impl_fluent_call,
    impl_model_sources,
};
use crate::{
    CallOptions, Error, ErrorKind, RerankCandidate, RerankModel, RerankRequest, RerankResponse,
};

define_call_wrapper!(
    /// A single-use rerank call bound to one live model handle.
    RerankCall,
    RerankModel,
    RerankRequest
);

impl<'a, M> RerankCall<'a, M>
where
    M: RerankModel + ?Sized,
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
                    "provider options do not match the selected rerank model",
                )
                .with_source(source)
            })
            .map_err(|error| self.state.contextualize_error(error))?;
        check_deadline(&options).map_err(|error| self.state.contextualize_error(error))?;
        Ok(options)
    }

    /// Execute one rerank request and return the complete response.
    pub async fn rerank(self) -> Result<RerankResponse, Error> {
        let options = self.preflight()?;
        let (model, request) = self.state.into_target();
        model.rerank(request, options).await
    }
}

/// Bind one complete rerank request to the selected live model.
pub fn call<M>(model: &M, request: RerankRequest) -> RerankCall<'_, M>
where
    M: RerankModel + ?Sized,
{
    RerankCall::new(model, request)
}

/// Execute one rerank request with default call options.
pub async fn rerank<M>(model: &M, request: RerankRequest) -> Result<RerankResponse, Error>
where
    M: RerankModel + ?Sized,
{
    call(model, request).rerank().await
}

/// Source of a shared [`RerankModel`] for the root [`rerank`](crate::rerank()) builder.
pub trait RerankModelSource: Send + 'static {
    /// Resolve this source into a shared rerank model handle.
    fn resolve_rerank_model(self) -> Result<Arc<dyn RerankModel>, Error>;
}

impl_model_sources!(
    RerankModelSource,
    resolve_rerank_model,
    RerankSelector,
    RerankModel
);

pub(crate) mod fluent {
    use super::{RerankDocumentsCall, RerankModelSource};
    use crate::call::FluentCall;

    /// Build one document reranking request from a lazy selector or a configured model.
    pub fn rerank<M: RerankModelSource>(model: M) -> RerankDocumentsCall {
        RerankDocumentsCall {
            call: FluentCall::new(move || model.resolve_rerank_model()),
            query: String::new(),
            documents: Vec::new(),
            top_n: None,
        }
    }
}

/// Owned reranking request. Await it directly or execute it with [`Self::send`].
#[must_use = "reranking calls must be awaited or sent"]
pub struct RerankDocumentsCall {
    call: FluentCall<dyn RerankModel>,
    query: String,
    documents: Vec<String>,
    top_n: Option<usize>,
}

impl RerankDocumentsCall {
    /// Set the query used to score the documents.
    pub fn query(mut self, query: impl Into<String>) -> Self {
        self.query = query.into();
        self
    }

    /// Append multiple documents in input order.
    pub fn documents(mut self, documents: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.documents.extend(documents.into_iter().map(Into::into));
        self
    }

    /// Append one document.
    pub fn document(mut self, document: impl Into<String>) -> Self {
        self.documents.push(document.into());
        self
    }

    /// Limit the result to the highest-scoring documents.
    pub fn top_n(mut self, top_n: usize) -> Self {
        self.top_n = Some(top_n);
        self
    }

    async fn execute(self) -> Result<RerankResponse, Error> {
        let call = self.call.anchor_deadline();
        let candidates = self
            .documents
            .into_iter()
            .map(RerankCandidate::new)
            .collect::<Result<Vec<_>, _>>()?;
        let mut request = RerankRequest::new(self.query, candidates)?;
        if let Some(top_n) = self.top_n {
            request = request.with_top_n(top_n)?;
        }

        let (model, options) = call.resolve()?;
        let state = CallState::with_base_options(model.as_ref(), request, options);
        RerankCall { state }.rerank().await
    }
}

impl_fluent_call!(RerankDocumentsCall, RerankResponse);
