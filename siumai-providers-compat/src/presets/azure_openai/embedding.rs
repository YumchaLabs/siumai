use async_trait::async_trait;
use siumai_core::{
    CallOptions, EmbeddingLimits, EmbeddingModel, EmbeddingRequest, EmbeddingResponse, Error,
    ErrorContext, ErrorKind, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation,
};
use siumai_protocol_openai::embedding::{
    EmbeddingConfig, TARGET, decode_embedding_response, encode_embedding_request,
};
use siumai_transport::{ProviderTransport, ReplaySafety, RequestTarget};

use crate::openai_compatible::extension::v2::{
    DirectDecoder, DirectResponse, ExecutionContext, PreparedCall, PreparedJsonBody, execute_direct,
};

use super::AzureOpenAiProvider;

/// Lightweight text embedding handle sharing an Azure OpenAI provider's transport.
#[derive(Clone, Debug)]
pub struct AzureOpenAiEmbeddingModel {
    transport: ProviderTransport,
    descriptor: ModelDescriptor,
}

impl AzureOpenAiEmbeddingModel {
    pub(super) fn new(provider: &AzureOpenAiProvider, model: ModelId) -> Self {
        let configured = &provider.inner;
        Self {
            transport: configured.transport().clone(),
            descriptor: ModelDescriptor::from_scope(
                provider.embedding_scope.clone(),
                model,
                ModelFamily::Embedding,
                configured.instance_id().clone(),
            ),
        }
    }
}

impl Model for AzureOpenAiEmbeddingModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl EmbeddingModel for AzureOpenAiEmbeddingModel {
    fn limits(&self) -> EmbeddingLimits {
        EmbeddingLimits {
            max_inputs: Some(2048),
            max_input_tokens: None,
        }
    }

    async fn embed(
        &self,
        request: EmbeddingRequest,
        options: CallOptions,
    ) -> Result<EmbeddingResponse, Error> {
        const INVALID_REQUEST: &str =
            "Azure OpenAI embedding request violates the transport contract";
        let context = ErrorContext {
            operation: Some(ModelOperation::Embed),
            provider: Some(self.provider_id().clone()),
            model: Some(self.model_id().clone()),
            route: None,
        };
        self.limits()
            .validate(&request)
            .map_err(|error| error.with_context(context.clone()))?;
        let selection = options.provider_options_for(self).map_err(|source| {
            Error::invalid_input("Azure OpenAI embedding options are invalid")
                .with_context(context.clone())
                .with_source(source)
        })?;
        if selection.typed().len() != 0 || selection.raw_override().is_some() {
            return Err(Error::unsupported(
                "Azure OpenAI embeddings do not accept provider options",
            )
            .with_context(context));
        }
        let body = encode_embedding_request(&request, self.model_id(), &EmbeddingConfig::new())
            .map_err(|error| error.with_context(context.clone()))?;
        let request_error = |source| {
            Error::new(ErrorKind::InvalidInput, INVALID_REQUEST)
                .with_context(context.clone())
                .with_source(source)
        };
        let body = PreparedJsonBody::new(&self.transport, &body).map_err(request_error)?;
        let target = RequestTarget::new(TARGET).map_err(request_error)?;
        let call = PreparedCall::new(
            target,
            body,
            ReplaySafety::Never,
            AzureEmbeddingDecoder {
                request,
                model: self.model_id().clone(),
            },
            ExecutionContext::new(
                context,
                INVALID_REQUEST,
                "Azure OpenAI rejected the embedding request",
                "Azure OpenAI returned an invalid embedding stream",
            ),
        );
        execute_direct(&self.transport, call, options).await
    }
}

struct AzureEmbeddingDecoder {
    request: EmbeddingRequest,
    model: ModelId,
}

impl DirectDecoder for AzureEmbeddingDecoder {
    type Output = EmbeddingResponse;

    fn decode(self, response: DirectResponse<'_>) -> Result<Self::Output, Error> {
        let mut decoded = decode_embedding_response(response.body(), &self.request, &self.model)?;
        decoded.metadata.request_id = response
            .headers()
            .diagnostics()
            .request_id()
            .map(str::to_owned);
        Ok(decoded)
    }
}
