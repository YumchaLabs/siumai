//! Mistral AI Chat Completions, text embeddings, and final-result audio transcription.
//!
//! Verified on 2026-12-07 against the [chat], [embeddings], and [transcription] APIs.
//! Pass a model ID that supports the selected operation and options.
//!
//! [chat]: https://docs.mistral.ai/api/endpoint/chat
//! [embeddings]: https://docs.mistral.ai/api/endpoint/embeddings
//! [transcription]: https://docs.mistral.ai/api/endpoint/audio/transcriptions

use std::sync::Arc;

use siumai_core::{
    EmbeddingModelProvider, Error, LanguageModelProvider, ModelId, ModelLookupError, Provider,
    ProviderId, ProviderRegistration, ProviderScope, TranscriptionModelProvider,
};
use siumai_protocol_openai::chat_completions::ContentThinkingMode;

use super::native::family_scope;

mod embedding;
pub mod models;
mod options;
mod transcription;

pub use embedding::{MistralEmbeddingDtype, MistralEmbeddingModel, MistralEmbeddingOptions};
pub use options::{MistralOptions, MistralPromptMode};
pub use transcription::{MistralTranscriptionModel, MistralTranscriptionOptions};

/// Mistral AI provider sharing transport across language, embedding, and transcription models.
#[derive(Clone, Debug)]
pub struct MistralProvider {
    inner: OpenAiCompatibleProvider,
    embedding_scope: Arc<ProviderScope>,
    transcription_scope: Arc<ProviderScope>,
}

fn mistral_dialect() -> ChatCompletionsDialect {
    ChatCompletionsDialect::openai_compatible()
        .with_content_thinking_mode(ContentThinkingMode::MistralContentBlocks)
}

bearer_preset_builder!(
    MistralProvider,
    MistralProviderBuilder,
    "mistral",
    "https://api.mistral.ai/v1",
    "MISTRAL_API_KEY",
    true,
    MistralProvider::from_inner;
    dialect = mistral_dialect();
    codec = options::MistralChatCodec
);

impl MistralProvider {
    fn from_inner(inner: OpenAiCompatibleProvider) -> Self {
        let base = inner.profile().recommended_scope();
        let embedding_scope = family_scope(base, "mistral.embeddings", embedding::API_MODE_ID);
        let transcription_scope = family_scope(base, "mistral.audio", transcription::API_MODE_ID);
        Self {
            inner,
            embedding_scope,
            transcription_scope,
        }
    }

    /// Configure the provider before constructing its shared runtime.
    pub fn builder() -> MistralProviderBuilder {
        MistralProviderBuilder::default()
    }

    /// Configure the preset with `MISTRAL_API_KEY`.
    pub fn from_env() -> Result<Self, PresetConfigError> {
        MistralProviderBuilder::from_env()?.build()
    }

    /// Create a Chat Completions handle for an open Mistral model ID.
    pub fn language_model(
        &self,
        model: impl Into<String>,
    ) -> Result<crate::OpenAiCompatibleLanguageModel, ModelLookupError> {
        self.inner.language(model)
    }

    /// Create a text embedding handle.
    pub fn embedding_model(
        &self,
        model: impl Into<String>,
    ) -> Result<MistralEmbeddingModel, ModelLookupError> {
        EmbeddingModelProvider::embedding_model(self, ModelId::new(model.into())?)
    }

    /// Create a final-result audio transcription handle.
    pub fn transcription_model(
        &self,
        model: impl Into<String>,
    ) -> Result<MistralTranscriptionModel, ModelLookupError> {
        TranscriptionModelProvider::transcription_model(self, ModelId::new(model.into())?)
    }

    /// Capture all three Mistral model families for Registry.
    pub fn registration(&self) -> ProviderRegistration {
        let embedding = self.clone();
        let transcription = self.clone();
        self.inner
            .registration()
            .bind_embedding(
                self.embedding_scope.clone(),
                Arc::new(move |model| {
                    Ok(Arc::new(EmbeddingModelProvider::embedding_model(
                        &embedding, model,
                    )?))
                }),
            )
            .expect("Mistral family scopes share one provider identity")
            .bind_transcription(
                self.transcription_scope.clone(),
                Arc::new(move |model| {
                    Ok(Arc::new(TranscriptionModelProvider::transcription_model(
                        &transcription,
                        model,
                    )?))
                }),
            )
            .expect("Mistral family scopes share one provider identity")
    }
}

impl Provider for MistralProvider {
    fn provider_id(&self) -> &ProviderId {
        self.inner.provider_id()
    }
}

#[async_trait::async_trait]
impl siumai_core::RemoteModelCatalog for MistralProvider {
    async fn list_models_page(
        &self,
        request: siumai_core::ModelListRequest,
        options: siumai_core::CallOptions,
    ) -> Result<siumai_core::ModelListPage, siumai_core::Error> {
        self.inner.list_models_page(request, options).await
    }
}

impl LanguageModelProvider for MistralProvider {
    type Model = crate::OpenAiCompatibleLanguageModel;

    fn language_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        self.inner.language_model(model)
    }
}

impl EmbeddingModelProvider for MistralProvider {
    type Model = MistralEmbeddingModel;

    fn embedding_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        Ok(MistralEmbeddingModel::new(self, model))
    }
}

impl TranscriptionModelProvider for MistralProvider {
    type Model = MistralTranscriptionModel;

    fn transcription_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
        Ok(MistralTranscriptionModel::new(self, model))
    }
}

fn response_model_id(model: Option<String>, requested: &ModelId) -> Result<ModelId, Error> {
    model.map_or_else(
        || Ok(requested.clone()),
        |model| {
            ModelId::new(model).map_err(|source| {
                Error::protocol_violation("Mistral returned an invalid model ID")
                    .with_source(source)
            })
        },
    )
}
