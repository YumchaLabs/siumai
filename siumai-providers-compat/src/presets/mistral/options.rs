use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use siumai_core::{
    Error, LanguageRequest, ModelFamily, ModelId, ProviderOptionError, ProviderScope,
    ReasoningEffort, TypedProviderOptions,
};
use siumai_protocol_openai::chat_completions::{API_MODE_ID, ChatCompletionsDialect};
use siumai_transport::RequestHeaders;

use crate::extension::v1::{ChatCodecPolicy, PreparedChatCall};

use super::super::chat::{apply_raw_chat_options, decode_options, encode_options, invalid_option};

/// Per-call Mistral chat controls. Bind these with `CallOptions::with_provider_options_for`.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MistralOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safe_prompt: Option<bool>,
    /// Reserved for clients sharing legacy document settings. The current Chat API rejects this option locally.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document_image_limit: Option<u32>,
    /// Reserved for clients sharing legacy document settings. The current Chat API rejects this option locally.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document_page_limit: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    /// Override the strictness of the structured output schema in the language request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict_json_schema: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_mode: Option<MistralPromptMode>,
}

impl fmt::Debug for MistralOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MistralOptions")
            .finish_non_exhaustive()
    }
}

/// Select a native Mistral system prompt mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MistralPromptMode {
    Reasoning,
}

impl TypedProviderOptions for MistralOptions {
    const NAMESPACE: &'static str = "mistral";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        for (field, limit) in [
            ("document_image_limit", self.document_image_limit),
            ("document_page_limit", self.document_page_limit),
        ] {
            if limit.is_some() {
                return Err(invalid_option(
                    field,
                    "the current Mistral Chat API does not document this field",
                ));
            }
        }
        Ok(())
    }
}

pub(super) struct MistralChatCodec;

impl ChatCodecPolicy for MistralChatCodec {
    fn name(&self) -> &'static str {
        "mistral"
    }

    fn prepare(
        &self,
        _model: &ModelId,
        mut request: LanguageRequest,
        dialect: ChatCompletionsDialect,
        extra: BTreeMap<String, Value>,
    ) -> Result<PreparedChatCall, Error> {
        let mut options = decode_options::<MistralOptions>(extra)?;
        if let Some(strict) = options.strict_json_schema.take() {
            let schema = request.structured_output.as_mut().ok_or_else(|| {
                Error::invalid_input(
                    "Mistral strict_json_schema requires a structured output schema",
                )
            })?;
            schema.strict = strict;
        }
        Ok(PreparedChatCall {
            request,
            dialect: dialect.with_stream_usage(false),
            extra: encode_options(&options)?,
            headers: RequestHeaders::new(),
            prompt_cache_resolver: None,
            warnings: Vec::new(),
        })
    }

    fn encode_request(
        &self,
        scope: &ProviderScope,
        model: &ModelId,
        prepared: &PreparedChatCall,
        stream: bool,
    ) -> Result<Value, Error> {
        let mut body = prepared.encode(scope, model, stream)?;
        if let Some(body) = body.as_object_mut()
            && let Some(seed) = body.shift_remove("seed")
        {
            body.insert("random_seed".to_owned(), seed);
        }
        Ok(body)
    }

    fn apply_raw_body_overlay(
        &self,
        body: &mut Value,
        raw: Option<&Map<String, Value>>,
    ) -> Result<(), ProviderOptionError> {
        apply_raw_chat_options(body, raw)
    }
}
