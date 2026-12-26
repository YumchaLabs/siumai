use std::collections::BTreeMap;
use std::fmt;
use std::io::Read as _;
use std::sync::Arc;

use async_trait::async_trait;
use base64::{engine::general_purpose::STANDARD, read::DecoderReader};
use serde::{Deserialize, Serialize};
use siumai_core::{
    CallOptions, EmbeddingLimits, EmbeddingModel, EmbeddingRequest, EmbeddingResponse, Error,
    ErrorKind, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation, ProviderOptionError,
    RerankLimits, RerankModel, RerankRequest, RerankResponse, RerankResult, ResponseMetadata,
    Usage, UsageValue,
};
use siumai_transport::{ReplaySafety, RequestBuildError, RequestPlan, TransportResponse};

use crate::provider_options::cohere::VALID_OUTPUT_DIMENSIONS;
use crate::provider_options::{
    CohereEmbeddingInputType, CohereEmbeddingOptions, CohereEmbeddingType,
};
use siumai_compat_core::http::{CapturedResponse, decode_json, diagnostic_header};
use siumai_compat_core::media::{accept_headers, contextualize, execute, post_json};

pub(crate) use siumai_compat_core::http::nonempty_request_id as response_request_id;

use super::options::{embedding_options, rerank_options};
use super::provider::CohereRuntime;
use super::wire::{
    EmbeddingWireImageUrl, EmbeddingWireInput, EmbeddingWireInputs, EmbeddingWirePart,
    EmbeddingWireRequest, EmbeddingWireResponse, RerankWireRequest, RerankWireResponse,
};

const MAX_EMBEDDING_INPUTS: usize = 96;
const MAX_EMBEDDING_PARTS_PER_INPUT: usize = 128;
const MAX_EMBEDDING_IMAGE_BYTES: usize = 20_000_000;
const DEFAULT_EMBEDDING_TYPES: &[CohereEmbeddingType] = &[CohereEmbeddingType::Float];

/// One text or base64 image part of a Cohere embedding input.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CohereEmbeddingPart {
    Text(String),
    /// An image data URL such as `data:image/png;base64,...`.
    ImageUrl(String),
}

impl fmt::Debug for CohereEmbeddingPart {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text(text) => formatter.debug_tuple("Text").field(&text.len()).finish(),
            Self::ImageUrl(url) => formatter.debug_tuple("ImageUrl").field(&url.len()).finish(),
        }
    }
}

/// Ordered parts combined into one embedding by Cohere.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CohereEmbeddingInput {
    pub content: Vec<CohereEmbeddingPart>,
}

impl CohereEmbeddingInput {
    pub fn new(content: impl IntoIterator<Item = CohereEmbeddingPart>) -> Self {
        Self {
            content: content.into_iter().collect(),
        }
    }
}

/// Cohere vectors grouped by representation. Each populated group follows input order.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CohereEmbeddingVectors {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub float: Option<Vec<Vec<f32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub int8: Option<Vec<Vec<i8>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uint8: Option<Vec<Vec<u8>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binary: Option<Vec<Vec<i8>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ubinary: Option<Vec<Vec<u8>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base64: Option<Vec<String>>,
}

/// Result of a native multimodal embedding call.
#[derive(Clone, PartialEq)]
pub struct CohereEmbeddingResponse {
    pub embeddings: CohereEmbeddingVectors,
    pub metadata: ResponseMetadata,
    pub usage: Usage,
    pub provider: BTreeMap<String, serde_json::Value>,
}

impl fmt::Debug for CohereEmbeddingResponse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CohereEmbeddingResponse")
            .field("metadata", &self.metadata)
            .finish_non_exhaustive()
    }
}
const MAX_RERANK_CANDIDATES: usize = 1000;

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

    /// Embed images, text, or mixed content using the native `inputs` field.
    /// Set dimensions and representations with [`CohereEmbeddingOptions`].
    pub async fn embed_multimodal(
        &self,
        inputs: &[CohereEmbeddingInput],
        options: CallOptions,
    ) -> Result<CohereEmbeddingResponse, Error> {
        let with_context = |error| contextualize(error, ModelOperation::Embed, &self.descriptor);
        let settings = embedding_options(&options, self)
            .map_err(option_error)
            .map_err(with_context)?;
        let wire_inputs = encode_multimodal_inputs(inputs).map_err(with_context)?;
        self.execute_embedding(
            EmbeddingWireInputs::Multimodal {
                inputs: wire_inputs,
            },
            inputs.len(),
            &settings,
            settings.output_dimension,
            options,
        )
        .await
        .map_err(with_context)
    }

    async fn execute_embedding(
        &self,
        inputs: EmbeddingWireInputs<'_>,
        input_count: usize,
        settings: &CohereEmbeddingOptions,
        output_dimension: Option<u32>,
        options: CallOptions,
    ) -> Result<CohereEmbeddingResponse, Error> {
        let options = options.resolve_deadline().map_err(Error::from)?;
        let embedding_types = settings
            .embedding_types
            .as_deref()
            .unwrap_or(DEFAULT_EMBEDDING_TYPES);
        let wire = EmbeddingWireRequest {
            model: self.model_id().as_str(),
            embedding_types,
            inputs,
            input_type: settings
                .input_type
                .unwrap_or(CohereEmbeddingInputType::SearchQuery),
            truncate: settings.truncate,
            output_dimension,
        };
        let plan = json_plan(
            self.runtime.routes.embed,
            &wire,
            self.runtime.replay_safety.clone(),
        )?;
        let response = execute(
            &self.runtime.transport,
            plan,
            options,
            provider_status_error,
        )
        .await?;
        let decoded: EmbeddingWireResponse = decode_json(
            response.body(),
            "Cohere returned an invalid embedding response",
        )?;
        decoded
            .embeddings
            .validate(embedding_types, input_count, output_dimension)?;
        Ok(CohereEmbeddingResponse {
            embeddings: decoded.embeddings,
            metadata: ResponseMetadata {
                response_id: decoded.id,
                request_id: response_request_id(response.headers()),
                model: Some(self.model_id().clone()),
            },
            usage: embedding_usage(&decoded.meta),
            provider: provider_metadata(&decoded.meta),
        })
    }
}

siumai_compat_core::media::impl_model_descriptor!(CohereEmbeddingModel);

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
        if provider_options
            .embedding_types
            .as_deref()
            .is_some_and(|types| !types.contains(&CohereEmbeddingType::Float))
        {
            return Err(with_context(Error::invalid_input(
                "portable Cohere embedding requires float vectors",
            )));
        }
        let mut response = self
            .execute_embedding(
                EmbeddingWireInputs::Texts {
                    texts: request.inputs(),
                },
                request.inputs().len(),
                &provider_options,
                dimensions,
                options,
            )
            .await
            .map_err(with_context)?;
        let embeddings = response.embeddings.float.take().ok_or_else(|| {
            with_context(Error::protocol_violation("Cohere omitted float embeddings"))
        })?;
        let other = serde_json::to_value(response.embeddings).map_err(|_| {
            with_context(Error::protocol_violation(
                "Cohere embedding representations could not be retained",
            ))
        })?;
        if other.as_object().is_some_and(|values| !values.is_empty()) {
            response
                .provider
                .insert("cohere.embedding_vectors".to_string(), other);
        }
        let result = EmbeddingResponse {
            embeddings,
            metadata: response.metadata,
            usage: response.usage,
            warnings: Vec::new(),
            provider: response.provider,
        };
        result.validate(&request).map_err(with_context)?;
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

siumai_compat_core::media::impl_model_descriptor!(CohereRerankModel);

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
        let plan = json_plan(
            self.runtime.routes.rerank,
            &wire,
            self.runtime.replay_safety.clone(),
        )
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

fn encode_multimodal_inputs(
    inputs: &[CohereEmbeddingInput],
) -> Result<Vec<EmbeddingWireInput<'_>>, Error> {
    if inputs.is_empty() || inputs.len() > MAX_EMBEDDING_INPUTS {
        return Err(Error::invalid_input(
            "Cohere requires 1 to 96 embedding inputs",
        ));
    }
    let mut image_bytes = 0_usize;
    inputs
        .iter()
        .map(|input| {
            if input.content.is_empty() || input.content.len() > MAX_EMBEDDING_PARTS_PER_INPUT {
                return Err(Error::invalid_input(
                    "Cohere embedding inputs require a bounded non-empty content list",
                ));
            }
            let content = input
                .content
                .iter()
                .map(|part| match part {
                    CohereEmbeddingPart::Text(text) if !text.trim().is_empty() => {
                        Ok(EmbeddingWirePart::Text { text })
                    }
                    CohereEmbeddingPart::Text(_) => Err(Error::invalid_input(
                        "Cohere embedding text must not be empty",
                    )),
                    CohereEmbeddingPart::ImageUrl(url) => {
                        let bytes = image_data_length(url).ok_or_else(|| {
                            Error::invalid_input(
                                "Cohere embedding images require a base64 image data URL",
                            )
                        })?;
                        image_bytes = image_bytes.saturating_add(bytes);
                        if image_bytes > MAX_EMBEDDING_IMAGE_BYTES {
                            return Err(Error::invalid_input(
                                "Cohere embedding images exceed the 20 MB aggregate limit",
                            ));
                        }
                        Ok(EmbeddingWirePart::ImageUrl {
                            image_url: EmbeddingWireImageUrl { url },
                        })
                    }
                })
                .collect::<Result<_, Error>>()?;
            Ok(EmbeddingWireInput { content })
        })
        .collect()
}

fn image_data_length(data_url: &str) -> Option<usize> {
    let (media_type, data) = data_url
        .strip_prefix("data:image/")?
        .split_once(";base64,")?;
    if media_type.is_empty()
        || media_type.len() > 128
        || !media_type
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'))
    {
        return None;
    }
    decoded_non_empty_base64_len(data, Some(MAX_EMBEDDING_IMAGE_BYTES))
}

impl CohereEmbeddingVectors {
    fn validate(
        &self,
        types: &[CohereEmbeddingType],
        inputs: usize,
        dimensions: Option<u32>,
    ) -> Result<(), Error> {
        let dimensions = dimensions.map(|value| value as usize);
        let packed_dimensions = dimensions.map(|value| value / 8);
        for kind in types {
            let valid = match kind {
                CohereEmbeddingType::Float => {
                    validates_vectors(&self.float, inputs, dimensions)
                        && self
                            .float
                            .iter()
                            .flatten()
                            .flatten()
                            .all(|value| value.is_finite())
                }
                CohereEmbeddingType::Int8 => validates_vectors(&self.int8, inputs, dimensions),
                CohereEmbeddingType::Uint8 => validates_vectors(&self.uint8, inputs, dimensions),
                CohereEmbeddingType::Binary => {
                    validates_vectors(&self.binary, inputs, packed_dimensions)
                }
                CohereEmbeddingType::Ubinary => {
                    validates_vectors(&self.ubinary, inputs, packed_dimensions)
                }
                CohereEmbeddingType::Base64 => self.base64.as_ref().is_some_and(|vectors| {
                    if vectors.len() != inputs {
                        return false;
                    }
                    let mut expected_width = None;
                    for vector in vectors {
                        let Some(width) = decoded_non_empty_base64_len(vector, None) else {
                            return false;
                        };
                        if let Some(first) = expected_width {
                            if width != first {
                                return false;
                            }
                        } else {
                            expected_width = Some(width);
                        }
                    }
                    expected_width.is_some()
                }),
            };
            if !valid {
                return Err(Error::protocol_violation(
                    "Cohere embedding vectors do not match the requested inputs or representation",
                ));
            }
        }
        Ok(())
    }
}

fn decoded_non_empty_base64_len(value: &str, max_bytes: Option<usize>) -> Option<usize> {
    if value.is_empty() {
        return None;
    }
    let mut reader = DecoderReader::new(value.as_bytes(), &STANDARD);
    let mut buffer = [0_u8; 4096];
    let mut decoded_len = 0_usize;
    loop {
        let count = reader.read(&mut buffer).ok()?;
        if count == 0 {
            break;
        }
        decoded_len = decoded_len.checked_add(count)?;
        if max_bytes.is_some_and(|max| decoded_len > max) {
            return None;
        }
    }
    (decoded_len > 0).then_some(decoded_len)
}

fn validates_vectors<T>(
    vectors: &Option<Vec<Vec<T>>>,
    inputs: usize,
    dimensions: Option<usize>,
) -> bool {
    vectors.as_ref().is_some_and(|vectors| {
        let width = dimensions.or_else(|| vectors.first().map(Vec::len));
        vectors.len() == inputs
            && width != Some(0)
            && vectors.iter().all(|vector| Some(vector.len()) == width)
    })
}

fn embedding_usage(meta: &serde_json::Value) -> Usage {
    let get_tokens = |key| {
        meta.get("billed_units")
            .and_then(|units| units.get(key))
            .and_then(serde_json::Value::as_u64)
    };
    let text = get_tokens("input_tokens");
    let image = get_tokens("image_tokens");
    let input = match (text, image) {
        (Some(text), Some(image)) => text.checked_add(image),
        _ => text.or(image),
    };
    let mut usage = Usage::default().with_input_tokens(usage_value(input));
    if let Some(image) = image {
        usage
            .provider
            .insert("image_tokens".to_string(), image.into());
    }
    usage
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
    captured_status_error(CapturedResponse::from_response(response))
}

pub(super) fn captured_status_error(response: CapturedResponse) -> Error {
    let headers = response.headers();
    let kind = match response.status().as_u16() {
        401 => ErrorKind::Authentication,
        403 => ErrorKind::Authorization,
        408 | 504 => ErrorKind::Timeout,
        429 => ErrorKind::RateLimited,
        500 | 502 | 503 | 529 => ErrorKind::Unavailable,
        _ => ErrorKind::Provider,
    };
    let mut diagnostics = response.diagnostics();
    if let Some(request_id) = diagnostic_header(headers, "x-request-id")
        .filter(|request_id| !request_id.as_str().is_empty())
    {
        diagnostics = diagnostics.with_request_id(request_id);
    }
    response.into_error(kind, "Cohere rejected the provider request", diagnostics)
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

    #[test]
    fn base64_embeddings_reject_invalid_payloads_and_accept_valid_base64() {
        let invalid = CohereEmbeddingVectors {
            base64: Some(vec!["!".to_owned()]),
            ..Default::default()
        };
        assert_eq!(
            invalid
                .validate(&[CohereEmbeddingType::Base64], 1, None)
                .unwrap_err()
                .kind(),
            ErrorKind::ProtocolViolation
        );

        let bad_padding = CohereEmbeddingVectors {
            base64: Some(vec!["AB==".to_owned()]),
            ..Default::default()
        };
        assert_eq!(
            bad_padding
                .validate(&[CohereEmbeddingType::Base64], 1, None)
                .unwrap_err()
                .kind(),
            ErrorKind::ProtocolViolation
        );

        let unequal_width = CohereEmbeddingVectors {
            base64: Some(vec!["AAAA".to_owned(), "AA==".to_owned()]),
            ..Default::default()
        };
        assert_eq!(
            unequal_width
                .validate(&[CohereEmbeddingType::Base64], 2, None)
                .unwrap_err()
                .kind(),
            ErrorKind::ProtocolViolation
        );

        let valid = CohereEmbeddingVectors {
            base64: Some(vec!["AAAA".to_owned(), "AQID".to_owned()]),
            ..Default::default()
        };
        assert!(
            valid
                .validate(&[CohereEmbeddingType::Base64], 2, None)
                .is_ok()
        );
    }

    #[test]
    fn canonical_base64_rejects_trailing_bits_on_image_and_embedding_paths() {
        for invalid_b64 in ["AB==", "AAB=", "AA", "===="] {
            let url = format!("data:image/png;base64,{invalid_b64}");
            assert!(
                image_data_length(&url).is_none(),
                "image path must reject {invalid_b64}"
            );
            let input = [CohereEmbeddingInput::new([CohereEmbeddingPart::ImageUrl(
                url,
            )])];
            assert_eq!(
                encode_multimodal_inputs(&input)
                    .err()
                    .expect("expected invalid base64 error")
                    .kind(),
                ErrorKind::InvalidInput
            );

            let vectors = CohereEmbeddingVectors {
                base64: Some(vec![invalid_b64.to_owned()]),
                ..Default::default()
            };
            assert_eq!(
                vectors
                    .validate(&[CohereEmbeddingType::Base64], 1, None)
                    .unwrap_err()
                    .kind(),
                ErrorKind::ProtocolViolation
            );
        }

        assert_eq!(image_data_length("data:image/png;base64,AQID"), Some(3));
        assert_eq!(decoded_non_empty_base64_len("AQID", Some(3)), Some(3));
        assert_eq!(decoded_non_empty_base64_len("AQID", Some(2)), None);
    }
}
