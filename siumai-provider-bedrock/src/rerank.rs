use std::collections::BTreeSet;
use std::fmt;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use siumai_core::{
    CallOptions, Error, ErrorKind, Model, ModelDescriptor, ModelFamily, ModelOperation,
    ProviderOptionBindingRequirement, ProviderOptionError, RerankLimits, RerankModel,
    RerankRequest, RerankResponse, RerankResult, TypedProviderOptions,
};
use siumai_transport::{EndpointConfig, ProviderTransport, ReplaySafety, RequestTarget};

use crate::http;
use crate::options::{normalized_key, rejected, typed_options, validate_additional_fields};
use crate::{BEDROCK_PROVIDER_ID, BEDROCK_RERANK_API_MODE_ID};

const MAX_CANDIDATES: usize = 1_000;
const MAX_RERANK_PAGES: usize = 32;
const MAX_TEXT_CHARS: usize = 32_000;

/// Bedrock Agent Runtime options for one Rerank request.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct BedrockRerankOptions {
    /// Model-specific inference options placed inside `modelConfiguration`.
    #[serde(skip_serializing_if = "Map::is_empty")]
    pub additional_model_request_fields: Map<String, Value>,
    /// Continuation token for [`BedrockRerankModel::rerank_page`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_token: Option<String>,
}

impl fmt::Debug for BedrockRerankOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BedrockRerankOptions")
            .finish_non_exhaustive()
    }
}

impl TypedProviderOptions for BedrockRerankOptions {
    const NAMESPACE: &'static str = BEDROCK_PROVIDER_ID;
    const MODEL_FAMILY: ModelFamily = ModelFamily::Rerank;
    const API_MODE: Option<&'static str> = Some(BEDROCK_RERANK_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self
            .next_token
            .as_deref()
            .is_some_and(|token| !valid_next_token(token))
        {
            return Err(rejected(
                "next_token",
                "expected 1 to 2048 non-whitespace characters",
            ));
        }
        let fields = &self.additional_model_request_fields;
        for key in fields.keys() {
            if !within_char_limit(key, 100) {
                return Err(rejected(
                    "additional_model_request_fields",
                    "expected keys of 1 to 100 characters",
                ));
            }
            if matches!(
                normalized_key(key).as_str(),
                "modelarn"
                    | "queries"
                    | "sources"
                    | "nexttoken"
                    | "rerankingconfiguration"
                    | "bedrockrerankingconfiguration"
                    | "modelconfiguration"
                    | "numberofresults"
            ) {
                return Err(ProviderOptionError::ProtectedField {
                    path: "additional_model_request_fields".to_owned(),
                });
            }
        }
        validate_additional_fields(fields)
    }

    fn binding_requirement(&self) -> ProviderOptionBindingRequirement {
        if self.additional_model_request_fields.is_empty() && self.next_token.is_none() {
            ProviderOptionBindingRequirement::Reusable
        } else {
            ProviderOptionBindingRequirement::ConfiguredInstance
        }
    }
}

/// One page of ranked candidates from Bedrock Agent Runtime.
pub struct BedrockRerankPage {
    pub response: RerankResponse,
    next_token: Option<String>,
}

impl BedrockRerankPage {
    /// Continuation token to pass with the same request to the same model.
    pub fn next_token(&self) -> Option<&str> {
        self.next_token.as_deref()
    }
}

impl fmt::Debug for BedrockRerankPage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BedrockRerankPage")
            .field("result_count", &self.response.results.len())
            .field("has_next_page", &self.next_token.is_some())
            .finish_non_exhaustive()
    }
}

/// Native text reranking through the Bedrock Agent Runtime `Rerank` operation.
#[derive(Debug, Clone)]
pub struct BedrockRerankModel {
    transport: ProviderTransport,
    descriptor: ModelDescriptor,
    model_arn: String,
    call_timeout: Duration,
}

impl BedrockRerankModel {
    pub(crate) fn new(
        transport: ProviderTransport,
        descriptor: ModelDescriptor,
        model_arn: String,
        call_timeout: Duration,
    ) -> Self {
        Self {
            transport,
            descriptor,
            model_arn,
            call_timeout,
        }
    }

    /// Endpoint selected for Rerank on this handle.
    pub fn endpoint(&self) -> &EndpointConfig {
        self.transport.endpoint()
    }

    /// Request one page. Bind [`BedrockRerankOptions`] with
    /// [`CallOptions::with_provider_options_for`] to supply a continuation token.
    pub async fn rerank_page(
        &self,
        request: RerankRequest,
        options: CallOptions,
    ) -> Result<BedrockRerankPage, Error> {
        self.rerank_page_with_options(request, options)
            .await
            .map_err(|error| http::with_context(error, self, ModelOperation::Rerank))
    }

    async fn rerank_page_with_options(
        &self,
        request: RerankRequest,
        options: CallOptions,
    ) -> Result<BedrockRerankPage, Error> {
        let options = options.resolve_deadline().map_err(Error::from)?;
        self.validate_request(&request)?;
        let native = typed_options(&options, self)?;
        let page = self.execute_page(&request, options, &native).await?;
        if native.next_token.is_none() && page.next_token.is_none() {
            page.response.validate(&request)?;
        }
        Ok(page)
    }

    fn validate_request(&self, request: &RerankRequest) -> Result<(), Error> {
        self.limits().validate(request)?;
        if !within_char_limit(request.query(), MAX_TEXT_CHARS)
            || request
                .candidates()
                .iter()
                .any(|candidate| !within_char_limit(candidate.text(), MAX_TEXT_CHARS))
        {
            return Err(Error::invalid_input(
                "Bedrock Rerank query and sources accept at most 32000 characters each",
            ));
        }
        Ok(())
    }

    async fn execute_page(
        &self,
        request: &RerankRequest,
        options: CallOptions,
        native: &BedrockRerankOptions,
    ) -> Result<BedrockRerankPage, Error> {
        let count = request.top_n().unwrap_or(request.candidates().len());
        let body = RequestWire {
            next_token: native.next_token.as_deref(),
            queries: [QueryWire {
                r#type: "TEXT",
                text_query: TextWire {
                    text: request.query(),
                },
            }],
            reranking_configuration: ConfigurationWire {
                r#type: "BEDROCK_RERANKING_MODEL",
                bedrock_reranking_configuration: BedrockConfigurationWire {
                    model_configuration: ModelConfigurationWire {
                        model_arn: &self.model_arn,
                        additional_model_request_fields: &native.additional_model_request_fields,
                    },
                    number_of_results: count,
                },
            },
            sources: request
                .candidates()
                .iter()
                .map(|candidate| SourceWire {
                    r#type: "INLINE",
                    inline_document_source: DocumentWire {
                        r#type: "TEXT",
                        text_document: TextWire {
                            text: candidate.text(),
                        },
                    },
                })
                .collect(),
        };
        http::json_len(&body, self.transport.limits().max_request_bytes).map_err(|source| {
            Error::invalid_input("Bedrock Rerank body exceeds the transport request size limit")
                .with_source(source)
        })?;
        let plan = http::json_plan(
            RequestTarget::new("rerank"),
            "application/json",
            &body,
            ReplaySafety::SemanticallyIdempotent,
        )?;
        let (status, headers, bytes) = self.transport.execute(plan, options).await?.into_parts();
        if !status.is_success() {
            return Err(http::response_error(status, &headers, &bytes));
        }
        let wire: ResponseWire = http::decode_json(&bytes)?;
        if wire
            .next_token
            .as_deref()
            .is_some_and(|token| !valid_next_token(token))
        {
            return Err(Error::protocol_violation(
                "Bedrock Rerank returned an invalid continuation token",
            ));
        }
        if wire.results.len() > count {
            return Err(Error::protocol_violation(
                "Bedrock Rerank returned more results than requested",
            ));
        }
        let mut indices = BTreeSet::new();
        let results = wire
            .results
            .into_iter()
            .map(|result| {
                let candidate = request.candidates().get(result.index).ok_or_else(|| {
                    Error::protocol_violation("Bedrock Rerank result index is out of range")
                })?;
                if !indices.insert(result.index) {
                    return Err(Error::protocol_violation(
                        "Bedrock Rerank returned a duplicate result index",
                    ));
                }
                RerankResult::new(
                    result.index,
                    result.relevance_score,
                    candidate.id().map(str::to_owned),
                )
            })
            .collect::<Result<_, _>>()?;
        let response = RerankResponse {
            results,
            metadata: http::metadata(self, &headers),
            usage: Default::default(),
            warnings: Vec::new(),
            provider: Default::default(),
        };
        Ok(BedrockRerankPage {
            response,
            next_token: wire.next_token,
        })
    }

    async fn rerank_all_pages(
        &self,
        request: &RerankRequest,
        options: CallOptions,
    ) -> Result<RerankResponse, Error> {
        let mut options = options.resolve_deadline().map_err(Error::from)?;
        if let Some(default_deadline) = Instant::now().checked_add(self.call_timeout) {
            let deadline = options
                .deadline()
                .map_or(default_deadline, |deadline| deadline.min(default_deadline));
            options = options.with_deadline(deadline);
        }
        self.validate_request(request)?;
        let mut native: BedrockRerankOptions = typed_options(&options, self)?;
        if native.next_token.is_some() {
            return Err(Error::invalid_input(
                "Bedrock Rerank continuation tokens require rerank_page",
            ));
        }

        let expected = request.top_n().unwrap_or(request.candidates().len());
        let BedrockRerankPage {
            mut response,
            mut next_token,
        } = self.execute_page(request, options.clone(), &native).await?;
        let mut indices: BTreeSet<_> = response.results.iter().map(RerankResult::index).collect();
        let mut tokens = BTreeSet::new();
        for page_count in 1..=MAX_RERANK_PAGES {
            let Some(token) = next_token else { break };
            if !tokens.insert(token.clone()) {
                return Err(Error::protocol_violation(
                    "Bedrock Rerank repeated a continuation token",
                ));
            }
            if response.results.len() >= expected {
                break;
            }
            if page_count == MAX_RERANK_PAGES {
                return Err(Error::new(
                    ErrorKind::ResponseLimit,
                    "Bedrock Rerank exceeded the page limit",
                ));
            }
            native.next_token = Some(token);
            let page = self.execute_page(request, options.clone(), &native).await?;
            for result in page.response.results {
                if !indices.insert(result.index()) {
                    return Err(Error::protocol_violation(
                        "Bedrock Rerank returned a duplicate result index across pages",
                    ));
                }
                response.results.push(result);
            }
            next_token = page.next_token;
        }
        response.validate(request)?;
        Ok(response)
    }
}

impl Model for BedrockRerankModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl RerankModel for BedrockRerankModel {
    fn limits(&self) -> RerankLimits {
        RerankLimits {
            max_candidates: Some(MAX_CANDIDATES),
        }
    }

    async fn rerank(
        &self,
        request: RerankRequest,
        options: CallOptions,
    ) -> Result<RerankResponse, Error> {
        self.rerank_all_pages(&request, options)
            .await
            .map_err(|error| http::with_context(error, self, ModelOperation::Rerank))
    }
}

fn within_char_limit(value: &str, maximum: usize) -> bool {
    !value.is_empty() && value.chars().take(maximum + 1).count() <= maximum
}

fn valid_next_token(value: &str) -> bool {
    within_char_limit(value, 2_048)
        && !value
            .chars()
            .any(|character| character.is_whitespace() || character.is_control())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct RequestWire<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    next_token: Option<&'a str>,
    queries: [QueryWire<'a>; 1],
    reranking_configuration: ConfigurationWire<'a>,
    sources: Vec<SourceWire<'a>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct QueryWire<'a> {
    r#type: &'static str,
    text_query: TextWire<'a>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ConfigurationWire<'a> {
    r#type: &'static str,
    bedrock_reranking_configuration: BedrockConfigurationWire<'a>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BedrockConfigurationWire<'a> {
    model_configuration: ModelConfigurationWire<'a>,
    number_of_results: usize,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelConfigurationWire<'a> {
    model_arn: &'a str,
    #[serde(skip_serializing_if = "Map::is_empty")]
    additional_model_request_fields: &'a Map<String, Value>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SourceWire<'a> {
    r#type: &'static str,
    inline_document_source: DocumentWire<'a>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DocumentWire<'a> {
    r#type: &'static str,
    text_document: TextWire<'a>,
}

#[derive(Serialize)]
struct TextWire<'a> {
    text: &'a str,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ResponseWire {
    results: Vec<ResultWire>,
    next_token: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ResultWire {
    index: usize,
    relevance_score: f64,
}
