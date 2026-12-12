use serde::{Deserialize, Serialize};
use serde_json::Number;
use siumai_core::ProviderOptionError;

use super::validation::{MAX_ID_CHARS, rejected, validate_text};

const MAX_FILTER_DEPTH: usize = 16;
const MAX_FILTER_NODES: usize = 256;

/// File-search tool filter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum OpenAiFileSearchFilter {
    Eq {
        key: String,
        value: OpenAiFileSearchFilterScalar,
    },
    Ne {
        key: String,
        value: OpenAiFileSearchFilterScalar,
    },
    Gt {
        key: String,
        value: OpenAiFileSearchFilterScalar,
    },
    Gte {
        key: String,
        value: OpenAiFileSearchFilterScalar,
    },
    Lt {
        key: String,
        value: OpenAiFileSearchFilterScalar,
    },
    Lte {
        key: String,
        value: OpenAiFileSearchFilterScalar,
    },
    In {
        key: String,
        value: OpenAiFileSearchFilterList,
    },
    Nin {
        key: String,
        value: OpenAiFileSearchFilterList,
    },
    And {
        filters: Vec<Self>,
    },
    Or {
        filters: Vec<Self>,
    },
}

/// Scalar accepted by a file-search comparison filter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OpenAiFileSearchFilterScalar {
    String(String),
    Number(Number),
    Boolean(bool),
}

/// Homogeneous values accepted by an `in` or `nin` file-search filter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OpenAiFileSearchFilterList {
    Strings(Vec<String>),
    Numbers(Vec<Number>),
}

/// File-search ranking options.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OpenAiFileSearchRankingOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ranker: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_threshold: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hybrid_search: Option<OpenAiFileSearchHybridSearch>,
}

/// Hybrid ranking weights for file search.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OpenAiFileSearchHybridSearch {
    pub embedding_weight: f64,
    pub text_weight: f64,
}

/// File-search hosted tool controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenAiFileSearchTool {
    pub vector_store_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_num_results: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ranking_options: Option<OpenAiFileSearchRankingOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filters: Option<OpenAiFileSearchFilter>,
}

impl OpenAiFileSearchTool {
    pub fn new(vector_store_ids: Vec<String>) -> Self {
        Self {
            vector_store_ids,
            max_num_results: None,
            ranking_options: None,
            filters: None,
        }
    }

    pub(super) fn validate(&self) -> Result<(), ProviderOptionError> {
        if self.vector_store_ids.is_empty() {
            return Err(rejected(
                "tools.vector_store_ids",
                "file search requires at least one vector store id",
            ));
        }
        for id in &self.vector_store_ids {
            validate_text("tools.vector_store_ids", id, MAX_ID_CHARS)?;
        }
        if self
            .max_num_results
            .is_some_and(|value| !(1..=50).contains(&value))
        {
            return Err(rejected(
                "tools.max_num_results",
                "file-search max_num_results must be between 1 and 50",
            ));
        }
        if let Some(ranking) = &self.ranking_options {
            if ranking
                .score_threshold
                .is_some_and(|value| !(0.0..=1.0).contains(&value))
            {
                return Err(rejected(
                    "tools.ranking_options.score_threshold",
                    "file-search score_threshold must be between 0 and 1",
                ));
            }
            if let Some(ranker) = &ranking.ranker {
                validate_text("tools.ranking_options.ranker", ranker, 256)?;
            }
            if let Some(hybrid) = ranking.hybrid_search
                && (!hybrid.embedding_weight.is_finite()
                    || !hybrid.text_weight.is_finite()
                    || hybrid.embedding_weight < 0.0
                    || hybrid.text_weight < 0.0
                    || (hybrid.embedding_weight == 0.0 && hybrid.text_weight == 0.0))
            {
                return Err(rejected(
                    "tools.ranking_options.hybrid_search",
                    "hybrid search weights must be finite, non-negative, and not both zero",
                ));
            }
        }
        if let Some(filter) = &self.filters {
            validate_file_filter(filter, 0, &mut 0)?;
        }
        Ok(())
    }
}

fn validate_file_filter(
    filter: &OpenAiFileSearchFilter,
    depth: usize,
    nodes: &mut usize,
) -> Result<(), ProviderOptionError> {
    *nodes = nodes.saturating_add(1);
    if *nodes > MAX_FILTER_NODES || depth > MAX_FILTER_DEPTH {
        return Err(rejected(
            "tools.filters",
            "file-search filters are too deep or large",
        ));
    }
    match filter {
        OpenAiFileSearchFilter::Eq { key, value }
        | OpenAiFileSearchFilter::Ne { key, value }
        | OpenAiFileSearchFilter::Gt { key, value }
        | OpenAiFileSearchFilter::Gte { key, value }
        | OpenAiFileSearchFilter::Lt { key, value }
        | OpenAiFileSearchFilter::Lte { key, value } => {
            validate_text("tools.filters.key", key, 256)?;
            match value {
                OpenAiFileSearchFilterScalar::String(value) => {
                    validate_text("tools.filters.value", value, 1024)?;
                }
                OpenAiFileSearchFilterScalar::Number(_)
                | OpenAiFileSearchFilterScalar::Boolean(_) => {}
            }
        }
        OpenAiFileSearchFilter::In { key, value } | OpenAiFileSearchFilter::Nin { key, value } => {
            validate_text("tools.filters.key", key, 256)?;
            match value {
                OpenAiFileSearchFilterList::Strings(values) => {
                    if values.is_empty() {
                        return Err(rejected(
                            "tools.filters.value",
                            "filter value list cannot be empty",
                        ));
                    }
                    for item in values {
                        validate_text("tools.filters.value", item, 1024)?;
                    }
                }
                OpenAiFileSearchFilterList::Numbers(values) if values.is_empty() => {
                    return Err(rejected(
                        "tools.filters.value",
                        "filter value list cannot be empty",
                    ));
                }
                OpenAiFileSearchFilterList::Numbers(_) => {}
            }
        }
        OpenAiFileSearchFilter::And { filters } | OpenAiFileSearchFilter::Or { filters } => {
            if filters.is_empty() {
                return Err(rejected(
                    "tools.filters",
                    "compound filters cannot be empty",
                ));
            }
            for child in filters {
                validate_file_filter(child, depth + 1, nodes)?;
            }
        }
    }
    Ok(())
}
