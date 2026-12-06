//! Run-local discovery of deferred tool bindings.

use std::collections::BTreeSet;
use std::fmt;
use std::future::ready;
use std::sync::{Arc, Mutex, PoisonError};

use serde::Deserialize;
use serde_json::{Value, json};
use siumai_core::{Error, ToolOutcome, ToolSpec};

use super::{
    ApprovalPolicy, EffectCertainty, ToolArgumentError, ToolBinding, ToolEffect,
    ToolExecutionError, ToolSetBuildError, ToolSetBuilder,
};
use crate::{IntoTool, PrepareStepFn, PrepareStepResult};

const MAX_DEFERRED_TOOLS: usize = 512;
const MAX_ACTIVE_DEFERRED: usize = 64;
const MAX_SEARCH_LIMIT: usize = 20;
const MAX_QUERY_CHARS: usize = 256;
const MAX_KEYWORDS: usize = 32;
const MAX_TAG_BYTES: usize = 128;
const MAX_DESCRIPTION_INDEX_BYTES: usize = 4096;
const MAX_DESCRIPTION_PREVIEW_BYTES: usize = 256;

/// A local tool advertised to the model after discovery. Keywords and category
/// supplement the tool's name and description during lexical matching.
#[derive(Clone)]
pub struct DeferredTool {
    binding: Result<ToolBinding, Arc<Error>>,
    keywords: Vec<String>,
    category: Option<String>,
}

impl DeferredTool {
    /// Defer a tool. Binding errors surface when building an agent or starting a call.
    pub fn new(tool: impl IntoTool) -> Self {
        Self {
            binding: tool.into_tool().map_err(Arc::new),
            keywords: Vec::new(),
            category: None,
        }
    }

    /// Replace the search keywords. Indexes up to 32 entries of 128 UTF-8 bytes each.
    pub fn with_keywords<I, S>(mut self, keywords: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.keywords = keywords
            .into_iter()
            .take(MAX_KEYWORDS)
            .map(|keyword| prefix(&keyword.into(), MAX_TAG_BYTES).to_owned())
            .collect();
        self
    }

    /// Add a category label. Retains up to 128 UTF-8 bytes for search and previews.
    pub fn with_category(mut self, category: impl Into<String>) -> Self {
        let category = category.into();
        let category = prefix(category.trim(), MAX_TAG_BYTES);
        self.category = (!category.is_empty()).then(|| category.to_owned());
        self
    }
}

impl<T: IntoTool> From<T> for DeferredTool {
    fn from(tool: T) -> Self {
        Self::new(tool)
    }
}

impl fmt::Debug for DeferredTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeferredTool")
            .field("keyword_count", &self.keywords.len())
            .field("has_category", &self.category.is_some())
            .finish_non_exhaustive()
    }
}

/// A reusable catalog of deferred tool definitions. Each call starts with fresh
/// activation state. Pass the set to a builder's `deferred_tools` method.
#[derive(Clone, Default)]
pub struct DeferredToolSet(Arc<Vec<DeferredTool>>);

impl fmt::Debug for DeferredToolSet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeferredToolSet")
            .field("tool_count", &self.0.len())
            .finish_non_exhaustive()
    }
}

impl DeferredToolSet {
    /// Collect tool definitions for later registration. Registration validates the
    /// bindings, the 512-tool limit, and any name collisions in the final catalog.
    pub fn from_tools<I, T>(tools: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: Into<DeferredTool>,
    {
        let mut set = Self::default();
        set.extend(tools);
        set
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn extend<I, T>(&mut self, tools: I)
    where
        I: IntoIterator<Item = T>,
        T: Into<DeferredTool>,
    {
        let remaining = MAX_DEFERRED_TOOLS + 1 - self.0.len();
        Arc::make_mut(&mut self.0).extend(tools.into_iter().take(remaining).map(Into::into));
    }
}

impl IntoIterator for DeferredToolSet {
    type Item = DeferredTool;
    type IntoIter = std::vec::IntoIter<DeferredTool>;

    fn into_iter(self) -> Self::IntoIter {
        Arc::unwrap_or_clone(self.0).into_iter()
    }
}

/// Configuration for the built-in deferred tool search.
///
/// Discovery activates matches for subsequent steps. An `activated` match
/// still needs to pass any `prepare_step` restrictions and the tool's own
/// validation and approval policy before it can run.
#[derive(Clone)]
pub struct ToolSearchOptions {
    /// Name advertised to the model. Defaults to `search_tools`.
    pub tool_name: String,
    /// Result limit used when the query omits `limit`. Defaults to five and must be in `1..=20`.
    pub default_limit: usize,
    /// Cumulative activation cap per run. Defaults to 16 and must be in `1..=64`.
    pub max_active_deferred: usize,
}

impl Default for ToolSearchOptions {
    fn default() -> Self {
        Self {
            tool_name: "search_tools".to_owned(),
            default_limit: 5,
            max_active_deferred: 16,
        }
    }
}

impl fmt::Debug for ToolSearchOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ToolSearchOptions")
            .field("default_limit", &self.default_limit)
            .field("max_active_deferred", &self.max_active_deferred)
            .finish_non_exhaustive()
    }
}

impl ToolSearchOptions {
    fn search_spec(&self) -> Result<ToolSpec, Error> {
        if !(1..=MAX_SEARCH_LIMIT).contains(&self.default_limit) {
            return Err(Error::invalid_input(
                "tool search default_limit must be in 1..=20",
            ));
        }
        if !(1..=MAX_ACTIVE_DEFERRED).contains(&self.max_active_deferred) {
            return Err(Error::invalid_input(
                "tool search max_active_deferred must be in 1..=64",
            ));
        }
        ToolSpec::new(
            self.tool_name.clone(),
            Some(
                "Find tools by name or capability. Activated tools can be called on later steps."
                    .to_owned(),
            ),
            json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "maxLength": MAX_QUERY_CHARS,
                        "description": "Search terms, or use an empty string or * to browse.",
                    },
                    "limit": { "type": "integer", "minimum": 1, "maximum": MAX_SEARCH_LIMIT },
                },
                "required": ["query"],
                "additionalProperties": false,
            }),
        )
        .map_err(|error| Error::invalid_input("invalid tool search name").with_source(error))
    }
}

#[derive(Clone, Default)]
pub(crate) struct ToolSearchConfig {
    pub(crate) tools: DeferredToolSet,
    pub(crate) options: Option<ToolSearchOptions>,
}

impl ToolSearchConfig {
    pub(crate) fn prepare<'a>(
        &self,
        eager_names: impl IntoIterator<Item = &'a str>,
    ) -> Result<Option<PreparedToolSearch<'_>>, Error> {
        if self.tools.is_empty() && self.options.is_none() {
            return Ok(None);
        }
        let options = self.options.clone().unwrap_or_default();
        let spec = options.search_spec()?;
        if self.tools.is_empty() {
            return Ok(None);
        }
        if self.tools.0.len() > MAX_DEFERRED_TOOLS {
            return Err(Error::invalid_input(
                "tool search supports at most 512 deferred tools",
            ));
        }

        let mut eager = eager_names
            .into_iter()
            .map(str::to_owned)
            .collect::<BTreeSet<_>>();
        if !eager.insert(spec.name().to_owned()) {
            return Err(duplicate_name(spec.name()));
        }
        let mut names = BTreeSet::new();
        let mut bindings = Vec::with_capacity(self.tools.0.len());
        for tool in self.tools.0.iter() {
            let binding = tool.binding.as_ref().map_err(|error| {
                Error::new(error.kind(), "invalid deferred tool binding")
                    .with_source(Arc::clone(error))
            })?;
            if eager.contains(binding.name()) || !names.insert(binding.name()) {
                return Err(duplicate_name(binding.name()));
            }
            bindings.push((tool, binding));
        }
        Ok(Some(PreparedToolSearch {
            options,
            eager,
            spec,
            bindings,
        }))
    }
}

fn duplicate_name(name: &str) -> Error {
    catalog_error(ToolSetBuildError::DuplicateName {
        name: name.to_owned(),
    })
}

fn catalog_error(error: ToolSetBuildError) -> Error {
    Error::invalid_input("duplicate tool name in tool search catalog").with_source(error)
}

pub(crate) struct PreparedToolSearch<'a> {
    options: ToolSearchOptions,
    eager: BTreeSet<String>,
    spec: ToolSpec,
    bindings: Vec<(&'a DeferredTool, &'a ToolBinding)>,
}

impl PreparedToolSearch<'_> {
    pub(crate) fn install(
        self,
        tools: &mut ToolSetBuilder,
        user_hook: Option<PrepareStepFn>,
    ) -> Result<PrepareStepFn, Error> {
        let mut catalog = Vec::with_capacity(self.bindings.len());
        for (deferred, binding) in self.bindings {
            catalog.push(SearchEntry::new(deferred, binding.spec()));
            tools.insert(binding.clone()).map_err(catalog_error)?;
        }

        let activated = Arc::new(Mutex::new(BTreeSet::new()));
        let search_activated = Arc::clone(&activated);
        let options = self.options;
        let search = ToolBinding::from_fn(
            self.spec,
            "tool-search-v1",
            |arguments| parse_query(arguments).map(|_| ()),
            move |request| {
                let outcome = parse_query(request.arguments())
                    .map(|query| ToolOutcome::Success {
                        value: search(&catalog, &search_activated, &options, query),
                    })
                    .map_err(|error| {
                        ToolExecutionError::executor_failed(
                            request.name(),
                            error.message(),
                            false,
                            EffectCertainty::NotDispatched,
                        )
                    });
                ready(outcome)
            },
        )
        .map_err(|error| Error::configuration("invalid tool search binding").with_source(error))?
        .with_effect(ToolEffect::ReadOnly)
        .with_approval_policy(ApprovalPolicy::NotRequired);
        tools.insert(search).map_err(catalog_error)?;

        let eager = self.eager;
        Ok(Arc::new(move |context| {
            let mut overrides = user_hook
                .as_ref()
                .map_or_else(PrepareStepResult::new, |hook| hook(context));
            let activated = activated.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(names) = &mut overrides.active_tools {
                names.retain(|name| eager.contains(name) || activated.contains(name));
            } else {
                overrides.active_tools =
                    Some(eager.iter().chain(activated.iter()).cloned().collect());
            }
            overrides
        }))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchQuery<'a> {
    query: &'a str,
    limit: Option<usize>,
}

fn parse_query(arguments: &Value) -> Result<SearchQuery<'_>, ToolArgumentError> {
    let query = SearchQuery::deserialize(arguments).map_err(|_| {
        ToolArgumentError::new("tool search requires a string query and an optional integer limit")
    })?;
    if query.query.chars().take(MAX_QUERY_CHARS + 1).count() > MAX_QUERY_CHARS {
        return Err(ToolArgumentError::new(
            "tool search query must be at most 256 characters",
        ));
    }
    if arguments.get("limit").is_some_and(Value::is_null)
        || query
            .limit
            .is_some_and(|limit| !(1..=MAX_SEARCH_LIMIT).contains(&limit))
    {
        return Err(ToolArgumentError::new(
            "tool search limit must be in 1..=20",
        ));
    }
    Ok(query)
}

struct SearchEntry {
    name: String,
    description: Option<String>,
    category: Option<String>,
    name_tokens: BTreeSet<String>,
    tag_tokens: BTreeSet<String>,
    description_tokens: BTreeSet<String>,
}

impl SearchEntry {
    fn new(deferred: &DeferredTool, spec: &ToolSpec) -> Self {
        let description = spec.description();
        Self {
            name: spec.name().to_owned(),
            description: description
                .map(|text| prefix(text, MAX_DESCRIPTION_PREVIEW_BYTES).to_owned()),
            category: deferred.category.clone(),
            name_tokens: tokens(spec.name()).collect(),
            tag_tokens: deferred
                .keywords
                .iter()
                .chain(deferred.category.iter())
                .flat_map(|tag| tokens(tag))
                .collect(),
            description_tokens: tokens(prefix(
                description.unwrap_or_default(),
                MAX_DESCRIPTION_INDEX_BYTES,
            ))
            .collect(),
        }
    }

    fn score(&self, terms: &BTreeSet<String>) -> usize {
        terms
            .iter()
            .map(|term| {
                if self.name_tokens.contains(term) {
                    4
                } else if self.tag_tokens.contains(term) {
                    2
                } else {
                    usize::from(self.description_tokens.contains(term))
                }
            })
            .sum()
    }
}

fn tokens(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|character: char| !character.is_alphanumeric())
        .filter(|term| !term.is_empty())
        .map(str::to_lowercase)
}

fn prefix(text: &str, maximum_bytes: usize) -> &str {
    &text[..text.floor_char_boundary(maximum_bytes)]
}

fn search(
    catalog: &[SearchEntry],
    activated: &Mutex<BTreeSet<String>>,
    options: &ToolSearchOptions,
    query: SearchQuery<'_>,
) -> Value {
    let text = query.query.trim();
    let browse = text.is_empty() || text == "*";
    let terms = tokens(text).collect::<BTreeSet<_>>();
    let mut ranked = catalog
        .iter()
        .filter_map(|entry| {
            let exact = entry.name.eq_ignore_ascii_case(text);
            let score = entry.score(&terms);
            (browse || exact || score > 0).then_some(((exact, score), entry))
        })
        .collect::<Vec<_>>();
    ranked.sort_unstable_by(|(left_score, left), (right_score, right)| {
        right_score
            .cmp(left_score)
            .then_with(|| left.name.cmp(&right.name))
    });

    let mut activated = activated.lock().unwrap_or_else(PoisonError::into_inner);
    let matches = ranked
        .into_iter()
        .take(query.limit.unwrap_or(options.default_limit))
        .map(|(_, entry)| {
            if activated.len() < options.max_active_deferred {
                activated.insert(entry.name.clone());
            }
            json!({
                "name": entry.name,
                "description": entry.description,
                "category": entry.category,
                "activated": activated.contains(&entry.name),
            })
        })
        .collect::<Vec<_>>();
    json!({
        "matches": matches,
        "total_deferred": catalog.len(),
        "active_deferred": activated.len(),
    })
}
