//! Provider-neutral remote model catalog and non-billable connection probing.
//!
//! Provider construction and Registry lookup remain synchronous and network-free.
//! Calling [`RemoteModelCatalog::list_models_page`], [`list_all_models`], or
//! [`probe_catalog_connection`] performs explicit remote I/O using the provider's
//! configured authentication, transport limits, and endpoint policy.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Error, ErrorKind};
use crate::options::CallOptions;
use crate::provider::{ModelId, Provider, ProviderId};

/// Default upper bound on pages collected by [`list_all_models`].
pub const DEFAULT_MODEL_LIST_MAX_PAGES: usize = 32;
/// Default upper bound on total models collected by [`list_all_models`].
pub const DEFAULT_MODEL_LIST_MAX_MODELS: usize = 4_096;
/// Maximum allowed opaque cursor byte length in [`ModelListRequest`].
pub const DEFAULT_MODEL_LIST_MAX_CURSOR_BYTES: usize = 4_096;
/// Maximum allowed per-page `limit` in [`ModelListRequest`].
pub const MAX_MODEL_LIST_PAGE_LIMIT: u32 = 1_000;

/// Request parameters for fetching one page from a provider's remote model catalog.
///
/// Debug formatting omits the raw opaque pagination cursor value.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelListRequest {
    /// Advisory per-page upper bound (`1..=1000`).
    ///
    /// Providers with native pagination forward this parameter to the server.
    /// Single-page providers honor it locally by returning at most `limit` models
    /// without fabricating a continuation cursor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<u32>,
    /// Opaque continuation cursor returned by a previous [`ModelListPage`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor: Option<String>,
}

impl ModelListRequest {
    /// Construct an unbounded first-page model list request.
    pub const fn new() -> Self {
        Self {
            limit: None,
            cursor: None,
        }
    }

    /// Set the advisory per-page model count limit (`1..=1000`).
    pub const fn with_limit(mut self, limit: u32) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Set the opaque continuation cursor from a previous page.
    pub fn with_cursor(mut self, cursor: impl Into<String>) -> Self {
        self.cursor = Some(cursor.into());
        self
    }

    /// Validate request parameters before transport dispatch.
    pub fn validate(&self) -> Result<(), Error> {
        if let Some(limit) = self.limit
            && (limit == 0 || limit > MAX_MODEL_LIST_PAGE_LIMIT)
        {
            return Err(Error::invalid_input(
                "model list limit must be between 1 and 1000",
            ));
        }
        if let Some(cursor) = &self.cursor {
            validate_cursor(cursor, ErrorKind::InvalidInput)?;
        }
        Ok(())
    }
}

impl fmt::Debug for ModelListRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ModelListRequest")
            .field("limit", &self.limit)
            .field("cursor_present", &self.cursor.is_some())
            .field("cursor_bytes", &self.cursor.as_ref().map_or(0, String::len))
            .finish_non_exhaustive()
    }
}

/// One model entry returned by a provider's remote model catalog.
///
/// For model-addressed providers, `id` is normalized for direct reuse with the same
/// provider's model constructors (for example, Gemini strips its wire `"models/"` prefix
/// and preserves the raw wire name in [`Self::provider`]). On deployment-scoped platforms
/// such as Azure OpenAI, catalog identifiers reflect the platform's model inventory and
/// do not replace caller-configured deployment names.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RemoteModelInfo {
    /// Provider-reported model identifier (normalized where the wire format adds a resource prefix).
    pub id: ModelId,
    /// Optional human-readable display name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    /// Optional owner or publisher label reported by the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owned_by: Option<String>,
    /// Optional creation or release timestamp as Unix seconds (UTC).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<i64>,
    /// Provider-specific metadata retained alongside portable fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider: BTreeMap<String, Value>,
}

impl RemoteModelInfo {
    /// Construct a remote model entry with its callable model ID.
    pub fn new(id: ModelId) -> Self {
        Self {
            id,
            display_name: None,
            owned_by: None,
            created_at: None,
            provider: BTreeMap::new(),
        }
    }

    /// Attach a human-readable display name.
    pub fn with_display_name(mut self, display_name: impl Into<String>) -> Self {
        self.display_name = Some(display_name.into());
        self
    }

    /// Attach an owner or publisher label.
    pub fn with_owned_by(mut self, owned_by: impl Into<String>) -> Self {
        self.owned_by = Some(owned_by.into());
        self
    }

    /// Attach a UTC Unix timestamp in seconds.
    pub const fn with_created_at(mut self, created_at: i64) -> Self {
        self.created_at = Some(created_at);
        self
    }

    /// Insert one provider-specific metadata key-value entry.
    pub fn with_provider_value(mut self, key: impl Into<String>, value: Value) -> Self {
        self.provider.insert(key.into(), value);
        self
    }
}

impl fmt::Debug for RemoteModelInfo {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let provider_keys: Vec<&str> = self.provider.keys().map(String::as_str).collect();
        formatter
            .debug_struct("RemoteModelInfo")
            .field("id", &self.id)
            .field("display_name_present", &self.display_name.is_some())
            .field("owned_by", &self.owned_by)
            .field("created_at", &self.created_at)
            .field("provider_keys", &provider_keys)
            .finish_non_exhaustive()
    }
}

/// One page of models returned by [`RemoteModelCatalog::list_models_page`].
///
/// Debug formatting omits the raw opaque continuation cursor value.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelListPage {
    /// Models returned in this page.
    pub models: Vec<RemoteModelInfo>,
    /// Opaque continuation cursor for fetching the next page, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
    /// Whether additional models exist beyond this page.
    #[serde(default)]
    pub has_more: bool,
}

impl ModelListPage {
    /// Construct a single completed page with no continuation cursor.
    pub const fn new(models: Vec<RemoteModelInfo>) -> Self {
        Self {
            models,
            next_cursor: None,
            has_more: false,
        }
    }

    /// Attach a continuation cursor and mark [`Self::has_more`] as `true`.
    pub fn with_next_cursor(mut self, cursor: impl Into<String>) -> Self {
        self.next_cursor = Some(cursor.into());
        self.has_more = true;
        self
    }

    /// Explicitly set whether more models exist beyond this page.
    pub const fn with_has_more(mut self, has_more: bool) -> Self {
        self.has_more = has_more;
        self
    }

    /// Validate that page pagination markers are internally consistent and well-formed.
    ///
    /// A present [`Self::next_cursor`] requires [`Self::has_more`] to be `true` and must
    /// satisfy the cursor syntax and byte-length bounds.
    pub fn validate(&self) -> Result<(), Error> {
        if let Some(cursor) = self.next_cursor.as_deref() {
            if !self.has_more {
                return Err(Error::protocol_violation(
                    "model list page carried a continuation cursor with has_more=false",
                ));
            }
            validate_cursor(cursor, ErrorKind::ProtocolViolation)?;
        }
        Ok(())
    }
}

impl fmt::Debug for ModelListPage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ModelListPage")
            .field("model_count", &self.models.len())
            .field("has_more", &self.has_more)
            .field("has_next_cursor", &self.next_cursor.is_some())
            .finish_non_exhaustive()
    }
}

/// Hard pagination bounds enforced by [`list_all_models`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelListLimits {
    max_pages: usize,
    max_models: usize,
    page_size: Option<u32>,
}

impl ModelListLimits {
    /// Maximum number of pages allowed in one collection run.
    pub const fn max_pages(&self) -> usize {
        self.max_pages
    }

    /// Maximum total number of models allowed in one collection run.
    pub const fn max_models(&self) -> usize {
        self.max_models
    }

    /// Optional per-page limit requested on each page fetch.
    pub const fn page_size(&self) -> Option<u32> {
        self.page_size
    }

    /// Override the maximum number of pages to fetch (must be at least 1).
    pub const fn with_max_pages(mut self, max_pages: usize) -> Self {
        self.max_pages = max_pages;
        self
    }

    /// Override the maximum total number of models to collect (must be at least 1).
    pub const fn with_max_models(mut self, max_models: usize) -> Self {
        self.max_models = max_models;
        self
    }

    /// Request a specific per-page size on each page fetch (`1..=1000`).
    ///
    /// Leave unset (`None`) when collecting from single-page providers so they
    /// return their full catalog without local truncation.
    pub const fn with_page_size(mut self, page_size: u32) -> Self {
        self.page_size = Some(page_size);
        self
    }

    /// Validate configured pagination limits before network execution.
    pub fn validate(&self) -> Result<(), Error> {
        if self.max_pages == 0 {
            return Err(Error::invalid_input(
                "model list max_pages must be at least 1",
            ));
        }
        if self.max_models == 0 {
            return Err(Error::invalid_input(
                "model list max_models must be at least 1",
            ));
        }
        if let Some(page_size) = self.page_size
            && (page_size == 0 || page_size > MAX_MODEL_LIST_PAGE_LIMIT)
        {
            return Err(Error::invalid_input(
                "model list page_size must be between 1 and 1000",
            ));
        }
        Ok(())
    }
}

impl Default for ModelListLimits {
    fn default() -> Self {
        Self {
            max_pages: DEFAULT_MODEL_LIST_MAX_PAGES,
            max_models: DEFAULT_MODEL_LIST_MAX_MODELS,
            page_size: None,
        }
    }
}

/// Result of a non-billable remote catalog connection probe.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConnectionProbe {
    /// Configured provider identity that answered the probe.
    pub provider_id: ProviderId,
    /// Monotonic round-trip latency of the probe request.
    pub latency: Duration,
    /// First model ID observed in the probe page, if the catalog is non-empty.
    pub sample_model_id: Option<ModelId>,
    /// Number of models returned in the probe page.
    pub observed_model_count: usize,
    /// Whether the provider reported additional models beyond the probe page.
    pub has_more: bool,
}

/// A configured provider that exposes a remote model catalog over its transport.
///
/// Implementations must remain explicit and never perform hidden network I/O
/// during provider construction or Registry lookup.
#[async_trait]
pub trait RemoteModelCatalog: Provider {
    /// Fetch one page of models from the provider's remote model catalog.
    async fn list_models_page(
        &self,
        request: ModelListRequest,
        options: CallOptions,
    ) -> Result<ModelListPage, Error>;
}

impl Provider for Arc<dyn RemoteModelCatalog> {
    fn provider_id(&self) -> &ProviderId {
        self.as_ref().provider_id()
    }
}

#[async_trait]
impl RemoteModelCatalog for Arc<dyn RemoteModelCatalog> {
    async fn list_models_page(
        &self,
        request: ModelListRequest,
        options: CallOptions,
    ) -> Result<ModelListPage, Error> {
        self.as_ref().list_models_page(request, options).await
    }
}

/// Collect all available models across pages within strict page, count, cursor,
/// cancellation, and deadline bounds.
pub async fn list_all_models<C>(
    catalog: &C,
    options: CallOptions,
    limits: ModelListLimits,
) -> Result<Vec<RemoteModelInfo>, Error>
where
    C: RemoteModelCatalog + ?Sized,
{
    let with_provider = |error: Error| attach_provider_context(catalog.provider_id(), error);
    limits.validate().map_err(with_provider)?;
    if options.has_provider_options() {
        return Err(with_provider(Error::invalid_input(
            "model catalog operations do not accept model provider options",
        )));
    }
    let options = options
        .resolve_deadline()
        .map_err(Error::from)
        .map_err(with_provider)?;
    let mut models = Vec::new();
    let mut cursor: Option<String> = None;
    let mut seen_cursors = BTreeSet::new();

    for page_index in 0..limits.max_pages {
        ensure_active(&options).map_err(with_provider)?;
        let mut request = ModelListRequest::new();
        if let Some(page_size) = limits.page_size {
            request = request.with_limit(page_size);
        }
        if let Some(next) = cursor.take() {
            request = request.with_cursor(next);
        }
        let page = catalog
            .list_models_page(request, options.clone())
            .await
            .map_err(with_provider)?;
        ensure_active(&options).map_err(with_provider)?;
        page.validate().map_err(with_provider)?;
        let new_total = models.len().saturating_add(page.models.len());
        if new_total > limits.max_models {
            return Err(with_provider(Error::new(
                ErrorKind::ResponseLimit,
                "remote model catalog exceeded the maximum model count",
            )));
        }
        models.extend(page.models);

        match page.next_cursor {
            Some(next) => {
                if !seen_cursors.insert(next.clone()) {
                    return Err(with_provider(Error::protocol_violation(
                        "provider model listing repeated a pagination cursor",
                    )));
                }
                if page_index + 1 >= limits.max_pages {
                    return Err(with_provider(Error::new(
                        ErrorKind::ResponseLimit,
                        "remote model catalog exceeded the maximum page count",
                    )));
                }
                cursor = Some(next);
            }
            None if page.has_more => {
                return Err(with_provider(Error::new(
                    ErrorKind::ResponseLimit,
                    "provider model listing reported more models without a continuation cursor",
                )));
            }
            None => return Ok(models),
        }
    }

    Err(with_provider(Error::new(
        ErrorKind::ResponseLimit,
        "remote model catalog exceeded the maximum page count",
    )))
}

/// Perform a non-billable connectivity probe by requesting a single-model catalog
/// page (`limit = 1`).
///
/// This never issues a billable text or media generation call. Note that single-page
/// providers (such as OpenAI and OpenAI-compatible gateways) fetch the catalog endpoint
/// and truncate locally to one item, and unauthenticated or public catalog endpoints
/// prove endpoint reachability rather than inference credential validity. Providers or
/// third-party proxies that do not expose a model listing endpoint return their typed
/// error (such as [`ErrorKind::Unsupported`] or an HTTP status accessible via
/// [`Error::status`] for HTTP 404).
pub async fn probe_catalog_connection<C>(
    catalog: &C,
    options: CallOptions,
) -> Result<ConnectionProbe, Error>
where
    C: RemoteModelCatalog + ?Sized,
{
    let with_provider = |error: Error| attach_provider_context(catalog.provider_id(), error);
    if options.has_provider_options() {
        return Err(with_provider(Error::invalid_input(
            "model catalog operations do not accept model provider options",
        )));
    }
    let options = options
        .resolve_deadline()
        .map_err(Error::from)
        .map_err(with_provider)?;
    ensure_active(&options).map_err(with_provider)?;
    let started = Instant::now();
    let page = catalog
        .list_models_page(ModelListRequest::new().with_limit(1), options.clone())
        .await
        .map_err(with_provider)?;
    ensure_active(&options).map_err(with_provider)?;
    page.validate().map_err(with_provider)?;
    Ok(ConnectionProbe {
        provider_id: catalog.provider_id().clone(),
        latency: started.elapsed(),
        sample_model_id: page.models.first().map(|model| model.id.clone()),
        observed_model_count: page.models.len(),
        has_more: page.has_more,
    })
}

fn attach_provider_context(provider_id: &ProviderId, error: Error) -> Error {
    if error.context().provider.is_some() {
        return error;
    }
    let mut context = error.context().clone();
    context.provider = Some(provider_id.clone());
    error.with_context(context)
}

fn validate_cursor(cursor: &str, kind: ErrorKind) -> Result<(), Error> {
    if cursor.trim().is_empty() {
        return Err(Error::new(kind, "model list cursor must not be empty"));
    }
    if cursor.len() > DEFAULT_MODEL_LIST_MAX_CURSOR_BYTES {
        return Err(Error::new(
            kind,
            "model list cursor exceeded the maximum allowed byte length",
        ));
    }
    if cursor.chars().any(char::is_control) {
        return Err(Error::new(
            kind,
            "model list cursor must not contain control characters",
        ));
    }
    Ok(())
}

fn ensure_active(options: &CallOptions) -> Result<(), Error> {
    if options.cancellation().is_cancelled() {
        return Err(Error::cancelled(
            "remote model catalog call cancelled before dispatch",
        ));
    }
    if options
        .deadline()
        .is_some_and(|deadline| Instant::now() >= deadline)
    {
        return Err(Error::new(
            ErrorKind::Timeout,
            "remote model catalog call deadline elapsed before dispatch",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::Cancellation;
    use crate::testing::MockModelCatalog;

    #[test]
    fn request_and_page_debug_redact_opaque_cursors() {
        let secret_cursor = "secret-cursor-token-xyz";
        let request = ModelListRequest::new()
            .with_limit(10)
            .with_cursor(secret_cursor);
        let req_debug = format!("{request:?}");
        assert!(!req_debug.contains(secret_cursor));
        assert!(req_debug.contains("cursor_present: true"));

        let page = ModelListPage::new(vec![
            RemoteModelInfo::new(ModelId::new("gpt-6.3-astra").unwrap())
                .with_display_name("SECRET_DISPLAY_NAME")
                .with_provider_value("secret_field", Value::String("SECRET_META".into())),
        ])
        .with_next_cursor(secret_cursor);
        let page_debug = format!("{page:?}");
        assert!(!page_debug.contains(secret_cursor));
        let info_debug = format!("{:?}", page.models[0]);
        assert!(!info_debug.contains("SECRET_DISPLAY_NAME"));
        assert!(!info_debug.contains("SECRET_META"));
        assert!(info_debug.contains("secret_field"));
    }

    #[test]
    fn request_validation_rejects_zero_oversized_and_control_cursors() {
        assert_eq!(
            ModelListRequest::new()
                .with_limit(0)
                .validate()
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            ModelListRequest::new()
                .with_limit(MAX_MODEL_LIST_PAGE_LIMIT + 1)
                .validate()
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            ModelListRequest::new()
                .with_cursor("   ")
                .validate()
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            ModelListRequest::new()
                .with_cursor("abc\ndef")
                .validate()
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            ModelListRequest::new()
                .with_cursor("a".repeat(DEFAULT_MODEL_LIST_MAX_CURSOR_BYTES + 1))
                .validate()
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    #[tokio::test]
    async fn list_all_models_collects_multiple_pages_and_guards_loops_and_limits() {
        let catalog = MockModelCatalog::new()
            .with_page(
                ModelListPage::new(vec![RemoteModelInfo::new(ModelId::new("model-a").unwrap())])
                    .with_next_cursor("page-2"),
            )
            .with_page(ModelListPage::new(vec![RemoteModelInfo::new(
                ModelId::new("model-b").unwrap(),
            )]));

        let all = list_all_models(&catalog, CallOptions::default(), ModelListLimits::default())
            .await
            .expect("two pages should collect cleanly");
        let ids: Vec<&str> = all.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, vec!["model-a", "model-b"]);
        assert_eq!(catalog.call_count(), 2);

        // Repeated cursor must fail closed instead of looping.
        let looping = MockModelCatalog::new()
            .with_page(
                ModelListPage::new(vec![RemoteModelInfo::new(ModelId::new("m1").unwrap())])
                    .with_next_cursor("dup"),
            )
            .with_page(
                ModelListPage::new(vec![RemoteModelInfo::new(ModelId::new("m2").unwrap())])
                    .with_next_cursor("dup"),
            );
        let err = list_all_models(&looping, CallOptions::default(), ModelListLimits::default())
            .await
            .expect_err("repeated cursor must fail");
        assert_eq!(err.kind(), ErrorKind::ProtocolViolation);

        // Max models bound must fail closed.
        let capped = MockModelCatalog::new().with_page(ModelListPage::new(vec![
            RemoteModelInfo::new(ModelId::new("m1").unwrap()),
            RemoteModelInfo::new(ModelId::new("m2").unwrap()),
        ]));
        let err = list_all_models(
            &capped,
            CallOptions::default(),
            ModelListLimits::default().with_max_models(1),
        )
        .await
        .expect_err("exceeding max_models must fail");
        assert_eq!(err.kind(), ErrorKind::ResponseLimit);

        // Max pages bound must fail closed when server still has a cursor.
        let too_many_pages = MockModelCatalog::new().with_page(
            ModelListPage::new(vec![RemoteModelInfo::new(ModelId::new("m1").unwrap())])
                .with_next_cursor("page-2"),
        );
        let err = list_all_models(
            &too_many_pages,
            CallOptions::default(),
            ModelListLimits::default().with_max_pages(1),
        )
        .await
        .expect_err("exceeding max_pages must fail");
        assert_eq!(err.kind(), ErrorKind::ResponseLimit);

        // has_more without cursor must fail closed.
        let truncated = MockModelCatalog::new().with_page(
            ModelListPage::new(vec![RemoteModelInfo::new(ModelId::new("m1").unwrap())])
                .with_has_more(true),
        );
        let err = list_all_models(
            &truncated,
            CallOptions::default(),
            ModelListLimits::default(),
        )
        .await
        .expect_err("has_more without cursor must fail");
        assert_eq!(err.kind(), ErrorKind::ResponseLimit);
    }

    #[tokio::test]
    async fn probe_catalog_connection_requests_limit_one_and_honors_cancellation() {
        let catalog: Arc<dyn RemoteModelCatalog> = Arc::new(
            MockModelCatalog::new()
                .with_provider_id(ProviderId::new("openai").unwrap())
                .with_page(
                    ModelListPage::new(vec![RemoteModelInfo::new(
                        ModelId::new("gpt-6.3-astra").unwrap(),
                    )])
                    .with_has_more(true),
                ),
        );

        let probe = probe_catalog_connection(&catalog, CallOptions::default())
            .await
            .expect("probe should succeed");
        assert_eq!(probe.provider_id.as_str(), "openai");
        assert_eq!(
            probe.sample_model_id.as_ref().map(ModelId::as_str),
            Some("gpt-6.3-astra")
        );
        assert_eq!(probe.observed_model_count, 1);
        assert!(probe.has_more);

        let cancel = Cancellation::new();
        cancel.cancel();
        let err =
            probe_catalog_connection(&catalog, CallOptions::default().with_cancellation(cancel))
                .await
                .expect_err("cancelled probe must fail before dispatch");
        assert_eq!(err.kind(), ErrorKind::Cancelled);
        assert_eq!(
            err.context().provider.as_ref().map(ProviderId::as_str),
            Some("openai")
        );
    }

    #[tokio::test]
    async fn page_validation_provider_options_cancellation_and_arc_disambiguation() {
        use crate::model::{Model, ModelDescriptor, ModelFamily};
        use crate::options::TypedProviderOptions;

        // Downstream generic code with T: Model + Provider on Arc<T> stays unambiguous.
        #[allow(dead_code)]
        fn resolve_model_provider<T: Model + Provider>(value: &Arc<T>) -> &ProviderId {
            value.provider_id()
        }

        // Contradictory ModelListPage (next_cursor with has_more=false) fails validation.
        let contradictory =
            ModelListPage::new(vec![RemoteModelInfo::new(ModelId::new("m1").unwrap())])
                .with_next_cursor("p2")
                .with_has_more(false);
        assert_eq!(
            contradictory.validate().unwrap_err().kind(),
            ErrorKind::ProtocolViolation
        );
        let from_json: ModelListPage = serde_json::from_value(serde_json::json!({
            "models": [{ "id": "m1" }],
            "next_cursor": "p2",
            "has_more": false
        }))
        .unwrap();
        assert_eq!(
            from_json.validate().unwrap_err().kind(),
            ErrorKind::ProtocolViolation
        );

        let bad_catalog = MockModelCatalog::new()
            .with_provider_id(ProviderId::new("contradictory").unwrap())
            .with_page(contradictory);
        let err = probe_catalog_connection(&bad_catalog, CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ProtocolViolation);
        assert_eq!(
            err.context().provider.as_ref().map(ProviderId::as_str),
            Some("contradictory")
        );

        // Model-scoped provider options are rejected before dispatch.
        #[derive(Serialize)]
        struct DummyOption {
            flag: bool,
        }
        impl TypedProviderOptions for DummyOption {
            const NAMESPACE: &'static str = "dummy";
            const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
        }
        struct DummyModel(ModelDescriptor);
        impl Model for DummyModel {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.0
            }
        }
        let dummy = DummyModel(ModelDescriptor::new(
            ProviderId::new("dummy").unwrap(),
            ModelId::new("m1").unwrap(),
            ModelFamily::Language,
        ));
        let opts = CallOptions::default()
            .with_provider_options_for(&dummy, &DummyOption { flag: true })
            .unwrap();
        let mock = MockModelCatalog::new().with_provider_id(ProviderId::new("dummy").unwrap());
        let err = list_all_models(&mock, opts.clone(), ModelListLimits::default())
            .await
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert_eq!(
            err.context().provider.as_ref().map(ProviderId::as_str),
            Some("dummy")
        );
        assert_eq!(mock.call_count(), 0);

        // Cancellation that fires while the final page is executing still fails closed.
        struct CancellingCatalog {
            provider_id: ProviderId,
            cancel: Cancellation,
        }
        impl Provider for CancellingCatalog {
            fn provider_id(&self) -> &ProviderId {
                &self.provider_id
            }
        }
        #[async_trait]
        impl RemoteModelCatalog for CancellingCatalog {
            async fn list_models_page(
                &self,
                _request: ModelListRequest,
                _options: CallOptions,
            ) -> Result<ModelListPage, Error> {
                self.cancel.cancel();
                Ok(ModelListPage::new(vec![RemoteModelInfo::new(
                    ModelId::new("m1").unwrap(),
                )]))
            }
        }
        let cancel = Cancellation::new();
        let cancelling = CancellingCatalog {
            provider_id: ProviderId::new("cancelling").unwrap(),
            cancel: cancel.clone(),
        };
        let err = list_all_models(
            &cancelling,
            CallOptions::default().with_cancellation(cancel),
            ModelListLimits::default(),
        )
        .await
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Cancelled);
        assert_eq!(
            err.context().provider.as_ref().map(ProviderId::as_str),
            Some("cancelling")
        );
    }
}
