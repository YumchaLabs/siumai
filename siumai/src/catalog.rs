//! Provider-neutral remote model catalog and non-billable connection probing facade.
//!
//! All calls are explicit and opt-in; provider construction and Registry lookup
//! remain synchronous and network-free.
//!
//! ```no_run
//! # async fn example(catalog: &dyn siumai::RemoteModelCatalog) -> Result<(), siumai::Error> {
//! use std::time::Duration;
//!
//! let probe = siumai::probe_connection(catalog)
//!     .timeout(Duration::from_secs(10))
//!     .without_retry()
//!     .await?;
//! println!("provider={} sample={:?}", probe.provider_id, probe.sample_model_id);
//!
//! let models = siumai::list_models(catalog)
//!     .timeout(Duration::from_secs(15))
//!     .await?;
//! println!("discovered {} models", models.len());
//! # Ok(())
//! # }
//! ```

use std::future::{Future, IntoFuture};
use std::pin::Pin;
use std::time::{Duration, Instant};

use siumai_core::{
    CallOptions, Cancellation, ConnectionProbe, Error, ModelListLimits, ModelListPage,
    ModelListRequest, RemoteModelCatalog, RemoteModelInfo, list_all_models,
    probe_catalog_connection,
};

struct CatalogCallOptions {
    options: Result<CallOptions, Error>,
}

impl Default for CatalogCallOptions {
    fn default() -> Self {
        Self {
            options: Ok(CallOptions::default()),
        }
    }
}

impl CatalogCallOptions {
    fn update(mut self, apply: impl FnOnce(CallOptions) -> Result<CallOptions, Error>) -> Self {
        self.options = self.options.and_then(apply);
        self
    }

    fn resolve(self) -> Result<CallOptions, Error> {
        let options = self.options?;
        if options.has_provider_options() {
            return Err(Error::invalid_input(
                "model catalog operations do not accept model provider options",
            ));
        }
        let options = options.resolve_deadline().map_err(Error::from)?;
        ensure_active(&options)?;
        Ok(options)
    }
}

fn ensure_active(options: &CallOptions) -> Result<(), Error> {
    if options.cancellation().is_cancelled() {
        return Err(Error::cancelled("remote model catalog call cancelled"));
    }
    crate::call::check_deadline(options)
}

fn attach_provider_context(provider_id: &siumai_core::ProviderId, error: Error) -> Error {
    if error.context().provider.is_some() {
        return error;
    }
    let mut context = error.context().clone();
    context.provider = Some(provider_id.clone());
    error.with_context(context)
}

macro_rules! impl_catalog_call_options {
    ($name:ident) => {
        impl<'a, C> $name<'a, C>
        where
            C: RemoteModelCatalog + ?Sized,
        {
            /// Replace the underlying [`CallOptions`] for this catalog operation.
            pub fn with_options(mut self, options: CallOptions) -> Self {
                self.options = CatalogCallOptions {
                    options: Ok(options),
                };
                self
            }

            /// Replace the underlying [`CallOptions`]. See [`Self::with_options`].
            pub fn call_options(self, options: CallOptions) -> Self {
                self.with_options(options)
            }

            /// Set a relative timeout anchored when this call executes.
            pub fn timeout(mut self, duration: Duration) -> Self {
                self.options = self
                    .options
                    .update(|options| options.with_timeout(duration).map_err(Error::from));
                self
            }

            /// Set an absolute deadline for this call.
            pub fn deadline(mut self, deadline: Instant) -> Self {
                self.options = self
                    .options
                    .update(|options| Ok(options.with_deadline(deadline)));
                self
            }

            /// Attach a cancellation token to this call.
            pub fn cancellation(mut self, cancellation: Cancellation) -> Self {
                self.options = self
                    .options
                    .update(|options| Ok(options.with_cancellation(cancellation)));
                self
            }

            /// Disable automatic transport retries for this call (useful for fast UI connection tests).
            pub fn without_retry(mut self) -> Self {
                self.options = self.options.update(|options| Ok(options.without_retry()));
                self
            }
        }
    };
}

/// Start a bounded multi-page model listing call against any [`RemoteModelCatalog`].
///
/// Accepts `&provider`, `&Siumai<P>`, `&Arc<dyn RemoteModelCatalog>`, or `&dyn RemoteModelCatalog`.
pub fn list_models<'a, C>(catalog: &'a C) -> ListModelsCall<'a, C>
where
    C: RemoteModelCatalog + ?Sized,
{
    ListModelsCall {
        catalog,
        limits: ModelListLimits::default(),
        options: CatalogCallOptions::default(),
    }
}

/// Start a single-page model listing call against any [`RemoteModelCatalog`].
///
/// Use this for explicit manual cursor pagination or small previews.
pub fn list_models_page<'a, C>(catalog: &'a C) -> ListModelsPageCall<'a, C>
where
    C: RemoteModelCatalog + ?Sized,
{
    ListModelsPageCall {
        catalog,
        request: ModelListRequest::new(),
        options: CatalogCallOptions::default(),
    }
}

/// Start a non-billable connectivity probe against any [`RemoteModelCatalog`].
///
/// Requests a single-model catalog page (`limit = 1`) through the provider's configured
/// transport, credentials, TLS/proxy settings, and endpoint policy. Single-page providers
/// (such as OpenAI and OpenAI-compatible gateways) fetch the catalog endpoint and truncate
/// locally; unauthenticated or public catalog endpoints prove endpoint reachability rather
/// than inference credential validity. Never sends a billable generation call.
pub fn probe_connection<'a, C>(catalog: &'a C) -> ProbeConnectionCall<'a, C>
where
    C: RemoteModelCatalog + ?Sized,
{
    ProbeConnectionCall {
        catalog,
        options: CatalogCallOptions::default(),
    }
}

/// Bounded multi-page remote model listing call. Await directly or call [`Self::send`].
#[must_use = "catalog calls must be awaited or sent"]
pub struct ListModelsCall<'a, C: RemoteModelCatalog + ?Sized> {
    catalog: &'a C,
    limits: ModelListLimits,
    options: CatalogCallOptions,
}

impl<'a, C> std::fmt::Debug for ListModelsCall<'a, C>
where
    C: RemoteModelCatalog + ?Sized,
{
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ListModelsCall")
            .field("provider_id", self.catalog.provider_id())
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl<'a, C> ListModelsCall<'a, C>
where
    C: RemoteModelCatalog + ?Sized,
{
    /// Replace all pagination bounds at once.
    pub fn limits(mut self, limits: ModelListLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Cap the maximum number of pages fetched.
    pub fn max_pages(mut self, max_pages: usize) -> Self {
        self.limits = self.limits.with_max_pages(max_pages);
        self
    }

    /// Cap the maximum total number of models collected.
    pub fn max_models(mut self, max_models: usize) -> Self {
        self.limits = self.limits.with_max_models(max_models);
        self
    }

    /// Forward an advisory per-page limit (`1..=1000`) to paginated providers.
    ///
    /// Leave unset (`None`, the default) when collecting from single-page providers
    /// (such as OpenAI and OpenAI-compatible gateways): single-page providers apply
    /// `limit` locally without emitting a continuation cursor, so setting `page_size`
    /// smaller than the catalog size causes full collection to fail closed with
    /// [`siumai_core::ErrorKind::ResponseLimit`].
    pub fn page_size(mut self, page_size: u32) -> Self {
        self.limits = self.limits.with_page_size(page_size);
        self
    }

    /// Execute the bounded multi-page model listing call.
    pub async fn send(self) -> Result<Vec<RemoteModelInfo>, Error> {
        let options = self
            .options
            .resolve()
            .map_err(|error| attach_provider_context(self.catalog.provider_id(), error))?;
        list_all_models(self.catalog, options, self.limits).await
    }
}

impl_catalog_call_options!(ListModelsCall);

impl<'a, C> IntoFuture for ListModelsCall<'a, C>
where
    C: RemoteModelCatalog + ?Sized,
{
    type Output = Result<Vec<RemoteModelInfo>, Error>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send + 'a>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.send())
    }
}

/// Single-page remote model listing call. Await directly or call [`Self::send`].
#[must_use = "catalog calls must be awaited or sent"]
pub struct ListModelsPageCall<'a, C: RemoteModelCatalog + ?Sized> {
    catalog: &'a C,
    request: ModelListRequest,
    options: CatalogCallOptions,
}

impl<'a, C> std::fmt::Debug for ListModelsPageCall<'a, C>
where
    C: RemoteModelCatalog + ?Sized,
{
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ListModelsPageCall")
            .field("provider_id", self.catalog.provider_id())
            .field("request", &self.request)
            .finish_non_exhaustive()
    }
}

impl<'a, C> ListModelsPageCall<'a, C>
where
    C: RemoteModelCatalog + ?Sized,
{
    /// Replace the full page request.
    pub fn request(mut self, request: ModelListRequest) -> Self {
        self.request = request;
        self
    }

    /// Set the advisory per-page limit (`1..=1000`).
    pub fn limit(mut self, limit: u32) -> Self {
        self.request = self.request.with_limit(limit);
        self
    }

    /// Continue pagination from an opaque cursor returned by a previous page.
    pub fn cursor(mut self, cursor: impl Into<String>) -> Self {
        self.request = self.request.with_cursor(cursor);
        self
    }

    /// Execute this single-page model listing call.
    pub async fn send(self) -> Result<ModelListPage, Error> {
        let with_provider =
            |error: Error| attach_provider_context(self.catalog.provider_id(), error);
        self.request.validate().map_err(with_provider)?;
        let options = self.options.resolve().map_err(with_provider)?;
        let page = self
            .catalog
            .list_models_page(self.request, options.clone())
            .await
            .map_err(with_provider)?;
        ensure_active(&options).map_err(with_provider)?;
        page.validate().map_err(with_provider)?;
        Ok(page)
    }
}

impl_catalog_call_options!(ListModelsPageCall);

impl<'a, C> IntoFuture for ListModelsPageCall<'a, C>
where
    C: RemoteModelCatalog + ?Sized,
{
    type Output = Result<ModelListPage, Error>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send + 'a>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.send())
    }
}

/// Non-billable connectivity probe call. Await directly or call [`Self::send`].
#[must_use = "probe calls must be awaited or sent"]
pub struct ProbeConnectionCall<'a, C: RemoteModelCatalog + ?Sized> {
    catalog: &'a C,
    options: CatalogCallOptions,
}

impl<'a, C> std::fmt::Debug for ProbeConnectionCall<'a, C>
where
    C: RemoteModelCatalog + ?Sized,
{
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ProbeConnectionCall")
            .field("provider_id", self.catalog.provider_id())
            .finish_non_exhaustive()
    }
}

impl<'a, C> ProbeConnectionCall<'a, C>
where
    C: RemoteModelCatalog + ?Sized,
{
    /// Execute this non-billable connectivity probe.
    pub async fn send(self) -> Result<ConnectionProbe, Error> {
        let options = self
            .options
            .resolve()
            .map_err(|error| attach_provider_context(self.catalog.provider_id(), error))?;
        probe_catalog_connection(self.catalog, options).await
    }
}

impl_catalog_call_options!(ProbeConnectionCall);

impl<'a, C> IntoFuture for ProbeConnectionCall<'a, C>
where
    C: RemoteModelCatalog + ?Sized,
{
    type Output = Result<ConnectionProbe, Error>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send + 'a>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.send())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use siumai_core::testing::MockModelCatalog;
    use siumai_core::{ErrorKind, ModelId, ProviderId};

    use super::*;
    use crate::Siumai;

    #[tokio::test]
    async fn facade_catalog_calls_accept_concrete_hub_arc_and_trait_objects() {
        let mock = MockModelCatalog::new()
            .with_provider_id(ProviderId::new("openai").unwrap())
            .with_page(
                ModelListPage::new(vec![RemoteModelInfo::new(
                    ModelId::new("gpt-6.3-astra").unwrap(),
                )])
                .with_next_cursor("p2"),
            )
            .with_page(ModelListPage::new(vec![RemoteModelInfo::new(
                ModelId::new("gpt-6.2-sol").unwrap(),
            )]));
        let hub = Siumai::from_provider(mock);

        let all = list_models(&hub)
            .timeout(Duration::from_secs(5))
            .without_retry()
            .await
            .expect("list_models over &Siumai<P>");
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].id.as_str(), "gpt-6.3-astra");
        assert_eq!(all[1].id.as_str(), "gpt-6.2-sol");

        let probe_mock = MockModelCatalog::new()
            .with_provider_id(ProviderId::new("anthropic").unwrap())
            .with_page(
                ModelListPage::new(vec![RemoteModelInfo::new(
                    ModelId::new("claude-sonnet-4-6").unwrap(),
                )])
                .with_has_more(true),
            );
        let catalog: Arc<dyn RemoteModelCatalog> = Siumai::from_provider(probe_mock).into_catalog();

        let probe = probe_connection(&catalog)
            .timeout(Duration::from_secs(5))
            .without_retry()
            .await
            .expect("probe_connection over &Arc<dyn RemoteModelCatalog>");
        assert_eq!(probe.provider_id.as_str(), "anthropic");
        assert_eq!(
            probe.sample_model_id.as_ref().map(ModelId::as_str),
            Some("claude-sonnet-4-6")
        );
        assert!(probe.has_more);

        let err = probe_connection(catalog.as_ref())
            .timeout(Duration::ZERO)
            .await
            .expect_err("zero timeout must fail cleanly");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }
}
