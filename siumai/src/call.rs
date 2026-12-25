use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use siumai_core::{
    CallOptions, CallOptionsError, Cancellation, Error, ErrorKind, MAX_PROVIDER_OPTION_ENTRIES,
    MAX_PROVIDER_OPTION_TOTAL_BYTES, Model, ProviderOptionBindingRequirement, ProviderOptionError,
    ProviderOptionPatch, ProviderOptions, TypedProviderOptions,
};

pub(crate) struct CallState<'a, M: ?Sized, R> {
    model: &'a M,
    request: R,
    base_options: CallOptions,
    provider_patches: Vec<ProviderOptionPatch>,
}

impl<'a, M, R> CallState<'a, M, R>
where
    M: Model + ?Sized,
{
    pub(crate) fn new(model: &'a M, request: R) -> Self {
        Self::with_base_options(model, request, CallOptions::default())
    }

    pub(crate) fn with_base_options(model: &'a M, request: R, base_options: CallOptions) -> Self {
        Self {
            model,
            request,
            base_options,
            provider_patches: Vec::new(),
        }
    }

    pub(crate) fn request(&self) -> &R {
        &self.request
    }

    pub(crate) fn model(&self) -> &M {
        self.model
    }

    pub(crate) fn base_options(&self) -> &CallOptions {
        &self.base_options
    }

    pub(crate) fn with_options(
        mut self,
        options: CallOptions,
    ) -> Result<Self, ProviderOptionError> {
        let mut candidate = options.clone();
        candidate.append_provider_options(self.provider_patches.iter().cloned())?;
        candidate.provider_options_for(self.model)?;
        self.base_options = options;
        Ok(self)
    }

    pub(crate) fn with_provider_options<T>(mut self, value: &T) -> Result<Self, ProviderOptionError>
    where
        T: TypedProviderOptions,
    {
        let patch = ProviderOptionPatch::typed_for_model(self.model, value)?;
        let mut candidate = self.base_options.clone();
        candidate.append_provider_options(
            self.provider_patches
                .iter()
                .cloned()
                .chain(std::iter::once(patch.clone())),
        )?;
        candidate.provider_options_for(self.model)?;
        self.provider_patches.push(patch);
        Ok(self)
    }

    pub(crate) fn resolve_deadline(&self) -> Result<CallOptions, CallOptionsError> {
        self.base_options.clone().resolve_deadline()
    }

    pub(crate) fn validate_provider_options(
        &self,
        options: &mut CallOptions,
    ) -> Result<(), ProviderOptionError> {
        options.append_provider_options(self.provider_patches.iter().cloned())?;
        options.provider_options_for(self.model).map(|_| ())
    }

    pub(crate) fn contextualize_error(&self, error: Error) -> Error {
        contextualize_error(self.model, error)
    }

    pub(crate) fn into_target(self) -> (&'a M, R) {
        (self.model, self.request)
    }
}

pub(crate) fn contextualize_error<M: Model + ?Sized>(model: &M, error: Error) -> Error {
    let Some(route) = model.route_id() else {
        return error;
    };
    let mut context = error.context().clone();
    context.route = Some(route.clone());
    context
        .provider
        .get_or_insert_with(|| model.provider_id().clone());
    context
        .model
        .get_or_insert_with(|| model.model_id().clone());
    error.with_context(context)
}

pub(crate) fn check_deadline(options: &CallOptions) -> Result<(), Error> {
    if options
        .deadline()
        .is_some_and(|deadline| deadline <= Instant::now())
    {
        return Err(Error::new(ErrorKind::Timeout, "call deadline elapsed"));
    }
    Ok(())
}

/// Define the mechanical portion shared by the six public family call
/// wrappers. Family modules retain their own preflight and terminal methods.
macro_rules! define_call_wrapper {
    ($(#[$meta:meta])* $name:ident, $model_trait:ident, $request:ty) => {
        $(#[$meta])*
        pub struct $name<'a, M: $model_trait + ?Sized> {
            state: $crate::call::CallState<'a, M, $request>,
        }

        impl<'a, M> $name<'a, M>
        where
            M: $model_trait + ?Sized,
        {
            fn new(model: &'a M, request: $request) -> Self {
                Self {
                    state: $crate::call::CallState::new(model, request),
                }
            }

            /// Return the complete portable request owned by this call.
            pub fn request(&self) -> &$request {
                self.state.request()
            }

            /// Return the replaceable caller-provided option baseline.
            ///
            /// Builder-owned provider patches are intentionally not exposed
            /// through this borrowed view; effective assembly is fallible and
            /// remains private.
            pub fn base_options(&self) -> &siumai_core::CallOptions {
                self.state.base_options()
            }

            /// Replace the call-option baseline while retaining builder-owned
            /// patches.
            ///
            /// The complete baseline-plus-patch candidate is validated
            /// synchronously before the replacement is accepted.
            pub fn with_options(
                self,
                options: siumai_core::CallOptions,
            ) -> Result<Self, siumai_core::ProviderOptionError> {
                Ok(Self {
                    state: self.state.with_options(options)?,
                })
            }

            /// Append one typed provider-option patch for this exact live
            /// model.
            ///
            /// The patch is validated together with the current baseline and
            /// all earlier builder patches before it is accepted.
            pub fn with_provider_options<T>(
                self,
                value: &T,
            ) -> Result<Self, siumai_core::ProviderOptionError>
            where
                T: siumai_core::TypedProviderOptions,
            {
                Ok(Self {
                    state: self.state.with_provider_options(value)?,
                })
            }
        }
    };
}

pub(crate) use define_call_wrapper;

type ModelResolver<M> = Box<dyn FnOnce() -> Result<Arc<M>, Error> + Send>;
type BindProviderOption<M> =
    fn(&M, ProviderOptions) -> Result<ProviderOptionPatch, ProviderOptionError>;

struct PendingProviderOption<M: ?Sized> {
    options: ProviderOptions,
    bind: BindProviderOption<M>,
}

impl<M: Model + ?Sized> PendingProviderOption<M> {
    fn new<T: TypedProviderOptions>(value: &T) -> Result<Self, ProviderOptionError> {
        Ok(Self {
            options: ProviderOptions::typed(value)?,
            bind: |model, options| {
                ProviderOptionPatch::typed_for_model(
                    model,
                    &SerializedProviderOption::<T>(options, PhantomData),
                )
            },
        })
    }
}

// Preserve the typed binding contract without borrowing or revalidating the original value.
struct SerializedProviderOption<T>(ProviderOptions, PhantomData<fn() -> T>);

impl<T> serde::Serialize for SerializedProviderOption<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.value().serialize(serializer)
    }
}

impl<T: TypedProviderOptions> TypedProviderOptions for SerializedProviderOption<T> {
    const NAMESPACE: &'static str = T::NAMESPACE;
    const MODEL_FAMILY: siumai_core::ModelFamily = T::MODEL_FAMILY;
    const API_MODE: Option<&'static str> = T::API_MODE;

    fn binding_requirement(&self) -> ProviderOptionBindingRequirement {
        if self.0.is_instance_sensitive() {
            ProviderOptionBindingRequirement::ConfiguredInstance
        } else {
            ProviderOptionBindingRequirement::Reusable
        }
    }
}

struct FluentCallOptions<M: ?Sized> {
    options: CallOptions,
    provider_options: Vec<PendingProviderOption<M>>,
    raw_provider_option: Option<serde_json::Value>,
}

/// Common model and option state for the owned family builders.
pub(crate) struct FluentCall<M: ?Sized> {
    resolve_model: ModelResolver<M>,
    options: Result<FluentCallOptions<M>, Error>,
}

impl<M: Model + ?Sized> FluentCall<M> {
    pub(crate) fn new(resolve: impl FnOnce() -> Result<Arc<M>, Error> + Send + 'static) -> Self {
        Self {
            resolve_model: Box::new(resolve),
            options: Ok(FluentCallOptions {
                options: CallOptions::default(),
                provider_options: Vec::new(),
                raw_provider_option: None,
            }),
        }
    }

    fn with_options(
        mut self,
        update: impl FnOnce(CallOptions) -> Result<CallOptions, Error>,
    ) -> Self {
        self.options = self.options.and_then(|mut state| {
            state.options = update(state.options)?;
            Ok(state)
        });
        self
    }

    pub(crate) fn with_provider_option<T: TypedProviderOptions>(mut self, value: &T) -> Self {
        self.options = self.options.and_then(|mut state| {
            if state.provider_options.len() >= MAX_PROVIDER_OPTION_ENTRIES {
                return Err(invalid_provider_option(
                    ProviderOptionError::TooManyEntries {
                        maximum: MAX_PROVIDER_OPTION_ENTRIES,
                    },
                ));
            }
            let option = PendingProviderOption::new(value).map_err(invalid_provider_option)?;
            let retained_bytes = option.options.retained_bytes()
                + state
                    .provider_options
                    .iter()
                    .map(|entry| entry.options.retained_bytes())
                    .sum::<usize>();
            if retained_bytes > MAX_PROVIDER_OPTION_TOTAL_BYTES {
                return Err(invalid_provider_option(
                    ProviderOptionError::AggregateTooLarge {
                        maximum: MAX_PROVIDER_OPTION_TOTAL_BYTES,
                    },
                ));
            }
            state.provider_options.push(option);
            Ok(state)
        });
        self
    }

    pub(crate) fn replace_options(mut self, options: CallOptions) -> Self {
        self.options = Ok(FluentCallOptions {
            options,
            provider_options: Vec::new(),
            raw_provider_option: None,
        });
        self
    }

    pub(crate) fn with_raw_provider_option(mut self, value: serde_json::Value) -> Self {
        self.options = self.options.and_then(|mut state| {
            if state.raw_provider_option.is_some() {
                return Err(invalid_provider_option(
                    ProviderOptionError::DuplicateRawTarget,
                ));
            }
            state.raw_provider_option = Some(value);
            Ok(state)
        });
        self
    }

    pub(crate) fn with_header(self, name: impl AsRef<str>, value: impl AsRef<str>) -> Self {
        let name = name.as_ref().to_owned();
        let value = value.as_ref().to_owned();
        self.with_options(move |options| Ok(options.with_header(name, value)?))
    }

    pub(crate) fn with_timeout(self, timeout: Duration) -> Self {
        self.with_options(|options| Ok(options.with_timeout(timeout)?))
    }

    pub(crate) fn with_cancellation(self, cancellation: Cancellation) -> Self {
        self.with_options(|options| Ok(options.with_cancellation(cancellation)))
    }

    pub(crate) fn anchor_deadline(self) -> Self {
        self.with_options(|options| options.resolve_deadline().map_err(Error::from))
    }

    pub(crate) fn resolve(self) -> Result<(Arc<M>, CallOptions), Error> {
        let state = self.options?;
        let model = (self.resolve_model)()?;
        let mut options = state.options;
        if !state.provider_options.is_empty() {
            let patches = state
                .provider_options
                .into_iter()
                .map(|option| (option.bind)(model.as_ref(), option.options))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|source| {
                    contextualize_error(model.as_ref(), invalid_provider_option(source))
                })?;
            options.append_provider_options(patches).map_err(|source| {
                contextualize_error(model.as_ref(), invalid_provider_option(source))
            })?;
        }
        if let Some(raw) = state.raw_provider_option {
            options = options
                .with_raw_provider_options_for(model.as_ref(), raw)
                .map_err(|source| {
                    contextualize_error(model.as_ref(), invalid_provider_option(source))
                })?;
        }
        Ok((model, options))
    }

    pub(crate) fn resolve_for_dispatch(self) -> Result<(Arc<M>, CallOptions), Error> {
        let (model, options) = self.anchor_deadline().resolve()?;
        options
            .provider_options_for(model.as_ref())
            .map_err(|source| {
                contextualize_error(model.as_ref(), invalid_provider_option(source))
            })?;
        check_deadline(&options).map_err(|error| contextualize_error(model.as_ref(), error))?;
        Ok((model, options))
    }
}

fn invalid_provider_option(source: ProviderOptionError) -> Error {
    Error::invalid_input("invalid provider option").with_source(source)
}

pub(crate) type CallFuture<T> = Pin<Box<dyn Future<Output = Result<T, Error>> + Send>>;

macro_rules! impl_fluent_call {
    ($name:ident, $response:ty) => {
        impl $name {
            /// Bind a typed provider option to the exact model used by this call.
            ///
            /// The builder validates and stores the value. Execution resolves the model and binds
            /// the option before dispatch.
            pub fn with_provider_option<T: $crate::TypedProviderOptions>(
                mut self,
                value: &T,
            ) -> Self {
                self.call = self.call.with_provider_option(value);
                self
            }

            /// Attach a checked raw provider option overlay bound to the exact resolved model.
            pub fn with_raw_provider_option(mut self, value: serde_json::Value) -> Self {
                self.call = self.call.with_raw_provider_option(value);
                self
            }

            /// Attach one validated non-credential HTTP header to this call.
            pub fn with_header(mut self, name: impl AsRef<str>, value: impl AsRef<str>) -> Self {
                self.call = self.call.with_header(name, value);
                self
            }

            /// Set a relative timeout that starts when the call executes.
            pub fn timeout(mut self, timeout: std::time::Duration) -> Self {
                self.call = self.call.with_timeout(timeout);
                self
            }

            /// Attach a cooperative cancellation token.
            pub fn cancellation(mut self, cancellation: $crate::Cancellation) -> Self {
                self.call = self.call.with_cancellation(cancellation);
                self
            }

            /// Replace the call options, including any previously attached provider options.
            pub fn with_options(mut self, options: $crate::CallOptions) -> Self {
                self.call = self.call.replace_options(options);
                self
            }

            /// Replace the call options. See [`Self::with_options`].
            pub fn call_options(self, options: $crate::CallOptions) -> Self {
                self.with_options(options)
            }

            /// Execute the call as an owned, sendable future.
            pub fn send(self) -> $crate::call::CallFuture<$response> {
                Box::pin(self.execute())
            }
        }

        impl std::future::IntoFuture for $name {
            type Output = Result<$response, $crate::Error>;
            type IntoFuture = $crate::call::CallFuture<$response>;

            fn into_future(self) -> Self::IntoFuture {
                self.send()
            }
        }
    };
}

macro_rules! impl_model_sources {
    ($source:ident, $resolve:ident, $selector:ident, $model:ident) => {
        impl $source for $crate::$selector {
            fn $resolve(self) -> Result<Arc<dyn $model>, $crate::Error> {
                self.resolve()
            }
        }

        // The core family traits already forward through Arc, including Arc<dyn Model>.
        impl<M: $model + 'static> $source for M {
            fn $resolve(self) -> Result<Arc<dyn $model>, $crate::Error> {
                Ok(Arc::new(self))
            }
        }
    };
}

pub(crate) use {impl_fluent_call, impl_model_sources};
