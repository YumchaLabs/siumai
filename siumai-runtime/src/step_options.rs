use std::marker::PhantomData;

use serde::Serialize;
use siumai_core::{
    CallOptions, Error, LanguageModel, Model, ProviderOptionBindingRequirement,
    ProviderOptionError, ProviderOptionPatch, ProviderOptions, TypedProviderOptions,
};

type BindProviderOption =
    fn(&dyn LanguageModel, ProviderOptions) -> Result<ProviderOptionPatch, ProviderOptionError>;

/// A validated value and its typed binder, retained without borrowing the original option.
#[derive(Clone)]
pub(crate) struct PendingProviderOption {
    options: ProviderOptions,
    bind: BindProviderOption,
}

impl PendingProviderOption {
    pub(crate) fn new<T: TypedProviderOptions>(option: &T) -> Result<Self, Error> {
        Ok(Self {
            options: ProviderOptions::typed(option).map_err(invalid_provider_option)?,
            bind: bind_provider_option::<T>,
        })
    }

    pub(crate) fn patch(&self, model: &dyn LanguageModel) -> Result<ProviderOptionPatch, Error> {
        (self.bind)(model, self.options.clone()).map_err(invalid_provider_option)
    }
}

pub(crate) fn invalid_provider_option(error: ProviderOptionError) -> Error {
    Error::invalid_input("invalid provider option").with_source(error)
}

struct SerializedProviderOption<T>(ProviderOptions, PhantomData<fn() -> T>);

impl<T> Serialize for SerializedProviderOption<T> {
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

fn bind_provider_option<T: TypedProviderOptions>(
    model: &dyn LanguageModel,
    options: ProviderOptions,
) -> Result<ProviderOptionPatch, ProviderOptionError> {
    ProviderOptionPatch::typed_for_model(
        model,
        &SerializedProviderOption::<T>(options, PhantomData),
    )
}

/// Provider options scoped to the configured model handles used by a run step.
///
/// Matching defaults are applied before caller-supplied [`CallOptions`]. Options configured
/// for other handles remain available for those handles if the model changes or falls back.
#[derive(Debug, Clone, Default)]
pub struct StepOptions {
    patches: Vec<ProviderOptionPatch>,
}

impl StepOptions {
    /// Attach a typed option to one configured model handle.
    pub fn with_provider_options<M, T>(mut self, model: &M, value: &T) -> Result<Self, Error>
    where
        M: Model + ?Sized,
        T: TypedProviderOptions,
    {
        self.patches
            .push(ProviderOptionPatch::typed_for_model(model, value)?);
        Ok(self)
    }

    pub(crate) fn apply(
        &self,
        model: &dyn LanguageModel,
        options: CallOptions,
    ) -> Result<CallOptions, Error> {
        options
            .prepend_provider_options(
                self.patches
                    .iter()
                    .filter(|patch| patch.matches_model(model))
                    .cloned(),
            )
            .map_err(invalid_provider_option)
    }
}
