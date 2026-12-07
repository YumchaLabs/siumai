//! Canonical one-model-step execution.
//!
//! This module deliberately has no tool catalog or run report. It is the
//! smallest execution boundary shared by direct calls and [`StepEngine`].

use siumai_core::{
    CallOptions, Error, LanguageCallError, LanguageModel, LanguageRequest, LanguageResponse,
    LanguageStream,
};

use crate::call::{validate_request, validate_tool_suppression};
use crate::{Runtime, StepOptions};

/// One validated call against one already-selected language model.
///
/// Provider-returned tool calls remain response/stream data. Local tool
/// execution belongs exclusively to the higher-level `StepEngine`.
pub(crate) struct SingleStep<'a, M: LanguageModel + ?Sized> {
    runtime: &'a Runtime,
    model: &'a M,
    step_options: &'a StepOptions,
}

impl<'a, M> SingleStep<'a, M>
where
    M: LanguageModel + ?Sized,
{
    pub(crate) fn new(runtime: &'a Runtime, model: &'a M, step_options: &'a StepOptions) -> Self {
        Self {
            runtime,
            model,
            step_options,
        }
    }

    /// Perform exactly one non-streaming provider call.
    pub(crate) async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        let options = options.resolve_deadline().map_err(Error::from)?;
        validate_request(&request).map_err(LanguageCallError::from)?;
        let options = self
            .runtime
            .prepare_options(self.model, self.step_options, options)
            .map_err(LanguageCallError::from)?;
        validate_tool_suppression(self.model, &options)?;
        self.model.generate(request, options).await
    }

    /// Establish exactly one provider stream.
    pub(crate) async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let options = options.resolve_deadline().map_err(Error::from)?;
        validate_request(&request)?;
        let options = self
            .runtime
            .prepare_options(self.model, self.step_options, options)?;
        validate_tool_suppression(self.model, &options)?;
        self.model.stream(request, options).await
    }
}
