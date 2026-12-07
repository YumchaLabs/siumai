use siumai_core::{CallOptions, Cancellation, Error, ErrorKind, LanguageModel, LanguageRequest};

pub(crate) struct CancelOnDrop(pub(crate) Cancellation);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

pub(crate) fn validate_request(request: &LanguageRequest) -> Result<(), Error> {
    request.validate().map_err(|source| {
        Error::new(ErrorKind::InvalidInput, "invalid language request").with_source(source)
    })
}

pub(crate) fn validate_tool_suppression(
    model: &(impl LanguageModel + ?Sized),
    options: &CallOptions,
) -> Result<(), Error> {
    if options.tools_disabled() && !model.supports_tool_suppression() {
        return Err(Error::unsupported(
            "selected model does not enforce tool suppression",
        ));
    }
    Ok(())
}
