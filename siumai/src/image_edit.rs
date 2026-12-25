//! Provider-neutral image editing facade.

use std::sync::Arc;

use siumai_core::ResourceKind;
pub use siumai_core::{
    ImageEditInput, ImageEditMask, ImageEditModel, ImageEditModelProvider, ImageEditRequest,
    MaskSemantics,
};

use crate::call::{FluentCall, contextualize_error, impl_fluent_call, impl_model_sources};
pub use crate::selectors::ImageEditSelector;
use crate::{Error, ImageResponse};

/// Source of a shared [`ImageEditModel`] for [`edit_image`].
pub trait ImageEditModelSource: Send + 'static {
    /// Resolve this source into a shared image editing model handle.
    fn resolve_image_edit_model(self) -> Result<Arc<dyn ImageEditModel>, Error>;
}

impl_model_sources!(
    ImageEditModelSource,
    resolve_image_edit_model,
    ImageEditSelector,
    ImageEditModel
);

/// Build an edit call for one or more input images and an optional mask.
pub fn edit_image(model: impl ImageEditModelSource, request: ImageEditRequest) -> EditImageCall {
    EditImageCall {
        call: FluentCall::new(move || model.resolve_image_edit_model()),
        request,
    }
}

/// Owned image editing request. Await it directly or execute it with [`Self::send`].
#[must_use = "image editing calls must be awaited or sent"]
pub struct EditImageCall {
    call: FluentCall<dyn ImageEditModel>,
    request: ImageEditRequest,
}

impl EditImageCall {
    async fn execute(self) -> Result<ImageResponse, Error> {
        let (model, options) = self.call.resolve_for_dispatch()?;
        let check_request = || {
            if let Some(maximum) = model.limits().max_outputs_per_call
                && self.request.count() > maximum
            {
                return Err(Error::limit_exceeded(
                    ResourceKind::ImageOutputs,
                    u64::from(self.request.count()),
                    u64::from(maximum),
                ));
            }
            if let Some(mask) = self.request.mask() {
                let accepted = model.supported_mask_semantics().ok_or_else(|| {
                    Error::unsupported("selected image editing model does not support masks")
                })?;
                if accepted != mask.semantics {
                    return Err(Error::invalid_input(
                        "image edit mask semantics do not match the selected model",
                    ));
                }
            }
            Ok(())
        };
        check_request().map_err(|error| contextualize_error(model.as_ref(), error))?;
        model.edit_image(self.request, options).await
    }
}

impl_fluent_call!(EditImageCall, ImageResponse);
