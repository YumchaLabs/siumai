//! Provider-neutral image generation facade.

use std::sync::Arc;

use crate::call::{
    CallState, FluentCall, check_deadline, define_call_wrapper, impl_fluent_call,
    impl_model_sources,
};
use crate::{CallOptions, Error, ErrorKind, ImageModel, ImageRequest, ImageResponse, ImageSize};

define_call_wrapper!(
    /// A single-use image call bound to one live model handle.
    ImageCall,
    ImageModel,
    ImageRequest
);

impl<'a, M> ImageCall<'a, M>
where
    M: ImageModel + ?Sized,
{
    fn preflight(&self) -> Result<CallOptions, Error> {
        let mut options = self
            .state
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.state.contextualize_error(error))?;
        self.state
            .model()
            .limits()
            .validate(self.state.request())
            .map_err(|error| self.state.contextualize_error(error))?;
        self.state
            .validate_provider_options(&mut options)
            .map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "provider options do not match the selected image model",
                )
                .with_source(source)
            })
            .map_err(|error| self.state.contextualize_error(error))?;
        check_deadline(&options).map_err(|error| self.state.contextualize_error(error))?;
        Ok(options)
    }

    /// Generate one set of final image artifacts.
    pub async fn generate(self) -> Result<ImageResponse, Error> {
        let options = self.preflight()?;
        let (model, request) = self.state.into_target();
        model.generate_image(request, options).await
    }
}

/// Bind one complete image request to the selected live model.
pub fn call<M>(model: &M, request: ImageRequest) -> ImageCall<'_, M>
where
    M: ImageModel + ?Sized,
{
    ImageCall::new(model, request)
}

/// Generate one set of final image artifacts with default call options.
pub async fn generate<M>(model: &M, request: ImageRequest) -> Result<ImageResponse, Error>
where
    M: ImageModel + ?Sized,
{
    call(model, request).generate().await
}

/// Source of a shared [`ImageModel`] for [`generate_image`].
pub trait ImageModelSource: Send + 'static {
    /// Resolve this source into a shared image generation model handle.
    fn resolve_image_model(self) -> Result<Arc<dyn ImageModel>, Error>;
}

impl_model_sources!(
    ImageModelSource,
    resolve_image_model,
    ImageSelector,
    ImageModel
);

/// Build one image generation request from a lazy selector or a configured model.
pub fn generate_image<M: ImageModelSource>(model: M) -> GenerateImageCall {
    GenerateImageCall {
        call: FluentCall::new(move || model.resolve_image_model()),
        prompt: String::new(),
        size: None,
        count: 1,
    }
}

/// Owned image generation request. Await it directly or execute it with [`Self::send`].
#[must_use = "image generation calls must be awaited or sent"]
pub struct GenerateImageCall {
    call: FluentCall<dyn ImageModel>,
    prompt: String,
    size: Option<ImageSize>,
    count: u32,
}

impl GenerateImageCall {
    /// Set the image prompt.
    pub fn prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt = prompt.into();
        self
    }

    /// Set the desired output dimensions.
    pub fn size(mut self, size: ImageSize) -> Self {
        self.size = Some(size);
        self
    }

    /// Set the number of images to generate. The default is one.
    pub fn count(mut self, count: u32) -> Self {
        self.count = count;
        self
    }

    async fn execute(self) -> Result<ImageResponse, Error> {
        let call = self.call.anchor_deadline();
        let mut request = ImageRequest::new(self.prompt)?.with_count(self.count)?;
        if let Some(size) = self.size {
            request = request.with_size(size.width(), size.height())?;
        }

        let (model, options) = call.resolve()?;
        let state = CallState::with_base_options(model.as_ref(), request, options);
        ImageCall { state }.generate().await
    }
}

impl_fluent_call!(GenerateImageCall, ImageResponse);

#[cfg(all(test, feature = "openai"))]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::{env, process::Command};

    use super::*;
    use crate::ImageSelector;
    use crate::providers::openai::images::OpenAiImageOptions;

    struct ObservedSelector(ImageSelector, Arc<AtomicBool>);

    impl ImageModelSource for ObservedSelector {
        fn resolve_image_model(self) -> Result<Arc<dyn ImageModel>, Error> {
            self.1.store(true, Ordering::Relaxed);
            self.0.resolve()
        }
    }

    #[test]
    fn provider_options_defer_openai_image_environment_lookup() {
        const CHILD: &str = "SIUMAI_IMAGE_LAZY_OPTIONS_TEST_CHILD";
        if env::var_os(CHILD).is_none() {
            let output = Command::new(env::current_exe().unwrap())
                .args([
                    "--exact",
                    "image::tests::provider_options_defer_openai_image_environment_lookup",
                ])
                .env(CHILD, "1")
                .env_remove("OPENAI_API_KEY")
                .output()
                .unwrap();
            assert!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout).contains("running 1 test"),
                "{}",
                String::from_utf8_lossy(&output.stdout)
            );
            return;
        }

        assert!(env::var_os("OPENAI_API_KEY").is_none());
        let resolved = Arc::new(AtomicBool::new(false));
        let selector = ObservedSelector(crate::openai::image("image-model"), resolved.clone());
        let future = generate_image(selector)
            .prompt("A lighthouse")
            .with_provider_option(&OpenAiImageOptions::default())
            .send();
        assert!(!resolved.load(Ordering::Relaxed));
        let error = futures::executor::block_on(future).unwrap_err();
        assert!(resolved.load(Ordering::Relaxed));
        assert_eq!(error.kind(), ErrorKind::Configuration);
    }
}
