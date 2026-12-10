//! Provider-neutral submission and status calls for asynchronous video jobs.

use std::borrow::Borrow;
use std::sync::Arc;

pub use siumai_core::{
    VideoArtifact, VideoJobId, VideoJobState, VideoJobStatus, VideoModel, VideoModelProvider,
    VideoPollOptions, VideoRequest,
};

use crate::Error;
use crate::call::{FluentCall, impl_fluent_call, impl_model_sources};
pub use crate::selectors::VideoSelector;

/// Source of a shared [`VideoModel`] for [`start_video`] and [`video_status`].
pub trait VideoModelSource: Send + 'static {
    fn resolve_video_model(self) -> Result<Arc<dyn VideoModel>, Error>;
}

impl_model_sources!(
    VideoModelSource,
    resolve_video_model,
    VideoSelector,
    VideoModel
);

/// Build a call to submit a video job and receive its initial status.
pub fn start_video(model: impl VideoModelSource, request: VideoRequest) -> SubmitVideoCall {
    SubmitVideoCall {
        call: FluentCall::new(move || model.resolve_video_model()),
        request,
    }
}

/// Owned video submission. Await it directly or execute it with [`Self::send`].
#[must_use = "video submissions must be awaited or sent"]
pub struct SubmitVideoCall {
    call: FluentCall<dyn VideoModel>,
    request: VideoRequest,
}

impl SubmitVideoCall {
    async fn execute(self) -> Result<VideoJobStatus, Error> {
        let (model, options) = self.call.resolve_for_dispatch()?;
        model.submit_video(self.request, options).await
    }
}

impl_fluent_call!(SubmitVideoCall, VideoJobStatus);

/// Build a call to fetch the current status of a video job from its model.
pub fn video_status(
    model: impl VideoModelSource,
    job_id: impl Borrow<VideoJobId>,
) -> VideoStatusCall {
    VideoStatusCall {
        call: FluentCall::new(move || model.resolve_video_model()),
        job_id: job_id.borrow().clone(),
    }
}

/// Owned video status lookup. Await it directly or execute it with [`Self::send`].
#[must_use = "video status calls must be awaited or sent"]
pub struct VideoStatusCall {
    call: FluentCall<dyn VideoModel>,
    job_id: VideoJobId,
}

impl VideoStatusCall {
    async fn execute(self) -> Result<VideoJobStatus, Error> {
        let (model, options) = self.call.resolve_for_dispatch()?;
        model.video_status(&self.job_id, options).await
    }
}

impl_fluent_call!(VideoStatusCall, VideoJobStatus);
