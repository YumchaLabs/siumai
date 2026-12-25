//! Provider-neutral submission, status, and bounded polling calls for asynchronous video jobs.

use std::borrow::Borrow;
use std::sync::Arc;
use std::time::Instant;

use futures::{FutureExt, pin_mut, select_biased};
use futures_timer::Delay;
pub use siumai_core::{
    VideoArtifact, VideoJobId, VideoJobState, VideoJobStatus, VideoModel, VideoModelProvider,
    VideoPollOptions, VideoRequest,
};

use crate::call::{FluentCall, check_deadline, impl_fluent_call, impl_model_sources};
pub use crate::selectors::VideoSelector;
use crate::{CallOptions, Error, ErrorKind};

/// Source of a shared [`VideoModel`] for [`start_video`], [`video_status`], [`generate_video`],
/// and [`wait_for_video`].
pub trait VideoModelSource: Send + 'static {
    /// Resolve this source into a shared video generation model handle.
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

/// Build a call to submit a video job and poll until a terminal state under bounded
/// [`VideoPollOptions`].
pub fn generate_video(model: impl VideoModelSource, request: VideoRequest) -> GenerateVideoCall {
    GenerateVideoCall {
        call: FluentCall::new(move || model.resolve_video_model()),
        request,
        poll_options: VideoPollOptions::default(),
    }
}

/// Owned video submission + bounded polling call.
#[must_use = "video generation calls must be awaited or sent"]
pub struct GenerateVideoCall {
    call: FluentCall<dyn VideoModel>,
    request: VideoRequest,
    poll_options: VideoPollOptions,
}

impl GenerateVideoCall {
    /// Customize local polling interval, total wait ceiling, and maximum status polls.
    pub const fn poll_options(mut self, poll_options: VideoPollOptions) -> Self {
        self.poll_options = poll_options;
        self
    }

    async fn execute(self) -> Result<VideoJobStatus, Error> {
        validate_poll_options(self.poll_options)?;
        let (model, options) = self.call.resolve_for_dispatch()?;
        let initial = model.submit_video(self.request, options.clone()).await?;
        if initial.state.is_terminal() {
            return Ok(initial);
        }
        poll_video_job(model.as_ref(), &initial.id, options, self.poll_options).await
    }
}

impl_fluent_call!(GenerateVideoCall, VideoJobStatus);

/// Build a call to poll an existing video job until it reaches a terminal state under bounded
/// [`VideoPollOptions`].
pub fn wait_for_video(
    model: impl VideoModelSource,
    job_id: impl Borrow<VideoJobId>,
) -> WaitVideoCall {
    WaitVideoCall {
        call: FluentCall::new(move || model.resolve_video_model()),
        job_id: job_id.borrow().clone(),
        poll_options: VideoPollOptions::default(),
    }
}

/// Owned bounded video-polling call.
#[must_use = "video wait calls must be awaited or sent"]
pub struct WaitVideoCall {
    call: FluentCall<dyn VideoModel>,
    job_id: VideoJobId,
    poll_options: VideoPollOptions,
}

impl WaitVideoCall {
    /// Customize local polling interval, total wait ceiling, and maximum status polls.
    pub const fn poll_options(mut self, poll_options: VideoPollOptions) -> Self {
        self.poll_options = poll_options;
        self
    }

    async fn execute(self) -> Result<VideoJobStatus, Error> {
        validate_poll_options(self.poll_options)?;
        let (model, options) = self.call.resolve_for_dispatch()?;
        poll_video_job(model.as_ref(), &self.job_id, options, self.poll_options).await
    }
}

impl_fluent_call!(WaitVideoCall, VideoJobStatus);

fn validate_poll_options(poll: VideoPollOptions) -> Result<(), Error> {
    if poll.max_polls == 0 {
        return Err(Error::invalid_input(
            "video poll_options.max_polls must be greater than zero",
        ));
    }
    if poll.max_wait.is_zero() {
        return Err(Error::invalid_input(
            "video poll_options.max_wait must be greater than zero",
        ));
    }
    Ok(())
}

async fn poll_video_job(
    model: &dyn VideoModel,
    job_id: &VideoJobId,
    base_options: CallOptions,
    poll: VideoPollOptions,
) -> Result<VideoJobStatus, Error> {
    let wait_deadline = Instant::now().checked_add(poll.max_wait).ok_or_else(|| {
        Error::invalid_input("video poll max_wait is too large for this platform")
    })?;
    let effective_deadline = base_options
        .deadline()
        .map_or(wait_deadline, |deadline| deadline.min(wait_deadline));
    let options = base_options.with_deadline(effective_deadline);

    for attempt in 0..poll.max_polls {
        if options.cancellation().is_cancelled() {
            return Err(Error::cancelled("video polling was cancelled"));
        }
        check_deadline(&options)?;
        let status = model.video_status(job_id, options.clone()).await?;
        if status.state.is_terminal() {
            return Ok(status);
        }
        if attempt + 1 >= poll.max_polls {
            break;
        }
        let now = Instant::now();
        if now
            .checked_add(poll.poll_interval)
            .is_none_or(|next_poll| next_poll >= effective_deadline)
        {
            return Err(Error::new(
                ErrorKind::Timeout,
                "video job polling exceeded deadline",
            ));
        }
        if !poll.poll_interval.is_zero() {
            let cancelled = options.cancellation().cancelled().fuse();
            let delay = Delay::new(poll.poll_interval).fuse();
            pin_mut!(cancelled);
            pin_mut!(delay);
            select_biased! {
                _ = cancelled => return Err(Error::cancelled("video polling was cancelled")),
                _ = delay => {}
            }
        }
    }

    Err(Error::new(
        ErrorKind::Timeout,
        "video job did not reach a terminal state within max_polls",
    ))
}
