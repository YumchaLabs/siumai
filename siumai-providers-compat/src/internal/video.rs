use siumai_compat_core::polling::{PollStep, poll_until_ready};
use siumai_core::{
    CallOptions, Error, ImageEditInput, MediaData, Model, ResponseMetadata, VideoArtifact,
    VideoJobId, VideoJobState, VideoJobStatus, VideoModel, VideoPollOptions,
};

/// Wait for an existing video job to succeed, fail, or be cancelled.
///
/// The caller controls the time and poll limits. Cancellation stops local polling.
pub async fn wait_for_video<M: VideoModel + ?Sized>(
    model: &M,
    id: &VideoJobId,
    policy: VideoPollOptions,
    options: CallOptions,
) -> Result<VideoJobStatus, Error> {
    poll_until_ready(policy, options, |options| async move {
        let status = model.video_status(id, options).await?;
        Ok(if status.state.is_terminal() {
            PollStep::Ready(status)
        } else {
            PollStep::Pending
        })
    })
    .await
}

pub(crate) fn status(
    model: &impl Model,
    id: &str,
    state: VideoJobState,
) -> Result<VideoJobStatus, Error> {
    let id = VideoJobId::new(id).map_err(|source| {
        Error::protocol_violation("video response has an invalid job identifier")
            .with_source(source)
    })?;
    Ok(VideoJobStatus {
        id,
        state,
        progress_percent: None,
        videos: Vec::new(),
        failure_message: None,
        metadata: ResponseMetadata {
            model: Some(model.model_id().clone()),
            ..Default::default()
        },
        usage: Default::default(),
        warnings: Vec::new(),
        provider: Default::default(),
    })
}

#[cfg(any(feature = "minimax", feature = "xai"))]
pub(crate) fn artifact(
    url: Option<&str>,
    duration_seconds: Option<u32>,
) -> Result<VideoArtifact, Error> {
    artifact_with_media_type(url, duration_seconds, "video/mp4")
}

pub(crate) fn artifact_with_media_type(
    url: Option<&str>,
    duration_seconds: Option<u32>,
    media_type: &str,
) -> Result<VideoArtifact, Error> {
    let url = url.filter(|url| is_http_url(url)).ok_or_else(|| {
        Error::protocol_violation("completed video job did not return a valid video URL")
    })?;
    Ok(VideoArtifact {
        media_type: media_type.to_owned(),
        data: MediaData::Url(url.to_owned()),
        duration_seconds,
    })
}

#[cfg(any(feature = "minimax", feature = "volcengine", feature = "xai"))]
pub(crate) fn validate_call(options: &CallOptions) -> Result<(), Error> {
    if options.has_provider_options() {
        return Err(Error::invalid_input(
            "portable video calls accept only portable request fields",
        ));
    }
    Ok(())
}

#[cfg(any(feature = "alibaba", feature = "xai"))]
pub(crate) fn whole_seconds(seconds: f64) -> Option<u32> {
    let rounded = seconds.round();
    (seconds >= 0.0 && rounded <= f64::from(u32::MAX)).then_some(rounded as u32)
}

pub(crate) fn reference_url(image: &ImageEditInput, max_bytes: usize) -> Result<&str, Error> {
    let MediaData::Url(url) = &image.data else {
        return Err(Error::invalid_input(
            "this video route requires a reference image URL",
        ));
    };
    if url.len() > max_bytes || !is_http_url(url) {
        return Err(Error::invalid_input("video reference image URL is invalid"));
    }
    Ok(url)
}

#[cfg(any(feature = "volcengine", feature = "minimax"))]
pub(crate) fn image_data_uri(image: &ImageEditInput, max_bytes: usize) -> Result<String, Error> {
    use base64::{Engine as _, engine::general_purpose::STANDARD};

    let MediaData::Bytes(bytes) = &image.data else {
        return Err(Error::invalid_input(
            "video reference image bytes are required",
        ));
    };
    let subtype = image.media_type.strip_prefix("image/").unwrap_or_default();
    if bytes.is_empty()
        || subtype.is_empty()
        || !subtype
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.' | b'_'))
        || base64::encoded_len(bytes.len(), true).is_none_or(|encoded| {
            encoded
                .saturating_add(image.media_type.len())
                .saturating_add(13)
                > max_bytes
        })
    {
        return Err(Error::invalid_input(
            "video reference image is invalid or too large",
        ));
    }
    Ok(format!(
        "data:{};base64,{}",
        image.media_type,
        STANDARD.encode(bytes)
    ))
}

fn is_http_url(value: &str) -> bool {
    value.trim() == value
        && !value.chars().any(char::is_control)
        && url::Url::parse(value).is_ok_and(|url| {
            matches!(url.scheme(), "http" | "https")
                && url.host_str().is_some()
                && url.username().is_empty()
                && url.password().is_none()
        })
}

/// Validate a provider-bound HTTP(S) input without relying on scheme or authority normalization.
#[cfg(any(feature = "alibaba", feature = "minimax", feature = "volcengine"))]
pub(crate) fn is_request_http_url(value: &str) -> bool {
    let Some((scheme, rest)) = value.split_once("://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if !(scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https"))
        || authority.is_empty()
        || authority.contains('@')
        || value.contains('\\')
        || value
            .chars()
            .any(|character| character.is_whitespace() || character.is_control())
    {
        return false;
    }

    is_http_url(value)
}

/// Check the media type and the shape of standard base64 without decoding the payload.
#[cfg(any(feature = "alibaba", feature = "minimax", feature = "volcengine"))]
pub(crate) fn is_base64_data_uri(value: &str) -> bool {
    let Some((mime, payload)) = value
        .strip_prefix("data:")
        .and_then(|value| value.split_once(";base64,"))
    else {
        return false;
    };
    let token = |part: &str| {
        !part.is_empty()
            && part
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"!#$&^_.+-".contains(&byte))
    };
    let encoded = payload.trim_end_matches('=');
    mime.split_once('/')
        .is_some_and(|(kind, subtype)| token(kind) && token(subtype))
        && !encoded.is_empty()
        && matches!(
            (encoded.len() % 4, payload.len() - encoded.len()),
            (0, 0) | (2, 0 | 2) | (3, 0 | 1)
        )
        && encoded
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/'))
}
