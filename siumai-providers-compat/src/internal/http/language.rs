use futures_util::StreamExt;
use http::{HeaderValue, StatusCode};
use siumai_core::{
    Error, ErrorContext, ErrorKind, LanguageStreamEvent, ModelDescriptor, ModelOperation,
    PublicDiagnosticText, StreamTerminal,
};
use siumai_transport::framing::SseFrameError;
use siumai_transport::{ResponseHeaders, TransportResponse, TransportStreamResponse};

const ERROR_CAPTURE_BYTES: usize = 64 * 1024;

pub(crate) struct CapturedResponse {
    pub(crate) status: StatusCode,
    pub(crate) headers: ResponseHeaders,
    pub(crate) body: Vec<u8>,
    pub(crate) truncated: bool,
}

impl CapturedResponse {
    pub(crate) fn from_response(response: TransportResponse) -> Self {
        let (status, headers, body) = response.into_parts();
        Self {
            status,
            headers,
            truncated: body.len() > ERROR_CAPTURE_BYTES,
            body: body[..body.len().min(ERROR_CAPTURE_BYTES)].to_vec(),
        }
    }

    pub(crate) async fn from_stream(response: TransportStreamResponse) -> Result<Self, Error> {
        let (status, headers, mut stream) = response.into_parts();
        let mut body = Vec::new();
        let mut truncated = false;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            let remaining = ERROR_CAPTURE_BYTES.saturating_sub(body.len());
            if remaining == 0 {
                truncated = true;
                break;
            }
            body.extend_from_slice(&chunk[..chunk.len().min(remaining)]);
            if chunk.len() > remaining {
                truncated = true;
                break;
            }
        }
        Ok(Self {
            status,
            headers,
            body,
            truncated,
        })
    }
}

pub(crate) fn accept_header(streaming: bool) -> HeaderValue {
    HeaderValue::from_static(if streaming {
        "text/event-stream"
    } else {
        "application/json"
    })
}

pub(crate) fn frame_error_kind(source: &SseFrameError) -> ErrorKind {
    match source {
        SseFrameError::FrameTooLarge
        | SseFrameError::EventTooLarge
        | SseFrameError::TooManyEvents => ErrorKind::ResponseLimit,
        _ => ErrorKind::Protocol,
    }
}

pub(crate) fn public_provider_identifier(value: &str) -> Option<PublicDiagnosticText> {
    if value.is_empty()
        || value.len() > 256
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return None;
    }
    PublicDiagnosticText::new(value).ok()
}

pub(crate) fn model_error_context(
    operation: ModelOperation,
    descriptor: &ModelDescriptor,
) -> ErrorContext {
    ErrorContext {
        operation: Some(operation),
        provider: Some(descriptor.provider().clone()),
        route: None,
        model: Some(descriptor.model().clone()),
    }
}

pub(crate) fn contextualize_terminal_error(
    event: &mut LanguageStreamEvent,
    context: &ErrorContext,
) {
    let LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. }) = event else {
        return;
    };
    let original = std::mem::replace(
        error,
        Error::new(
            ErrorKind::Internal,
            "stream error context replacement failed",
        ),
    );
    *error = original.with_context(context.clone());
}
