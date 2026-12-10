use siumai_compat_core::http::openai;
use siumai_core::{Error, ErrorKind};
use siumai_transport::{RequestBuildError, TransportResponse, TransportStreamResponse};

pub(crate) fn request_build_error(message: &'static str, source: RequestBuildError) -> Error {
    Error::new(ErrorKind::InvalidInput, message).with_source(source)
}

pub(crate) fn response_error(message: &'static str, response: TransportResponse) -> Error {
    openai::response_error(response, message)
}

pub(crate) async fn stream_response_error(
    message: &'static str,
    response: TransportStreamResponse,
) -> Error {
    openai::stream_response_error(response, message).await
}
