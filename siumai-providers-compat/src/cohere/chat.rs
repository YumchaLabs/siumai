use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use siumai_core::stream::established_stream;
use siumai_core::{
    CallOptions, Error, ErrorKind, LanguageCallError, LanguageModel, LanguageRequest,
    LanguageResponse, LanguageStream, LanguageStreamDecoder, LanguageStreamEvent, Model,
    ModelDescriptor, ModelFamily, ModelId, ModelOperation, StreamTerminal,
};
use siumai_transport::framing::{SseDecoder, SseFrameError};
use siumai_transport::{RequestPlan, TransportStreamResponse};

use super::chat_stream::ChatStreamDecoder;
use super::chat_wire::{decode_response, encode_request};
use super::model::{
    ERROR_CAPTURE_BYTES, option_error, provider_status_error, provider_status_error_parts,
    request_build_error,
};
use super::options::chat_options;
use super::provider::CohereRuntime;
use crate::internal::media::{accept_headers, contextualize, execute, post_json};

/// Lightweight model handle for the native `POST /v2/chat` endpoint.
///
/// Model identifiers remain open, including private and future models.
#[derive(Clone)]
pub struct CohereLanguageModel {
    pub(crate) runtime: Arc<CohereRuntime>,
    descriptor: ModelDescriptor,
}

impl CohereLanguageModel {
    pub(crate) fn new(runtime: Arc<CohereRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.language_scope.clone(),
            model,
            ModelFamily::Language,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }

    fn prepare_plan(
        &self,
        request: LanguageRequest,
        call: &CallOptions,
        stream: bool,
    ) -> Result<RequestPlan, Error> {
        let options = chat_options(call, self).map_err(option_error)?;
        let body = encode_request(
            self.model_id(),
            request,
            options,
            stream,
            call.tools_disabled(),
        )?;
        let headers = accept_headers(if stream {
            "text/event-stream"
        } else {
            "application/json"
        })
        .map_err(request_build_error)?;
        post_json("chat", headers, &body, self.runtime.replay_safety.clone())
            .map_err(request_build_error)
    }
}

crate::internal::media::impl_model_descriptor!(CohereLanguageModel);

#[async_trait]
impl LanguageModel for CohereLanguageModel {
    fn supports_tool_suppression(&self) -> bool {
        true
    }

    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        let with_context = |error| contextualize(error, ModelOperation::Generate, &self.descriptor);
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(with_context)?;
        let plan = self
            .prepare_plan(request, &options, false)
            .map_err(with_context)?;
        let response = execute(
            &self.runtime.transport,
            plan,
            options,
            provider_status_error,
        )
        .await
        .map_err(with_context)?;
        let diagnostics = response
            .headers()
            .diagnostics()
            .with_status(response.status().as_u16());
        Ok(decode_response(response.body(), self.model_id())
            .map_err(|error| with_context(error.with_diagnostics(diagnostics)))?)
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let with_context = |error| contextualize(error, ModelOperation::Stream, &self.descriptor);
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(with_context)?;
        let plan = self
            .prepare_plan(request, &options, true)
            .map_err(with_context)?;
        let cancellation = options.cancellation().clone();
        let response = self
            .runtime
            .transport
            .execute_stream(plan, options)
            .await
            .map_err(with_context)?;
        if !response.status().is_success() {
            return Err(with_context(stream_status_error(response).await));
        }
        let (status, headers, body) = response.into_parts();
        let diagnostics = headers.diagnostics().with_status(status.as_u16());
        Ok(decode_chat_stream(
            body,
            SseDecoder::new(self.runtime.transport.limits()),
            ChatStreamDecoder::new(self.model_id().clone(), diagnostics),
            self.descriptor.clone(),
            cancellation,
        ))
    }
}

fn decode_chat_stream(
    mut body: impl Stream<Item = Result<Bytes, Error>> + Send + Unpin + 'static,
    mut framing: SseDecoder,
    mut decoder: ChatStreamDecoder,
    descriptor: ModelDescriptor,
    cancellation: siumai_core::Cancellation,
) -> LanguageStream {
    established_stream(cancellation, move |_| {
        async_stream::try_stream! {
            let with_context = |error| contextualize(error, ModelOperation::Stream, &descriptor);
            while let Some(chunk) = body.next().await {
                let chunk = chunk.map_err(with_context)?;
                // The framer reports errors for the whole supplied slice. Feed one line at a
                // time so a dispatched message-end settles before any trailing data is read.
                for line in chunk.split_inclusive(|byte| matches!(byte, b'\r' | b'\n')) {
                    for frame in framing.push(line).map_err(sse_error).map_err(with_context)? {
                        for event in decoder.decode(&frame).map_err(with_context)? {
                            let event = match event {
                                LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial }) => LanguageStreamEvent::Terminal(StreamTerminal::Failed { error: with_context(error), partial }),
                                event => event,
                            };
                            yield event;
                        }
                        if decoder.terminal_seen() {
                            return;
                        }
                    }
                }
            }
            framing.finish().map_err(sse_error).map_err(with_context)?;
            for event in decoder.finish().map_err(with_context)? {
                yield event;
            }
        }
    })
}

fn sse_error(source: SseFrameError) -> Error {
    let kind = match source {
        SseFrameError::FrameTooLarge
        | SseFrameError::EventTooLarge
        | SseFrameError::TooManyEvents => ErrorKind::ResponseLimit,
        SseFrameError::UnexpectedEof => ErrorKind::UnexpectedEof,
        _ => ErrorKind::Protocol,
    };
    Error::new(kind, "invalid Cohere Chat SSE framing").with_source(source)
}

async fn stream_status_error(response: TransportStreamResponse) -> Error {
    let (status, headers, mut stream) = response.into_parts();
    let mut body = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = match chunk {
            Ok(chunk) => chunk,
            Err(error) => return error,
        };
        // Keep one extra byte so the shared diagnostics can report truncation.
        let remaining = ERROR_CAPTURE_BYTES + 1 - body.len();
        body.extend_from_slice(&chunk[..chunk.len().min(remaining)]);
        if chunk.len() >= remaining {
            break;
        }
    }
    provider_status_error_parts(status, &headers, &body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_transport::TransportLimits;

    #[tokio::test]
    async fn terminal_settlement_is_invariant_to_chunk_boundaries() {
        let model = super::super::CohereProvider::builder("offline-key")
            .build()
            .unwrap()
            .language("future-command")
            .unwrap();
        let terminal = b"data: {\"type\":\"message-start\"}\r\n\r\ndata: {\"type\":\"message-end\",\"delta\":{\"finish_reason\":\"COMPLETE\"}}\r\n\r\n";
        let bytes = [terminal.as_slice(), b"data: \xff\n\n"].concat();
        for split in [
            0,
            1,
            terminal.len() - 1,
            terminal.len(),
            terminal.len() + 2,
            bytes.len(),
        ] {
            let chunks = [
                Bytes::copy_from_slice(&bytes[..split]),
                Bytes::copy_from_slice(&bytes[split..]),
            ];
            let events = decode_chat_stream(
                futures_util::stream::iter(chunks.into_iter().map(Ok)),
                SseDecoder::new(&TransportLimits::default()),
                ChatStreamDecoder::new(model.model_id().clone(), Default::default()),
                model.descriptor().clone(),
                Default::default(),
            )
            .collect::<Vec<_>>()
            .await;
            assert!(
                matches!(
                    events.as_slice(),
                    [
                        LanguageStreamEvent::Started { .. },
                        LanguageStreamEvent::Terminal(StreamTerminal::Completed { .. })
                    ]
                ),
                "split at {split}: {events:?}"
            );
        }
    }
}
