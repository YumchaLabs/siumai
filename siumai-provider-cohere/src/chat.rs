use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use futures_util::{Stream, TryStreamExt, stream};
use siumai_core::stream::established_stream;
use siumai_core::{
    CallOptions, Error, LanguageModel, LanguageRequest, LanguageResponse, LanguageStream,
    LanguageStreamDecoder, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation,
};
use siumai_transport::{RequestPlan, TransportLimits, TransportStreamResponse};

use super::chat_stream::ChatStreamDecoder;
use super::chat_wire::{decode_response, encode_request};
use super::model::{
    captured_status_error, option_error, provider_status_error, request_build_error,
};
use super::options::chat_options;
use super::provider::CohereRuntime;
use siumai_compat_core::http::{
    CapturedResponse, contextualize_terminal_error, model_error_context,
};
use siumai_compat_core::media::{accept_headers, contextualize, execute, post_json};
use siumai_compat_core::sse::SseFrames;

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
        post_json(
            self.runtime.routes.chat,
            headers,
            &body,
            self.runtime.replay_safety.clone(),
        )
        .map_err(request_build_error)
    }
}

siumai_compat_core::media::impl_model_descriptor!(CohereLanguageModel);

#[async_trait]
impl LanguageModel for CohereLanguageModel {
    fn supports_tool_suppression(&self) -> bool {
        true
    }

    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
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
            self.runtime.transport.limits(),
            ChatStreamDecoder::new(self.model_id().clone(), diagnostics),
            self.descriptor.clone(),
            cancellation,
        ))
    }
}

fn decode_chat_stream(
    body: impl Stream<Item = Result<Bytes, Error>> + Send + Unpin + 'static,
    limits: &TransportLimits,
    mut decoder: ChatStreamDecoder,
    descriptor: ModelDescriptor,
    cancellation: siumai_core::Cancellation,
) -> LanguageStream {
    // Cohere settles at message-end. Supply one line at a time so later events cannot
    // invalidate a dispatched terminal event from the same transport chunk.
    let lines = body
        .map_ok(|mut chunk| {
            stream::iter(std::iter::from_fn(move || {
                if chunk.is_empty() {
                    return None;
                }
                let length = chunk
                    .iter()
                    .position(|byte| matches!(byte, b'\r' | b'\n'))
                    .map_or(chunk.len(), |index| index + 1);
                Some(Ok(chunk.split_to(length)))
            }))
        })
        .try_flatten();
    let mut framing = SseFrames::new(lines, limits, "invalid Cohere Chat SSE framing");
    established_stream(cancellation, move |_| {
        async_stream::try_stream! {
            let context = model_error_context(ModelOperation::Stream, &descriptor);
            let with_context = |error: Error| error.with_context(context.clone());
            while let Some(frames) = framing.next_batch().await.map_err(with_context)? {
                for frame in frames {
                    for mut event in decoder.decode(&frame).map_err(with_context)? {
                        contextualize_terminal_error(&mut event, &context);
                        yield event;
                    }
                    if decoder.terminal_seen() {
                        return;
                    }
                }
            }
            for event in decoder.finish().map_err(with_context)? {
                yield event;
            }
        }
    })
}

async fn stream_status_error(response: TransportStreamResponse) -> Error {
    match CapturedResponse::from_stream(response).await {
        Ok(response) => captured_status_error(response),
        Err(error) => error,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use siumai_core::{LanguageStreamEvent, StreamTerminal};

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
                &TransportLimits::default(),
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
