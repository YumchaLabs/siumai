use std::convert::Infallible;

use axum::body::{Body, Bytes};
use axum::response::Response;
use futures::{Stream, StreamExt};
use siumai_core::LanguageStream;
use siumai_runtime::{RunEvent, RunStream};

use crate::json::bounded_sse_frame;
use crate::{
    GatewayEvent, GatewayPolicy, GatewayProjectionError, JsonEncodingError, ServerTrustContext,
};

use super::response::apply_gateway_headers;

pub(crate) fn data_sse_response(body: Body) -> Response {
    use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE, HeaderValue};

    let mut response = Response::new(body);
    let headers = response.headers_mut();
    headers.insert(
        CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response
}

#[cfg(any(feature = "gemini-sse", feature = "openai-responses-sse"))]
pub(crate) fn protocol_sse_response(
    mut frames: impl Stream<Item = Result<axum::body::Bytes, siumai_core::Error>>
    + Send
    + Unpin
    + 'static,
    error_frame: fn(u64, siumai_core::ErrorKind) -> axum::body::Bytes,
) -> Response {
    let downstream = async_stream::stream! {
        let mut sequence = 0;
        while let Some(item) = frames.next().await {
            match item {
                Ok(frame) => {
                    yield Ok::<_, Infallible>(frame);
                    sequence += 1;
                }
                Err(error) => {
                    yield Ok(error_frame(sequence, error.kind()));
                    break;
                }
            }
        }
    };
    let mut response = data_sse_response(Body::from_stream(downstream));
    apply_gateway_headers(&mut response, None, &GatewayPolicy::default());
    response
}

/// Project a canonical one-model stream with the default safe server policy.
pub fn language_sse(stream: LanguageStream) -> Response<Body> {
    language_sse_with_policy(stream, GatewayPolicy::default())
}

/// Project a canonical one-model stream with an explicit server policy.
pub fn language_sse_with_policy(stream: LanguageStream, policy: GatewayPolicy) -> Response<Body> {
    sse_response(stream, None, policy, GatewayEvent::from_language)
}

/// Project a canonical trusted tool-run stream with the default server policy.
pub fn run_sse<T: Send + 'static>(
    stream: RunStream<T>,
    trust: ServerTrustContext,
) -> Response<Body> {
    run_sse_with_policy(stream, trust, GatewayPolicy::default())
}

/// Project a canonical trusted tool-run stream with an explicit server policy.
pub fn run_sse_with_policy<T: Send + 'static>(
    stream: RunStream<T>,
    trust: ServerTrustContext,
    policy: GatewayPolicy,
) -> Response<Body> {
    let route = trust.route().clone();
    sse_response(stream, Some(trust), policy, move |item, policy| {
        let event = match item {
            Ok(event) => event,
            Err(error) => return Ok(GatewayEvent::from_run_error(&error)),
        };
        let event_route = match &event {
            RunEvent::Started { route, .. } | RunEvent::StepStarted { route, .. } => route.as_ref(),
            RunEvent::ModelTransition { transition } => transition.route.as_ref(),
            RunEvent::StepFinished { record } => record.executed_route(),
            _ => None,
        };
        if event_route.is_some_and(|event_route| event_route != &route) {
            return Err(GatewayProjectionError::TrustRouteMismatch);
        }
        GatewayEvent::from_run(event, policy)
    })
}

fn sse_response<S, I, F>(
    stream: S,
    trust: Option<ServerTrustContext>,
    policy: GatewayPolicy,
    project: F,
) -> Response<Body>
where
    S: Stream<Item = I> + Send + 'static,
    I: Send + 'static,
    F: Fn(I, &GatewayPolicy) -> Result<GatewayEvent, GatewayProjectionError>
        + Send
        + Sync
        + 'static,
{
    let limit = policy.limits().sse_event_bytes();
    let idle_timeout = policy.stream().idle_timeout();
    let projection_policy = policy.clone();
    let downstream = async_stream::stream! {
        let mut upstream = Box::pin(stream);
        let mut terminal_seen = false;

        while !terminal_seen {
            let next = match idle_timeout {
                Some(timeout) => match tokio::time::timeout(timeout, upstream.next()).await {
                    Ok(next) => next,
                    Err(_) => {
                        yield Ok::<_, Infallible>(fallback_event(
                            GatewayEvent::stream_failed(
                                "stream_idle_timeout",
                                "gateway stream idle timeout",
                            ),
                            limit,
                        ));
                        break;
                    }
                },
                None => upstream.next().await,
            };

            let Some(item) = next else {
                yield Ok::<_, Infallible>(fallback_event(
                    GatewayEvent::stream_failed(
                        "unexpected_eof",
                        "gateway stream ended without a terminal event",
                    ),
                    limit,
                ));
                break;
            };

            let event = match project(item, &projection_policy) {
                Ok(event) => event,
                Err(error) => {
                    let error = match error {
                        GatewayProjectionError::ResponseLimit(_) => GatewayEvent::stream_failed(
                            "sse_event_too_large", "server projection failed",
                        ),
                        error => GatewayEvent::projection_failed(&error),
                    };
                    yield Ok::<_, Infallible>(fallback_event(error, limit));
                    break;
                }
            };
            terminal_seen = event.is_terminal();
            match encode_event(event, limit) {
                Ok(event) => yield Ok::<_, Infallible>(event),
                Err(code) => {
                    yield Ok::<_, Infallible>(fallback_event(
                        GatewayEvent::stream_failed(code, "server projection failed"),
                        limit,
                    ));
                    break;
                }
            }
        }
    };

    let body = match policy.stream().keep_alive_interval() {
        Some(interval) => Body::from_stream(async_stream::stream! {
            futures::pin_mut!(downstream);
            loop {
                tokio::select! {
                    biased;
                    item = downstream.next() => match item {
                        Some(frame) => yield frame,
                        None => break,
                    },
                    _ = tokio::time::sleep(interval) => {
                        yield Ok(Bytes::from_static(b": keep-alive\n\n"));
                    }
                }
            }
        }),
        None => Body::from_stream(downstream),
    };
    let mut response = data_sse_response(body);
    apply_gateway_headers(&mut response, trust.as_ref(), &policy);
    response
}

fn encode_event(event: GatewayEvent, limit: usize) -> Result<Bytes, &'static str> {
    bounded_sse_frame(Some(event.kind()), &event, limit)
        .map(Bytes::from)
        .map_err(|error| match error {
            JsonEncodingError::LimitExceeded { .. } | JsonEncodingError::NestingLimit => {
                "sse_event_too_large"
            }
            JsonEncodingError::Serialization(_) => "projection_serialization_failed",
        })
}

fn fallback_event(event: GatewayEvent, limit: usize) -> Bytes {
    // The fixed fallback is smaller than the minimum configurable frame size.
    encode_event(event, limit).unwrap_or_else(|_| Bytes::from_static(concat!(
        "event: server.projection.failed\ndata: ",
        r#"{"type":"server.projection.failed","data":{"error":{"code":"projection_failed","message":"server projection failed"}}}"#,
        "\n\n",
    ).as_bytes()))
}

#[cfg(test)]
mod tests {
    use http_body_util::BodyExt;
    use serde_json::{Value, json};
    use siumai_core::stream::established_stream;
    use siumai_core::{
        CallOptions, Citation, LanguageStreamEvent, StreamTerminal, Usage, UsageUpdate,
    };

    use super::*;

    #[tokio::test]
    async fn default_language_sse_omits_provider_details_and_cancellation_reason() {
        let cancellation = CallOptions::default().cancellation().clone();
        let stream = established_stream(cancellation, |_| {
            futures::stream::iter([
                Ok(LanguageStreamEvent::Usage(UsageUpdate::delta(
                    Usage::default()
                        .with_output_tokens(3_u64)
                        .with_provider_value("details", "private-usage"),
                ))),
                Ok(LanguageStreamEvent::Citation(Citation {
                    source_id: "source-1".into(),
                    title: None,
                    url: None,
                    start: None,
                    end: None,
                    provider: [("details".into(), json!("private-citation"))].into(),
                })),
                Ok(LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                    reason: "private-cancellation".into(),
                    partial: None,
                })),
            ])
        });
        let bytes = language_sse(stream)
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes();
        let body = std::str::from_utf8(&bytes).unwrap();
        let events: Vec<Value> = body
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str(data).unwrap())
            .collect();

        assert!(!body.contains("private-"));
        assert_eq!(events.len(), 3);
        assert_eq!(events[0]["type"], "model.usage");
        assert_eq!(events[0]["data"]["usage"]["kind"], "Delta");
        assert_eq!(events[0]["data"]["usage"]["usage"]["output_tokens"], 3);
        assert_eq!(events[0]["losses"][0]["code"], "provider_usage_omitted");
        assert_eq!(events[1]["type"], "model.citation");
        assert_eq!(events[1]["data"]["citation"]["source_id"], "source-1");
        assert_eq!(events[1]["losses"][0]["code"], "provider_citation_omitted");
        assert_eq!(events[2]["type"], "model.cancelled");
        assert_eq!(events[2]["data"]["reason"], "model generation cancelled");
    }
}
