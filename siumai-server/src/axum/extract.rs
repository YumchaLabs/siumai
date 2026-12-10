use std::ops::Deref;

use axum::extract::{FromRequest, Request};
use axum::http::header::CONTENT_TYPE;
use axum::response::Response;
use serde::de::DeserializeOwned;

use crate::{GatewayLimits, GatewayPolicy};

use super::{GatewayBodyReadError, read_request_json};

/// A JSON request decoded under the configured server body limit.
///
/// Add a [`GatewayPolicy`] or [`GatewayLimits`] using `axum::Extension` to
/// configure the body limit. The policy takes precedence when both are present.
/// The extractor accepts `application/json` and `application/*+json`.
///
/// `Debug` is intentionally redacted so logging an extracted request value
/// never exposes user prompts, tool inputs, or payload credentials.
pub struct BoundedJson<T>(pub T);

impl<T> std::fmt::Debug for BoundedJson<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("BoundedJson")
            .field(&"[REDACTED]")
            .finish()
    }
}

impl<T> BoundedJson<T> {
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> Deref for BoundedJson<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<S, T> FromRequest<S> for BoundedJson<T>
where
    S: Send + Sync,
    T: DeserializeOwned,
{
    type Rejection = Response;

    async fn from_request(request: Request, _: &S) -> Result<Self, Self::Rejection> {
        let extensions = request.extensions();
        let policy = extensions
            .get::<GatewayPolicy>()
            .cloned()
            .unwrap_or_else(|| {
                GatewayPolicy::default().with_limits(
                    extensions
                        .get::<GatewayLimits>()
                        .copied()
                        .unwrap_or_default(),
                )
            });
        let mut content_types = request.headers().get_all(CONTENT_TYPE).iter();
        let has_json_content_type = content_types
            .next()
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<mime::Mime>().ok())
            .is_some_and(|value| {
                value.type_() == mime::APPLICATION
                    && (value.subtype() == mime::JSON || value.suffix() == Some(mime::JSON))
            })
            && content_types.next().is_none();

        if !has_json_content_type {
            return Err(GatewayBodyReadError::UnsupportedMediaType.to_response(&policy));
        }

        read_request_json(request.into_body(), &policy)
            .await
            .map(Self)
            .map_err(|error| error.to_response(&policy))
    }
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use http_body_util::BodyExt;
    use serde::Deserialize;

    use super::*;
    use crate::{GatewayLimits, MIN_SERVER_RESPONSE_LIMIT_BYTES};

    #[derive(Debug, Deserialize)]
    struct Payload {
        value: String,
    }

    fn request(body: &'static str) -> Request<Body> {
        Request::builder()
            .header(CONTENT_TYPE, "application/json; charset=utf-8")
            .body(Body::from(body))
            .unwrap()
    }

    #[tokio::test]
    async fn bounded_json_extracts_valid_json_with_default_limits() {
        let payload = BoundedJson::<Payload>::from_request(request(r#"{"value":"ok"}"#), &())
            .await
            .unwrap();

        assert_eq!(payload.value, "ok");
    }

    #[tokio::test]
    async fn bounded_json_enforces_policy_body_limits_and_redacts_payloads() {
        let policy = GatewayPolicy::default().with_limits(
            GatewayLimits::new(
                8,
                8,
                MIN_SERVER_RESPONSE_LIMIT_BYTES,
                MIN_SERVER_RESPONSE_LIMIT_BYTES,
            )
            .unwrap(),
        );
        let mut request = request(r#"{"value":"oversized"}"#);
        request.extensions_mut().insert(policy);
        let error = BoundedJson::<Payload>::from_request(request, &())
            .await
            .unwrap_err();

        assert_eq!(error.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body = error.into_body().collect().await.unwrap().to_bytes();
        let body = std::str::from_utf8(&body).unwrap();
        assert!(body.contains("request_body_too_large"));
        assert!(!body.contains("oversized"));
    }

    #[tokio::test]
    async fn bounded_json_distinguishes_malformed_json_and_media_types() {
        let malformed = BoundedJson::<Payload>::from_request(request("secret-not-json"), &())
            .await
            .unwrap_err();
        assert_eq!(malformed.status(), StatusCode::BAD_REQUEST);
        let malformed_body = malformed.into_body().collect().await.unwrap().to_bytes();
        assert!(
            !std::str::from_utf8(&malformed_body)
                .unwrap()
                .contains("secret-not-json")
        );

        let without_content_type = Request::builder()
            .body(Body::from(r#"{"value":"ok"}"#))
            .unwrap();
        let unsupported = BoundedJson::<Payload>::from_request(without_content_type, &())
            .await
            .unwrap_err();
        assert_eq!(unsupported.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }

    #[tokio::test]
    async fn bounded_json_debug_redacts_extracted_payload() {
        let extracted = BoundedJson::<serde_json::Value>::from_request(
            request(r#"{"prompt":"canary-user-secret","token":"canary-api-key"}"#),
            &(),
        )
        .await
        .unwrap();
        let debug = format!("{extracted:?}");
        assert!(debug.contains("REDACTED"));
        assert!(!debug.contains("canary-user-secret"));
        assert!(!debug.contains("canary-api-key"));
    }
}
