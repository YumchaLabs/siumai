//! Axum chat endpoint compatible with Vercel AI SDK `@ai-sdk/react` `useChat` (UI Stream v1).
//!
//! Check with: `cargo check -p siumai --example axum_ui_stream --no-default-features --features openai,server-ui`

use axum::Router;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use serde::Deserialize;
use siumai::prelude::*;
use siumai::server::axum::BoundedJson;
use siumai::server::ui_stream::{
    UiMessage, convert_ui_messages_to_model_messages, into_ui_message_sse_response,
};

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<UiMessage>,
}

async fn chat_handler(BoundedJson(payload): BoundedJson<ChatRequest>) -> Response {
    let model_messages = match convert_ui_messages_to_model_messages(&payload.messages) {
        Ok(messages) => messages,
        Err(err) => return (StatusCode::BAD_REQUEST, err.to_string()).into_response(),
    };

    match stream_text(openai("gpt-6.2-sol"))
        .messages(model_messages)
        .await
    {
        Ok(stream) => into_ui_message_sse_response(stream),
        Err(err) => (StatusCode::BAD_GATEWAY, err.to_string()).into_response(),
    }
}

#[tokio::main]
async fn main() {
    let _app: Router = Router::new().route("/api/chat", post(chat_handler));
    println!("Axum router ready for Vercel AI SDK useChat (x-vercel-ai-ui-message-stream: v1).");
}
