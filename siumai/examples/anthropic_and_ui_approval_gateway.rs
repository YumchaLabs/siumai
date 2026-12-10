//! Serve Anthropic Messages JSON/SSE and Vercel UI Message Stream v1 on localhost:3000.
//!
//! `cargo run -p siumai --example anthropic_and_ui_approval_gateway --no-default-features --features server,runtime`
//!
//! POST this body as JSON to `/v1/messages`. Set `stream` to `true` for SSE.
//!
//! ```json
//! {"model":"demo-model","max_tokens":64,"messages":[{"role":"user","content":"Hello"}],"stream":false}
//! ```
//!
//! POST this body as JSON to `/api/chat` to receive a `tool-approval-request`.
//!
//! ```json
//! {"messages":[{"id":"user-1","role":"user","parts":[{"type":"text","text":"When does Central close?"}]}]}
//! ```
//!
//! To try approval ingress, add an assistant message with a `tool-lookup_hours` part whose
//! `state` is `approval-responded`. Include `toolCallId` and `approval.id` from the stream, the
//! original `input`, and `approval.approved`. The response streams an acknowledgement of the
//! parsed decisions. The host owns authorization and tool execution.

use std::net::Ipv4Addr;
use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::Response;
use axum::routing::post;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;
use siumai::prelude::*;
use siumai::server::axum::BoundedJson;
use siumai::server::{
    ServerGateway, UiMessage, UiStreamOptions, convert_ui_messages_to_model_messages,
    extract_ui_approval_decisions, into_anthropic_messages_json_response,
    into_anthropic_messages_sse_response, into_ui_message_sse_response,
    into_ui_message_sse_response_with_options,
};
use siumai::testing::MockLanguageModel;
use siumai::{LanguageCompletionReason, LanguageRequest, LanguageResponse};

const PUBLIC_MODEL: &str = "demo-model";

#[derive(Deserialize)]
struct MessagesRequest {
    model: String,
    max_tokens: u64,
    messages: Vec<TextMessage>,
    #[serde(default)]
    stream: bool,
}

#[derive(Deserialize)]
#[serde(tag = "role", rename_all = "lowercase")]
enum TextMessage {
    User { content: String },
    Assistant { content: String },
}

async fn anthropic_messages(
    State(gateway): State<ServerGateway>,
    BoundedJson(input): BoundedJson<MessagesRequest>,
) -> Result<Response, StatusCode> {
    if input.model != PUBLIC_MODEL || input.max_tokens == 0 || input.messages.is_empty() {
        return Err(StatusCode::BAD_REQUEST);
    }
    let messages = input.messages.into_iter().map(|message| match message {
        TextMessage::User { content } => Message::user(content),
        TextMessage::Assistant { content } => Message::assistant(content),
    });
    let request = LanguageRequest::new(messages.collect()).with_max_output_tokens(input.max_tokens);
    if input.stream {
        let stream = gateway
            .stream(request, CallOptions::default())
            .await
            .map_err(|_| StatusCode::BAD_GATEWAY)?;
        Ok(into_anthropic_messages_sse_response(stream, PUBLIC_MODEL))
    } else {
        let response = gateway
            .generate(request, CallOptions::default())
            .await
            .map_err(|_| StatusCode::BAD_GATEWAY)?;
        Ok(into_anthropic_messages_json_response(
            &response,
            PUBLIC_MODEL,
        ))
    }
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<UiMessage>,
}

#[derive(Deserialize, JsonSchema)]
struct Lookup {
    branch: String,
}

async fn ui_chat(BoundedJson(input): BoundedJson<ChatRequest>) -> Result<Response, StatusCode> {
    let decisions =
        extract_ui_approval_decisions(&input.messages).map_err(|_| StatusCode::BAD_REQUEST)?;
    if !decisions.is_empty() {
        // Authorization belongs to the host. Match an authenticated actor and the approval ID
        // to the stored run, step, and frozen tool call before executing anything.
        let approved = decisions
            .iter()
            .filter(|decision| decision.approved)
            .count();
        let acknowledgement = format!(
            "Parsed {} approval decision(s), with {approved} approved.",
            decisions.len()
        );
        let stream = stream_text(MockLanguageModel::new().with_text(acknowledgement))
            .prompt("Acknowledge receipt of the approval decisions.")
            .await
            .map_err(|_| StatusCode::BAD_GATEWAY)?;
        return Ok(into_ui_message_sse_response(stream));
    }

    let messages = convert_ui_messages_to_model_messages(&input.messages)
        .map_err(|_| StatusCode::BAD_REQUEST)?;
    let model =
        MockLanguageModel::new().with_tool_call("lookup_hours", json!({"branch": "Central"}));
    let lookup = Tool::typed(
        "lookup_hours",
        "Look up a branch's opening hours",
        |args: Lookup| async move {
            Ok::<_, std::convert::Infallible>(format!("{} is open until 18:00.", args.branch))
        },
    )
    .read_only()
    .needs_approval();
    // The default approval decider suspends the run for external approval.
    let agent = Agent::builder(model)
        .tool(lookup)
        .build()
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let stream = agent
        .stream(messages)
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(into_ui_message_sse_response_with_options(
        stream,
        UiStreamOptions::default(),
    ))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let reply = LanguageResponse::completed(
        vec![ContentPart::text("Hello from the offline model.")],
        LanguageCompletionReason::Stop,
        Usage::default().with_input_tokens(4).with_output_tokens(7),
    )?;
    let model = MockLanguageModel::new().with_handler(move |_, _| Ok(reply.clone()));
    let app = Router::new()
        .route("/v1/messages", post(anthropic_messages))
        .route("/api/chat", post(ui_chat))
        .with_state(ServerGateway::new(Arc::new(model)));

    let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 3000)).await?;
    println!("POST to http://localhost:3000/v1/messages or /api/chat");
    axum::serve(listener, app).await?;
    Ok(())
}
