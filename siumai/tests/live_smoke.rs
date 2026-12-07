//! Opt-in live integration smoke tests against real provider APIs.
//!
//! Every test in this file is marked `#[ignore]` and skips gracefully when the
//! corresponding provider environment variable is not set. Never hardcode API
//! keys, private URLs, or proxy addresses here; rely on standard environment
//! variables (`OPENAI_API_KEY`, `GEMINI_API_KEY` or `GOOGLE_API_KEY`,
//! `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, and optional `HTTP_PROXY`/`HTTPS_PROXY`).
//!
//! Run explicitly with:
//! ```bash
//! cargo nextest run -p siumai --test live_smoke --all-features --run-ignored only --no-capture
//! ```

#[cfg(any(
    all(feature = "openai", feature = "runtime"),
    all(feature = "google", feature = "runtime"),
    all(feature = "deepseek", feature = "runtime"),
    all(feature = "openrouter", feature = "runtime"),
    all(feature = "server", feature = "openai"),
    all(feature = "server", feature = "google"),
    all(feature = "server", feature = "deepseek"),
))]
fn env_present(name: &str) -> bool {
    std::env::var(name)
        .map(|value| !value.trim().is_empty())
        .unwrap_or(false)
}

#[cfg(all(feature = "openai", feature = "runtime"))]
#[tokio::test]
#[ignore = "live network test requiring OPENAI_API_KEY"]
async fn live_openai_responses_text_and_streaming() {
    use futures::StreamExt;
    use siumai::prelude::*;

    if !env_present("OPENAI_API_KEY") {
        eprintln!("skipping live_openai_responses_text_and_streaming: OPENAI_API_KEY unset");
        return;
    }

    let result = generate_text(openai("gpt-4o-mini"))
        .prompt("Reply with exactly: SIUMAI-OK")
        .max_tokens(16)
        .await
        .expect("OpenAI generate_text failed");
    assert!(
        result.text().contains("SIUMAI"),
        "expected OpenAI response to contain the SIUMAI marker"
    );

    let mut stream = stream_text(openai("gpt-4o-mini"))
        .prompt("Count 1 2 3 separated by spaces.")
        .max_tokens(24)
        .await
        .expect("OpenAI stream_text setup failed");
    let mut streamed = String::new();
    {
        let mut chunks = Box::pin(stream.text_stream());
        while let Some(chunk) = chunks.next().await {
            streamed.push_str(&chunk.expect("OpenAI text delta failed"));
        }
    }
    let finished = stream.finish().await.expect("OpenAI stream finish failed");
    assert!(
        !streamed.trim().is_empty(),
        "expected non-empty OpenAI stream output"
    );
    assert!(!finished.total_usage().output_tokens.is_unknown());
}

#[cfg(all(feature = "google", feature = "runtime"))]
#[tokio::test]
#[ignore = "live network test requiring GEMINI_API_KEY or GOOGLE_API_KEY"]
async fn live_gemini_interactions_text_and_streaming() {
    use futures::StreamExt;
    use siumai::prelude::*;

    if !env_present("GEMINI_API_KEY") && !env_present("GOOGLE_API_KEY") {
        eprintln!(
            "skipping live_gemini_interactions_text_and_streaming: GEMINI_API_KEY/GOOGLE_API_KEY unset"
        );
        return;
    }

    let model_id = std::env::var("SIUMAI_LIVE_GEMINI_MODEL")
        .unwrap_or_else(|_| "gemini-3.5-flash-lite".to_owned());

    let result = generate_text(gemini(model_id.clone()))
        .prompt("Reply with exactly: GEMINI-OK")
        .max_tokens(32)
        .await
        .expect("Gemini generate_text failed");
    assert!(
        !result.text().trim().is_empty(),
        "expected non-empty Gemini response"
    );

    let mut stream = stream_text(gemini(model_id))
        .prompt("Count 1 2 3 separated by spaces.")
        .max_tokens(64)
        .await
        .expect("Gemini stream_text setup failed");
    let mut streamed = String::new();
    {
        let mut chunks = Box::pin(stream.text_stream());
        while let Some(chunk) = chunks.next().await {
            streamed.push_str(&chunk.expect("Gemini text delta failed"));
        }
    }
    let _finished = stream.finish().await.expect("Gemini stream finish failed");
    assert!(
        !streamed.trim().is_empty(),
        "expected non-empty Gemini stream output"
    );
}

#[cfg(all(feature = "deepseek", feature = "runtime"))]
#[tokio::test]
#[ignore = "live network test requiring DEEPSEEK_API_KEY"]
async fn live_deepseek_chat() {
    use siumai::prelude::*;
    use siumai::providers::deepseek::models::DEEPSEEK_FLASH;

    if !env_present("DEEPSEEK_API_KEY") {
        eprintln!("skipping live_deepseek_chat: DEEPSEEK_API_KEY unset");
        return;
    }

    let model_id =
        std::env::var("SIUMAI_LIVE_DEEPSEEK_MODEL").unwrap_or_else(|_| DEEPSEEK_FLASH.to_string());
    let result = generate_text(deepseek(model_id))
        .prompt("Reply with exactly: DEEPSEEK-OK")
        .max_tokens(256)
        .await
        .expect("DeepSeek generate_text failed");
    assert!(!result.text().trim().is_empty());
}

#[cfg(all(feature = "openrouter", feature = "runtime"))]
#[tokio::test]
#[ignore = "live network test requiring OPENROUTER_API_KEY"]
async fn live_openrouter_chat() {
    use siumai::prelude::*;

    if !env_present("OPENROUTER_API_KEY") {
        eprintln!("skipping live_openrouter_chat: OPENROUTER_API_KEY unset");
        return;
    }

    let result = generate_text(openrouter("openai/gpt-4o-mini"))
        .prompt("Reply with exactly: OPENROUTER-OK")
        .max_tokens(16)
        .await
        .expect("OpenRouter generate_text failed");
    assert!(!result.text().trim().is_empty());
}

#[cfg(all(feature = "server", feature = "openai"))]
#[tokio::test]
#[ignore = "live cross-protocol network test requiring OPENAI_API_KEY"]
async fn live_cross_protocol_openai_to_anthropic_and_gemini_sse() {
    use futures::StreamExt;
    use siumai::prelude::*;
    use siumai::server::{
        MessagesProjectionMode, encode_language_stream_as_anthropic_sse_with_mode,
        encode_language_stream_as_gemini_sse,
    };

    if !env_present("OPENAI_API_KEY") {
        eprintln!(
            "skipping live_cross_protocol_openai_to_anthropic_and_gemini_sse: OPENAI_API_KEY unset"
        );
        return;
    }

    let model = openai("gpt-4o-mini").resolve().expect("resolve OpenAI");
    let mut request = LanguageRequest::new(vec![Message::user("Reply with 2 words: hello bridge")]);
    request.generation.max_output_tokens = Some(24);

    let anth_stream = model
        .stream(request.clone(), CallOptions::default())
        .await
        .expect("OpenAI stream setup");
    let anth_body: String = encode_language_stream_as_anthropic_sse_with_mode(
        anth_stream,
        "claude-sonnet-4-6",
        MessagesProjectionMode::CrossProtocol,
    )
    .map(|frame| String::from_utf8_lossy(&frame.expect("Anthropic SSE frame")).into_owned())
    .collect::<Vec<_>>()
    .await
    .concat();
    assert!(anth_body.contains("event: message_start\n"));
    assert!(anth_body.contains("event: content_block_delta\n"));
    assert!(anth_body.contains("\"text_delta\""));
    assert!(anth_body.contains("event: message_stop\n"));

    let gem_stream = model
        .stream(request, CallOptions::default())
        .await
        .expect("OpenAI stream setup");
    let gem_body: String = encode_language_stream_as_gemini_sse(gem_stream, "gemini-2.5-flash")
        .map(|frame| String::from_utf8_lossy(&frame.expect("Gemini SSE frame")).into_owned())
        .collect::<Vec<_>>()
        .await
        .concat();
    assert!(gem_body.contains("\"candidates\""));
    assert!(gem_body.contains("\"text\""));
    assert!(gem_body.contains("\"finishReason\":\"STOP\""));
}

#[cfg(all(feature = "server", feature = "google"))]
#[tokio::test]
#[ignore = "live cross-protocol network test requiring GEMINI_API_KEY or GOOGLE_API_KEY"]
async fn live_cross_protocol_gemini_to_openai_responses_and_anthropic_sse() {
    use futures::StreamExt;
    use siumai::prelude::*;
    use siumai::server::{
        MessagesProjectionMode, encode_language_stream_as_anthropic_sse_with_mode,
        encode_language_stream_as_openai_responses_sse,
    };

    if !env_present("GEMINI_API_KEY") && !env_present("GOOGLE_API_KEY") {
        eprintln!(
            "skipping live_cross_protocol_gemini_to_openai_responses_and_anthropic_sse: GEMINI_API_KEY/GOOGLE_API_KEY unset"
        );
        return;
    }

    let model_id = std::env::var("SIUMAI_LIVE_GEMINI_MODEL")
        .unwrap_or_else(|_| "gemini-3.5-flash-lite".to_owned());
    let model = gemini(model_id).resolve().expect("resolve Gemini");
    let mut request = LanguageRequest::new(vec![Message::user("Reply with 2 words: hi siumai")]);
    request.generation.max_output_tokens = Some(128);

    let resp_stream = model
        .stream(request.clone(), CallOptions::default())
        .await
        .expect("Gemini stream setup");
    let resp_body: String = encode_language_stream_as_openai_responses_sse(resp_stream, "gpt-5")
        .map(|frame| String::from_utf8_lossy(&frame.expect("Responses SSE frame")).into_owned())
        .collect::<Vec<_>>()
        .await
        .concat();
    assert!(resp_body.contains("event: response.created\n"));
    assert!(resp_body.contains("event: response.output_text.delta\n"));
    assert!(resp_body.contains("event: response.completed\n"));

    let anth_stream = model
        .stream(request, CallOptions::default())
        .await
        .expect("Gemini stream setup");
    let anth_body: String = encode_language_stream_as_anthropic_sse_with_mode(
        anth_stream,
        "claude-sonnet-4-6",
        MessagesProjectionMode::CrossProtocol,
    )
    .map(|frame| String::from_utf8_lossy(&frame.expect("Anthropic SSE frame")).into_owned())
    .collect::<Vec<_>>()
    .await
    .concat();
    assert!(anth_body.contains("event: message_start\n"));
    assert!(anth_body.contains("event: content_block_delta\n"));
    assert!(anth_body.contains("\"text_delta\""));
    assert!(anth_body.contains("event: message_stop\n"));
}

#[cfg(all(feature = "server", feature = "deepseek"))]
#[tokio::test]
#[ignore = "live cross-protocol network test requiring DEEPSEEK_API_KEY"]
async fn live_cross_protocol_deepseek_to_openai_responses_sse() {
    use futures::StreamExt;
    use siumai::prelude::*;
    use siumai::providers::deepseek::models::DEEPSEEK_FLASH;
    use siumai::server::encode_language_stream_as_openai_responses_sse;

    if !env_present("DEEPSEEK_API_KEY") {
        eprintln!(
            "skipping live_cross_protocol_deepseek_to_openai_responses_sse: DEEPSEEK_API_KEY unset"
        );
        return;
    }

    let model_id =
        std::env::var("SIUMAI_LIVE_DEEPSEEK_MODEL").unwrap_or_else(|_| DEEPSEEK_FLASH.to_string());
    let model = deepseek(model_id.as_str())
        .resolve()
        .expect("resolve DeepSeek");
    let mut request = LanguageRequest::new(vec![Message::user("Reply with 2 words: deepseek ok")]);
    request.generation.max_output_tokens = Some(256);

    let stream = model
        .stream(request, CallOptions::default())
        .await
        .expect("DeepSeek stream setup");
    let body: String = encode_language_stream_as_openai_responses_sse(stream, &model_id)
        .map(|frame| String::from_utf8_lossy(&frame.expect("Responses SSE frame")).into_owned())
        .collect::<Vec<_>>()
        .await
        .concat();
    assert!(body.contains("event: response.created\n"));
    assert!(body.contains("event: response.output_text.delta\n"));
    assert!(body.contains("event: response.completed\n"));
}
