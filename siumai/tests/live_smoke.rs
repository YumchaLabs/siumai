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
//! cargo nextest run -p siumai --test live_smoke --no-default-features --features "runtime all-providers" --run-ignored only --no-capture
//! ```

#![deny(unsafe_code)]

#[cfg(any(
    all(feature = "openai", feature = "runtime"),
    all(feature = "google", feature = "runtime"),
    all(feature = "deepseek", feature = "runtime"),
    all(feature = "openrouter", feature = "runtime"),
    all(feature = "xai", feature = "runtime"),
    all(feature = "groq", feature = "runtime"),
    all(feature = "moonshotai", feature = "runtime"),
    feature = "elevenlabs",
    feature = "google",
    feature = "openai",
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
        .expect("OpenAI generate_text failed")
        .into_completed()
        .expect("run completed");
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
    let finished = stream
        .finish()
        .await
        .expect("OpenAI stream finish failed")
        .into_completed()
        .expect("run completed");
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
        .expect("Gemini generate_text failed")
        .into_completed()
        .expect("run completed");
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
    let _finished = stream
        .finish()
        .await
        .expect("Gemini stream finish failed")
        .into_completed()
        .expect("run completed");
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
        .expect("DeepSeek generate_text failed")
        .into_completed()
        .expect("run completed");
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
        .expect("OpenRouter generate_text failed")
        .into_completed()
        .expect("run completed");
    assert!(!result.text().trim().is_empty());
}

#[cfg(all(feature = "server", feature = "openai"))]
#[tokio::test]
#[ignore = "live cross-protocol network test requiring OPENAI_API_KEY"]
async fn live_cross_protocol_openai_to_anthropic_and_gemini_sse() {
    use futures::StreamExt;
    use siumai::LanguageRequest;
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
    use siumai::LanguageRequest;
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
    use siumai::LanguageRequest;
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

#[cfg(all(feature = "openai", feature = "runtime"))]
#[tokio::test]
#[ignore = "live network test requiring OPENAI_API_KEY"]
async fn live_openai_wave10_gpt_6_2_sol() {
    use futures::StreamExt;
    use siumai::prelude::*;
    use siumai::providers::openai::models::GPT_6_2_SOL;

    if !env_present("OPENAI_API_KEY") {
        eprintln!("skipping live_openai_wave10_gpt_6_2_sol: OPENAI_API_KEY unset");
        return;
    }

    let model_id =
        std::env::var("SIUMAI_LIVE_OPENAI_MODEL").unwrap_or_else(|_| GPT_6_2_SOL.to_owned());
    let result = generate_text(openai(model_id.clone()))
        .prompt("Reply with exactly: SOL-OK")
        .max_tokens(128)
        .await
        .expect("OpenAI GPT-6.2 Sol generate_text failed")
        .into_completed()
        .expect("run completed");
    assert!(
        !result.text().trim().is_empty(),
        "expected non-empty OpenAI GPT-6.2 Sol response"
    );

    let mut stream = stream_text(openai(model_id))
        .prompt("Count 1 2 3 separated by spaces.")
        .max_tokens(128)
        .await
        .expect("OpenAI GPT-6.2 Sol stream_text setup failed");
    let mut streamed = String::new();
    {
        let mut chunks = Box::pin(stream.text_stream());
        while let Some(chunk) = chunks.next().await {
            streamed.push_str(&chunk.expect("OpenAI GPT-6.2 Sol text delta failed"));
        }
    }
    let _finished = stream
        .finish()
        .await
        .expect("OpenAI GPT-6.2 Sol stream finish failed")
        .into_completed()
        .expect("run completed");
    assert!(
        !streamed.trim().is_empty(),
        "expected non-empty OpenAI GPT-6.2 Sol stream output"
    );
}

#[cfg(all(feature = "xai", feature = "runtime"))]
#[tokio::test]
#[ignore = "live network test requiring XAI_API_KEY"]
async fn live_xai_responses_and_streaming() {
    use futures::StreamExt;
    use siumai::prelude::*;
    use siumai::providers::xai::models::language::GROK_4_7;

    if !env_present("XAI_API_KEY") {
        eprintln!("skipping live_xai_responses_and_streaming: XAI_API_KEY unset");
        return;
    }

    let model_id = std::env::var("SIUMAI_LIVE_XAI_MODEL").unwrap_or_else(|_| GROK_4_7.to_owned());
    let result = generate_text(xai(model_id.clone()))
        .prompt("Reply with exactly: XAI-OK")
        .max_tokens(128)
        .await
        .expect("xAI generate_text failed")
        .into_completed()
        .expect("run completed");
    assert!(
        !result.text().trim().is_empty(),
        "expected non-empty xAI response"
    );

    let mut stream = stream_text(xai(model_id))
        .prompt("Count 1 2 3 separated by spaces.")
        .max_tokens(128)
        .await
        .expect("xAI stream_text setup failed");
    let mut streamed = String::new();
    {
        let mut chunks = Box::pin(stream.text_stream());
        while let Some(chunk) = chunks.next().await {
            streamed.push_str(&chunk.expect("xAI text delta failed"));
        }
    }
    let _finished = stream
        .finish()
        .await
        .expect("xAI stream finish failed")
        .into_completed()
        .expect("run completed");
    assert!(
        !streamed.trim().is_empty(),
        "expected non-empty xAI stream output"
    );
}

#[cfg(all(feature = "groq", feature = "runtime"))]
#[tokio::test]
#[ignore = "live network test requiring GROQ_API_KEY"]
async fn live_groq_chat_and_streaming() {
    use futures::StreamExt;
    use siumai::prelude::*;
    use siumai::providers::groq::models::language::GPT_OSS_20B;

    if !env_present("GROQ_API_KEY") {
        eprintln!("skipping live_groq_chat_and_streaming: GROQ_API_KEY unset");
        return;
    }

    let model_id =
        std::env::var("SIUMAI_LIVE_GROQ_MODEL").unwrap_or_else(|_| GPT_OSS_20B.to_owned());
    let result = generate_text(groq(model_id.clone()))
        .prompt("Reply with exactly: GROQ-OK")
        .max_tokens(256)
        .await
        .expect("Groq generate_text failed")
        .into_completed()
        .expect("run completed");
    assert!(
        !result.text().trim().is_empty(),
        "expected non-empty Groq response"
    );

    let mut stream = stream_text(groq(model_id))
        .prompt("Count 1 2 3 separated by spaces.")
        .max_tokens(256)
        .await
        .expect("Groq stream_text setup failed");
    let mut streamed = String::new();
    {
        let mut chunks = Box::pin(stream.text_stream());
        while let Some(chunk) = chunks.next().await {
            streamed.push_str(&chunk.expect("Groq text delta failed"));
        }
    }
    let _finished = stream
        .finish()
        .await
        .expect("Groq stream finish failed")
        .into_completed()
        .expect("run completed");
    assert!(
        !streamed.trim().is_empty(),
        "expected non-empty Groq stream output"
    );
}

#[cfg(all(feature = "moonshotai", feature = "runtime"))]
#[tokio::test]
#[ignore = "live network test requiring MOONSHOT_API_KEY"]
async fn live_moonshotai_chat_and_streaming() {
    use futures::StreamExt;
    use siumai::prelude::*;
    use siumai::providers::moonshotai::{
        MoonshotCredential, MoonshotProvider, models::KIMI_K3_1_PRO,
    };
    use siumai::{LanguageModel, ReplayDomain, ReplayDomainId};

    if !env_present("MOONSHOT_API_KEY") {
        eprintln!("skipping live_moonshotai_chat_and_streaming: MOONSHOT_API_KEY unset");
        return;
    }

    let model_id =
        std::env::var("SIUMAI_LIVE_MOONSHOT_MODEL").unwrap_or_else(|_| KIMI_K3_1_PRO.to_owned());
    let model: std::sync::Arc<dyn LanguageModel> = if let Ok(base_url) =
        std::env::var("SIUMAI_LIVE_MOONSHOT_BASE_URL")
        && !base_url.trim().is_empty()
    {
        let key = std::env::var("MOONSHOT_API_KEY").unwrap();
        let provider = MoonshotProvider::builder(MoonshotCredential::api_key(key))
            .with_base_url(&base_url)
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("live-smoke-moonshot").expect("valid replay domain id"),
            ))
            .build()
            .expect("build custom MoonshotAI provider");
        std::sync::Arc::new(provider.language(model_id).expect("resolve Moonshot model"))
    } else {
        moonshotai(model_id)
            .resolve()
            .expect("resolve Moonshot model")
    };

    let result = generate_text(model.clone())
        .prompt("Reply with exactly: KIMI-OK")
        .max_tokens(512)
        .await
        .expect("MoonshotAI generate_text failed")
        .into_completed()
        .expect("run completed");
    assert!(
        !result.text().trim().is_empty(),
        "expected non-empty MoonshotAI response"
    );

    let mut stream = stream_text(model)
        .prompt("Count 1 2 3 separated by spaces.")
        .max_tokens(512)
        .await
        .expect("MoonshotAI stream_text setup failed");
    let mut streamed = String::new();
    {
        let mut chunks = Box::pin(stream.text_stream());
        while let Some(chunk) = chunks.next().await {
            streamed.push_str(&chunk.expect("MoonshotAI text delta failed"));
        }
    }
    let _finished = stream
        .finish()
        .await
        .expect("MoonshotAI stream finish failed")
        .into_completed()
        .expect("run completed");
    assert!(
        !streamed.trim().is_empty(),
        "expected non-empty MoonshotAI stream output"
    );
}

#[cfg(feature = "elevenlabs")]
#[tokio::test]
#[ignore = "live network test requiring ELEVENLABS_API_KEY"]
async fn live_elevenlabs_speech() {
    use siumai::prelude::*;
    use siumai::providers::elevenlabs::models::{DEFAULT_VOICE, ELEVEN_FLASH_V2_5};

    if !env_present("ELEVENLABS_API_KEY") {
        eprintln!("skipping live_elevenlabs_speech: ELEVENLABS_API_KEY unset");
        return;
    }

    let model_id = std::env::var("SIUMAI_LIVE_ELEVENLABS_MODEL")
        .unwrap_or_else(|_| ELEVEN_FLASH_V2_5.to_owned());
    let response = generate_speech(elevenlabs::speech(model_id))
        .text("Hello from Siumai.")
        .voice(DEFAULT_VOICE)
        .await
        .expect("ElevenLabs generate_speech failed");
    assert!(
        response.media_type.starts_with("audio/"),
        "expected audio media type, got {}",
        response.media_type
    );
    assert!(
        response.audio.len() > 256,
        "expected non-trivial audio payload, got {} bytes",
        response.audio.len()
    );
}

#[cfg(feature = "google")]
#[tokio::test]
#[ignore = "live network test requiring GEMINI_API_KEY or GOOGLE_API_KEY"]
async fn live_gemini_wave10_search_citations() {
    use siumai::LanguageRequest;
    use siumai::prelude::*;
    use siumai::providers::google::{
        models::GEMINI_3_5_FLASH_LITE,
        options::{GeminiInteractionsControls, GeminiInteractionsHostedTool},
    };

    if !env_present("GEMINI_API_KEY") && !env_present("GOOGLE_API_KEY") {
        eprintln!(
            "skipping live_gemini_wave10_search_citations: GEMINI_API_KEY/GOOGLE_API_KEY unset"
        );
        return;
    }

    let search_model_id = std::env::var("SIUMAI_LIVE_GEMINI_SEARCH_MODEL")
        .unwrap_or_else(|_| GEMINI_3_5_FLASH_LITE.to_owned());
    let model = gemini(search_model_id)
        .resolve()
        .expect("resolve Gemini search model");
    let options = GeminiInteractionsControls::new().with_hosted_tools(vec![
        GeminiInteractionsHostedTool::GoogleSearch {
            search_types: Vec::new(),
        },
    ]);
    let call = CallOptions::default()
        .with_provider_options_for(model.as_ref(), &options)
        .expect("bind Gemini Interactions search options");
    let mut request = LanguageRequest::new(vec![Message::user(
        "What is the official homepage URL of the Rust programming language? Answer in one short sentence.",
    )]);
    request.generation.max_output_tokens = Some(256);
    let response = model
        .generate(request, call)
        .await
        .expect("Gemini Interactions Google Search generate failed");
    let has_text = response
        .content()
        .iter()
        .any(|part| matches!(part, ContentPart::Text { text } if !text.trim().is_empty()));
    assert!(has_text, "expected non-empty Gemini Search response text");
    let citation_count = response
        .content()
        .iter()
        .filter(|part| matches!(part, ContentPart::Citation(_)))
        .count();
    eprintln!("Gemini Interactions Google Search returned {citation_count} inline citation(s)");
}

#[cfg(feature = "google")]
#[tokio::test]
#[ignore = "live network test requiring GEMINI_API_KEY or GOOGLE_API_KEY"]
async fn live_gemini_wave10_tts() {
    use siumai::prelude::*;
    use siumai::providers::google::models::GEMINI_3_8_FLASH_TTS;

    if !env_present("GEMINI_API_KEY") && !env_present("GOOGLE_API_KEY") {
        eprintln!("skipping live_gemini_wave10_tts: GEMINI_API_KEY/GOOGLE_API_KEY unset");
        return;
    }

    let tts_model_id = std::env::var("SIUMAI_LIVE_GEMINI_TTS_MODEL")
        .unwrap_or_else(|_| GEMINI_3_8_FLASH_TTS.to_owned());
    let speech = generate_speech(gemini::speech(tts_model_id))
        .text("Hello from Siumai.")
        .voice("Kore")
        .await
        .expect("Gemini Interactions TTS generate_speech failed");
    assert!(
        speech.media_type.starts_with("audio/"),
        "expected audio media type, got {}",
        speech.media_type
    );
    assert!(
        speech.audio.len() > 256,
        "expected non-trivial Gemini TTS audio, got {} bytes",
        speech.audio.len()
    );
    eprintln!(
        "Gemini Interactions TTS succeeded: media_type={}, bytes={}",
        speech.media_type,
        speech.audio.len()
    );
}

#[cfg(feature = "openai")]
#[tokio::test]
#[ignore = "live network test requiring SIUMAI_LIVE_IMAGE_BASE_URL and SIUMAI_LIVE_IMAGE_API_KEY"]
async fn live_openai_compatible_gpt_image() {
    use siumai::providers::openai::images::{
        OpenAiImageBackground, OpenAiImageGenerationQuality, OpenAiImageOptions,
    };
    use siumai::providers::openai::{OpenAiCredential, OpenAiProvider};
    use siumai::transport::EndpointConfig;
    use siumai::{CallOptions, ImageModel, ImageRequest, MediaData, ReplayDomain, ReplayDomainId};

    if !env_present("SIUMAI_LIVE_IMAGE_BASE_URL") || !env_present("SIUMAI_LIVE_IMAGE_API_KEY") {
        eprintln!(
            "skipping live_openai_compatible_gpt_image: SIUMAI_LIVE_IMAGE_BASE_URL/SIUMAI_LIVE_IMAGE_API_KEY unset"
        );
        return;
    }

    let base_url = std::env::var("SIUMAI_LIVE_IMAGE_BASE_URL").unwrap();
    let api_key = std::env::var("SIUMAI_LIVE_IMAGE_API_KEY").unwrap();
    let model_id = std::env::var("SIUMAI_LIVE_IMAGE_MODEL")
        .unwrap_or_else(|_| "gpt-image-2.6-flare-h".to_owned());

    let endpoint = EndpointConfig::public_or_loopback(&base_url).expect("valid image endpoint");
    let provider = OpenAiProvider::builder(OpenAiCredential::api_key(api_key))
        .with_endpoint(endpoint)
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("live-smoke-image").expect("valid replay domain id"),
        ))
        .build()
        .expect("build OpenAI image provider");
    let model = provider.image(model_id).expect("resolve image model");

    let request = ImageRequest::new(
        "Minimalist crisp flat vector-style app icon of a smiling golden siu mai dumpling in a bamboo steamer basket, centered with clean padding",
    )
    .expect("valid prompt")
    .with_size(1024, 1024)
    .expect("valid size");
    let options = OpenAiImageOptions::new()
        .with_quality(OpenAiImageGenerationQuality::Low)
        .with_background(OpenAiImageBackground::Transparent);
    let call = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("bind OpenAiImageOptions");

    let response = model
        .generate_image(request, call)
        .await
        .expect("OpenAI-compatible GPT image generation failed");
    assert_eq!(response.images.len(), 1);
    let MediaData::Bytes(bytes) = &response.images[0].data else {
        panic!("expected inline image bytes from GPT image model");
    };
    assert!(
        bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "expected valid PNG header, got media_type={}",
        response.images[0].media_type
    );
    assert!(
        bytes.len() > 4096,
        "expected non-trivial PNG output, got {} bytes",
        bytes.len()
    );
    eprintln!(
        "GPT image generation succeeded: media_type={}, bytes={}",
        response.images[0].media_type,
        bytes.len()
    );

    if let Ok(out_path) = std::env::var("SIUMAI_LIVE_IMAGE_OUT")
        && !out_path.trim().is_empty()
    {
        if let Some(parent) = std::path::Path::new(&out_path).parent() {
            std::fs::create_dir_all(parent).expect("create image output parent dir");
        }
        std::fs::write(&out_path, bytes).expect("write generated PNG for visual inspection");
    }
}
