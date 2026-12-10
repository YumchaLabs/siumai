//! Observe a cache hit and rechunk a scripted stream without a provider or credentials.
//!
//! `cargo run -p siumai --example middleware_and_testing --no-default-features --features runtime`

#![deny(unsafe_code)]

use std::sync::Arc;

use futures::TryStreamExt;
use siumai::middleware::{
    CacheMiddleware, GuardrailDecision, GuardrailMiddleware, InMemoryResponseCache,
    TelemetryMiddleware, TracingMiddleware, wrap_language_model,
};
use siumai::prelude::*;
use siumai::runtime::SmoothStreamOptions;
use siumai::testing::MockLanguageModel;

#[tokio::main]
async fn main() -> Result<(), Error> {
    let mock = MockLanguageModel::new()
        .with_text("The service is ready.")
        .with_chunks(["Rust re", "wards care", "ful design."]);
    let cache = Arc::new(InMemoryResponseCache::new(8));
    let model = wrap_language_model(mock.clone())
        .layer(TracingMiddleware::new())
        .layer(TelemetryMiddleware::new(|event| {
            println!(
                "Model call finished: stream={}, error={:?}",
                event.is_stream, event.error_kind
            );
        }))
        .layer(
            GuardrailMiddleware::builder()
                .before_request(|request, _| {
                    if request.messages.len() <= 4 {
                        GuardrailDecision::Allow
                    } else {
                        GuardrailDecision::Reject {
                            reason: "This demo accepts at most four messages".into(),
                        }
                    }
                })
                .build(),
        )
        .layer(CacheMiddleware::new(cache.clone()));

    for _ in 0..2 {
        let result = generate_text(model.clone())
            .prompt("Report service status.")
            .temperature(0.0)
            .await?
            .into_completed()?;
        assert_eq!(result.text(), "The service is ready.");
    }
    // Policy and telemetry run on both logical calls. The mock handled only the cache miss.
    assert_eq!(mock.call_count(), 1);
    assert_eq!(cache.len(), 1);

    let mut stream = stream_text(model)
        .prompt("Write a sentence about Rust.")
        .await?;
    let chunks: Vec<String> = stream
        .smooth_text_stream(SmoothStreamOptions::word())
        .try_collect()
        .await?;
    assert_eq!(chunks, ["Rust ", "rewards ", "careful ", "design."]);
    assert_eq!(
        chunks.concat(),
        stream.finish().await?.into_completed()?.text()
    );
    println!("Display chunks: {chunks:?}");
    Ok(())
}
