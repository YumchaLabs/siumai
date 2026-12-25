//! Explicit `Siumai::builder()` hubs, immutable `Registry` routing, and default middleware.
//!
//! Run with: `cargo run -p siumai --example registry_and_builder --no-default-features --features openai,ollama,registry`

#![deny(unsafe_code)]

use std::sync::Arc;

use siumai::middleware::{DefaultSettingsMiddleware, TracingMiddleware};
use siumai::registry::RegistryBuilder;
use siumai::{GenerationConfig, Model, Siumai};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Construct explicit hubs via Siumai::builder() (network-free!).
    let cloud = Siumai::builder().openai("sk-demo-not-sent").build()?;
    let local = Siumai::builder().ollama().build()?;
    let _files = cloud.files();
    let direct = local.language("llama3.3")?;

    // 2. Register into a deterministic, immutable Registry with default language middleware.
    let mut registry = RegistryBuilder::new();
    registry.register_named("cloud", cloud.registration())?;
    registry.register_named("local", local.registration())?;
    registry
        .with_language_middleware(Arc::new(TracingMiddleware::new()))
        .with_language_middleware(Arc::new(DefaultSettingsMiddleware::new(
            GenerationConfig::default().with_temperature(0.1),
        )));
    let registry = registry.build()?;
    assert_eq!(registry.snapshot().language_middleware_count(), 2);

    // 3. Resolve models by canonical `route:model`; default middleware layers automatically.
    let model = registry.language_model("local:llama3.3")?;
    assert_eq!(model.model_id(), direct.model_id());

    println!(
        "Resolved {} via {:?} ({} default language middleware layer(s))",
        model.descriptor().model(),
        model.descriptor().provider(),
        registry.snapshot().language_middleware_count()
    );
    Ok(())
}
