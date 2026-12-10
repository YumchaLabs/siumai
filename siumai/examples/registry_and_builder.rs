//! Explicit `Siumai::builder()` hubs, immutable `Registry` routing, and middleware.
//!
//! Run with: `cargo run --example registry_and_builder --features openai,ollama,registry`

#![deny(unsafe_code)]

use siumai::middleware::{DefaultSettingsMiddleware, wrap_shared_language_model};
use siumai::registry::RegistryBuilder;
use siumai::{GenerationConfig, Model, Siumai};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Construct explicit hubs via Siumai::builder() (network-free!).
    let cloud = Siumai::builder().openai("sk-demo-not-sent").build()?;
    let local = Siumai::builder().ollama().build()?;
    let _files = cloud.files();
    let direct = local.language("llama3.3")?;

    // 2. Register into a deterministic, immutable Registry.
    let mut registry = RegistryBuilder::new();
    registry.register_named("cloud", cloud.registration())?;
    registry.register_named("local", local.registration())?;
    let registry = registry.build()?;

    // 3. Resolve models by canonical `route:model` string and wrap with middleware.
    let model = registry.language_model("local:llama3.3")?;
    assert_eq!(model.model_id(), direct.model_id());
    let wrapped = wrap_shared_language_model(model).layer(DefaultSettingsMiddleware::new(
        GenerationConfig::default().with_temperature(0.1),
    ));

    println!(
        "Resolved {} via {:?}",
        wrapped.descriptor().model(),
        wrapped.descriptor().provider()
    );
    Ok(())
}
