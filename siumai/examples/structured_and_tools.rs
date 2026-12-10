//! Combine a callable tool, an agent, and typed structured output.
//!
//! Run with `OPENAI_API_KEY=... cargo run --example structured_and_tools --no-default-features --features openai,macros`.

#![deny(unsafe_code)]

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use siumai::prelude::*;
use siumai::runtime::{SchemaValidationError, schema_for};

/// Look up the current weather for a city.
#[siumai::tool(read_only)]
async fn get_weather(city: String) -> Result<serde_json::Value, String> {
    Ok(serde_json::json!({
        "city": city,
        "temp_c": 22,
        "condition": "clear"
    }))
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct TravelAdvice {
    city: String,
    temp_c: i32,
    packing_list: Vec<String>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = Output::<TravelAdvice>::with_schema(
        "travel_advice",
        schema_for::<TravelAdvice>(),
        |_: &Value, value: &Value| {
            TravelAdvice::deserialize(value)
                .map(|_| ())
                .map_err(|_| SchemaValidationError::new("expected a travel advice object"))
        },
    );
    let agent = Agent::builder(openai("gpt-5"))
        .instructions("Check the weather tool before making packing recommendations.")
        .tool(get_weather_tool())
        .max_steps(5)
        .output(output.repair_once())
        .build()?;

    let advice = agent
        .generate("What should I pack for Tokyo today?")
        .await?
        .into_completed()?
        .into_output();

    println!(
        "{} ({}°C)\nPack: {}",
        advice.city,
        advice.temp_c,
        advice.packing_list.join(", ")
    );
    Ok(())
}
