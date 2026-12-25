//! Demonstrate multimodal `ToolOutput::parts`, `AddToolInputExamplesMiddleware`,
//! `repair_tool_call` + `InvalidArgumentsPolicy::Recoverable`, and incremental
//! `RunStream::element_stream()` completely offline.
//!
//! `cargo run -p siumai --example tool_repair_and_multimodal_output --no-default-features --features runtime,json-schema,macros`

#![deny(unsafe_code)]

use futures::TryStreamExt;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use siumai::middleware::wrap_language_model;
use siumai::prelude::*;
use siumai::runtime::{
    AddToolInputExamplesMiddleware, InvalidArgumentsPolicy, ToolCallRepairContext,
    ToolCallRepairFailureKind, ToolOutcomePolicy,
};
use siumai::testing::MockLanguageModel;
use siumai::{MediaPart, ToolCall, ToolOutcome};

/// Render a tiny chart snapshot and return multimodal text, image, and JSON parts.
#[siumai::tool(read_only, strict, input_examples = [json!({"topic": "latency"})])]
async fn render_metric_chart(topic: String) -> ToolOutput {
    let png_header = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    ToolOutput::parts(vec![
        ToolResultPart::text(format!("Rendered sparkline for {topic}")),
        ToolResultPart::media(MediaPart::bytes("image/png", png_header)),
        ToolResultPart::json(json!({"topic": topic, "p99_ms": 18})),
    ])
}

#[derive(Debug, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct MetricNote {
    metric: String,
    status: String,
}

#[tokio::main]
async fn main() -> Result<(), Error> {
    // 1. Wrap a mock model with AddToolInputExamplesMiddleware so dialects without native
    // `input_examples` wire fields still receive bounded examples in tool descriptions.
    let mock = MockLanguageModel::new()
        // Step 1: wrong field name (`subject` instead of `topic`) -> repaired by hook.
        .with_tool_call_id(
            "call-repairable",
            "render_metric_chart",
            json!({"subject": "latency"}),
        )
        // Step 2: unfixable arguments -> hook returns None, default Recoverable policy
        // feeds a sanitized ExecutionFailed outcome back instead of aborting the run.
        .with_tool_call_id("call-bad", "render_metric_chart", json!({"bogus": true}))
        .with_text("Latency p99 is 18 ms based on the rendered chart.");

    let model = wrap_language_model(mock.clone())
        .layer(AddToolInputExamplesMiddleware::new().with_prefix("Examples:"));

    // Default ToolOutcomePolicy uses InvalidArgumentsPolicy::Recoverable.
    let policy = ToolOutcomePolicy::default();
    assert_eq!(
        policy.invalid_arguments(),
        InvalidArgumentsPolicy::Recoverable
    );

    let agent = Agent::builder(model)
        .instructions("Render the requested metric chart and summarize the result.")
        .tool(render_metric_chart_tool())
        .tool_outcome_policy(policy)
        .max_steps(4)
        .repair_tool_call(|ctx: ToolCallRepairContext| async move {
            if ctx.failure_kind != ToolCallRepairFailureKind::InvalidArguments {
                return None;
            }
            ctx.call
                .arguments()
                .get("subject")
                .and_then(Value::as_str)
                .and_then(|topic| {
                    ToolCall::local(
                        ctx.call.id().to_owned(),
                        ctx.call.name().to_owned(),
                        json!({"topic": topic}),
                    )
                    .ok()
                })
        })
        .build()?;

    let completed = agent
        .generate("Show me the latency chart.")
        .await?
        .into_completed()?;

    // Verify AddToolInputExamplesMiddleware embedded the example into the description.
    let first_spec = &mock.recorded_requests()[0].tools[0];
    assert!(first_spec.input_examples().is_empty());
    assert!(
        first_spec
            .description()
            .is_some_and(|desc| desc.contains("Examples:") && desc.contains("\"latency\""))
    );

    // Step 1 succeeded after hook repair and produced multimodal ToolOutcome::Parts.
    assert!(matches!(
        &completed.steps()[0].tool_results()[0].outcome,
        ToolOutcome::Parts { parts } if parts.len() == 3
    ));
    // Step 2 fell back to a sanitized recoverable failure instead of aborting the run.
    assert!(matches!(
        &completed.steps()[1].tool_results()[0].outcome,
        ToolOutcome::ExecutionFailed { .. }
    ));
    println!("Agent summary: {}", completed.text());

    // 2. Stream typed array items incrementally via RunStream::element_stream().
    let array_mock = MockLanguageModel::new().with_chunks([
        r#"[{"metric":"p99_latency","status":"healthy"},"#,
        r#"{"metric":"error_rate","status":"elevated"}]"#,
    ]);
    let mut stream = stream_text(array_mock)
        .prompt("List current service metrics.")
        .output(Output::array::<MetricNote>())
        .await?;

    let notes: Vec<MetricNote> = stream.element_stream().try_collect().await?;
    let final_notes = stream.finish().await?.into_completed()?.into_output();
    assert_eq!(notes, final_notes);
    println!("Streamed {} metric note(s): {notes:?}", notes.len());

    Ok(())
}
