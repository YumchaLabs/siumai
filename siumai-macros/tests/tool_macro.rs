#![deny(unsafe_code)]

#[path = "tool_macro/state.rs"]
mod state;

use std::sync::Arc;
use std::time::Duration;

use serde::Serialize;
use serde_json::{Value, json};
use siumai_macros::tool;
use siumai_runtime::__private::siumai_core::testing::MockLanguageModel;
use siumai_runtime::__private::siumai_core::{Error, ErrorKind, ToolOutcome};
use siumai_runtime::tool::{ApprovalPolicy, ToolConcurrency, ToolEffect, ToolSet};
use siumai_runtime::{
    Agent, IntoTool, RunEvent, RunOutcome, ToolContext, ToolError, ToolOutput, generate_text,
    stream_text,
};
use tokio::sync::Notify;

mod domain {
    #[derive(serde::Deserialize, schemars::JsonSchema)]
    pub(super) struct ToolContext {
        pub(super) label: String,
    }
}

#[tool]
fn describe_context(input: domain::ToolContext, ctx: ::siumai_runtime::ToolContext) -> String {
    format!("{}:{}", input.label, ctx.call_id())
}

#[derive(Debug, Serialize)]
struct WeatherReport {
    city: String,
    temp_c: i32,
}

/// Fetch the current weather for a city.
#[tool(read_only)]
async fn get_weather(city: String) -> Result<WeatherReport, String> {
    if city.is_empty() {
        return Err("city must not be empty".into());
    }
    Ok(WeatherReport { city, temp_c: 23 })
}

#[tool(
    name = "echo_with_ctx",
    description = "Echo input with call id",
    parallel_safe
)]
async fn echo(message: String, ctx: ToolContext) -> serde_json::Value {
    json!({
        "call_id": ctx.call_id(),
        "tool": ctx.tool_name(),
        "message": message,
    })
}

/// Simple health check tool.
#[tool]
async fn ping() -> String {
    "pong".into()
}

type LookupResult = Result<String, String>;

#[tool]
async fn lookup() -> LookupResult {
    Err("private lookup diagnostic".into())
}

#[tool]
async fn recover() -> ToolOutput {
    ToolOutput::recoverable_error("choose a supported city")
}

#[tool]
async fn recover_with_details() -> Result<ToolOutput, ToolError> {
    Err(ToolError::recoverable_with_details(
        "choose an available city",
        json!({"available": ["Oslo"]}),
    ))
}

#[tool(blocking)]
fn fatal_lookup() -> Result<String, ToolError> {
    Err(Error::configuration("lookup configuration failed")
        .with_source(std::io::Error::other("private cause"))
        .into())
}

fn requires_approval(arguments: &Value) -> bool {
    arguments["count"].as_u64().is_some_and(|count| count > 1)
}

fn public_output(output: Value) -> ToolOutput {
    ToolOutput::value(output["count"].clone())
}

#[tool(
    factory = "make_inventory_tool",
    needs_approval = "requires_approval",
    to_model_output = "public_output",
    strict,
    input_examples = [json!({"count": 1})],
    allowed_callers("direct", "code_execution"),
)]
async fn inventory(#[state] release: Arc<Notify>, count: u32, ctx: ToolContext) -> Value {
    ctx.report_progress(json!({"status": "checking inventory"}));
    release.notified().await;
    json!({"count": count, "internal": "inventory source"})
}

fn model_calling(tool: &str, arguments: Value) -> MockLanguageModel {
    MockLanguageModel::new()
        .with_tool_call_id("call-0", tool, arguments)
        .with_text("Done")
}

async fn invoke(tool: impl IntoTool, arguments: Value) -> ToolOutcome {
    let binding = tool.into_tool().unwrap();
    let model = model_calling(binding.name(), arguments);
    let result = generate_text(model)
        .prompt("Call the tool")
        .tool(binding)
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_eq!(result.text, "Done");
    let results = result.steps()[0].tool_results();
    assert_eq!(results.len(), 1);
    results[0].outcome.clone()
}

#[tokio::test]
async fn macro_keeps_domain_tool_context_in_the_model_input() {
    let binding = describe_context_tool().into_tool().unwrap();
    assert_eq!(binding.spec().input_schema()["required"], json!(["input"]));
    assert_eq!(
        invoke(binding, json!({"input": {"label": "test"}})).await,
        ToolOutcome::Success {
            value: json!("test:call-0")
        }
    );
}

#[tokio::test]
async fn macro_maps_an_aliased_result_error_to_an_execution_failure() {
    assert_eq!(
        invoke(lookup_tool(), json!({})).await,
        ToolOutcome::ExecutionFailed {
            message: "tool execution failed".into(),
            retryable: false,
            details: None,
        }
    );
}

#[tokio::test]
async fn macro_accepts_plain_values_results_and_explicit_outputs() {
    assert_eq!(
        invoke(ping_tool(), json!({})).await,
        ToolOutcome::Success {
            value: json!("pong"),
        }
    );
    assert_eq!(
        invoke(get_weather_tool(), json!({"city": "Oslo"})).await,
        ToolOutcome::Success {
            value: json!({"city": "Oslo", "temp_c": 23}),
        }
    );
    assert_eq!(
        invoke(recover_tool(), json!({})).await,
        ToolOutcome::ExecutionFailed {
            message: "choose a supported city".into(),
            retryable: false,
            details: None,
        }
    );
}

#[tokio::test]
async fn macro_preserves_the_original_async_function() {
    let weather = get_weather("Oslo".into()).await.unwrap();
    assert_eq!(weather.city, "Oslo");
    assert_eq!(weather.temp_c, 23);
    assert_eq!(
        get_weather(String::new()).await.unwrap_err(),
        "city must not be empty"
    );
}

#[tokio::test]
async fn recoverable_details_reach_the_model_and_fatal_errors_reach_the_host() {
    assert_eq!(
        invoke(recover_with_details_tool, json!({})).await,
        ToolOutcome::ExecutionFailed {
            message: "choose an available city".into(),
            retryable: false,
            details: Some(json!({"available": ["Oslo"]})),
        }
    );

    let error = generate_text(model_calling("fatal_lookup", json!({})))
        .prompt("Call the tool")
        .tool(fatal_lookup_tool)
        .await
        .unwrap_err();
    let stream_error = stream_text(model_calling("fatal_lookup", json!({})))
        .prompt("Call the tool")
        .tool(fatal_lookup_tool)
        .await
        .unwrap()
        .finish()
        .await
        .unwrap_err();
    for error in [error, stream_error] {
        assert_eq!(error.kind(), ErrorKind::Configuration);
        assert_eq!(error.message(), "lookup configuration failed");
        let source = error
            .sensitive_source()
            .unwrap()
            .expose()
            .downcast_ref::<std::io::Error>();
        assert_eq!(source.unwrap().to_string(), "private cause");
        assert!(!format!("{error:?}").contains("private cause"));
    }
}

#[tokio::test]
async fn macro_factory_exposes_metadata_maps_output_and_reports_live_progress() {
    let release = Arc::new(Notify::new());
    let binding = make_inventory_tool(release.clone()).into_tool().unwrap();
    assert_eq!(binding.name(), "inventory");
    assert!(binding.strict());
    assert_eq!(binding.input_examples(), &[json!({"count": 1})]);
    assert_eq!(binding.allowed_callers(), &["direct", "code_execution"]);
    assert_eq!(binding.spec().strict(), Some(true));
    assert_eq!(binding.spec().input_examples(), &[json!({"count": 1})]);
    assert_eq!(
        binding.spec().allowed_callers(),
        &["direct", "code_execution"]
    );
    assert_eq!(binding.spec().input_schema()["required"], json!(["count"]));

    let wire_model = model_calling("inventory", json!({"count": 1}));
    let agent = Agent::builder(wire_model.clone())
        .tool(binding.clone())
        .build()
        .unwrap();
    let mut stream = agent.stream("Check inventory").await.unwrap();
    let progress = tokio::time::timeout(Duration::from_secs(3), async {
        while let Some(event) = stream.next_event().await {
            match event.unwrap() {
                RunEvent::ToolProgress {
                    call_id,
                    tool_name,
                    payload,
                } => {
                    return (call_id, tool_name, payload);
                }
                RunEvent::ToolCompleted { .. } => panic!("the tool must wait for the reader"),
                _ => {}
            }
        }
        panic!("the stream ended before tool progress");
    })
    .await
    .expect("progress must arrive while the tool is still waiting");
    assert_eq!(
        progress,
        (
            "call-0".to_owned(),
            "inventory".to_owned(),
            json!({"status": "checking inventory"})
        )
    );
    release.notify_one();

    let (step, ordinal, completed) = tokio::time::timeout(Duration::from_secs(3), async {
        while let Some(event) = stream.next_event().await {
            if let RunEvent::ToolCompleted {
                step,
                ordinal,
                result,
            } = event.unwrap()
            {
                return (step, ordinal, result);
            }
        }
        panic!("the stream ended before tool completion");
    })
    .await
    .expect("tool completion must arrive after releasing the tool");
    assert_eq!(ordinal, 0);
    assert_eq!(completed.call_id, "call-0");
    assert_eq!(completed.name, "inventory");
    assert_eq!(completed.outcome, ToolOutcome::Success { value: json!(1) });

    let result = stream.finish().await.unwrap().into_completed().unwrap();
    assert_eq!(result.text, "Done");
    assert_eq!(result.steps()[0].index(), step);
    assert_eq!(result.steps()[0].tool_results(), &[completed]);

    let first_request = &wire_model.recorded_requests()[0];
    assert_eq!(first_request.tools.len(), 1);
    assert_eq!(first_request.tools[0].strict(), Some(true));
    assert_eq!(
        first_request.tools[0].input_examples(),
        &[json!({"count": 1})]
    );
    assert_eq!(
        first_request.tools[0].allowed_callers(),
        &["direct", "code_execution"]
    );

    let agent = Agent::builder(model_calling("inventory", json!({"count": 2})))
        .tool(binding)
        .build()
        .unwrap();
    let outcome = tokio::time::timeout(Duration::from_secs(3), async {
        agent.generate("Check inventory").await.unwrap()
    })
    .await
    .expect("a tool requiring approval must suspend before dispatch");
    assert!(matches!(outcome, RunOutcome::Suspended(_)));
}

#[test]
fn macro_tools_preserve_metadata_and_accept_both_bare_and_called_forms() {
    let binding_bare = get_weather_tool.into_tool().expect("bare fn converts");
    let binding_called = get_weather_tool().into_tool().expect("called fn converts");
    assert_eq!(binding_bare.name(), "get_weather");
    assert_eq!(binding_called.name(), "get_weather");
    assert_eq!(
        binding_bare.spec().description(),
        Some("Fetch the current weather for a city.")
    );
    assert_eq!(binding_bare.effect(), ToolEffect::ReadOnly);
    assert!(matches!(
        binding_bare.concurrency(),
        ToolConcurrency::SafeParallel { .. }
    ));
    assert_eq!(binding_bare.approval_policy(), ApprovalPolicy::NotRequired);

    let echo_binding = echo_tool.into_tool().expect("echo converts");
    assert_eq!(echo_binding.name(), "echo_with_ctx");
    assert_eq!(
        echo_binding.spec().description(),
        Some("Echo input with call id")
    );
    assert_eq!(echo_binding.effect(), ToolEffect::SideEffecting);
    assert!(matches!(
        echo_binding.concurrency(),
        ToolConcurrency::SafeParallel { .. }
    ));

    let ping_binding = ping_tool.into_tool().expect("ping converts");
    assert_eq!(ping_binding.name(), "ping");
    assert_eq!(
        ping_binding.spec().description(),
        Some("Simple health check tool.")
    );

    let set = ToolSet::from_bindings([binding_bare, echo_binding, ping_binding])
        .expect("unique tool names");
    assert_eq!(set.len(), 3);
}
