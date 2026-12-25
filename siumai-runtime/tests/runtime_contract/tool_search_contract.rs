use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};
use siumai_core::testing::MockLanguageModel;
use siumai_core::{ErrorKind, LanguageRequest, Message, ToolCall, ToolOutcome, ToolSpec};
use siumai_runtime::tool::ToolArgumentError;
use siumai_runtime::{
    Agent, DeferredTool, DeferredToolSet, InvalidArgumentsPolicy, PrepareStepResult, RunOutcome,
    RunResult, Tool, ToolOutcomePolicy, ToolOutput, ToolSearchOptions, generate_text, stream_text,
};

fn refund_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"invoice_id": {"type": "string"}},
        "required": ["invoice_id"],
        "additionalProperties": false,
    })
}

fn refund_tool() -> Tool {
    Tool::dynamic_with_validator(
        "refund_invoice",
        "Refund a settled invoice",
        refund_schema(),
        |input| match input["invoice_id"].as_str() {
            Some(_) => Ok(()),
            None => Err(ToolArgumentError::new("invoice_id is required")),
        },
        |input, _| async move { Ok(ToolOutput::value(json!({"refunded": input["invoice_id"]}))) },
    )
}

fn tool(name: impl Into<String>, description: &str) -> Tool {
    Tool::dynamic_unvalidated(name, description, json!({"type": "object"}), |_, _| async {
        Ok(ToolOutput::text("ok"))
    })
}

fn deferred_catalog() -> DeferredToolSet {
    DeferredToolSet::from_tools(
        (0..9)
            .map(|index| DeferredTool::new(tool(format!("inventory_{index}"), "Manage inventory")))
            .chain([DeferredTool::new(refund_tool())
                .with_keywords(["rebate", "billing adjustment"])
                .with_category("Finance")]),
    )
}

fn invoice_run(model: MockLanguageModel) -> MockLanguageModel {
    model
        .with_tool_call("search_tools", json!({"query": "iNvOiCe ReFuNd"}))
        .with_tool_call("refund_invoice", json!({"invoice_id": "inv-7"}))
        .with_text("Refunded.")
}

fn tool_names(request: &LanguageRequest) -> Vec<&str> {
    request.tools.iter().map(ToolSpec::name).collect()
}

fn assert_invoice_run(model: &MockLanguageModel, result: &RunResult<String>, streaming: bool) {
    let calls = model.recorded_calls();
    assert_eq!(calls.len(), 3);
    assert!(calls.iter().all(|call| call.is_stream == streaming));
    assert_eq!(tool_names(&calls[0].request), ["eager", "search_tools"]);
    assert_eq!(
        tool_names(&calls[1].request),
        ["eager", "refund_invoice", "search_tools"]
    );
    let exposed = &calls[1].request.tools[1];
    assert_eq!(exposed.input_schema(), &refund_schema());
    assert_eq!(result.text(), "Refunded.");
    let results: Vec<_> = result
        .steps()
        .iter()
        .flat_map(|step| step.tool_results())
        .collect();
    assert_eq!(
        results[0].outcome,
        ToolOutcome::Success {
            value: json!({
                "matches": [{
                    "name": "refund_invoice",
                    "description": "Refund a settled invoice",
                    "category": "Finance",
                    "activated": true,
                }],
                "total_deferred": 10,
                "active_deferred": 1,
            }),
        }
    );
    assert_eq!(
        results[1].outcome,
        ToolOutcome::Success {
            value: json!({"refunded": "inv-7"}),
        }
    );
}

#[tokio::test]
async fn generate_text_registers_full_schemas_after_discovery() {
    let model = invoice_run(MockLanguageModel::new());
    let result = generate_text(model.clone())
        .prompt("Refund invoice inv-7.")
        .tool(tool("eager", "Always visible"))
        .deferred_tools(deferred_catalog())
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_invoice_run(&model, &result, false);
}

#[tokio::test]
async fn stream_text_registers_full_schemas_after_discovery() {
    let model = invoice_run(MockLanguageModel::new());
    let result = stream_text(model.clone())
        .prompt("Refund invoice inv-7.")
        .tool(tool("eager", "Always visible"))
        .deferred_tools(deferred_catalog())
        .await
        .unwrap()
        .finish()
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_invoice_run(&model, &result, true);
}

#[tokio::test]
async fn agent_supports_discovery_with_fresh_state_for_each_run() {
    let model = invoice_run(invoice_run(MockLanguageModel::new()));
    let agent = Agent::builder(model.clone())
        .tool(tool("eager", "Always visible"))
        .deferred_tools(deferred_catalog())
        .build()
        .unwrap();

    let generated = agent
        .generate("Refund invoice inv-7.")
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_invoice_run(&model, &generated, false);
    model.reset_recordings();
    let streamed = agent
        .stream("Refund invoice inv-7.")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_invoice_run(&model, &streamed, true);
}

#[tokio::test]
async fn discovery_cannot_authorize_a_tool_call_in_the_same_step() {
    for streaming in [false, true] {
        let executions = Arc::new(AtomicUsize::new(0));
        let deferred = Tool::dynamic_unvalidated(
            "refund_invoice",
            "Refund a settled invoice",
            refund_schema(),
            {
                let executions = Arc::clone(&executions);
                move |_, _| {
                    executions.fetch_add(1, Ordering::Relaxed);
                    async { Ok(ToolOutput::text("refunded")) }
                }
            },
        );
        let model = MockLanguageModel::new().with_tool_calls(vec![
            ToolCall::local("search", "search_tools", json!({"query": "refund invoice"})).unwrap(),
            ToolCall::local("refund", "refund_invoice", json!({"invoice_id": "inv-7"})).unwrap(),
        ]);

        let error = if streaming {
            stream_text(model.clone())
                .prompt("Refund invoice inv-7.")
                .deferred_tool(deferred)
                .await
                .unwrap()
                .finish()
                .await
                .unwrap_err()
        } else {
            generate_text(model.clone())
                .prompt("Refund invoice inv-7.")
                .deferred_tool(deferred)
                .await
                .unwrap_err()
        };
        assert_eq!(error.kind(), ErrorKind::Tool);
        assert_eq!(executions.load(Ordering::Relaxed), 0);
        let requests = model.recorded_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(tool_names(&requests[0]), ["search_tools"]);
    }
}

#[tokio::test]
async fn search_ranks_matches_and_caps_total_activation_across_queries() {
    let model = MockLanguageModel::new()
        .with_tool_call("discover", json!({"query": "INVOICE", "limit": 3}))
        .with_tool_call("discover", json!({"query": "*"}))
        .with_tool_call("discover", json!({"query": "  "}))
        .with_text("Done.");
    let result = stream_text(model.clone())
        .prompt("Browse tools.")
        .deferred_tool(tool("invoice_balance", "Balance lookup"))
        .deferred_tool_with_keywords(tool("billing_portal", "Open the portal"), ["Invoice"])
        .deferred_tool(tool("audit", "Find invoice history"))
        .tool_search_options(ToolSearchOptions {
            tool_name: "discover".into(),
            default_limit: 2,
            max_active_deferred: 2,
        })
        .await
        .unwrap()
        .finish()
        .await
        .unwrap()
        .into_completed()
        .unwrap();

    let results: Vec<_> = result
        .steps()
        .iter()
        .flat_map(|step| step.tool_results())
        .collect();
    let matches: Vec<_> = results
        .iter()
        .map(|result| match &result.outcome {
            ToolOutcome::Success { value } => {
                assert_eq!(value["active_deferred"], 2);
                assert_eq!(value["total_deferred"], 3);
                value["matches"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|entry| {
                        (
                            entry["name"].as_str().unwrap(),
                            entry["activated"].as_bool().unwrap(),
                        )
                    })
                    .collect::<Vec<_>>()
            }
            outcome => panic!("unexpected tool outcome: {outcome:?}"),
        })
        .collect();
    assert_eq!(
        matches[0],
        [
            ("invoice_balance", true),
            ("billing_portal", true),
            ("audit", false)
        ]
    );
    assert_eq!(matches[1], [("audit", false), ("billing_portal", true)]);
    assert_eq!(matches[2], matches[1]);
    let requests = model.recorded_requests();
    assert_eq!(tool_names(&requests[0]), ["discover"]);
    for request in &requests[1..] {
        assert_eq!(
            tool_names(request),
            ["billing_portal", "discover", "invoice_balance"]
        );
    }
}

#[tokio::test]
async fn agent_prepare_step_preserves_restrictions_and_other_overrides() {
    let model = invoice_run(MockLanguageModel::new());
    let seen_steps = Arc::new(AtomicUsize::new(0));
    let agent = Agent::builder(model.clone())
        .tool(tool("eager", "Always eligible"))
        .deferred_tools(deferred_catalog())
        .prepare_step({
            let seen_steps = Arc::clone(&seen_steps);
            move |context| {
                seen_steps.fetch_add(1, Ordering::Relaxed);
                async move {
                    let options = PrepareStepResult::new().with_system("Step instructions");
                    Ok(if context.step_index == 0 {
                        options.with_active_tools(["search_tools", "refund_invoice", "remote"])
                    } else {
                        options.with_active_tools(["refund_invoice", "inventory_0", "remote"])
                    })
                }
            }
        })
        .build()
        .unwrap();
    let input = LanguageRequest::new(vec![Message::user("Refund invoice inv-7.")])
        .with_tools([ToolSpec::new("remote", None, json!({"type": "object"})).unwrap()]);
    assert_eq!(
        agent
            .generate(input)
            .await
            .unwrap()
            .into_completed()
            .unwrap()
            .text(),
        "Refunded."
    );

    let requests = model.recorded_requests();
    assert_eq!(seen_steps.load(Ordering::Relaxed), 3);
    assert_eq!(tool_names(&requests[0]), ["remote", "search_tools"]);
    assert_eq!(tool_names(&requests[1]), ["remote", "refund_invoice"]);
    assert_eq!(tool_names(&requests[2]), ["remote", "refund_invoice"]);
    for request in requests {
        assert_eq!(request.messages[0], Message::system("Step instructions"));
    }
}

#[tokio::test]
async fn a_caller_whitelist_can_still_exclude_an_activated_tool() {
    let model = invoice_run(MockLanguageModel::new());
    let error = generate_text(model.clone())
        .prompt("Refund invoice inv-7.")
        .prepare_step(|_| async {
            Ok(PrepareStepResult::new().with_active_tools(["search_tools"]))
        })
        .deferred_tool(refund_tool())
        .await
        .unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Tool);
    let requests = model.recorded_requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(tool_names(&requests[1]), ["search_tools"]);
}

#[tokio::test]
async fn a_large_catalog_sends_only_short_matches_and_activates_category_hits() {
    let description = format!("Start review. {}", "é".repeat(600));
    let catalog = DeferredToolSet::from_tools(
        (0..199)
            .map(|index| DeferredTool::new(tool(format!("inventory_{index}"), "Warehouse records")))
            .chain([DeferredTool::new(tool("review", &description)).with_category("Finance")]),
    );
    let model = MockLanguageModel::new()
        .with_tool_call("search_tools", json!({"query": "fInAnCe"}))
        .with_text("Done.");
    let result = generate_text(model.clone())
        .prompt("Find a finance tool.")
        .deferred_tools(catalog)
        .await
        .unwrap()
        .into_completed()
        .unwrap();

    let calls = model.recorded_requests();
    assert_eq!(tool_names(&calls[0]), ["search_tools"]);
    assert_eq!(tool_names(&calls[1]), ["review", "search_tools"]);
    assert_eq!(calls[1].tools[0].description(), Some(description.as_str()));
    let results: Vec<_> = result
        .steps()
        .iter()
        .flat_map(|step| step.tool_results())
        .collect();
    let ToolOutcome::Success { value } = &results[0].outcome else {
        panic!("search did not return matches");
    };
    assert_eq!(value["total_deferred"], 200);
    assert_eq!(value["matches"].as_array().unwrap().len(), 1);
    let matched = &value["matches"][0];
    assert_eq!(matched["category"], "Finance");
    assert_eq!(matched["name"], "review");
    assert_eq!(matched["activated"], true);
    assert!(matched["description"].as_str().unwrap().len() <= 256);
    assert!(matched.get("input_schema").is_none());
}

#[tokio::test]
async fn discovering_a_tool_does_not_grant_host_approval() {
    let model = invoice_run(MockLanguageModel::new());
    let outcome = Agent::builder(model.clone())
        .deferred_tool(refund_tool().needs_approval())
        .build()
        .unwrap()
        .generate("Refund invoice inv-7.")
        .await
        .unwrap();

    let RunOutcome::Suspended(suspension) = outcome else {
        panic!("discovery cannot grant approval");
    };
    assert_eq!(suspension.pending_requests().len(), 1);
    assert_eq!(
        suspension.pending_requests()[0].call().name(),
        "refund_invoice"
    );
    let requests = model.recorded_requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(tool_names(&requests[1]), ["refund_invoice", "search_tools"]);
}

#[tokio::test]
async fn deferred_collisions_fail_before_execution() {
    let model = MockLanguageModel::new();
    let error = generate_text(model.clone())
        .prompt("Search.")
        .tool(refund_tool())
        .deferred_tool(refund_tool())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);

    let error = stream_text(model.clone())
        .prompt("Search.")
        .deferred_tool(tool("search_tools", "Conflicting tool"))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);

    let error = Agent::builder(model.clone())
        .deferred_tool(refund_tool())
        .tool_search_options(ToolSearchOptions {
            tool_name: "refund_invoice".into(),
            ..ToolSearchOptions::default()
        })
        .build()
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);

    let input = LanguageRequest::new(vec![Message::user("Search.")]).with_tools([ToolSpec::new(
        "refund_invoice",
        None,
        refund_schema(),
    )
    .unwrap()]);
    let error = generate_text(model.clone())
        .input(input)
        .deferred_tool(refund_tool())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(model.call_count(), 0);
}

#[tokio::test]
async fn invalid_search_options_fail_before_execution() {
    let model = MockLanguageModel::new();
    for options in [
        ToolSearchOptions {
            tool_name: "invalid name".into(),
            ..ToolSearchOptions::default()
        },
        ToolSearchOptions {
            default_limit: 0,
            ..ToolSearchOptions::default()
        },
        ToolSearchOptions {
            default_limit: 21,
            ..ToolSearchOptions::default()
        },
        ToolSearchOptions {
            max_active_deferred: 0,
            ..ToolSearchOptions::default()
        },
        ToolSearchOptions {
            max_active_deferred: 65,
            ..ToolSearchOptions::default()
        },
    ] {
        let error = generate_text(model.clone())
            .prompt("Search.")
            .deferred_tool(refund_tool())
            .tool_search_options(options)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    assert_eq!(model.call_count(), 0);
}

#[tokio::test]
async fn invalid_search_queries_are_rejected_before_tool_dispatch() {
    for arguments in [
        json!({"query": "", "limit": 0}),
        json!({"query": "", "limit": 21}),
        json!({"query": "", "limit": null}),
        json!({"query": "é".repeat(257)}),
    ] {
        // Default v0.13.0 policy converts invalid search arguments into a recoverable error so the model can retry.
        let recoverable_model = MockLanguageModel::new()
            .with_tool_call("search_tools", arguments.clone())
            .with_text("recovered");
        let completed = generate_text(recoverable_model.clone())
            .prompt("Search.")
            .deferred_tool(refund_tool())
            .await
            .unwrap()
            .into_completed()
            .unwrap();
        assert_eq!(completed.text, "recovered");
        assert!(matches!(
            completed.steps()[0].tool_results()[0].outcome,
            ToolOutcome::ExecutionFailed { .. }
        ));
        assert_eq!(recoverable_model.call_count(), 2);

        // Explicit Fatal policy fails immediately on step 1.
        let fatal_model = MockLanguageModel::new().with_tool_call("search_tools", arguments);
        let error = generate_text(fatal_model.clone())
            .prompt("Search.")
            .deferred_tool(refund_tool())
            .tool_outcome_policy(
                ToolOutcomePolicy::default().with_invalid_arguments(InvalidArgumentsPolicy::Fatal),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Tool);
        assert_eq!(fatal_model.call_count(), 1);
    }
}
