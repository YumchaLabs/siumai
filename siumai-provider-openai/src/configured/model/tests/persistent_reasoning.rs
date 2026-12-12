use siumai_core::{LanguageIncompleteReason, LanguageTermination, ReasoningEffort};
use wiremock::matchers::{body_json, body_partial_json};

use super::video::local_provider;
use super::*;
use crate::GPT_6_3_ASTRA;
use crate::experimental::responses::{
    OpenAiPersistentReasoning, OpenAiPersistentReasoningDeadline,
};
use crate::{OpenAiResponsesInput, OpenAiResponsesRetrieveOptions};

const PERSISTENT: OpenAiPersistentReasoning =
    OpenAiPersistentReasoning::new(OpenAiPersistentReasoningDeadline::HOURS_24);

fn clock() -> OpenAiResponsesOptions {
    OpenAiResponsesOptions::default().with_tool(OpenAiResponsesTool::Clock)
}

fn timing_items() -> Vec<Value> {
    vec![
        json!({"type": "reasoning_deadline", "id": "rd_1", "deadline": "2026-12-13T10:00:00Z", "reason": "activated"}),
        json!({"type": "current_time_reminder", "id": "ctr_1", "current_time": "2026-12-12T10:00:00Z"}),
        json!({"type": "clock_call", "id": "cc_1", "call_id": "call_clock"}),
        json!({"type": "clock_call_output", "id": "cco_1", "call_id": "call_clock", "output": "2026-12-12T10:00:00Z"}),
        json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque-state"}),
        json!({"type": "function_call", "id": "fc_1", "call_id": "call_lookup", "name": "lookup", "arguments": "{}", "status": "completed"}),
    ]
}

fn deadline_exceeded(output: &[Value]) -> Value {
    json!({"id": "resp_deadline", "model": GPT_6_3_ASTRA, "status": "incomplete", "store": false,
        "output": output, "incomplete_details": {"reason": "reasoning_deadline_exceeded"}})
}

#[tokio::test]
async fn persistent_reasoning_checks_the_final_generation_controls_and_tool_list() {
    let server = MockServer::start().await;
    let provider = local_provider(&server).build().unwrap();
    let model = provider.responses(GPT_6_3_ASTRA).unwrap();
    let base = CallOptions::default()
        .with_provider_options_for(&model, &PERSISTENT)
        .unwrap();
    let with_clock = base
        .clone()
        .with_provider_options_for(&model, &clock())
        .unwrap();
    let effort =
        clock().with_reasoning(OpenAiReasoning::default().with_effort(OpenAiReasoningEffort::Low));
    let raw = |fields| {
        with_clock
            .clone()
            .with_raw_provider_options_for(&model, fields)
            .unwrap()
    };
    for (request, options, expected) in [
        (request(), base, "clock"),
        (
            request(),
            with_clock.clone().with_tools_disabled(true),
            "clock",
        ),
        (
            request().with_tool_choice(siumai_core::ToolChoice::None),
            with_clock.clone(),
            "clock",
        ),
        (
            request()
                .with_tools([ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap()])
                .with_tool_choice(siumai_core::ToolChoice::Named {
                    name: "lookup".into(),
                }),
            with_clock.clone(),
            "clock",
        ),
        (
            request().with_reasoning(ReasoningEffort::Low),
            with_clock.clone(),
            "reasoning.effort",
        ),
        (
            request(),
            CallOptions::default()
                .with_provider_options_for(&model, &effort)
                .unwrap()
                .with_provider_options_for(&model, &PERSISTENT)
                .unwrap(),
            "reasoning.effort",
        ),
        (
            request(),
            raw(json!({"reasoning": {"effort": "high"}})),
            "reasoning.effort",
        ),
        (
            request(),
            raw(json!({"conversation": "conv_1"})),
            "Conversations",
        ),
        (
            request(),
            raw(json!({"truncation": "disabled"})),
            "truncation",
        ),
        (
            request(),
            raw(json!({"multi_agent": {"enabled": true}})),
            "multi_agent",
        ),
        (
            request(),
            raw(json!({"reasoning": {"experimental": {"persistent": {"deadline": "12h"}}}})),
            "24h",
        ),
    ] {
        let error = model.generate_native(request, options).await.unwrap_err();
        assert!(error.message().contains(expected), "{error}");
    }
    let inherited = local_provider(&server)
        .with_responses_defaults(effort)
        .build()
        .unwrap()
        .responses(GPT_6_3_ASTRA)
        .unwrap();
    let options = CallOptions::default()
        .with_provider_options_for(&inherited, &PERSISTENT)
        .unwrap();
    assert!(
        inherited
            .generate_native(request(), options)
            .await
            .unwrap_err()
            .message()
            .contains("reasoning.effort")
    );
    assert!(server.received_requests().await.unwrap().is_empty());

    let raw = with_clock.with_raw_provider_options_for(&model, json!({"reasoning": {"effort": null, "summary": "concise"}, "multi_agent": {"enabled": false}})).unwrap();
    Mock::given(method("POST")).and(path("/v1/responses")).and(body_partial_json(json!({
        "reasoning": {"effort": null, "summary": "concise", "experimental": {"persistent": {"deadline": "24h"}}},
        "tools": [{"type": "clock"}], "multi_agent": {"enabled": false}
    }))).respond_with(ResponseTemplate::new(200).set_body_json(deadline_exceeded(&[]))).expect(1).mount(&server).await;
    model.generate_native(request(), raw).await.unwrap();
}

#[tokio::test]
async fn explicit_raw_reasoning_null_disables_the_independent_typed_option() {
    let server = MockServer::start().await;
    let model = local_provider(&server)
        .build()
        .unwrap()
        .responses(GPT_6_3_ASTRA)
        .unwrap();
    let options = CallOptions::default()
        .with_provider_options_for(&model, &PERSISTENT)
        .unwrap()
        .with_raw_provider_options_for(&model, json!({"reasoning": null}))
        .unwrap();
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_json(
            json!({"model": GPT_6_3_ASTRA, "stream": false, "reasoning": null,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "hello"}]}]}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(deadline_exceeded(&[])))
        .expect(1)
        .mount(&server)
        .await;
    model.generate_native(request(), options).await.unwrap();
}

#[tokio::test]
async fn persistent_reasoning_replays_timing_items_and_encodes_an_ordered_renewal() {
    let server = MockServer::start().await;
    let provider = local_provider(&server)
        .with_responses_defaults(OpenAiResponsesOptions {
            store: Some(false),
            include: vec![OpenAiResponseInclude::ReasoningEncryptedContent],
            ..clock()
        })
        .build()
        .unwrap();
    let model = provider.responses(GPT_6_3_ASTRA).unwrap();
    let options = CallOptions::default()
        .with_provider_options_for(&model, &PERSISTENT)
        .unwrap();
    let request =
        request().with_tools([ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap()]);
    let timing = timing_items();
    let mut events = Vec::new();
    let sparse = [
        json!({"type": "reasoning_deadline", "id": "rd_1", "deadline": null, "reason": ""}),
        json!({"type": "current_time_reminder", "id": "ctr_1"}),
        json!({"type": "clock_call", "id": "cc_1", "call_id": ""}),
        json!({"type": "clock_call_output", "id": "cco_1", "output": null}),
    ];
    for (index, (item, done)) in timing.iter().zip(sparse).enumerate() {
        events.push(
            json!({"type": "response.output_item.added", "output_index": index, "item": item}),
        );
        events.push(
            json!({"type": "response.output_item.done", "output_index": index, "item": done}),
        );
    }
    events
        .push(json!({"type": "response.incomplete", "response": deadline_exceeded(&timing[4..])}));
    let sse = events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect::<String>();
    let mut body = json!({"model": GPT_6_3_ASTRA, "stream": true, "store": false, "include": ["reasoning.encrypted_content"],
        "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}, {"type": "clock"}],
        "reasoning": {"experimental": {"persistent": {"deadline": "24h"}}},
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "hello"}]}]});
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_json(body.clone()))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .expect(1)
        .mount(&server)
        .await;
    let mut stream = model
        .stream_native(request.clone(), options.clone())
        .await
        .unwrap();
    let mut batch = None;
    while let Some(frame) = stream.next().await {
        let frame = frame.unwrap();
        if let Some(StreamTerminal::Completed { response }) = frame.terminal() {
            assert!(batch.is_none());
            assert_eq!(
                response.termination(),
                &LanguageTermination::Incomplete(LanguageIncompleteReason::Other(
                    "reasoning_deadline_exceeded".into()
                ))
            );
            batch = Some(frame.output_batch().unwrap());
        }
    }
    let batch = batch.unwrap();
    assert_eq!(serde_json::to_value(batch.items()).unwrap(), json!(timing));
    Mock::given(method("GET"))
        .and(path("/v1/responses/resp_deadline"))
        .respond_with(ResponseTemplate::new(200).set_body_json(deadline_exceeded(&timing)))
        .expect(1)
        .mount(&server)
        .await;
    let retrieved = provider
        .responses_resource()
        .retrieve_output_batch(
            "resp_deadline",
            OpenAiResponsesRetrieveOptions::default(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(batch.items(), retrieved.items());

    let input = OpenAiResponsesInput::from(request)
        .with_output(batch)
        .with_message(Message::tool_result(ToolResult {
            call_id: "call_lookup".into(),
            name: "lookup".into(),
            outcome: ToolOutcome::Success {
                value: json!("available"),
            },
        }))
        .with_reasoning_renewal();
    body["stream"] = json!(false);
    body["input"].as_array_mut().unwrap().extend(timing);
    body["input"].as_array_mut().unwrap().extend([
        json!({"type": "function_call_output", "call_id": "call_lookup", "output": "available"}),
        json!({"type": "configuration_update", "reasoning": {"experimental": {"persistent": {"deadline": "24h"}}}}),
    ]);
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_json(body))
        .respond_with(ResponseTemplate::new(200).set_body_json(deadline_exceeded(&[])))
        .expect(1)
        .mount(&server)
        .await;
    let response = model.generate_native_input(input, options).await.unwrap();
    assert!(
        matches!(response.portable().unwrap().termination(), LanguageTermination::Incomplete(LanguageIncompleteReason::Other(reason)) if reason == "reasoning_deadline_exceeded")
    );
}

#[tokio::test]
async fn reasoning_renewal_requires_configuration_prior_turn_and_all_pending_results_first() {
    let server = MockServer::start().await;
    let model = local_provider(&server)
        .with_responses_defaults(clock())
        .build()
        .unwrap()
        .responses(GPT_6_3_ASTRA)
        .unwrap();
    let options = CallOptions::default()
        .with_provider_options_for(&model, &PERSISTENT)
        .unwrap();
    let prior = json!({"id": "resp_waiting", "model": GPT_6_3_ASTRA, "status": "completed", "output": timing_items()});
    let batch = crate::OpenAiResponsesOutputBatch::new(
        Arc::new(serde_json::from_value(prior).unwrap()),
        model
            .runtime
            .responses_replay_origin(model.model_id().clone(), Some(true)),
    )
    .unwrap();
    let stored = OpenAiResponsesInput::from_previous_response(batch.clone());
    let inline = OpenAiResponsesInput::new().with_output(batch.clone());
    let result = Message::tool_result(ToolResult {
        call_id: "call_lookup".into(),
        name: "lookup".into(),
        outcome: ToolOutcome::Success {
            value: json!("available"),
        },
    });
    let answered = stored.clone().with_message(result.clone());
    for (input, options, expected) in [
        (
            OpenAiResponsesInput::new().with_reasoning_renewal(),
            options.clone(),
            "prior turn",
        ),
        (
            OpenAiResponsesInput::new()
                .with_reasoning_renewal()
                .with_output(batch),
            options.clone(),
            "prior turn",
        ),
        (
            answered.clone().with_reasoning_renewal(),
            CallOptions::default(),
            "requires Persistent Reasoning",
        ),
        (
            stored.with_reasoning_renewal().with_message(result.clone()),
            options.clone(),
            "pending tool results",
        ),
        (
            inline.with_reasoning_renewal().with_message(result),
            options.clone(),
            "pending tool results",
        ),
        (
            answered
                .clone()
                .with_reasoning_renewal()
                .with_reasoning_renewal(),
            options.clone(),
            "at most one",
        ),
    ] {
        let error = model
            .generate_native_input(input, options)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(error.message().contains(expected), "{error}");
    }
    assert!(server.received_requests().await.unwrap().is_empty());
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_json(json!({"model": GPT_6_3_ASTRA, "stream": false, "previous_response_id": "resp_waiting",
            "tools": [{"type": "clock"}], "reasoning": {"experimental": {"persistent": {"deadline": "24h"}}},
            "input": [
                {"type": "function_call_output", "call_id": "call_lookup", "output": "available"},
                {"type": "configuration_update", "reasoning": {"experimental": {"persistent": {"deadline": "24h"}}}},
            ]})))
        .respond_with(ResponseTemplate::new(200).set_body_json(deadline_exceeded(&[])))
        .expect(1).mount(&server).await;
    model
        .generate_native_input(answered.with_reasoning_renewal(), options)
        .await
        .unwrap();
}
