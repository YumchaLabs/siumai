use wiremock::matchers::body_json;

use super::video::local_provider;
use super::*;
use crate::{OpenAiResponsesInput, OpenAiResponsesResponse};

fn completed(id: &str, output: &[Value]) -> Value {
    json!({"id": id, "model": GPT_5_6_SOL, "status": "completed", "output": output})
}

async fn initial_turn(server: &MockServer, output: &[Value]) -> OpenAiResponsesResponse {
    let model = local_provider(server)
        .build()
        .unwrap()
        .responses(GPT_5_6_SOL)
        .unwrap();
    let _mock = Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completed("resp_first", output)))
        .expect(1)
        .mount_as_scoped(server)
        .await;
    model
        .generate_native(request(), CallOptions::default())
        .await
        .unwrap()
}

fn result(call_id: &str, name: &str) -> Message {
    Message::tool_result(ToolResult {
        call_id: call_id.into(),
        name: name.into(),
        outcome: ToolOutcome::Success {
            value: json!("done"),
        },
    })
}

#[tokio::test]
async fn stored_tool_results_keep_custom_type_and_programmatic_caller_without_inline_history() {
    let server = MockServer::start().await;
    let model = local_provider(&server)
        .build()
        .unwrap()
        .responses(GPT_5_6_SOL)
        .unwrap();
    let caller = json!({"type": "programmatic", "caller_id": "prog_1"});
    let calls = [
        json!({"id": "custom_1", "type": "custom_tool_call", "call_id": "call_custom", "name": "grammar", "input": "fixture"}),
        json!({"id": "fc_1", "type": "function_call", "call_id": "call_function", "name": "lookup", "arguments": "{}", "caller": caller}),
    ];
    let batch = initial_turn(&server, &calls).await.output_batch().unwrap();
    let outputs = [
        json!({"type": "custom_tool_call_output", "call_id": "call_custom", "output": "done"}),
        json!({"type": "function_call_output", "call_id": "call_function", "output": "done", "caller": caller}),
    ];
    let stored = OpenAiResponsesInput::from_previous_response(batch.clone());
    let inline = OpenAiResponsesInput::new().with_output(batch);
    for (input, wire) in [
        (
            stored,
            json!({"model": GPT_5_6_SOL, "stream": false, "previous_response_id": "resp_first", "input": outputs}),
        ),
        (
            inline,
            json!({"model": GPT_5_6_SOL, "stream": false, "input": calls.into_iter().chain(outputs).collect::<Vec<_>>()}),
        ),
    ] {
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(body_json(wire))
            .respond_with(ResponseTemplate::new(200).set_body_json(completed("resp_next", &[])))
            .expect(1)
            .mount(&server)
            .await;
        let response = model
            .generate_native_input(
                input
                    .with_message(result("call_custom", "grammar"))
                    .with_message(result("call_function", "lookup")),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(response.native().id, "resp_next");
    }
}

#[tokio::test]
async fn inline_batch_and_projected_message_share_item_and_call_identity_checks() {
    let server = MockServer::start().await;
    let model = local_provider(&server)
        .build()
        .unwrap()
        .responses(GPT_5_6_SOL)
        .unwrap();
    let message = json!({"type": "message", "id": "msg_1", "role": "assistant", "content": [{"type": "output_text", "text": "hello", "annotations": []}]});
    let clock = json!({"type": "clock_call", "id": "clock_1", "call_id": "call_clock"});
    let response = initial_turn(&server, &[message.clone(), clock.clone()]).await;
    let projection = response
        .portable()
        .unwrap()
        .project_assistant_history()
        .into_message()
        .unwrap();
    let mut other_clock = clock.clone();
    other_clock["id"] = json!("clock_2");
    let other = crate::OpenAiResponsesOutputBatch::new(
        Arc::new(serde_json::from_value(completed("resp_other", &[other_clock])).unwrap()),
        model
            .runtime
            .responses_replay_origin(model.model_id().clone(), None),
    )
    .unwrap();
    for batch in [response.output_batch().unwrap(), other] {
        let input = OpenAiResponsesInput::new()
            .with_message(projection.clone())
            .with_output(batch);
        let error = model
            .generate_native_input(input, CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(
            error
                .message()
                .contains("duplicate native item or call identities")
        );
    }
    assert_eq!(server.received_requests().await.unwrap().len(), 1);

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_json(
            json!({"model": GPT_5_6_SOL, "stream": false, "input": [message, clock]}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(completed("resp_next", &[])))
        .expect(1)
        .mount(&server)
        .await;
    model
        .generate_native(
            LanguageRequest::new(vec![projection]),
            CallOptions::default(),
        )
        .await
        .unwrap();
}
