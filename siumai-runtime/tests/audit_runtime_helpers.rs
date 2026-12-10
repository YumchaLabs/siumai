#![deny(unsafe_code)]

use std::time::Duration;

use serde_json::json;
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    CallOptions, ContentPart, Error, ErrorKind, Message, ToolCall, ToolOutcome, ToolResult,
};
use siumai_runtime::history::HistoryValidationError;
use siumai_runtime::tool::ToolBinding;
use siumai_runtime::{Agent, Conversation, IntoTool, generate_text};

struct InvalidTool;

impl IntoTool for InvalidTool {
    fn into_tool(self) -> Result<ToolBinding, Error> {
        Err(Error::invalid_input("invalid test tool"))
    }
}

#[tokio::test]
async fn replacing_call_options_clears_only_the_deferred_options_error() {
    let model = MockLanguageModel::new().with_text("ready");
    let result = generate_text(model.clone())
        .prompt("go")
        .timeout(Duration::ZERO)
        .call_options(CallOptions::default())
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_eq!(result.text(), "ready");

    let error = generate_text(model.clone())
        .prompt("go")
        .timeout(Duration::ZERO)
        .tool(InvalidTool)
        .call_options(CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(error.message(), "invalid test tool");
    assert_eq!(model.recorded_requests().len(), 1);
}

#[tokio::test]
async fn conversation_rejects_mismatched_tool_result_names_before_model_submission() {
    let model = MockLanguageModel::new().with_text("unexpected submission");
    let agent = Agent::new(model.clone());
    let history = vec![
        Message::assistant_parts([ContentPart::ToolCall(
            ToolCall::local("call", "lookup", json!({})).unwrap(),
        )])
        .unwrap(),
        Message::tool_result(ToolResult {
            call_id: "call".into(),
            name: "wrong_tool".into(),
            outcome: ToolOutcome::Success { value: json!(42) },
        }),
    ];
    let mut conversation = Conversation::from_messages(history.clone());
    let direct_error = conversation.send(model.clone(), "next").await.unwrap_err();
    let agent_error = conversation
        .send_with_agent(&agent, "next")
        .await
        .unwrap_err();
    for error in [direct_error, agent_error] {
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(matches!(
            error
                .sensitive_source()
                .and_then(|source| source.expose().downcast_ref::<HistoryValidationError>()),
            Some(HistoryValidationError::ToolResultNameMismatch { .. })
        ));
    }
    assert_eq!(conversation.messages(), history);
    assert!(model.recorded_requests().is_empty());
}
