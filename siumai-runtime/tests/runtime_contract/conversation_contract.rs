use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    ContentPart, Error, ErrorKind, LanguageCompletionReason, LanguageResponse, Message,
    MessageRole, Model, ModelDescriptor, ModelFamily, ModelId, OpaqueProviderItem, ProtocolId,
    ProviderId, ProviderProvenance, ReplayDomain, ReplayDomainId, ToolCall, ToolOutcome,
    ToolResult, Usage,
};
use siumai_runtime::{
    Agent, Conversation, ConversationError, HistoryProjectionError, PrepareStepResult,
    ProjectionLossReason, ProjectionPolicy, Tool, ToolOutput, history::validate_messages,
};

fn local_call(id: &str, name: &str) -> ToolCall {
    ToolCall::local(id, name, json!({})).unwrap()
}

#[test]
fn conversation_round_trips_and_truncates_with_redacted_debug() {
    let mut conversation = Conversation::new();
    assert!(conversation.is_empty());
    conversation.push(Message::system("private system message"));
    conversation.push(Message::developer("private developer message"));
    conversation.push_user("previous question");
    conversation.push_assistant("previous answer");
    conversation.push_user("recent question");
    conversation.push_assistant("recent answer");
    let debug = format!("{conversation:?}");
    assert_eq!(debug, "Conversation { message_count: 6 }");

    let json = conversation.to_json().unwrap();
    assert_eq!(
        Conversation::from_json(&json).unwrap().into_messages(),
        conversation.messages()
    );
    assert!(Conversation::from_json("{").is_err());
    let original = conversation.clone().into_messages();
    conversation.truncate(4);
    assert_eq!(conversation.messages()[..2], original[..2]);
    assert_eq!(conversation.messages()[2..], original[4..]);
    conversation.truncate(1);
    assert_eq!(conversation.messages(), &original[..1]);
    conversation.truncate(0);
    assert!(conversation.is_empty());
    conversation.push_user("new question");
    conversation.clear();
    assert!(conversation.is_empty());
}

#[test]
fn conversation_serialization_requires_explicit_opt_in_for_media_urls() {
    let private_url = "https://example.test/private?signature=secret-value";
    let conversation = Conversation::from_messages(vec![
        Message::user_parts([ContentPart::image_url("image/png", private_url)]).unwrap(),
    ]);
    assert!(matches!(
        conversation.to_json(),
        Err(ConversationError::MediaUrls)
    ));
    let error = serde_json::to_value(&conversation).unwrap_err();
    for diagnostic in [
        error.to_string(),
        format!("{error:?}"),
        format!("{conversation:?}"),
    ] {
        assert!(!diagnostic.contains("secret-value"));
    }
    let opted_in = conversation.to_json_allowing_media_urls().unwrap();
    assert!(opted_in.contains(private_url));
    let imported = Conversation::from_json(&opted_in).unwrap();
    assert!(matches!(
        imported.to_json(),
        Err(ConversationError::MediaUrls)
    ));
}

#[test]
fn conversation_truncation_keeps_parallel_tool_messages_as_one_group() {
    let result = |id: &str| {
        Message::tool_result(ToolResult {
            call_id: id.into(),
            name: "lookup".into(),
            outcome: ToolOutcome::Success { value: json!(42) },
        })
    };
    let history = vec![
        Message::system("system"),
        Message::developer("developer"),
        Message::user("question"),
        Message::new(
            MessageRole::Assistant,
            [
                ContentPart::ToolCall(local_call("one", "lookup")),
                ContentPart::ToolCall(local_call("two", "lookup")),
            ],
        ),
        result("one"),
        result("two"),
        Message::assistant("answer"),
    ];
    for cap in [4, 5] {
        let mut conversation = Conversation::from_messages(history.clone());
        conversation.truncate(cap);
        assert_eq!(
            conversation.messages(),
            [&history[..2], &history[6..]].concat()
        );
    }
    let mut conversation = Conversation::from_messages(history.clone());
    conversation.truncate(6);
    assert_eq!(
        conversation.messages(),
        [&history[..2], &history[3..]].concat()
    );
}

#[test]
fn conversation_import_checks_limits_and_redacts_parse_diagnostics() {
    let invalid = r#"{"messages":[{"role":"private-message-role","content":[]}]}"#;
    let error = Conversation::from_json(invalid).unwrap_err();
    assert!(
        matches!(error, ConversationError::Json { kind: serde_json::error::Category::Data, line: 1, column } if column > 0)
    );
    assert!(!error.to_string().contains("private-message-role"));
    assert!(!format!("{error:?}").contains("private-message-role"));
    assert!(matches!(
        Conversation::from_json_with_limits(invalid, invalid.len() - 1, 8),
        Err(ConversationError::JsonTooLarge { .. })
    ));
    assert!(matches!(
        Conversation::from_json_with_limits(invalid, invalid.len(), 0),
        Err(ConversationError::TooManyMessages { maximum: 0 })
    ));
    let snapshot =
        Conversation::from_messages(vec![Message::user("first"), Message::assistant("second")])
            .to_json()
            .unwrap();
    assert_eq!(
        Conversation::from_json_with_limits(&snapshot, snapshot.len(), 2)
            .unwrap()
            .len(),
        2
    );
    assert!(matches!(
        Conversation::from_json_with_limits(&snapshot, snapshot.len(), 1),
        Err(ConversationError::TooManyMessages { maximum: 1 })
    ));
    let oversized = " ".repeat(4 * 1024 * 1024 + 1);
    assert!(matches!(
        Conversation::from_json(&oversized),
        Err(ConversationError::JsonTooLarge { maximum: 4_194_304 })
    ));
    let too_many_messages = Conversation::from_messages(vec![Message::user("x"); 2_049])
        .to_json()
        .unwrap();
    assert!(matches!(
        Conversation::from_json(&too_many_messages),
        Err(ConversationError::TooManyMessages { maximum: 2_048 })
    ));
}

#[tokio::test]
async fn successive_turns_keep_multimodal_and_grouped_tool_history_without_agent_instructions() {
    let model = MockLanguageModel::new()
        .with_tool_call_id("first", "lookup", json!({}))
        .with_text("tool answer")
        .with_text("image answer")
        .with_text("direct answer");
    let instructions = [
        Message::system("agent rules"),
        Message::developer("agent-only guidance"),
    ];
    let agent = Agent::builder(model.clone())
        .instruction_messages(instructions.clone())
        .tool(Tool::dynamic_unvalidated(
            "lookup",
            "lookup",
            json!({"type": "object"}),
            |_, _| async { Ok(ToolOutput::text("result")) },
        ))
        .build()
        .unwrap();
    let system = Message::system("shared instructions");
    let mut conversation = Conversation::from_messages(vec![system.clone()]);
    let reply = conversation
        .send_with_agent(&agent, "look up a value")
        .await
        .unwrap();
    assert_eq!(reply.text, "tool answer");
    assert_eq!(conversation.messages(), reply.messages());
    assert_eq!(conversation.len(), 5);
    assert_eq!(conversation.messages()[3].role(), MessageRole::Tool);

    let image = Message::user_parts([
        ContentPart::text("What is in this image?"),
        ContentPart::image_url("image/png", "https://example.test/item.png"),
    ])
    .unwrap();
    let reply = conversation
        .send_message_with_agent(&agent, image.clone())
        .await
        .unwrap();
    assert_eq!(reply.text, "image answer");
    assert_eq!(conversation.messages(), reply.messages());
    assert_eq!(conversation.messages()[5], image);
    let requests = model.recorded_requests();
    assert_eq!(requests[2].messages[..2], instructions);
    assert_eq!(requests[2].messages[2..], conversation.messages()[..6]);

    let reply = conversation
        .send(model.clone(), "one more question")
        .await
        .unwrap();
    assert_eq!(reply.text, "direct answer");
    assert_eq!(conversation.messages(), reply.messages());
    let request = model.last_request().unwrap();
    assert_eq!(request.messages[0], system);
    assert_eq!(request.messages.len(), 8);
    validate_messages(conversation.messages()).unwrap();
}

#[tokio::test]
async fn an_error_after_a_tool_runs_keeps_conversation_history_atomic() {
    let executed = Arc::new(AtomicUsize::new(0));
    let model = MockLanguageModel::new()
        .with_tool_call_id("first", "lookup", json!({}))
        .with_error(Error::new(ErrorKind::Provider, "private error"));
    let tool = Tool::dynamic_unvalidated("lookup", "lookup", json!({"type": "object"}), {
        let executed = executed.clone();
        move |_, _| {
            executed.fetch_add(1, Ordering::SeqCst);
            async { Ok(ToolOutput::text("result")) }
        }
    });
    let agent = Agent::builder(model).tool(tool).build().unwrap();
    let mut conversation = Conversation::from_messages(vec![
        Message::user("previous question"),
        Message::assistant("previous answer"),
    ]);
    let snapshot = conversation.to_json().unwrap();
    let error = conversation
        .send_with_agent(&agent, "run a tool")
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Provider);
    assert_eq!(executed.load(Ordering::SeqCst), 1);
    assert_eq!(conversation.to_json().unwrap(), snapshot);
    let failing =
        MockLanguageModel::new().with_error(Error::new(ErrorKind::Provider, "private error"));
    assert_eq!(
        conversation
            .send(failing, "plain question")
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Provider
    );
    assert_eq!(conversation.to_json().unwrap(), snapshot);
}

#[tokio::test]
async fn conversation_projects_opaque_history_for_the_actual_destination() {
    fn model_in_domain(model: &str, domain: &str) -> MockLanguageModel {
        MockLanguageModel::new().with_descriptor(
            ModelDescriptor::new(
                ProviderId::new("test").unwrap(),
                ModelId::new(model).unwrap(),
                ModelFamily::Language,
            )
            .with_protocol(ProtocolId::new("test.protocol").unwrap())
            .with_replay_domain(ReplayDomain::custom(ReplayDomainId::new(domain).unwrap())),
        )
    }
    fn reasoning(model: &MockLanguageModel, marker: &str) -> ContentPart {
        let descriptor = model.descriptor();
        ContentPart::ProviderOpaque(
            OpaqueProviderItem::new(
                ProviderProvenance::from_scope(descriptor.scope(), descriptor.model().clone())
                    .unwrap(),
                "reasoning.encrypted",
                json!({"id": marker}),
            )
            .unwrap(),
        )
    }

    let source = model_in_domain("source-model", "source-domain");
    let first = LanguageResponse::completed(
        vec![
            ContentPart::text("first"),
            reasoning(&source, "private-opaque"),
        ],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let source = source.with_response(first);
    let mut conversation = Conversation::new();
    conversation.send(source.clone(), "first").await.unwrap();
    let snapshot = conversation.to_json().unwrap();
    assert!(snapshot.contains("\"source\":"));

    let foreign = model_in_domain("foreign-model", "foreign-domain");
    let foreign_agent = Agent::new(foreign.clone());
    let swapped = Agent::builder(source.clone())
        .prepare_step({
            let foreign = foreign.clone();
            move |_| {
                let foreign = foreign.clone();
                async move { Ok(PrepareStepResult::new().with_model(foreign)) }
            }
        })
        .build()
        .unwrap();
    let errors = [
        conversation
            .send(foreign.clone(), "next")
            .await
            .unwrap_err(),
        conversation
            .send_with_agent(&foreign_agent, "next")
            .await
            .unwrap_err(),
        conversation
            .send_message_with_agent(&swapped, Message::user("next"))
            .await
            .unwrap_err(),
    ];
    for error in errors {
        let projection = error
            .sensitive_source()
            .unwrap()
            .expose()
            .downcast_ref::<HistoryProjectionError>()
            .unwrap();
        assert_eq!(projection.policy(), ProjectionPolicy::Strict);
        assert_eq!(
            projection.losses()[0].reason,
            ProjectionLossReason::ForeignProviderOpaque
        );
        assert!(!format!("{error:?}").contains("private-opaque"));
    }
    assert!(foreign.recorded_requests().is_empty());
    assert_eq!(conversation.to_json().unwrap(), snapshot);

    // Imported snapshot preserves source metadata so continuing on the same replay domain works.
    let mut imported_same = Conversation::from_json(&snapshot).unwrap();
    let resumed_source = model_in_domain("source-model", "source-domain").with_text("resumed");
    let resumed = imported_same
        .send(resumed_source.clone(), "next")
        .await
        .unwrap();
    assert_eq!(resumed.text, "resumed");
    assert!(
        resumed_source
            .last_request()
            .unwrap()
            .messages
            .iter()
            .flat_map(Message::content)
            .any(|part| matches!(
                part.content(),
                ContentPart::ProviderOpaque(item) if item.kind() == "reasoning.encrypted"
            ))
    );

    // Imported snapshot still rejects foreign domains under default Strict policy,
    // and continues cleanly when opted into BestEffort.
    let mut imported_foreign = Conversation::from_json(&snapshot).unwrap();
    assert_eq!(
        imported_foreign
            .send(foreign.clone(), "next")
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    let mut imported_best_effort = Conversation::from_json(&snapshot)
        .unwrap()
        .with_projection_policy(ProjectionPolicy::BestEffort);
    let foreign_ok = model_in_domain("foreign-model", "foreign-domain").with_text("best-effort");
    assert_eq!(
        imported_best_effort
            .send(foreign_ok.clone(), "next")
            .await
            .unwrap()
            .text,
        "best-effort"
    );
    assert!(
        foreign_ok
            .last_request()
            .unwrap()
            .messages
            .iter()
            .flat_map(Message::content)
            .all(|part| !matches!(part.content(), ContentPart::ProviderOpaque(_)))
    );

    // Legacy JSON snapshots without `source` still fail closed under Strict policy.
    let mut legacy_value: serde_json::Value = serde_json::from_str(&snapshot).unwrap();
    legacy_value.as_object_mut().unwrap().remove("source");
    let mut legacy_imported =
        Conversation::from_json(&serde_json::to_string(&legacy_value).unwrap()).unwrap();
    assert_eq!(
        legacy_imported
            .send(source.clone(), "next")
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    let mut appended = conversation.clone();
    appended.push(Message::assistant_parts([reasoning(&foreign, "foreign-opaque")]).unwrap());
    assert_eq!(
        appended
            .send(source.clone(), "next")
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(source.call_count(), 1);

    let same_domain = model_in_domain("new-model", "source-domain").with_text("next");
    conversation
        .send(same_domain.clone(), "next")
        .await
        .unwrap();
    assert!(
        same_domain
            .last_request()
            .unwrap()
            .messages
            .iter()
            .flat_map(Message::content)
            .any(|part| matches!(part.content(), ContentPart::ProviderOpaque(_)))
    );
}
