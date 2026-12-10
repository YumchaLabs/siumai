#![deny(unsafe_code)]

use serde::{Deserialize, Serialize};
use serde_json::json;
use siumai_core::{
    ContentAnnotationTarget, ContentPart, LanguageRequest, Message, MessageAnnotationTarget,
    MessagePart, MessageRole, MessageValidationError, ModelDescriptor, ModelFamily, ModelId,
    OpaqueProviderItem, ProtocolId, ProviderId, ProviderItemRelation, ProviderProvenance,
    ReplayDomain, ReplayDomainId, ToolCall, ToolOutcome, ToolResult, TypedProviderAnnotation,
    Usage, UsageValue,
};
use siumai_runtime::history::{
    Exchange, HistoryValidationError, ProjectionLocation, ProjectionLossReason, ProjectionPolicy,
    PruneOptions, StepUsageSummary, UsageCoverage, group_exchanges, map_tool_results,
    project_history, prune_messages, split_messages, validate_messages,
};

fn tool_calls(ids: &[&str]) -> Message {
    Message::assistant_parts(
        ids.iter()
            .map(|id| ContentPart::ToolCall(ToolCall::local(*id, "lookup", json!({})).unwrap())),
    )
    .unwrap()
}

fn tool_result(id: &str) -> ToolResult {
    ToolResult {
        call_id: id.to_owned(),
        name: "lookup".to_owned(),
        outcome: ToolOutcome::Success { value: json!(id) },
    }
}

fn descriptor(domain: &str) -> ModelDescriptor {
    ModelDescriptor::new(
        ProviderId::new("fixture").unwrap(),
        ModelId::new("model").unwrap(),
        ModelFamily::Language,
    )
    .with_protocol(ProtocolId::new("fixture.protocol").unwrap())
    .with_replay_domain(ReplayDomain::custom(ReplayDomainId::new(domain).unwrap()))
}

fn opaque_message(
    model: &ModelDescriptor,
    kind: &str,
    item_id: &str,
    relation: ProviderItemRelation,
) -> Message {
    let provenance = ProviderProvenance::from_scope(model.scope(), model.model().clone()).unwrap();
    let item = OpaqueProviderItem::builder(provenance, kind, json!({"raw": [1, 2, 3]}))
        .item_id(item_id)
        .relation(relation)
        .build()
        .unwrap();
    Message::assistant_parts([ContentPart::ProviderOpaque(item)]).unwrap()
}

#[test]
fn grouping_and_splitting_cover_empty_leading_and_adjacent_user_messages() {
    assert!(group_exchanges(&[]).is_empty());
    assert!(
        prune_messages(
            &[],
            PruneOptions {
                keep_last_exchanges: 0,
                ..PruneOptions::default()
            }
        )
        .is_empty()
    );
    let messages = [
        Message::system("Instructions"),
        Message::developer("Additional instructions"),
        Message::user("First question"),
        Message::user("Follow-up"),
        Message::assistant("Answer"),
    ];
    let exchanges = group_exchanges(&messages[..2]);
    assert_eq!(exchanges[0].messages(), &messages[..2]);
    assert_eq!(exchanges.len(), 1);
    let exchanges = group_exchanges(&messages);
    let grouped: Vec<_> = exchanges.iter().map(Exchange::messages).collect();
    assert_eq!(grouped, [&messages[..2], &messages[2..3], &messages[3..]]);

    let split = split_messages(&messages, 1);
    assert_eq!(split.instructions, &messages[..2]);
    assert_eq!(split.older, &messages[2..3]);
    assert_eq!(split.recent, &messages[3..]);
    let split = split_messages(&messages, 0);
    assert_eq!(split.instructions, &messages[..2]);
    assert_eq!(split.older, &messages[2..]);
    assert!(split.recent.is_empty());
    let split = split_messages(&messages, usize::MAX);
    assert!(split.older.is_empty());
    assert_eq!(split.instructions, &messages[..2]);
    assert_eq!(split.recent, &messages[2..]);
    let retained = prune_messages(
        &messages,
        PruneOptions {
            keep_last_exchanges: usize::MAX,
            ..PruneOptions::default()
        },
    );
    assert_eq!(retained, messages);
}

#[test]
fn compaction_keeps_overlapping_cross_exchange_tool_links_atomic() {
    let messages = vec![
        Message::system("Instructions"),
        Message::user("Old question"),
        Message::assistant("Old answer"),
        Message::user("First tool question"),
        tool_calls(&["first"]),
        Message::user("Second tool question"),
        tool_calls(&["second", "third"]),
        Message::tool_result(tool_result("first")),
        Message::user("Follow-up"),
        Message::tool_results([tool_result("third"), tool_result("second")]).unwrap(),
        Message::assistant("Combined answer"),
        Message::user("Current question"),
    ];
    validate_messages(&messages).unwrap();
    let exchanges = group_exchanges(&messages);
    let grouped: Vec<_> = exchanges.iter().map(Exchange::messages).collect();
    assert_eq!(
        grouped,
        [
            &messages[..1],
            &messages[1..3],
            &messages[3..11],
            &messages[11..]
        ]
    );
    let split = split_messages(&messages, 2);
    assert_eq!(split.instructions, &messages[..1]);
    assert_eq!(split.older, &messages[1..3]);
    assert_eq!(split.recent, &messages[3..]);

    for (keep_last_exchanges, start) in [(1, 11), (2, 3)] {
        let pruned = prune_messages(
            &messages,
            PruneOptions {
                keep_last_exchanges,
                drop_older_exchanges: true,
                ..PruneOptions::default()
            },
        );
        assert_eq!(pruned, [&messages[..1], &messages[start..]].concat());
        validate_messages(&pruned).unwrap();
    }
}

#[test]
fn pruning_retains_custom_items_their_links_and_pending_calls() {
    let model = descriptor("first-scope");
    let messages = vec![
        Message::system("Instructions"),
        Message::developer("Additional instructions"),
        Message::user("Portable tool"),
        tool_calls(&["portable"]),
        Message::tool_result(tool_result("portable")),
        Message::user("Native tool"),
        opaque_message(
            &model,
            "custom_tool_call",
            "native-call",
            ProviderItemRelation::new("portable_source", "portable").unwrap(),
        ),
        Message::user("Native result"),
        opaque_message(
            &model,
            "custom_tool_call_output",
            "native-result",
            ProviderItemRelation::new("derived_from", "native-call").unwrap(),
        ),
        Message::user("Pending tool"),
        tool_calls(&["pending"]),
        Message::user("Unprotected turn"),
        Message::assistant("Unprotected answer"),
    ];
    let exchanges = group_exchanges(&messages);
    assert_eq!(exchanges[1].messages(), &messages[2..9]);
    let pruned = prune_messages(
        &messages,
        PruneOptions {
            keep_last_exchanges: 0,
            drop_older_exchanges: true,
            ..PruneOptions::default()
        },
    );
    assert_eq!(pruned, messages[..11]);
    assert_eq!(
        validate_messages(&pruned),
        Err(HistoryValidationError::UnresolvedToolCall {
            location: ProjectionLocation::message_content(10, 0),
        })
    );
}

#[test]
fn native_identifiers_are_scoped_for_grouping_and_projection() {
    let source = descriptor("first-scope");
    let target = descriptor("other-scope");
    let messages = vec![
        Message::user("First scope"),
        opaque_message(
            &source,
            "custom_tool_call",
            "native-call",
            ProviderItemRelation::call("provider-owned").unwrap(),
        ),
        Message::user("Other scope"),
        opaque_message(
            &target,
            "custom_tool_call",
            "native-call",
            ProviderItemRelation::call("provider-owned").unwrap(),
        ),
    ];
    let split = split_messages(&messages, 1);
    assert_eq!(split.older, &messages[..2]);
    assert_eq!(split.recent, &messages[2..]);

    let error = project_history(
        LanguageRequest::new(messages),
        &source,
        &target,
        ProjectionPolicy::Strict,
    )
    .unwrap_err();
    assert_eq!(error.losses().len(), 1);
    assert_eq!(
        error.losses()[0].reason,
        ProjectionLossReason::ForeignProviderOpaque
    );
    assert_eq!(
        error.losses()[0].location,
        ProjectionLocation::message_content(1, 0)
    );
}

#[derive(Serialize, Deserialize)]
struct MessageLabel {
    label: String,
}

impl TypedProviderAnnotation for MessageLabel {
    type Target = MessageAnnotationTarget;
    const NAMESPACE: &'static str = "fixture";
}

#[derive(Serialize, Deserialize)]
struct ContentLabel {
    label: String,
}

impl TypedProviderAnnotation for ContentLabel {
    type Target = ContentAnnotationTarget;
    const NAMESPACE: &'static str = "fixture";
}

#[test]
fn result_mapping_changes_only_outcomes_in_content_order() {
    let results = Message::new(
        MessageRole::Tool,
        ["first", "second"].map(|id| {
            MessagePart::new(ContentPart::ToolResult(tool_result(id)))
                .with_provider_annotation(&ContentLabel {
                    label: id.to_owned(),
                })
                .unwrap()
        }),
    )
    .with_provider_annotation(&MessageLabel {
        label: "results".to_owned(),
    })
    .unwrap();
    let mut messages = [
        tool_calls(&["first", "second"]),
        results,
        Message::assistant("Answer"),
    ];
    let original = messages.clone();
    let mut visited = Vec::new();
    map_tool_results(&mut messages, |result| {
        assert_eq!(result, &tool_result(&result.call_id));
        visited.push(result.call_id.clone());
        ToolOutcome::Success {
            value: json!("summary"),
        }
    });

    assert_eq!(visited, ["first", "second"]);
    assert_eq!(messages[0], original[0]);
    assert_eq!(messages[2], original[2]);
    assert_eq!(messages[1].role(), original[1].role());
    assert_eq!(messages[1].annotations(), original[1].annotations());
    for ((part, before), id) in messages[1]
        .content()
        .iter()
        .zip(original[1].content())
        .zip(visited)
    {
        assert_eq!(part.annotations(), before.annotations());
        assert_eq!(
            part.content(),
            &ContentPart::ToolResult(ToolResult {
                outcome: ToolOutcome::Success {
                    value: json!("summary")
                },
                ..tool_result(&id)
            })
        );
    }
    validate_messages(&messages).unwrap();
}

#[test]
fn history_validation_reports_portable_tool_link_errors_by_location() {
    let location = ProjectionLocation::message_content;
    let call = tool_calls(&["private-call-id"]);
    let result = Message::tool_result(tool_result("private-call-id"));
    let mismatched = Message::tool_result(ToolResult {
        name: "private-other-name".to_owned(),
        ..tool_result("private-call-id")
    });
    let cases = [
        (
            vec![call.clone(), result.clone(), call.clone()],
            HistoryValidationError::DuplicateToolCall {
                first: location(0, 0),
                duplicate: location(2, 0),
            },
        ),
        (
            vec![result.clone(), call.clone()],
            HistoryValidationError::OrphanedToolResult {
                location: location(0, 0),
            },
        ),
        (
            vec![call.clone(), result.clone(), result],
            HistoryValidationError::DuplicateToolResult {
                first: location(1, 0),
                duplicate: location(2, 0),
            },
        ),
        (
            vec![call.clone(), mismatched],
            HistoryValidationError::ToolResultNameMismatch {
                call: location(0, 0),
                result: location(1, 0),
            },
        ),
    ];
    for (messages, expected) in cases {
        let error = validate_messages(&messages).unwrap_err();
        assert_eq!(error, expected);
        assert!(!format!("{error:?} {error}").contains("private-"));
    }

    let invalid = Message::new(
        MessageRole::User,
        [ContentPart::ToolResult(tool_result("call"))],
    );
    assert!(matches!(
        validate_messages(&[invalid]),
        Err(HistoryValidationError::InvalidMessage {
            message_index: 0,
            source: MessageValidationError::ContentNotAllowed {
                content_index: 0,
                ..
            },
        })
    ));
    assert_eq!(
        validate_messages(&[call]),
        Err(HistoryValidationError::UnresolvedToolCall {
            location: location(0, 0),
        })
    );
    validate_messages(&[]).unwrap();
}

#[test]
fn usage_coverage_distinguishes_unknown_steps_known_zeros_and_missing_dimensions() {
    let mut summary = StepUsageSummary::default();
    assert_eq!(summary.coverage(), UsageCoverage::Unknown);
    assert_eq!(summary.recorded_steps(), 0);
    assert_eq!(summary.total_usage(), &Usage::default());

    summary.record(&Usage::default().with_provider_value("fixture_units", 1));
    assert_eq!(summary.coverage(), UsageCoverage::Unknown);
    summary.record(&Usage::default().with_reasoning_tokens(0));
    assert_eq!(summary.coverage(), UsageCoverage::Partial);
    assert_eq!(summary.total_usage().reasoning_tokens, UsageValue::Known(0));
    summary.record(&Usage::default().with_input_tokens(5).with_output_tokens(0));
    assert_eq!(summary.total_usage().input_tokens, UsageValue::Known(5));
    assert_eq!(summary.total_usage().output_tokens, UsageValue::Known(0));
    assert_eq!(summary.total_usage().total_tokens, UsageValue::Unknown);

    summary.record(&primary_usage(2).with_provider_value("fixture_units", 2));
    assert_eq!(summary.coverage(), UsageCoverage::Partial);
    assert_eq!(summary.recorded_steps(), 4);
    assert_eq!(summary.total_usage().input_tokens, UsageValue::Known(7));
    assert_eq!(summary.total_usage().total_tokens, UsageValue::Known(4));
    assert_eq!(
        summary.total_usage().provider.get("fixture_units"),
        Some(&json!(2))
    );
}

fn primary_usage(tokens: u64) -> Usage {
    Usage::default()
        .with_input_tokens(tokens)
        .with_output_tokens(tokens)
        .with_total_tokens(tokens * 2)
}

#[test]
fn complete_primary_usage_allows_optional_breakdowns_to_be_missing() {
    let observations = primary_usage(2)
        .with_reasoning_tokens(1)
        .with_cache_read_tokens(2)
        .with_cache_write_tokens(0)
        .with_audio_input_tokens(1)
        .with_audio_output_tokens(1)
        .with_orchestration_tokens(1)
        .with_no_cache_input_tokens(0)
        .with_text_output_tokens(1);
    let mut summary = StepUsageSummary::default();
    summary.record(&primary_usage(0));
    assert_eq!(summary.coverage(), UsageCoverage::Complete);
    summary.record(&observations);
    summary.record(
        &primary_usage(3)
            .with_reasoning_tokens(2)
            .with_text_output_tokens(3),
    );

    let expected = observations
        .with_input_tokens(5)
        .with_output_tokens(5)
        .with_total_tokens(10)
        .with_reasoning_tokens(3)
        .with_text_output_tokens(4);
    assert_eq!(summary.total_usage(), &expected);
    assert_eq!(summary.coverage(), UsageCoverage::Complete);

    summary.record(&Usage::default());
    assert_eq!(summary.total_usage(), &expected);
    assert_eq!(summary.coverage(), UsageCoverage::Partial);
}

#[test]
fn usage_overflow_is_sticky_and_independent_per_field() {
    let mut summary = StepUsageSummary::default();
    summary.record(&primary_usage(1).with_cache_read_tokens(u64::MAX));
    summary.record(&primary_usage(1).with_cache_read_tokens(1));
    assert_eq!(summary.coverage(), UsageCoverage::Partial);
    assert_eq!(summary.total_usage().total_tokens, UsageValue::Known(4));
    assert_eq!(summary.total_usage().cache_read_tokens, UsageValue::Unknown);

    summary.record(&Usage::default().with_total_tokens(u64::MAX));
    summary.record(&primary_usage(1).with_cache_read_tokens(1));
    assert_eq!(summary.coverage(), UsageCoverage::Partial);
    assert_eq!(summary.total_usage().total_tokens, UsageValue::Unknown);
    assert_eq!(summary.total_usage().cache_read_tokens, UsageValue::Unknown);
    assert_eq!(summary.total_usage().input_tokens, UsageValue::Known(3));
    assert_eq!(summary.total_usage().output_tokens, UsageValue::Known(3));
}

#[test]
fn pruning_redacts_only_older_reasoning_and_oversized_tool_outputs() {
    let source = descriptor("fixture-redaction");
    let older_result = ToolResult {
        outcome: ToolOutcome::Success {
            value: json!("private".repeat(200)),
        },
        ..tool_result("old")
    };
    let reasoning = Message::assistant_parts([
        ContentPart::Reasoning {
            text: "Old reasoning".into(),
        },
        ContentPart::text("Keep this"),
    ])
    .unwrap();
    let opaque = opaque_message(
        &source,
        "custom",
        "native",
        ProviderItemRelation::new("source", "old").unwrap(),
    );
    let messages = vec![
        Message::system("Instructions"),
        Message::user("Old"),
        reasoning,
        tool_calls(&["old"]),
        opaque.clone(),
        Message::tool_result(older_result),
        Message::user("New"),
        tool_calls(&["new"]),
        Message::tool_result(ToolResult {
            outcome: ToolOutcome::Success {
                value: json!("recent".repeat(200)),
            },
            ..tool_result("new")
        }),
    ];
    let pruned = prune_messages(
        &messages,
        PruneOptions {
            keep_last_exchanges: 1,
            strip_older_reasoning: true,
            max_older_tool_result_bytes: Some(256),
            ..PruneOptions::default()
        },
    );
    assert_eq!(pruned[0], messages[0]);
    assert_eq!(pruned[2], Message::assistant("Keep this"));
    assert_eq!(pruned[4], opaque);
    assert_eq!(
        pruned[5],
        Message::tool_result(ToolResult {
            outcome: ToolOutcome::Success {
                value: json!("[tool output pruned]")
            },
            ..tool_result("old")
        })
    );
    assert_eq!(pruned[6..], messages[6..]);
    assert_eq!(messages[2].content().len(), 2);
    validate_messages(&pruned).unwrap();
}
