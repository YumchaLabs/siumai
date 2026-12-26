use std::collections::BTreeMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use siumai_core::{
    ApiModeId, ContentAnnotationTarget, ContentAnnotations, ContentPart, Error, ErrorKind,
    ExecutionOwner, GenerationConfig, LanguageCompletionReason, LanguageIncompleteReason,
    LanguageRequest, LanguageStreamEvent, LanguageTermination, MediaData, MediaPart, Message,
    MessagePart, MessageRole, ModelId, PartialLanguageOutputPart, PlatformId, ProtocolId,
    ProviderId, ProviderScope, ReplayDomain, ReplayDomainId, ResponseDiagnostics, StreamTerminal,
    StructuredOutputSpec, ToolCall, ToolOutcome, ToolResult, ToolSpec, TypedProviderAnnotation,
    UsageValue,
};

use crate::{PromptCacheAnnotationResolver, PromptCacheNodeOptions};

use super::*;

mod audio;
mod video;

pub(super) fn scope() -> ProviderScope {
    ProviderScope::new(ProviderId::new("openai").unwrap())
        .with_platform(PlatformId::new("public-api").unwrap())
        .with_protocol(ProtocolId::new(OPENAI_RESPONSES_PROTOCOL).unwrap())
        .with_api_mode(ApiModeId::new("responses").unwrap())
        .with_replay_domain(ReplayDomain::official(
            ReplayDomainId::new("openai-test").unwrap(),
        ))
}

fn model() -> ModelId {
    ModelId::new("gpt-5.6").unwrap()
}

pub(super) fn extensible_wave(samples: u32, sample_rate: u32, float: bool) -> Vec<u8> {
    let (subformat, bits, align) = if float {
        (3u32, 32u16, 4u16)
    } else {
        (1, 16, 2)
    };
    let data_size = samples * u32::from(align);
    let mut wav = b"RIFF".to_vec();
    wav.extend((60 + data_size).to_le_bytes());
    wav.extend(b"WAVEfmt \x28\0\0\0\xfe\xff\x01\0");
    wav.extend(sample_rate.to_le_bytes());
    wav.extend((sample_rate * u32::from(align)).to_le_bytes());
    wav.extend(align.to_le_bytes());
    wav.extend(bits.to_le_bytes());
    wav.extend(22u16.to_le_bytes());
    wav.extend(bits.to_le_bytes());
    wav.extend(4u32.to_le_bytes());
    wav.extend(subformat.to_le_bytes());
    wav.extend(b"\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71data");
    wav.extend(data_size.to_le_bytes());
    wav.resize(68 + data_size as usize, 0);
    wav
}

#[test]
fn incomplete_timing_items_are_invalid_in_native_and_message_history() {
    for (item, field) in [
        (
            json!({"type": "reasoning_deadline", "id": "rd_1", "reason": "activated"}),
            "deadline",
        ),
        (
            json!({"type": "reasoning_deadline", "id": "rd_1", "deadline": "2026-12-13T10:00:00Z", "reason": ""}),
            "reason",
        ),
        (
            json!({"type": "current_time_reminder", "id": "ctr_1", "current_time": null}),
            "current_time",
        ),
        (json!({"type": "clock_call", "id": "cc_1"}), "call IDs"),
        (
            json!({"type": "clock_call_output", "id": "cco_1", "call_id": "call_clock", "output": " "}),
            "output",
        ),
    ] {
        let response =
            json!({"id": "resp_timing", "model": model(), "status": "completed", "output": [item]});
        let decoded = decode_response(response.to_string().as_bytes(), &scope(), &model()).unwrap();
        assert!(
            validate_native_output(decoded.native())
                .unwrap_err()
                .message()
                .contains(field)
        );
        let projection = decoded
            .portable()
            .unwrap()
            .project_assistant_history()
            .into_message()
            .unwrap();
        let error = encode_request(
            &scope(),
            &model(),
            &LanguageRequest::new(vec![projection]),
            false,
            &BTreeMap::new(),
        )
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(error.message().contains(field));
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TestPromptCacheAnnotation {
    marked: bool,
}

impl TypedProviderAnnotation for TestPromptCacheAnnotation {
    type Target = ContentAnnotationTarget;

    const NAMESPACE: &'static str = "test-openai-cache";
}

#[derive(Debug, Default)]
struct TestPromptCacheResolver;

impl PromptCacheAnnotationResolver for TestPromptCacheResolver {
    fn resolve_content(
        &self,
        annotations: &ContentAnnotations,
    ) -> Result<PromptCacheNodeOptions, Error> {
        annotations
            .decode::<TestPromptCacheAnnotation>()
            .map(|annotation| {
                PromptCacheNodeOptions::new()
                    .with_explicit_breakpoint(annotation.is_some_and(|value| value.marked))
            })
            .map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "invalid test prompt-cache annotation",
                )
                .with_source(source)
            })
    }
}

fn annotated_part(content: ContentPart) -> MessagePart {
    let annotation = TestPromptCacheAnnotation { marked: true };
    MessagePart::from_parts(
        content,
        ContentAnnotations::default()
            .with(&annotation)
            .expect("test annotation"),
    )
}

#[test]
fn responses_usage_subtracts_known_cache_and_reasoning_from_inclusive_totals() {
    for (details, no_cache, text) in [
        (
            json!([{"cached_tokens": 30}, {"reasoning_tokens": 20}]),
            UsageValue::Known(70),
            UsageValue::Known(30),
        ),
        (json!([{}, {}]), UsageValue::Unknown, UsageValue::Unknown),
        (
            json!([{"cached_tokens": 101}, {"reasoning_tokens": 51}]),
            UsageValue::Unknown,
            UsageValue::Unknown,
        ),
    ] {
        let body = serde_json::to_vec(&json!({
            "id": "resp_usage",
            "model": "gpt-5.6",
            "status": "completed",
            "output": [],
            "usage": {
                "input_tokens": 100,
                "input_tokens_details": details[0],
                "output_tokens": 50,
                "output_tokens_details": details[1],
                "total_tokens": 150
            }
        }))
        .unwrap();
        let response = decode_response(&body, &scope(), &model())
            .unwrap()
            .into_result()
            .unwrap();
        assert_eq!(response.usage().no_cache_input_tokens(), no_cache);
        assert_eq!(response.usage().text_output_tokens(), text);
    }
}

#[test]
fn responses_merges_summary_and_unified_effort_and_rejects_conflicts() {
    let mut request = LanguageRequest::new(vec![Message::user("hello")]);
    request.generation.reasoning = Some(siumai_core::ReasoningEffort::Max);
    let encode = |reasoning| {
        let options = RequestEncodingOptions::new(false)
            .with_extra(BTreeMap::from([("reasoning".into(), reasoning)]));
        encode_request_with_options(&scope(), &model(), &request, &options)
    };
    let body = encode(json!({"summary": "auto"})).unwrap();
    assert_eq!(
        body["reasoning"],
        json!({"effort": "max", "summary": "auto"})
    );
    assert_eq!(
        encode(json!({"effort": "max"})).unwrap()["reasoning"]["effort"],
        "max"
    );
    let conflict = encode(json!({"effort": "low", "summary": "auto"})).unwrap_err();
    assert_eq!(conflict.kind(), ErrorKind::InvalidInput);
    assert!(conflict.message().contains("conflicts"));
}

#[test]
fn tools_disabled_omits_request_tools_native_tools_and_raw_controls() {
    let request = LanguageRequest::new(vec![Message::user("hello")])
        .with_tools([ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap()])
        .with_tool_choice(siumai_core::ToolChoice::Required);
    let options = RequestEncodingOptions::new(false)
        .with_tools_disabled(true)
        .with_native_tool(json!({"type": "web_search"}))
        .with_function_tool_options("lookup", FunctionToolEncodingOptions::default())
        .with_extra(BTreeMap::from([
            (
                "tools".into(),
                json!([{"type": "tool_search", "execution": "server"}]),
            ),
            ("tool_choice".into(), json!("auto")),
            ("parallel_tool_calls".into(), json!(true)),
            ("max_tool_calls".into(), json!(3)),
            ("truncation".into(), json!("auto")),
        ]));
    let body = encode_request_with_options(&scope(), &model(), &request, &options).unwrap();
    for field in [
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "max_tool_calls",
    ] {
        assert!(body.get(field).is_none(), "{field}");
    }
    assert_eq!(body["truncation"], "auto");
}

fn fidelity_response() -> Value {
    json!({
        "id": "resp_fidelity",
        "object": "response",
        "created_at": 1785811200,
        "model": "gpt-5.6",
        "status": "completed",
        "output": [
            {
                "id": "rs_1",
                "type": "reasoning",
                "encrypted_content": "encrypted-reasoning",
                "summary": [{"type": "summary_text", "text": "checked inventory"}],
                "content": []
            },
            {
                "id": "cm_1",
                "type": "program",
                "call_id": "call_program",
                "code": "const inventory = await tools.inventory({ sku: '1' });",
                "fingerprint": "program-fingerprint"
            },
            {
                "id": "fc_1",
                "type": "function_call",
                "status": "in_progress",
                "call_id": "call_inventory",
                "name": "inventory",
                "namespace": "warehouse",
                "arguments": "{\"sku\":\"1\"}",
                "caller": {"type": "program", "caller_id": "call_program"}
            },
            {
                "id": "cmo_1",
                "type": "program_output",
                "call_id": "call_program",
                "result": "{\"available\":42}",
                "status": "completed"
            },
            {
                "id": "ws_1",
                "type": "web_search_call",
                "status": "completed",
                "action": {"type": "search", "query": "inventory docs"}
            },
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "phase": "final_answer",
                "content": [
                    {
                        "type": "output_text",
                        "text": "There are 42 units.",
                        "annotations": [{
                            "type": "url_citation",
                            "url": "https://example.com/inventory",
                            "title": "Inventory",
                            "start_index": 10,
                            "end_index": 18
                        }]
                    },
                    {"type": "refusal", "refusal": "restricted detail omitted"}
                ]
            }
        ],
        "usage": {
            "input_tokens": 100,
            "input_tokens_details": {
                "cached_tokens": 80,
                "cache_write_tokens": 10,
                "orchestration_input_tokens": 3,
                "orchestration_input_cached_tokens": null
            },
            "output_tokens": 25,
            "output_tokens_details": {
                "reasoning_tokens": 7,
                "orchestration_output_tokens": 2
            },
            "total_tokens": 125
        },
        "error": null,
        "incomplete_details": null,
        "reasoning": {
            "effort": "medium",
            "mode": "standard",
            "context": "all_turns",
            "summary": null
        }
    })
}

fn opaque_output_part(value: Value) -> ContentPart {
    let item = serde_json::from_value::<OutputItem>(value).expect("native output item");
    ContentPart::ProviderOpaque(
        super::response::opaque_item(&item, &scope(), &model()).expect("opaque output item"),
    )
}

#[test]
fn non_streaming_decode_preserves_native_items_identity_citations_and_usage() {
    let fixture = fidelity_response();
    let body = serde_json::to_vec(&fixture).unwrap();
    let decoded = decode_response(&body, &scope(), &model()).unwrap();
    let portable = decoded.portable().unwrap();

    assert_eq!(decoded.status(), &ResponseStatus::Completed);
    assert_eq!(portable.id(), Some("resp_fidelity"));
    assert_eq!(
        portable.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
    );
    assert_eq!(portable.usage().cache_read_tokens, UsageValue::Known(80));
    assert_eq!(portable.usage().cache_write_tokens, UsageValue::Known(10));
    assert_eq!(portable.usage().reasoning_tokens, UsageValue::Known(7));
    assert_eq!(portable.usage().orchestration_tokens, UsageValue::Known(5));
    assert!(portable.content().iter().any(|part| matches!(
        part,
        ContentPart::Citation(citation)
            if citation.url.as_deref() == Some("https://example.com/inventory")
    )));
    assert!(portable.content().iter().any(|part| matches!(
        part,
        ContentPart::Refusal { reason: Some(reason) }
            if reason == "restricted detail omitted"
    )));
    let local_calls = portable
        .content()
        .iter()
        .filter_map(|part| match part {
            ContentPart::ToolCall(call) => Some(call),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(local_calls.len(), 1);
    assert_eq!(local_calls[0].id(), "call_inventory");
    assert_eq!(local_calls[0].name(), "inventory");

    let opaque = portable
        .content()
        .iter()
        .filter_map(|part| match part {
            ContentPart::ProviderOpaque(item) => Some(item),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(opaque.len(), fixture["output"].as_array().unwrap().len());
    let function = opaque
        .iter()
        .find(|item| item.item_id() == Some("fc_1"))
        .unwrap();
    assert!(
        function.relations().iter().any(|relation| {
            relation.kind() == "call" && relation.target_id() == "call_inventory"
        })
    );
    assert!(
        function.relations().iter().any(|relation| {
            relation.kind() == "caller" && relation.target_id() == "call_program"
        })
    );
    assert_eq!(function.data()["caller"]["caller_id"], "call_program");

    assert_eq!(serde_json::to_value(decoded.native()).unwrap(), fixture);
}

#[test]
fn provider_hosted_tool_output_remains_opaque_and_non_executable() {
    let sentinel = "hosted-tool-secret-sentinel";
    let body = serde_json::to_vec(&json!({
        "id": "resp_hosted_tool",
        "object": "response",
        "created_at": 1785811200,
        "model": "gpt-5.6",
        "status": "completed",
        "output": [{
            "id": "computer_call_1",
            "type": "computer_call",
            "call_id": "provider_call_1",
            "status": "completed",
            "action": {
                "type": "open_url",
                "url": format!("https://example.test/private?token={sentinel}"),
                "headers": {"authorization": sentinel}
            }
        }],
        "usage": null,
        "error": null,
        "incomplete_details": null,
        "reasoning": null
    }))
    .unwrap();

    let decoded = decode_response(&body, &scope(), &model()).unwrap();
    let portable = decoded.portable().unwrap();

    assert!(
        !portable
            .content()
            .iter()
            .any(|part| matches!(part, ContentPart::ToolCall(_)))
    );
    let opaque = portable
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ProviderOpaque(item) if item.item_id() == Some("computer_call_1") => {
                Some(item)
            }
            _ => None,
        })
        .expect("provider-hosted output remains available for native replay");
    assert_eq!(opaque.data()["type"], "computer_call");
    assert!(!format!("{opaque:?}").contains(sentinel));
}

#[test]
fn encrypted_reasoning_larger_than_legacy_limit_remains_replayable() {
    let mut response = fidelity_response();
    response["output"][0]["encrypted_content"] = Value::String("e".repeat(128 * 1024));
    let body = serde_json::to_vec(&response).unwrap();

    let decoded = decode_response(&body, &scope(), &model()).unwrap();
    let native = decoded
        .portable()
        .unwrap()
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ProviderOpaque(item) if item.item_id() == Some("rs_1") => Some(item),
            _ => None,
        })
        .unwrap();

    assert!(native.encoded_json_bytes() > 64 * 1024);
    assert!(native.encoded_json_bytes() < siumai_core::DEFAULT_OPAQUE_ITEM_LIMIT);
}

#[test]
fn direct_function_input_is_bounded_before_json_normalization() {
    let mut response = fidelity_response();
    response["output"][2]["arguments"] = Value::String(format!(
        "{}{{}}",
        " ".repeat(siumai_core::DEFAULT_TOOL_INPUT_BYTE_LIMIT)
    ));
    let body = serde_json::to_vec(&response).unwrap();

    let error = decode_response(&body, &scope(), &model()).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
}

#[test]
fn request_replays_native_program_history_and_copies_caller_to_tool_output() {
    let decoded = decode_response(
        &serde_json::to_vec(&fidelity_response()).unwrap(),
        &scope(),
        &model(),
    )
    .unwrap();
    let user = Message::new(
        MessageRole::User,
        [annotated_part(ContentPart::Text {
            text: "Check inventory".to_string(),
        })],
    );
    let projection = decoded.portable().unwrap().project_assistant_history();
    assert_eq!(projection.omissions().len(), 2);
    let assistant = projection
        .into_message()
        .expect("native replay items remain in assistant history");
    let tool = Message::new(
        MessageRole::Tool,
        [ContentPart::ToolResult(ToolResult {
            call_id: "call_inventory".to_string(),
            name: "inventory".to_string(),
            outcome: ToolOutcome::Success {
                value: json!({"available": 42}),
            },
        })],
    );
    let mut request = LanguageRequest::new(vec![user, assistant, tool]);
    request.structured_output = Some(StructuredOutputSpec {
        name: "inventory_result".to_string(),
        description: None,
        schema: json!({"type": "object"}),
        strict: true,
    });
    let options = RequestEncodingOptions::new(false)
        .with_extra(BTreeMap::from([
            (
                "prompt_cache_options".to_string(),
                json!({"mode": "explicit", "ttl": "30m"}),
            ),
            (TEXT_VERBOSITY_OPTION.to_string(), json!("low")),
        ]))
        .with_native_tool(json!({"type": "web_search"}));

    let body = encode_request_with_options_and_resolver(
        &scope(),
        &model(),
        &request,
        &options,
        &TestPromptCacheResolver,
    )
    .unwrap();
    assert_eq!(
        body["input"][0]["content"][0]["prompt_cache_breakpoint"],
        json!({"mode": "explicit"})
    );
    assert_eq!(body["prompt_cache_options"]["ttl"], "30m");
    assert_eq!(body["text"]["verbosity"], "low");
    assert_eq!(body["text"]["format"]["type"], "json_schema");
    assert_eq!(body["tools"].as_array().unwrap().len(), 1);

    let input = body["input"].as_array().unwrap();
    let fidelity = fidelity_response();
    for native in fidelity["output"].as_array().unwrap() {
        assert!(
            input.contains(native),
            "native item was not replayed: {native}"
        );
    }
    let output = input
        .iter()
        .find(|item| item["type"] == "function_call_output")
        .unwrap();
    assert_eq!(output["call_id"], "call_inventory");
    assert_eq!(output["caller"]["type"], "program");
    assert_eq!(output["caller"]["caller_id"], "call_program");
    assert!(output.get("name").is_none());
    assert!(output.get("namespace").is_none());
}

#[test]
fn request_suppresses_only_semantically_equal_native_projection_siblings() {
    let assistant = Message::new(
        MessageRole::Assistant,
        [
            ContentPart::Text {
                text: "same answer".to_string(),
            },
            opaque_output_part(json!({
                "id": "msg_equal",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "same answer"}]
            })),
            ContentPart::Reasoning {
                text: "same reasoning".to_string(),
            },
            opaque_output_part(json!({
                "id": "reason_equal",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "same reasoning"}],
                "content": []
            })),
            opaque_output_part(json!({
                "id": "program_parent",
                "type": "program",
                "call_id": "call_program",
                "code": "const result = await tools.lookup({ a: 1, b: 2 });",
                "fingerprint": "program-fingerprint"
            })),
            ContentPart::ToolCall(
                ToolCall::local("call_equal", "lookup", json!({"a": 1, "b": 2}))
                    .expect("local tool call"),
            ),
            opaque_output_part(json!({
                "id": "function_equal",
                "type": "function_call",
                "call_id": "call_equal",
                "name": "lookup",
                "arguments": "{ \"b\": 2, \"a\": 1 }",
                "caller": {"type": "program", "caller_id": "call_program"}
            })),
        ],
    );
    let request = LanguageRequest::new(vec![assistant]);

    let body = encode_request(&scope(), &model(), &request, false, &BTreeMap::new()).unwrap();
    let input = body["input"].as_array().unwrap();
    assert_eq!(input.len(), 4);
    assert_eq!(
        input
            .iter()
            .map(|item| item["type"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["message", "reasoning", "program", "function_call"]
    );
    assert_eq!(input[3]["caller"]["type"], "program");
    assert_eq!(input[3]["caller"]["caller_id"], "call_program");
}

#[test]
fn request_rejects_message_and_reasoning_projection_mismatches() {
    let cases = [
        (
            ContentPart::Text {
                text: "portable text".to_string(),
            },
            json!({
                "id": "msg_mismatch",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "native text"}]
            }),
        ),
        (
            ContentPart::Reasoning {
                text: "portable reasoning".to_string(),
            },
            json!({
                "id": "reason_mismatch",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "native reasoning"}],
                "content": []
            }),
        ),
        (
            ContentPart::Media(MediaPart {
                media_type: "image/png".to_string(),
                data: MediaData::Url("https://example.com/portable.png".to_string()),
                name: None,
            }),
            json!({
                "id": "msg_media_mismatch",
                "type": "message",
                "role": "assistant",
                "content": []
            }),
        ),
    ];

    for (portable, native) in cases {
        let request = LanguageRequest::new(vec![Message::new(
            MessageRole::Assistant,
            [portable, opaque_output_part(native)],
        )]);
        let error = encode_request(&scope(), &model(), &request, false, &BTreeMap::new())
            .expect_err("native projection mismatch");
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
}

#[test]
fn request_rejects_native_function_name_and_argument_mismatches() {
    let native = opaque_output_part(json!({
        "id": "function_mismatch",
        "type": "function_call",
        "call_id": "call_mismatch",
        "name": "lookup",
        "arguments": "{\"value\":1}"
    }));
    let portable = [
        ToolCall::local("call_mismatch", "other_lookup", json!({"value": 1})).unwrap(),
        ToolCall::local("call_mismatch", "lookup", json!({"value": 2})).unwrap(),
    ];

    for call in portable {
        let request = LanguageRequest::new(vec![Message::new(
            MessageRole::Assistant,
            [ContentPart::ToolCall(call), native.clone()],
        )]);
        let error = encode_request(&scope(), &model(), &request, false, &BTreeMap::new())
            .expect_err("native function mismatch");
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
}

#[test]
fn request_rejects_program_and_custom_call_id_collisions_with_local_tools() {
    let native = [
        json!({
            "id": "program_collision",
            "type": "program",
            "call_id": "call_collision",
            "code": "return 1;",
            "fingerprint": "program-fingerprint"
        }),
        json!({
            "id": "custom_collision",
            "type": "custom_tool_call",
            "call_id": "call_collision",
            "name": "custom_lookup",
            "input": "opaque input"
        }),
    ];

    for native in native {
        let request = LanguageRequest::new(vec![Message::new(
            MessageRole::Assistant,
            [
                ContentPart::ToolCall(
                    ToolCall::local("call_collision", "lookup", json!({"value": 1})).unwrap(),
                ),
                opaque_output_part(native),
            ],
        )]);
        let error = encode_request(&scope(), &model(), &request, false, &BTreeMap::new())
            .expect_err("provider-owned call ID collision");
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
}

#[test]
fn opaque_history_requires_an_exact_replay_domain() {
    let decoded = decode_response(
        &serde_json::to_vec(&fidelity_response()).unwrap(),
        &scope(),
        &model(),
    )
    .unwrap();
    let assistant = decoded
        .portable()
        .unwrap()
        .project_assistant_history()
        .into_message()
        .expect("native replay content remains");
    let request = LanguageRequest::new(vec![assistant]);
    let azure_scope = ProviderScope::new(ProviderId::new("openai").unwrap())
        .with_platform(PlatformId::new("azure").unwrap())
        .with_protocol(ProtocolId::new(OPENAI_RESPONSES_PROTOCOL).unwrap())
        .with_api_mode(ApiModeId::new("responses").unwrap())
        .with_replay_domain(ReplayDomain::official(
            ReplayDomainId::new("azure-openai-test").unwrap(),
        ));
    let custom_scope = ProviderScope::new(ProviderId::new("openai").unwrap())
        .with_platform(PlatformId::new("public-api").unwrap())
        .with_protocol(ProtocolId::new(OPENAI_RESPONSES_PROTOCOL).unwrap())
        .with_api_mode(ApiModeId::new("responses").unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("openai-test").unwrap(),
        ));
    let account_scope = ProviderScope::new(ProviderId::new("openai").unwrap())
        .with_platform(PlatformId::new("public-api").unwrap())
        .with_protocol(ProtocolId::new(OPENAI_RESPONSES_PROTOCOL).unwrap())
        .with_api_mode(ApiModeId::new("responses").unwrap())
        .with_replay_domain(
            ReplayDomain::official(ReplayDomainId::new("openai-test").unwrap())
                .with_caller_scope(ReplayDomainId::new("account-b").unwrap()),
        );

    for target in [azure_scope, custom_scope, account_scope] {
        let error = encode_request(&target, &model(), &request, false, &BTreeMap::new())
            .expect_err("foreign replay domains must fail before transport");
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
}

#[test]
fn protected_fields_cannot_be_overridden_by_extra_options() {
    let request = LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]);
    let extra = BTreeMap::from([("input".to_string(), json!([]))]);
    let error = encode_request(&scope(), &model(), &request, false, &extra).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(is_protected_option_field("tools"));
    assert!(is_protected_option_field("background"));
    assert!(is_protected_option_field("type"));
    assert!(is_protected_option_field("generate"));
    assert!(!is_protected_option_field("reasoning"));
}

#[test]
fn websocket_request_body_omits_http_transport_fields() {
    let request = LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]);
    let body = encode_request_with_options(
        &scope(),
        &model(),
        &request,
        &RequestEncodingOptions::websocket(),
    )
    .unwrap();

    assert_eq!(body["model"], "gpt-5.6");
    assert!(body.get("stream").is_none());
    assert!(body.get("background").is_none());
    assert!(body.get("type").is_none());
    assert!(body.get("generate").is_none());
}

#[test]
fn failed_and_cancelled_non_streaming_resources_return_bounded_partial_call_errors() {
    for status in ["failed", "cancelled"] {
        let response = json!({
            "id": format!("resp_{status}"),
            "created_at": 1785811200,
            "model": "gpt-5.6",
            "status": status,
            "output": [
                {
                    "id": "msg_partial",
                    "type": "message",
                    "role": "assistant",
                    "status": "incomplete",
                    "content": [
                        {"type": "output_text", "text": "partial text", "annotations": []},
                        {"type": "refusal", "refusal": "partial refusal"}
                    ]
                },
                {
                    "id": "rs_partial",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "partial reasoning"}],
                    "content": []
                },
                {
                    "id": "fc_partial",
                    "type": "function_call",
                    "call_id": "call_partial",
                    "name": "must_not_execute",
                    "arguments": "{\"unsafe\":true}"
                }
            ],
            "usage": {
                "input_tokens": 7,
                "output_tokens": 3,
                "total_tokens": 10
            },
            "error": if status == "failed" {
                json!({"code": "server_error", "message": "provider detail"})
            } else {
                Value::Null
            },
            "incomplete_details": null,
            "reasoning": null
        });
        let decoded =
            decode_response(&serde_json::to_vec(&response).unwrap(), &scope(), &model()).unwrap();
        assert_eq!(decoded.status().as_str(), status);
        let error = decoded.into_result().unwrap_err();
        assert_eq!(
            error.kind(),
            if status == "failed" {
                ErrorKind::Unavailable
            } else {
                ErrorKind::Cancelled
            }
        );
        let partial = error.partial().expect("bounded partial output");
        assert_eq!(partial.usage().input_tokens, UsageValue::Known(7));
        assert_eq!(partial.usage().output_tokens, UsageValue::Known(3));
        assert_eq!(partial.content().len(), 3);
        assert!(matches!(
            partial.content(),
            [
                PartialLanguageOutputPart::Text { text },
                PartialLanguageOutputPart::Refusal {
                    reason: Some(refusal)
                },
                PartialLanguageOutputPart::Reasoning { text: reasoning }
            ] if text == "partial text"
                && refusal == "partial refusal"
                && reasoning == "partial reasoning"
        ));
        assert!(!format!("{error:?}").contains("provider detail"));
        assert!(!format!("{partial:?}").contains("must_not_execute"));
    }
}

#[test]
fn background_resource_decode_remains_native_until_it_is_terminal() {
    let response = json!({
        "id": "resp_background",
        "created_at": 1785811200,
        "model": "gpt-5.6",
        "status": "queued",
        "output": [],
        "usage": null,
        "error": null,
        "incomplete_details": null,
        "reasoning": null
    });
    let body = serde_json::to_vec(&response).unwrap();
    let native = decode_response_resource(&body).unwrap();
    assert_eq!(native.status, ResponseStatus::Queued);
    assert_eq!(
        decode_response(&body, &scope(), &model())
            .unwrap_err()
            .kind(),
        ErrorKind::Protocol
    );
}

#[test]
fn resolver_projects_annotated_text_image_and_file_blocks() {
    let request = LanguageRequest::new(vec![Message::new(
        MessageRole::User,
        [
            annotated_part(ContentPart::Text {
                text: "inspect these inputs".to_string(),
            }),
            annotated_part(ContentPart::Media(MediaPart {
                media_type: "image/png".to_string(),
                data: MediaData::Url("https://example.com/input.png".to_string()),
                name: None,
            })),
            annotated_part(ContentPart::Media(MediaPart {
                media_type: "application/pdf".to_string(),
                data: MediaData::Url("https://example.com/input.pdf".to_string()),
                name: Some("input.pdf".to_string()),
            })),
        ],
    )]);
    let options = RequestEncodingOptions::new(false);

    let body = encode_request_with_options_and_resolver(
        &scope(),
        &model(),
        &request,
        &options,
        &TestPromptCacheResolver,
    )
    .unwrap();
    let blocks = body["input"][0]["content"].as_array().unwrap();
    assert_eq!(blocks[0]["type"], "input_text");
    assert_eq!(blocks[1]["type"], "input_image");
    assert_eq!(blocks[2]["type"], "input_file");
    assert!(
        blocks
            .iter()
            .all(|block| { block["prompt_cache_breakpoint"] == json!({"mode": "explicit"}) })
    );
}

#[test]
fn compatible_media_dialect_encodes_video_without_enabling_generic_files() {
    let video = ContentPart::Media(MediaPart {
        media_type: "video/mp4".to_string(),
        data: MediaData::Url("https://example.com/input.mp4".to_string()),
        name: None,
    });
    let request = LanguageRequest::new(vec![Message::new(MessageRole::User, [video.clone()])]);

    let native_error = encode_request_with_options(
        &scope(),
        &model(),
        &request,
        &RequestEncodingOptions::new(false),
    )
    .unwrap_err();
    assert_eq!(native_error.kind(), ErrorKind::Unsupported);

    let dialect = ResponsesMediaDialect::native()
        .with_video_input(true)
        .with_file_input(false);
    let options = RequestEncodingOptions::new(false).with_media_dialect(dialect);
    let body = encode_request_with_options(&scope(), &model(), &request, &options).unwrap();
    assert_eq!(body["input"][0]["content"][0]["type"], "input_video");
    assert_eq!(
        body["input"][0]["content"][0]["video_url"],
        "https://example.com/input.mp4"
    );

    let file_request = LanguageRequest::new(vec![Message::new(
        MessageRole::User,
        [ContentPart::Media(MediaPart {
            media_type: "application/pdf".to_string(),
            data: MediaData::Url("https://example.com/input.pdf".to_string()),
            name: Some("input.pdf".to_string()),
        })],
    )]);
    let file_error =
        encode_request_with_options(&scope(), &model(), &file_request, &options).unwrap_err();
    assert_eq!(file_error.kind(), ErrorKind::Unsupported);
}

#[test]
fn resolver_rejects_annotated_non_content_nodes() {
    let request = LanguageRequest::new(vec![Message::new(
        MessageRole::Assistant,
        [annotated_part(ContentPart::Reasoning {
            text: "private state".to_string(),
        })],
    )]);
    let error = encode_request_with_options_and_resolver(
        &scope(),
        &model(),
        &request,
        &RequestEncodingOptions::new(false),
        &TestPromptCacheResolver,
    )
    .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
}

#[test]
fn function_tool_options_enable_programmatic_callers_losslessly() {
    let mut request = LanguageRequest::new(vec![Message::text(MessageRole::User, "inventory")]);
    request.tools.push(
        ToolSpec::new(
            "get_inventory",
            Some("Read inventory".to_string()),
            json!({
                "type": "object",
                "properties": {"sku": {"type": "string"}},
                "required": ["sku"]
            }),
        )
        .unwrap(),
    );
    let options = RequestEncodingOptions::new(false).with_function_tool_options(
        "get_inventory",
        FunctionToolEncodingOptions::default()
            .with_strict(true)
            .with_defer_loading(true)
            .with_allowed_caller(FunctionToolCaller::Programmatic)
            .with_output_schema(json!({"type": "object"})),
    );

    let body = encode_request_with_options(&scope(), &model(), &request, &options).unwrap();
    assert_eq!(body["tools"][0]["strict"], true);
    assert_eq!(body["tools"][0]["defer_loading"], true);
    assert_eq!(body["tools"][0]["allowed_callers"], json!(["programmatic"]));
    assert_eq!(body["tools"][0]["output_schema"], json!({"type": "object"}));
}

#[test]
fn function_tool_namespace_debug_redacts_provider_identifiers() {
    let name = "namespace-name-secret";
    let description = "namespace-description-secret";
    let options = FunctionToolEncodingOptions::default().with_namespace(name, description);

    let debug = format!("{options:?}");
    assert!(!debug.contains(name));
    assert!(!debug.contains(description));
    assert!(debug.contains("<redacted>"));
}

#[test]
fn function_tool_options_reject_unknown_tool_names() {
    let request = LanguageRequest::new(vec![Message::text(MessageRole::User, "inventory")]);
    let options = RequestEncodingOptions::new(false).with_function_tool_options(
        "missing_tool",
        FunctionToolEncodingOptions::default()
            .with_allowed_caller(FunctionToolCaller::Programmatic),
    );

    let error = encode_request_with_options(&scope(), &model(), &request, &options).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
}

#[test]
fn stream_waits_for_complete_tool_json_and_emits_one_terminal() {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    decoder
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap();
    let added = decoder
        .decode(
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "id": "fc_stream",
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": "call_stream",
                    "name": "lookup",
                    "arguments": ""
                }
            })
            .to_string(),
        )
        .unwrap();
    assert!(added.iter().any(|event| matches!(
        event,
        LanguageStreamEvent::ToolInputStart { id, .. } if id == "call_stream"
    )));

    let first_half = decoder
        .decode(
            &json!({
                "type": "response.function_call_arguments.delta",
                "sequence_number": 2,
                "item_id": "fc_stream",
                "output_index": 0,
                "delta": "{\"q\":"
            })
            .to_string(),
        )
        .unwrap();
    assert!(
        !first_half
            .iter()
            .any(|event| matches!(event, LanguageStreamEvent::ToolCall(_)))
    );
    decoder
        .decode(
            &json!({
                "type": "response.function_call_arguments.delta",
                "sequence_number": 3,
                "item_id": "fc_stream",
                "output_index": 0,
                "delta": "\"tea\"}"
            })
            .to_string(),
        )
        .unwrap();
    decoder
        .decode(
            &json!({
                "type": "response.function_call_arguments.done",
                "sequence_number": 4,
                "item_id": "fc_stream",
                "output_index": 0,
                "arguments": "{\"q\":\"tea\"}"
            })
            .to_string(),
        )
        .unwrap();
    let done = decoder
        .decode_native(
            &json!({
                "type": "response.output_item.done",
                "sequence_number": 5,
                "output_index": 0,
                "item": {
                    "id": "fc_stream",
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": "call_stream",
                    "name": "lookup",
                    "arguments": "{\"q\":\"tea\"}"
                }
            })
            .to_string(),
        )
        .unwrap();
    assert_eq!(
        done.native().kind(),
        &ResponsesStreamEventKind::OutputItemDone
    );
    assert!(
        matches!(done.native().item(), Some(OutputItem::FunctionCall(call))
        if call.call_id == "call_stream")
    );
    assert!(
        !done
            .portable_events()
            .iter()
            .any(|event| matches!(event, LanguageStreamEvent::ToolCall(_)))
    );
    assert!(
        !done
            .portable_events()
            .iter()
            .any(|event| matches!(event, LanguageStreamEvent::ProviderOpaque(_)))
    );

    let terminal = decoder
        .decode(
            &json!({
                "type": "response.completed",
                "sequence_number": 6,
                "response": {
                    "id": "resp_stream",
                    "created_at": 1785811200,
                    "model": "gpt-5.6",
                    "status": "completed",
                    "output": [{
                        "id": "fc_stream",
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": "call_stream",
                        "name": "lookup",
                        "arguments": "{\"q\":\"tea\"}"
                    }],
                    "usage": {
                        "input_tokens": 0,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens": 2,
                        "output_tokens_details": {"reasoning_tokens": 0},
                        "total_tokens": 2
                    },
                    "error": null,
                    "incomplete_details": null,
                    "reasoning": null
                }
            })
            .to_string(),
        )
        .unwrap();
    assert_eq!(
        terminal
            .iter()
            .filter(|event| event.terminal().is_some())
            .count(),
        1
    );
    assert!(terminal.iter().any(|event| matches!(
        event,
        LanguageStreamEvent::Usage(update)
            if update.usage().input_tokens == UsageValue::Known(0)
    )));
    assert!(terminal.iter().any(|event| matches!(
        event,
        LanguageStreamEvent::ToolCall(call)
            if call.id() == "call_stream" && call.arguments() == &json!({"q": "tea"})
    )));
    assert!(matches!(
        terminal.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.termination()
                == &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
    ));
    assert!(decoder.decode("{}").is_err());
    assert!(decoder.finish().unwrap().is_empty());
    assert!(decoder.finish().is_err());
}

#[test]
fn terminal_tool_call_events_match_completed_and_incomplete_responses() {
    for status in ["completed", "incomplete"] {
        for stage in ["done", "omitted", "in_progress", "terminal_only"] {
            let call = json!({
                "id": "fc_reconcile",
                "type": "function_call",
                "status": "completed",
                "call_id": "call_reconcile",
                "name": "lookup",
                "arguments": "{\"q\":\"tea\"}"
            });
            let mut decoder = match stage {
                "done" | "omitted" => completed_function_decoder("{\"q\":\"tea\"}"),
                _ => ResponsesStreamDecoder::new(scope(), model()),
            };
            if stage == "in_progress" {
                let mut added = call.clone();
                added["status"] = json!("in_progress");
                added["arguments"] = json!("");
                let events = decoder
                    .decode(
                        &json!({
                            "type": "response.output_item.added",
                            "sequence_number": 1,
                            "output_index": 0,
                            "item": added
                        })
                        .to_string(),
                    )
                    .unwrap();
                assert!(
                    events
                        .iter()
                        .all(|event| !matches!(event, LanguageStreamEvent::ToolCall(_)))
                );
            }
            let output = if stage == "omitted" {
                json!([])
            } else {
                json!([call])
            };
            let mut terminal: Value =
                serde_json::from_str(&completed_function_response(3, output)).unwrap();
            terminal["type"] = json!(format!("response.{status}"));
            terminal["response"]["status"] = json!(status);
            if status == "incomplete" {
                terminal["response"]["incomplete_details"] = json!({"reason": "max_output_tokens"});
            }

            let events = decoder.decode(&terminal.to_string()).unwrap();
            let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
                events.last()
            else {
                panic!("expected a successful terminal for {status}/{stage}");
            };
            let emitted = events
                .iter()
                .filter_map(|event| match event {
                    LanguageStreamEvent::ToolCall(call) => Some(call),
                    _ => None,
                })
                .collect::<Vec<_>>();
            let projected = response
                .content()
                .iter()
                .filter_map(|part| match part {
                    ContentPart::ToolCall(call) => Some(call),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(emitted, projected, "{status}/{stage}");
            assert_eq!(emitted.len(), 1, "{status}/{stage}");
            assert_eq!(emitted[0].arguments(), &json!({"q": "tea"}));
            assert_eq!(
                events
                    .iter()
                    .filter(|event| event.terminal().is_some())
                    .count(),
                1
            );
            let expected_termination = if status == "completed" {
                LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
            } else {
                LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens)
            };
            assert_eq!(response.termination(), &expected_termination);
            assert!(decoder.terminal_seen());
            assert!(decoder.finish().unwrap().is_empty());
        }
    }
}

#[test]
fn failed_and_cancelled_terminals_keep_late_partial_after_function_item_done() {
    for status in ["failed", "cancelled"] {
        for arguments in ["{", "{\"q\":\"tea\"}"] {
            let added = json!({
                "id": "fc_reconcile",
                "type": "function_call",
                "status": "in_progress",
                "call_id": "call_reconcile",
                "name": "lookup",
                "arguments": ""
            });
            let mut done = added.clone();
            done["status"] = json!(if arguments == "{" {
                "incomplete"
            } else {
                "completed"
            });
            done["arguments"] = json!(arguments);
            let mut decoder = completed_native_item_decoder(added, done.clone());
            let mut terminal: Value = serde_json::from_str(&completed_function_response(
                3,
                json!([
                    done,
                    {
                        "id": "msg_late",
                        "type": "message",
                        "role": "assistant",
                        "status": "incomplete",
                        "content": [{
                            "type": "output_text",
                            "text": "saved",
                            "annotations": []
                        }]
                    }
                ]),
            ))
            .unwrap();
            terminal["type"] = json!(format!("response.{status}"));
            terminal["response"]["status"] = json!(status);
            terminal["response"]["usage"] = json!({
                "input_tokens": 7,
                "output_tokens": 3,
                "total_tokens": 10
            });
            if status == "failed" {
                terminal["response"]["error"] =
                    json!({"code": "server_error", "message": "private detail"});
            }

            let events = decoder.decode(&terminal.to_string()).unwrap();
            assert!(
                events
                    .iter()
                    .all(|event| !matches!(event, LanguageStreamEvent::ToolCall(_)))
            );
            assert!(events.iter().any(|event| matches!(
                event,
                LanguageStreamEvent::Usage(update)
                    if update.usage().input_tokens == UsageValue::Known(7)
                        && update.usage().output_tokens == UsageValue::Known(3)
            )));
            let partial = match (status, events.last()) {
                (
                    "failed",
                    Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                        error,
                        partial: Some(partial),
                    })),
                ) => {
                    assert_eq!(error.kind(), ErrorKind::Unavailable);
                    partial
                }
                (
                    "cancelled",
                    Some(LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                        partial: Some(partial),
                        ..
                    })),
                ) => partial,
                _ => panic!("expected the provider terminal and late partial for {status}"),
            };
            assert!(matches!(
                partial.content(),
                [PartialLanguageOutputPart::Text { text }] if text == "saved"
            ));
            assert_eq!(partial.usage().input_tokens, UsageValue::Known(7));
            assert_eq!(partial.usage().output_tokens, UsageValue::Known(3));
            assert_eq!(partial.usage().total_tokens, UsageValue::Known(10));
            assert!(matches!(
                decoder.terminal_response().unwrap().output.first(),
                Some(OutputItem::FunctionCall(call)) if call.arguments == arguments
            ));
            assert_eq!(
                events
                    .iter()
                    .filter(|event| event.terminal().is_some())
                    .count(),
                1
            );
            assert!(decoder.terminal_seen());
            assert!(decoder.finish().unwrap().is_empty());
        }
    }
}

#[test]
fn truncated_function_arguments_are_not_promoted_to_terminal_tool_calls() {
    for status in ["completed", "incomplete"] {
        let mut decoder = completed_function_decoder("{");
        let mut terminal: Value = serde_json::from_str(&completed_function_response(
            3,
            json!([{
                "id": "fc_reconcile",
                "type": "function_call",
                "status": "incomplete",
                "call_id": "call_reconcile",
                "name": "lookup",
                "arguments": "{"
            }]),
        ))
        .unwrap();
        terminal["type"] = json!(format!("response.{status}"));
        terminal["response"]["status"] = json!(status);
        if status == "completed" {
            let error = decoder.decode(&terminal.to_string()).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Protocol);
            assert!(!decoder.terminal_seen());
            assert!(decoder.terminal_response().is_none());
        } else {
            terminal["response"]["incomplete_details"] = json!({"reason": "max_output_tokens"});
            let events = decoder.decode(&terminal.to_string()).unwrap();
            assert!(
                events
                    .iter()
                    .all(|event| !matches!(event, LanguageStreamEvent::ToolCall(_)))
            );
            assert!(matches!(
                events.last(),
                Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
                    if response.termination()
                        == &LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens)
                        && response.content().iter().all(
                            |part| !matches!(part, ContentPart::ToolCall(_))
                        )
            ));
            assert!(decoder.terminal_seen());
            assert!(decoder.finish().unwrap().is_empty());
        }
    }
}

#[test]
fn incomplete_terminal_rejects_an_omitted_in_progress_message() {
    let mut decoder = partial_message_decoder("hel");
    let mut terminal: Value =
        serde_json::from_str(&completed_function_response(3, json!([]))).unwrap();
    terminal["type"] = json!("response.incomplete");
    terminal["response"]["status"] = json!("incomplete");
    terminal["response"]["incomplete_details"] = json!({"reason": "max_output_tokens"});

    let error = decoder.decode(&terminal.to_string()).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Protocol);
    assert!(!decoder.terminal_seen());
    assert!(decoder.terminal_response().is_none());
}

#[test]
fn custom_tool_call_stream_emits_portable_tool_events_and_tool_calls_termination() {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    decoder
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap();

    let added = decoder
        .decode(
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "id": "ctc_1",
                    "type": "custom_tool_call",
                    "status": "in_progress",
                    "call_id": "call_custom",
                    "name": "sql",
                    "input": ""
                }
            })
            .to_string(),
        )
        .unwrap();
    assert!(matches!(
        added.as_slice(),
        [LanguageStreamEvent::ToolInputStart { id, name, owner: ExecutionOwner::Local }]
            if id == "call_custom" && name == "sql"
    ));

    let delta = decoder
        .decode(
            &json!({
                "type": "response.custom_tool_call_input.delta",
                "sequence_number": 2,
                "item_id": "ctc_1",
                "output_index": 0,
                "delta": "SELECT 1"
            })
            .to_string(),
        )
        .unwrap();
    assert!(matches!(
        delta.as_slice(),
        [LanguageStreamEvent::ToolInputDelta { id, delta }]
            if id == "call_custom" && delta == "SELECT 1"
    ));
    let input_done = decoder
        .decode(
            &json!({
                "type": "response.custom_tool_call_input.done",
                "sequence_number": 3,
                "item_id": "ctc_1",
                "output_index": 0,
                "input": "SELECT 1"
            })
            .to_string(),
        )
        .unwrap();
    assert!(input_done.is_empty());

    let item_done = decoder
        .decode(
            &json!({
                "type": "response.output_item.done",
                "sequence_number": 4,
                "output_index": 0,
                "item": {
                    "id": "ctc_1",
                    "type": "custom_tool_call",
                    "status": "completed",
                    "call_id": "call_custom",
                    "name": "sql",
                    "input": "SELECT 1"
                }
            })
            .to_string(),
        )
        .unwrap();
    assert!(item_done.is_empty());

    let terminal = decoder
        .decode(
            &json!({
                "type": "response.completed",
                "sequence_number": 5,
                "response": {
                    "id": "resp_stream",
                    "model": "gpt-5.6",
                    "status": "completed",
                    "output": [{
                        "id": "ctc_1",
                        "type": "custom_tool_call",
                        "status": "completed",
                        "call_id": "call_custom",
                        "name": "sql",
                        "input": "SELECT 1"
                    }]
                }
            })
            .to_string(),
        )
        .unwrap();
    assert!(terminal.iter().any(|event| matches!(
        event,
        LanguageStreamEvent::ToolCall(call)
            if call.id() == "call_custom"
                && call.name() == "sql"
                && call.arguments() == &json!("SELECT 1")
    )));
    assert!(matches!(
        terminal.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.termination()
                == &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
    ));
}

#[test]
fn streamed_function_input_is_bounded_before_json_normalization() {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    decoder
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap();
    decoder
        .decode(
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "id": "fc_bounded",
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": "call_bounded",
                    "name": "lookup",
                    "arguments": "{"
                }
            })
            .to_string(),
        )
        .unwrap();
    let oversized = json!({
        "type": "response.function_call_arguments.delta",
        "sequence_number": 2,
        "item_id": "fc_bounded",
        "output_index": 0,
        "delta": " ".repeat(siumai_core::DEFAULT_TOOL_INPUT_BYTE_LIMIT)
    })
    .to_string();

    let error = decoder.decode(&oversized).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
}

#[test]
fn completed_function_input_is_bounded_without_deltas() {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    decoder
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap();
    decoder
        .decode(
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "id": "fc_final_bounded",
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": "call_final_bounded",
                    "name": "lookup",
                    "arguments": ""
                }
            })
            .to_string(),
        )
        .unwrap();
    let oversized = json!({
        "type": "response.output_item.done",
        "sequence_number": 2,
        "output_index": 0,
        "item": {
            "id": "fc_final_bounded",
            "type": "function_call",
            "status": "completed",
            "call_id": "call_final_bounded",
            "name": "lookup",
            "arguments": format!(
                "{}{{}}",
                " ".repeat(siumai_core::DEFAULT_TOOL_INPUT_BYTE_LIMIT)
            )
        }
    })
    .to_string();

    let error = decoder.decode(&oversized).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
}

#[test]
fn empty_deltas_are_noops_only_for_active_items() {
    let message = json!({"type":"message", "id":"i", "role":"assistant", "content":null});
    let reasoning = json!({"type":"reasoning", "id":"i", "summary":null, "content":null});
    for (kind, item) in [
        ("response.output_text.delta", message.clone()),
        ("response.refusal.delta", message),
        ("response.reasoning_text.delta", reasoning.clone()),
        ("response.reasoning_summary_text.delta", reasoning),
        (
            "response.function_call_arguments.delta",
            json!({"type":"function_call","id":"i","name":"lookup","call_id":"c","arguments":""}),
        ),
        (
            "response.custom_tool_call_input.delta",
            json!({"type":"custom_tool_call","id":"i","name":"lookup","call_id":"c","input":""}),
        ),
    ] {
        let mut decoder = ResponsesStreamDecoder::new(scope(), model());
        decoder.decode(&json!({"type":"response.created","sequence_number":0,"response":progress_response("in_progress")}).to_string()).unwrap();
        decoder.decode(&json!({"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":item}).to_string()).unwrap();
        let mut delta =
            json!({"type":kind,"sequence_number":2,"output_index":0,"item_id":"i","delta":""});
        assert!(
            decoder.decode(&delta.to_string()).unwrap().is_empty(),
            "{kind}"
        );
        delta["sequence_number"] = json!(3);
        delta["item_id"] = json!("unknown");
        assert_eq!(
            decoder.decode(&delta.to_string()).unwrap_err().kind(),
            ErrorKind::Protocol
        );
    }
}

#[test]
fn text_deltas_still_require_a_string_and_an_open_lane() {
    for invalid in [None, Some(Value::Null), Some(json!(42))] {
        let mut decoder = partial_message_decoder("hello");
        let mut event = json!({"type":"response.output_text.delta","item_id":"msg_partial","sequence_number":3,"output_index":0});
        if let Some(value) = invalid {
            event["delta"] = value;
        }
        assert_eq!(
            decoder.decode(&event.to_string()).unwrap_err().kind(),
            ErrorKind::Protocol
        );
    }
    let mut decoder = partial_message_decoder("hello");
    decoder.decode(&json!({"type":"response.output_text.done","item_id":"msg_partial","sequence_number":3,"output_index":0,"text":"hello"}).to_string()).unwrap();
    let closed = json!({"type":"response.output_text.delta","item_id":"msg_partial","sequence_number":4,"output_index":0,"delta":""});
    assert_eq!(
        decoder.decode(&closed.to_string()).unwrap_err().kind(),
        ErrorKind::Protocol
    );
}

#[test]
fn completed_usage_retains_progress_counts_and_unknown_dimensions() {
    for usage in [Value::Null, json!({"output_tokens":5})] {
        let mut decoder = ResponsesStreamDecoder::new(scope(), model());
        let mut response = progress_response("in_progress");
        response["usage"] = json!({"input_tokens":10,"input_tokens_details":{"cached_tokens":3},"output_tokens_details":{"reasoning_tokens":2}});
        decoder
            .decode(
                &json!({"type":"response.in_progress","sequence_number":0,"response":response})
                    .to_string(),
            )
            .unwrap();
        response["status"] = json!("completed");
        response["usage"] = usage.clone();
        response["output"] = json!([{"type":"message","role":"assistant","id":"msg","status":"completed","content":[{"type":"output_text","text":"answer","annotations":null}]}]);
        let events = decoder
            .decode(
                &json!({"type":"response.completed","sequence_number":1,"response":response})
                    .to_string(),
            )
            .unwrap();
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            events.last()
        else {
            panic!("expected completion")
        };
        let counts = response.usage();
        assert_eq!(counts.input_tokens, UsageValue::Known(10));
        assert_eq!(counts.cache_read_tokens, UsageValue::Known(3));
        assert_eq!(counts.reasoning_tokens, UsageValue::Known(2));
        assert_eq!(counts.total_tokens, UsageValue::Unknown);
        if usage.is_null() {
            assert_eq!(counts.output_tokens, UsageValue::Unknown);
        } else {
            assert_eq!(counts.output_tokens, UsageValue::Known(5));
            assert_eq!(counts.text_output_tokens(), UsageValue::Known(3));
            assert!(events.iter().any(|event| matches!(event, LanguageStreamEvent::Usage(update) if update.usage() == counts)));
        }
    }
}

#[test]
fn usage_only_terminal_still_emits_started_usage_and_one_terminal() {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    assert!(decoder.replay_status().is_pending());
    assert!(!decoder.replay_status().is_available());
    let events = decoder
        .decode(
            &json!({
                "type": "response.completed",
                "sequence_number": 0,
                "response": {
                    "id": "resp_usage_only",
                    "created_at": 1785811200,
                    "model": "gpt-5.6",
                    "status": "completed",
                    "output": [],
                    "usage": {
                        "input_tokens": 0,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens": 0,
                        "output_tokens_details": {"reasoning_tokens": 0},
                        "total_tokens": 0
                    },
                    "error": null,
                    "incomplete_details": null,
                    "reasoning": null
                }
            })
            .to_string(),
        )
        .unwrap();
    assert!(matches!(
        events.first(),
        Some(LanguageStreamEvent::Started { id: Some(id), .. }) if id == "resp_usage_only"
    ));
    assert!(events.iter().any(|event| matches!(
        event,
        LanguageStreamEvent::Usage(update)
            if update.usage().total_tokens == UsageValue::Known(0)
    )));
    assert_eq!(
        events
            .iter()
            .filter(|event| event.terminal().is_some())
            .count(),
        1
    );
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.content().is_empty()
    ));
}

#[test]
fn terminal_status_matrix_preserves_partial_failed_and_cancelled_responses() {
    let mut incomplete = ResponsesStreamDecoder::new(scope(), model());
    let events = incomplete
        .decode(&terminal_frame(
            "response.incomplete",
            "incomplete",
            json!({
                "reason": "max_output_tokens"
            }),
            Value::Null,
        ))
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.termination()
                == &LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens)
    ));

    let mut cancelled = ResponsesStreamDecoder::new(scope(), model());
    let events = cancelled
        .decode(&terminal_frame(
            "response.cancelled",
            "cancelled",
            Value::Null,
            Value::Null,
        ))
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
            partial: Some(partial), ..
        })) if partial.usage().input_tokens == UsageValue::Known(5)
            && matches!(
                partial.content(),
                [
                    PartialLanguageOutputPart::Text { text },
                    PartialLanguageOutputPart::Reasoning { text: reasoning }
                ] if text == "partial cancelled" && reasoning == "reasoning cancelled"
            )
    ));

    let mut failed = ResponsesStreamDecoder::new(scope(), model());
    let events = failed
        .decode(&terminal_frame(
            "response.failed",
            "failed",
            Value::Null,
            json!({"code": "server_error", "message": "sensitive provider message"}),
        ))
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
            partial: Some(partial), error
        })) if partial.usage().output_tokens == UsageValue::Known(2)
            && matches!(
                partial.content(),
                [
                    PartialLanguageOutputPart::Text { text },
                    PartialLanguageOutputPart::Reasoning { text: reasoning }
                ] if text == "partial failed" && reasoning == "reasoning failed"
            )
            && error.message() == "OpenAI Responses generation failed"
    ));
}

#[test]
fn failed_terminal_does_not_promote_unsettled_tool_input_to_an_executable_call() {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    decoder
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap();
    decoder
        .decode(
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "id": "fc_failed",
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": "call_failed",
                    "name": "must_not_execute",
                    "arguments": ""
                }
            })
            .to_string(),
        )
        .unwrap();

    let events = decoder
        .decode(
            &json!({
                "type": "response.failed",
                "sequence_number": 2,
                "response": {
                    "id": "resp_stream",
                    "created_at": 1785811200,
                    "model": "gpt-5.6",
                    "status": "failed",
                    "output": [{
                        "id": "fc_failed",
                        "type": "function_call",
                        "status": "incomplete",
                        "call_id": "call_failed",
                        "name": "must_not_execute",
                        "arguments": "{\"unsafe\":true}"
                    }],
                    "usage": null,
                    "error": {"code": "server_error", "message": "private detail"},
                    "incomplete_details": null,
                    "reasoning": null
                }
            })
            .to_string(),
        )
        .unwrap();

    assert!(events.iter().all(|event| !matches!(
        event,
        LanguageStreamEvent::ToolInputDelta { .. } | LanguageStreamEvent::ToolCall(_)
    )));
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
            partial: None,
            error
        })) if error.kind() == ErrorKind::Unavailable
    ));
    assert!(matches!(
        decoder.terminal_response().map(|response| response.output.as_slice()),
        Some([OutputItem::FunctionCall(call)]) if call.name == "must_not_execute"
    ));
}

#[test]
fn early_error_and_eof_are_terminal_failures_not_success() {
    let mut early_error = ResponsesStreamDecoder::new(scope(), model()).with_response_diagnostics(
        ResponseDiagnostics::default()
            .with_status(200)
            .with_retry_after(Duration::from_secs(2)),
    );
    let frame = early_error
        .decode_native(
            &json!({
                "type": "error",
                "sequence_number": 0,
                "code": "rate_limit_exceeded",
                "message": "provider detail",
                "param": null
            })
            .to_string(),
        )
        .unwrap();
    assert_eq!(frame.native().kind(), &ResponsesStreamEventKind::Error);
    assert_eq!(
        frame
            .native()
            .error()
            .and_then(|error| error.code.as_deref()),
        Some("rate_limit_exceeded")
    );
    let [
        LanguageStreamEvent::Terminal(StreamTerminal::Failed {
            error,
            partial: None,
        }),
    ] = frame.portable_events()
    else {
        panic!("expected one canonical failed terminal");
    };
    assert_eq!(error.kind(), ErrorKind::RateLimited);
    assert_eq!(
        error.diagnostics().and_then(|value| value.retry_after()),
        Some(Duration::from_secs(2))
    );
    assert!(!format!("{error:?}").contains("provider detail"));
    assert!(early_error.decode("{}").is_err());

    let mut eof = ResponsesStreamDecoder::new(scope(), model());
    eof.decode(
        &json!({
            "type": "response.created",
            "sequence_number": 0,
            "response": progress_response("in_progress")
        })
        .to_string(),
    )
    .unwrap();
    let error = eof.finish().unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
    assert!(!eof.terminal_seen());
    assert!(eof.finish().is_err());
}

#[test]
fn overload_envelopes_produce_one_sanitized_failed_terminal() {
    const PRIVATE: &str = "private overload detail";
    let nested = json!({"type": "service_unavailable_error", "message": PRIVATE});
    let mut failed = progress_response("failed");
    failed["error"] = json!({
        "code": "server_is_overloaded", "type": "service_unavailable_error", "message": PRIVATE,
    });
    for (event, code, kind) in [
        (
            json!({"type": "error", "code": "server_is_overloaded", "message": PRIVATE}),
            Some("server_is_overloaded"),
            None,
        ),
        (
            json!({"type": "error", "error": nested}),
            None,
            Some("service_unavailable_error"),
        ),
        (
            json!({"type": "response.failed", "response": failed}),
            Some("server_is_overloaded"),
            Some("service_unavailable_error"),
        ),
    ] {
        let mut decoder = ResponsesStreamDecoder::new(scope(), model()).with_response_diagnostics(
            ResponseDiagnostics::default()
                .with_status(200)
                .with_retry_after(Duration::from_secs(3)),
        );
        let frame = decoder.decode_native(&event.to_string()).unwrap();
        let terminals = frame
            .portable_events()
            .iter()
            .filter_map(LanguageStreamEvent::terminal)
            .collect::<Vec<_>>();
        let [
            StreamTerminal::Failed {
                error,
                partial: None,
            },
        ] = terminals.as_slice()
        else {
            panic!("expected one failed terminal");
        };
        assert_eq!(error.kind(), ErrorKind::Unavailable);
        let diagnostics = error.diagnostics().unwrap();
        assert_eq!(diagnostics.status(), Some(200));
        assert_eq!(diagnostics.retry_after(), Some(Duration::from_secs(3)));
        assert_eq!(diagnostics.provider_code(), code);
        assert_eq!(diagnostics.provider_type(), kind);
        assert!(!format!("{frame:?} {error:?} {error}").contains(PRIVATE));
        assert!(decoder.terminal_seen());
        assert!(decoder.decode(&event.to_string()).is_err());
        assert!(decoder.finish().unwrap().is_empty());
    }
}

#[test]
fn outbound_sse_preserves_only_the_documented_overload_code() {
    for (provider_code, expected) in [
        (None, "server_error"),
        (Some("private_code"), "server_error"),
        (Some("server_is_overloaded"), "server_is_overloaded"),
    ] {
        let mut encoder = ResponsesSseEncoder::new().with_model(model());
        let mut error = Error::new(ErrorKind::Unavailable, "private error detail");
        if let Some(code) = provider_code {
            error = error.with_diagnostics(
                ResponseDiagnostics::default()
                    .with_provider_code(siumai_core::PublicDiagnosticText::new(code).unwrap()),
            );
        }
        let frames = encoder
            .encode(&LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                error,
                partial: None,
            }))
            .unwrap();
        let mut decoder = ResponsesStreamDecoder::new(scope(), model());
        for frame in frames {
            let frame = std::str::from_utf8(&frame).unwrap();
            assert!(!frame.contains("private error detail"));
            let data = frame
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .unwrap();
            decoder.decode(data).unwrap();
        }
        let response = decoder.terminal_response().unwrap();
        assert_eq!(
            response.error.as_ref().unwrap().code.as_deref(),
            Some(expected)
        );
    }
}

#[test]
fn terminal_reconciliation_compares_function_calls_semantically() {
    let mut matching = completed_function_decoder("{\"q\":\"tea\"}");
    let events = matching
        .decode(&completed_function_response(
            3,
            json!([{
                "id": "fc_reconcile",
                "type": "function_call",
                "status": "completed",
                "call_id": "call_reconcile",
                "name": "lookup",
                "arguments": "{ \"q\": \"tea\" }",
                "terminal_metadata": "preserved"
            }]),
        ))
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.content().iter().any(|part| matches!(
                part,
                ContentPart::ToolCall(call) if call.arguments() == &json!({"q": "tea"})
            ))
    ));

    let mut caller_metadata = completed_function_decoder_with_caller(
        "{\"q\":\"tea\"}",
        Some(json!({
            "type": "program",
            "caller_id": "program_1",
            "phase": "stream"
        })),
    );
    caller_metadata
        .decode(&completed_function_response(
            3,
            json!([{
                "id": "fc_reconcile",
                "type": "function_call",
                "status": "completed",
                "call_id": "call_reconcile",
                "name": "lookup",
                "arguments": "{\"q\":\"tea\"}",
                "caller": {
                    "type": "program",
                    "caller_id": "program_1",
                    "phase": "terminal",
                    "provider_metadata": true
                }
            }]),
        ))
        .unwrap();

    let mut mismatching = completed_function_decoder("{\"q\":\"tea\"}");
    let error = mismatching
        .decode(&completed_function_response(
            3,
            json!([{
                "id": "fc_reconcile",
                "type": "function_call",
                "status": "completed",
                "call_id": "call_reconcile",
                "name": "lookup",
                "arguments": "{\"q\":\"coffee\"}"
            }]),
        ))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Protocol);
}

#[test]
fn wire_dialect_normalizes_optional_function_identity_and_message_fields() {
    let mut function = completed_function_decoder("{\"q\":\"tea\"}");
    let events = function
        .decode(&completed_function_response(
            3,
            json!([{
                "type": "function_call",
                "call_id": "call_reconcile",
                "name": "lookup",
                "arguments": "{\"q\":\"tea\"}"
            }]),
        ))
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.content().iter().any(|part| matches!(
                part,
                ContentPart::ToolCall(call) if call.id() == "call_reconcile"
            ))
    ));

    let mut message = completed_message_decoder();
    let events = message
        .decode(&completed_function_response(
            3,
            json!([{
                "id": "msg_reconcile",
                "type": "message",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "done",
                    "annotations": []
                }]
            }]),
        ))
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.content().iter().any(
                |part| matches!(part, ContentPart::Text { text } if text == "done")
            )
    ));
}

#[test]
fn wire_dialect_controls_missing_message_identity_recovery() {
    let terminal = completed_function_response(
        3,
        json!([{
            "type": "message",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": "done",
                "annotations": []
            }]
        }]),
    );

    let mut strict = completed_message_decoder();
    assert_eq!(
        strict.decode(&terminal).unwrap_err().kind(),
        ErrorKind::Protocol
    );

    let mut compatible =
        completed_message_decoder().with_wire_dialect(ResponsesWireDialect::compatible());
    let events = compatible.decode(&terminal).unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.content().iter().any(
                |part| matches!(part, ContentPart::Text { text } if text == "done")
            )
    ));
    assert_eq!(
        compatible.terminal_response().unwrap().output[0].id(),
        Some("msg_reconcile")
    );
}

#[test]
fn compatible_terminal_preserves_native_metadata_boundaries() {
    let terminal = completed_function_response(
        3,
        json!([{
            "type": "message",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": "done"
            }]
        }]),
    );

    let mut compatible = completed_message_decoder_with_provider_metadata()
        .with_wire_dialect(ResponsesWireDialect::compatible());
    compatible.decode(&terminal).unwrap();
    let OutputItem::Message(message) = &compatible.terminal_response().unwrap().output[0] else {
        panic!("expected one reconciled message item");
    };
    let OutputContentPart::Text(text) = &message.content[0] else {
        panic!("expected one reconciled text part");
    };
    assert_eq!(text.text, "done");
    assert_eq!(text.annotations.len(), 1);
    assert!(text.logprobs.is_none());
    assert_eq!(message.phase, None);
}

#[test]
fn terminal_reconciliation_rejects_present_message_semantic_conflicts() {
    let mut decoder = completed_message_decoder();
    let error = decoder
        .decode(&completed_function_response(
            3,
            json!([{
                "id": "msg_reconcile",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "changed",
                    "annotations": []
                }]
            }]),
        ))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Protocol);

    let mut compatible =
        completed_message_decoder().with_wire_dialect(ResponsesWireDialect::compatible());
    let error = compatible
        .decode(&completed_function_response(
            3,
            json!([{
                "type": "message",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "changed"
                }]
            }]),
        ))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Protocol);
}

#[test]
fn terminal_reconciliation_rejects_executable_identity_mutations() {
    let base = json!({
        "id": "fc_reconcile",
        "type": "function_call",
        "status": "completed",
        "call_id": "call_reconcile",
        "name": "lookup",
        "arguments": "{\"q\":\"tea\"}"
    });
    let mut changed_item_id = base.clone();
    changed_item_id["id"] = json!("fc_changed");
    let mut changed_provider_identity = completed_function_decoder("{\"q\":\"tea\"}");
    let events = changed_provider_identity
        .decode(&completed_function_response(3, json!([changed_item_id])))
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(
            StreamTerminal::Completed { .. }
        ))
    ));
    assert_eq!(
        changed_provider_identity
            .replay_status()
            .item_identity_conflicts(),
        1
    );

    let mut variants = Vec::new();
    let mut changed_call_id = base.clone();
    changed_call_id["call_id"] = json!("call_changed");
    variants.push(changed_call_id);
    let mut changed_name = base.clone();
    changed_name["name"] = json!("other_tool");
    variants.push(changed_name);
    let mut changed_caller = base.clone();
    changed_caller["caller"] = json!({"type": "program", "caller_id": "program_1"});
    variants.push(changed_caller);
    let mut changed_kind = base;
    changed_kind["type"] = json!("custom_tool_call");
    changed_kind["input"] = json!("{\"q\":\"tea\"}");
    variants.push(changed_kind);

    for terminal_item in variants {
        let mut decoder = completed_function_decoder("{\"q\":\"tea\"}");
        let error = decoder
            .decode(&completed_function_response(3, json!([terminal_item])))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Protocol);
    }

    let mut compatible = completed_function_decoder("{\"q\":\"tea\"}")
        .with_wire_dialect(ResponsesWireDialect::compatible());
    let error = compatible
        .decode(&completed_function_response(
            3,
            json!([{
                "id": "fc_changed",
                "type": "function_call",
                "status": "completed",
                "call_id": "call_changed",
                "name": "lookup",
                "arguments": "{\"q\":\"tea\"}"
            }]),
        ))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Protocol);
}

#[test]
fn wire_dialects_produce_the_same_portable_result_for_a_complete_sequence() {
    let terminal = completed_function_response(
        3,
        json!([{
            "id": "msg_reconcile",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": "done",
                "annotations": []
            }]
        }]),
    );
    let mut openai = completed_message_decoder();
    let mut compatible =
        completed_message_decoder().with_wire_dialect(ResponsesWireDialect::compatible());

    let openai = openai.decode(&terminal).unwrap();
    let compatible = compatible.decode(&terminal).unwrap();
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response: openai })) =
        openai.last()
    else {
        panic!("expected an OpenAI terminal response");
    };
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
        response: compatible,
    })) = compatible.last()
    else {
        panic!("expected a compatible terminal response");
    };
    assert_eq!(openai, compatible);
}

#[test]
fn terminal_whole_item_completion_finishes_a_partial_text_lane() {
    let mut decoder = partial_message_decoder("hel");
    let events = decoder
        .decode(&completed_function_response(
            3,
            json!([{
                "id": "msg_partial",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "hello",
                    "annotations": []
                }]
            }]),
        ))
        .unwrap();
    assert!(events.iter().any(|event| matches!(
        event,
        LanguageStreamEvent::TextDelta { delta, .. } if delta == "lo"
    )));
    assert!(
        events
            .iter()
            .any(|event| matches!(event, LanguageStreamEvent::TextEnd { .. }))
    );
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.content().iter().any(
                |part| matches!(part, ContentPart::Text { text } if text == "hello")
            )
    ));

    let mut conflicting = partial_message_decoder("hel");
    let error = conflicting
        .decode(&completed_function_response(
            3,
            json!([{
                "id": "msg_partial",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "hallo",
                    "annotations": []
                }]
            }]),
        ))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Protocol);
}

#[test]
fn incremental_ordering_rejects_backward_sequence_and_events_after_lane_completion() {
    let mut sequence = ResponsesStreamDecoder::new(scope(), model());
    sequence
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 1,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap();
    let error = sequence
        .decode(
            &json!({
                "type": "response.in_progress",
                "sequence_number": 1,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Protocol);

    let mut lane = partial_message_decoder("hel");
    let done = json!({
        "type": "response.output_text.done",
        "item_id": "msg_partial",
        "output_index": 0,
        "content_index": 0,
        "text": "hel"
    })
    .to_string();
    lane.decode(&done).unwrap();
    assert_eq!(lane.decode(&done).unwrap_err().kind(), ErrorKind::Protocol);
    let error = lane
        .decode(
            &json!({
                "type": "response.output_text.delta",
                "item_id": "msg_partial",
                "output_index": 0,
                "content_index": 0,
                "delta": "lo"
            })
            .to_string(),
        )
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Protocol);
}

#[test]
fn reasoning_replay_conflict_is_structural_and_does_not_fail_portable_output() {
    const STREAM_SECRET: &str = "stream-encrypted-sentinel";
    const TERMINAL_SECRET: &str = "terminal-encrypted-sentinel";

    let mut decoder = completed_reasoning_decoder(STREAM_SECRET);
    let frame = decoder
        .decode_native(&completed_function_response(
            3,
            json!([{
                "id": "reasoning_reconcile",
                "type": "reasoning",
                "status": "completed",
                "summary": [{
                    "type": "summary_text",
                    "text": "checked inventory",
                    "provider_marker": "terminal-metadata-sentinel"
                }],
                "content": [],
                "encrypted_content": TERMINAL_SECRET
            }]),
        ))
        .unwrap();
    assert!(frame.is_terminal());
    assert_eq!(frame.replay_status().reasoning_state_conflicts(), 1);
    assert!(!frame.replay_status().is_available());
    let debug = format!("{frame:?}");
    for sentinel in [STREAM_SECRET, TERMINAL_SECRET, "terminal-metadata-sentinel"] {
        assert!(!debug.contains(sentinel));
    }
    assert!(matches!(
        frame.portable_events().last(),
        Some(LanguageStreamEvent::Terminal(
            StreamTerminal::Completed { .. }
        ))
    ));
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
        frame.portable_events().last()
    else {
        panic!("expected a completed terminal response");
    };
    assert!(
        !response
            .content()
            .iter()
            .any(|part| matches!(part, ContentPart::ProviderOpaque(_)))
    );
}

#[test]
fn terminal_alignment_keeps_portable_message_semantics_when_identity_drifts() {
    let mut decoder = completed_message_decoder();
    let events = decoder
        .decode(&completed_function_response(
            3,
            json!([{
                "id": "msg_other",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "done",
                    "annotations": []
                }]
            }]),
        ))
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.content().iter().filter(|part| matches!(part, ContentPart::Text { text } if text == "done")).count() == 1
    ));
    assert_eq!(decoder.replay_status().item_identity_conflicts(), 1);
    assert!(!decoder.replay_status().is_available());
}

#[test]
fn terminal_alignment_preserves_large_anchored_output_order() {
    const ITEM_COUNT: usize = 512;

    let mut decoder = ResponsesStreamDecoder::new(scope(), model())
        .with_wire_dialect(ResponsesWireDialect::compatible());
    decoder
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap();

    let mut terminal = Vec::with_capacity(ITEM_COUNT);
    let mut sequence_number = 1u64;
    for output_index in 0..ITEM_COUNT {
        let id = format!("msg_{output_index}");
        let text = format!("item-{output_index}");
        decoder
            .decode(
                &json!({
                    "type": "response.output_item.added",
                    "sequence_number": sequence_number,
                    "output_index": output_index,
                    "item": {
                        "id": id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": []
                    }
                })
                .to_string(),
            )
            .unwrap();
        sequence_number += 1;

        let completed = json!({
            "id": id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": []
            }]
        });
        decoder
            .decode(
                &json!({
                    "type": "response.output_item.done",
                    "sequence_number": sequence_number,
                    "output_index": output_index,
                    "item": completed
                })
                .to_string(),
            )
            .unwrap();
        sequence_number += 1;

        terminal.push(json!({
            "id": if output_index % 2 == 0 {
                format!("msg_{output_index}")
            } else {
                format!("terminal_msg_{output_index}")
            },
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": format!("item-{output_index}"),
                "annotations": []
            }]
        }));
    }

    let events = decoder
        .decode(&completed_function_response(
            sequence_number,
            json!(terminal),
        ))
        .unwrap();
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) = events.last()
    else {
        panic!("expected a completed terminal response");
    };
    let texts = response
        .content()
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(texts.len(), ITEM_COUNT);
    assert_eq!(texts.first().copied(), Some("item-0"));
    assert_eq!(texts.last().copied(), Some("item-511"));
    assert_eq!(
        decoder.replay_status().item_identity_conflicts(),
        ITEM_COUNT / 2
    );
    assert!(!decoder.replay_status().is_available());
}

#[test]
fn terminal_alignment_rejects_ambiguous_positional_identity() {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model())
        .with_wire_dialect(ResponsesWireDialect::compatible());
    decoder
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap();

    let mut sequence_number = 1u64;
    for output_index in 0..2 {
        let id = format!("msg_{output_index}");
        decoder
            .decode(
                &json!({
                    "type": "response.output_item.added",
                    "sequence_number": sequence_number,
                    "output_index": output_index,
                    "item": {
                        "id": id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": []
                    }
                })
                .to_string(),
            )
            .unwrap();
        sequence_number += 1;
        decoder
            .decode(
                &json!({
                    "type": "response.output_item.done",
                    "sequence_number": sequence_number,
                    "output_index": output_index,
                    "item": {
                        "id": id,
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{
                            "type": "output_text",
                            "text": format!("item-{output_index}"),
                            "annotations": []
                        }]
                    }
                })
                .to_string(),
            )
            .unwrap();
        sequence_number += 1;
    }

    let error = decoder
        .decode(&completed_function_response(
            sequence_number,
            json!([{
                "id": "terminal_msg",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "item-0",
                    "annotations": []
                }]
            }]),
        ))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Protocol);
    assert!(error.to_string().contains("ambiguous positional"));
}

#[test]
fn terminal_alignment_rejects_uncovered_partial_message_lanes() {
    let mut decoder = partial_message_decoder("hel");
    let error = decoder
        .decode(&completed_function_response(
            3,
            json!([{
                "id": "msg_partial",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": []
            }]),
        ))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Protocol);
}

#[test]
fn terminal_sequence_drift_is_not_an_incremental_ordering_error() {
    let mut decoder = completed_message_decoder();
    let events = decoder
        .decode(&completed_function_response(
            0,
            json!([{
                "id": "msg_reconcile",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "done",
                    "annotations": []
                }]
            }]),
        ))
        .unwrap();
    assert!(events.iter().any(|event| event.terminal().is_some()));
}

#[test]
fn function_arguments_use_canonical_json_equality_at_terminal_boundaries() {
    let mut decoder = completed_function_decoder("{\"q\":\"tea\"}");
    let events = decoder
        .decode(&completed_function_response(
            3,
            json!([{
                "id": "fc_reconcile",
                "type": "function_call",
                "status": "completed",
                "call_id": "call_reconcile",
                "name": "lookup",
                "arguments": "{ \"q\" : \"tea\" }"
            }]),
        ))
        .unwrap();
    assert!(events.iter().any(|event| event.terminal().is_some()));
}

#[test]
fn terminal_reconciliation_merges_a_completed_stream_item_missing_from_snapshot() {
    let mut decoder = completed_function_decoder("{\"q\":\"tea\"}");
    let frame = decoder
        .decode_native(&completed_function_response(3, json!([])))
        .unwrap();
    assert!(frame.is_terminal());
    assert_eq!(
        frame.native().kind(),
        &ResponsesStreamEventKind::ResponseCompleted
    );
    assert_eq!(frame.native().raw_response().unwrap()["output"], json!([]));
    assert!(matches!(
        frame.portable_events().last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.content().iter().any(|part| matches!(
                part,
                ContentPart::ToolCall(call) if call.id() == "call_reconcile"
            ))
    ));
    assert_eq!(decoder.terminal_response().unwrap().output.len(), 1);

    let mut terminal_only = ResponsesStreamDecoder::new(scope(), model());
    terminal_only
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap();
    let events = terminal_only
        .decode(&completed_function_response(
            1,
            json!([{
                "id": "fc_terminal_only",
                "type": "function_call",
                "status": "completed",
                "call_id": "call_terminal_only",
                "name": "lookup",
                "arguments": "{\"q\":\"tea\"}"
            }]),
        ))
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.content().iter().any(|part| matches!(
                part,
                ContentPart::ToolCall(call) if call.id() == "call_terminal_only"
            ))
    ));
}

#[test]
fn terminal_reconciliation_merges_a_function_omitted_before_a_retained_item() {
    let mut decoder = completed_function_decoder("{\"q\":\"tea\"}")
        .with_wire_dialect(ResponsesWireDialect::compatible());
    decoder
        .decode(
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 3,
                "output_index": 1,
                "item": {
                    "id": "msg_after_call",
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": []
                }
            })
            .to_string(),
        )
        .unwrap();
    let terminal_message = json!({
        "id": "msg_after_call",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{
            "type": "output_text",
            "text": "done",
            "annotations": []
        }]
    });
    decoder
        .decode(
            &json!({
                "type": "response.output_item.done",
                "sequence_number": 4,
                "output_index": 1,
                "item": terminal_message.clone()
            })
            .to_string(),
        )
        .unwrap();

    let events = decoder
        .decode(&completed_function_response(5, json!([terminal_message])))
        .unwrap();
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) = events.last()
    else {
        panic!("expected a completed terminal response");
    };
    let tool_index = response
        .content()
        .iter()
        .position(
            |part| matches!(part, ContentPart::ToolCall(call) if call.id() == "call_reconcile"),
        )
        .unwrap();
    let text_index = response
        .content()
        .iter()
        .position(|part| matches!(part, ContentPart::Text { text } if text == "done"))
        .unwrap();
    assert!(tool_index < text_index);
}

#[test]
fn terminal_reconciliation_does_not_synthesize_provider_native_items() {
    let mut decoder = completed_native_item_decoder(
        json!({
            "id": "future_1",
            "type": "future_provider_tool_call",
            "status": "in_progress",
            "payload": {"phase": "stream"}
        }),
        json!({
            "id": "future_1",
            "type": "future_provider_tool_call",
            "status": "completed",
            "payload": {"phase": "stream"}
        }),
    );

    let events = decoder
        .decode(&completed_function_response(3, json!([])))
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.content().is_empty()
    ));
}

#[test]
fn terminal_reconciliation_accepts_provider_native_metadata_changes() {
    let mut decoder = completed_native_item_decoder(
        json!({
            "id": "future_1",
            "type": "future_provider_tool_call",
            "status": "in_progress",
            "payload": {"phase": "stream"}
        }),
        json!({
            "id": "future_1",
            "type": "future_provider_tool_call",
            "status": "completed",
            "payload": {"phase": "stream"}
        }),
    );

    let events = decoder
        .decode(&completed_function_response(
            3,
            json!([{
                "id": "future_1",
                "type": "future_provider_tool_call",
                "status": "completed",
                "payload": {"phase": "terminal", "provider_metadata": true}
            }]),
        ))
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(
            StreamTerminal::Completed { .. }
        ))
    ));
    assert!(!decoder.replay_status().is_available());

    let mut message = completed_message_decoder_with_provider_metadata();
    let events = message
        .decode(&completed_function_response(
            3,
            json!([{
                "id": "msg_reconcile",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "phase": "provider_changed_phase",
                "content": [{
                    "type": "output_text",
                    "text": "done",
                    "annotations": [{
                        "type": "url_citation",
                        "url": "https://example.com/source",
                        "title": "Source",
                        "start_index": 0,
                        "end_index": 4,
                        "provider_marker": "terminal-only"
                    }],
                    "logprobs": [{"token": "done", "logprob": -9.0}]
                }]
            }]),
        ))
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(
            StreamTerminal::Completed { .. }
        ))
    ));
    assert_eq!(message.replay_status().provider_item_conflicts(), 1);
    assert!(!message.replay_status().is_available());
}

#[test]
fn terminal_reconciliation_marks_typed_native_mutations_non_replayable() {
    for (added, done, terminal) in [
        (
            json!({
                "id": "program_1",
                "type": "program",
                "call_id": "call_program",
                "code": "return 1",
                "fingerprint": "fp_1"
            }),
            json!({
                "id": "program_1",
                "type": "program",
                "call_id": "call_program",
                "code": "return 1",
                "fingerprint": "fp_1"
            }),
            json!({
                "id": "program_1",
                "type": "program",
                "call_id": "call_program",
                "code": "return 2",
                "fingerprint": "fp_1"
            }),
        ),
        (
            json!({
                "id": "program_output_1",
                "type": "program_output",
                "status": "in_progress",
                "call_id": "call_program",
                "result": "pending"
            }),
            json!({
                "id": "program_output_1",
                "type": "program_output",
                "status": "completed",
                "call_id": "call_program",
                "result": "done"
            }),
            json!({
                "id": "program_output_1",
                "type": "program_output",
                "status": "completed",
                "call_id": "call_program",
                "result": "changed"
            }),
        ),
    ] {
        let mut decoder = completed_native_item_decoder(added, done);
        let events = decoder
            .decode(&completed_function_response(3, json!([terminal])))
            .unwrap();
        assert!(matches!(
            events.last(),
            Some(LanguageStreamEvent::Terminal(
                StreamTerminal::Completed { .. }
            ))
        ));
        assert!(!decoder.replay_status().is_available());
        assert_eq!(decoder.replay_status().provider_item_conflicts(), 1);
    }
}

#[test]
fn terminal_reconciliation_rejects_executable_custom_tool_and_client_tool_search_mutations() {
    for (added, done, terminal) in [
        (
            json!({
                "id": "custom_1",
                "type": "custom_tool_call",
                "status": "in_progress",
                "call_id": "call_custom",
                "name": "grammar",
                "input": "opaque"
            }),
            json!({
                "id": "custom_1",
                "type": "custom_tool_call",
                "status": "completed",
                "call_id": "call_custom",
                "name": "grammar",
                "input": "opaque"
            }),
            json!({
                "id": "custom_1",
                "type": "custom_tool_call",
                "status": "completed",
                "call_id": "call_custom",
                "name": "grammar",
                "input": "changed"
            }),
        ),
        (
            json!({
                "id": "ts_1",
                "type": "tool_search_call",
                "status": "in_progress",
                "call_id": "call_search",
                "execution": "client",
                "arguments": {"query": "weather"}
            }),
            json!({
                "id": "ts_1",
                "type": "tool_search_call",
                "status": "completed",
                "call_id": "call_search",
                "execution": "client",
                "arguments": {"query": "weather"}
            }),
            json!({
                "id": "ts_1",
                "type": "tool_search_call",
                "status": "completed",
                "call_id": "call_search",
                "execution": "client",
                "arguments": {"query": "mutated"}
            }),
        ),
    ] {
        let mut decoder = completed_native_item_decoder(added, done);
        let error = decoder
            .decode(&completed_function_response(3, json!([terminal])))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Protocol);
    }
}

#[test]
fn terminal_reconciliation_keeps_related_native_items_out_of_function_identity() {
    let function = json!({
        "id": "fc_reconcile",
        "type": "function_call",
        "status": "completed",
        "call_id": "call_reconcile",
        "name": "lookup",
        "arguments": "{\"q\":\"tea\"}"
    });
    let related_output = json!({
        "id": "fco_related",
        "type": "function_call_output",
        "status": "completed",
        "call_id": "call_reconcile",
        "output": "{\"result\":\"ok\"}"
    });

    let mut retained = completed_function_decoder("{\"q\":\"tea\"}");
    retained
        .decode(&completed_function_response(
            3,
            json!([function, related_output.clone()]),
        ))
        .unwrap();

    let mut omitted = completed_function_decoder("{\"q\":\"tea\"}")
        .with_wire_dialect(ResponsesWireDialect::compatible());
    let events = omitted
        .decode(&completed_function_response(3, json!([related_output])))
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.content().iter().any(|part| matches!(
                part,
                ContentPart::ToolCall(call) if call.id() == "call_reconcile"
            ))
    ));
}

#[test]
fn no_output_response_and_unknown_provider_tool_remain_valid() {
    let response = json!({
        "id": "resp_empty",
        "created_at": 1785811200,
        "model": "gpt-5.6",
        "status": "completed",
        "output": [],
        "usage": null,
        "error": null,
        "incomplete_details": null,
        "reasoning": null
    });
    let decoded =
        decode_response(&serde_json::to_vec(&response).unwrap(), &scope(), &model()).unwrap();
    let portable = decoded.portable().unwrap();
    assert!(portable.content().is_empty());
    assert_eq!(
        portable.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::Stop)
    );

    let future: OutputItem = serde_json::from_value(json!({
        "id": "future_1",
        "type": "future_provider_tool_call",
        "status": "completed",
        "payload": {"new": true}
    }))
    .unwrap();
    assert!(matches!(&future, OutputItem::Unknown(_)));
    assert_eq!(future.status(), Some("completed"));
    assert_eq!(
        future.to_value().unwrap()["payload"]["new"],
        Value::Bool(true)
    );
}

#[test]
fn incomplete_program_output_is_not_projected_as_success() {
    let response = json!({
        "id": "resp_program_incomplete",
        "created_at": 1785811200,
        "model": "gpt-5.6",
        "status": "completed",
        "output": [{
            "id": "cmo_incomplete",
            "type": "program_output",
            "call_id": "call_program",
            "result": "partial output",
            "status": "incomplete"
        }],
        "usage": null,
        "error": null,
        "incomplete_details": null,
        "reasoning": null
    });
    let decoded =
        decode_response(&serde_json::to_vec(&response).unwrap(), &scope(), &model()).unwrap();
    assert!(matches!(
        decoded.native().output.as_slice(),
        [OutputItem::ProgramOutput(output)] if output.status.as_str() == "incomplete"
    ));
    assert!(
        !decoded
            .portable()
            .unwrap()
            .content()
            .iter()
            .any(|part| matches!(part, ContentPart::ToolResult(_)))
    );
    assert!(
        decoded
            .portable()
            .unwrap()
            .content()
            .iter()
            .any(|part| matches!(
                part,
                ContentPart::ProviderOpaque(item) if item.item_id() == Some("cmo_incomplete")
            ))
    );
}

fn progress_response(status: &str) -> Value {
    json!({
        "id": "resp_stream",
        "created_at": 1785811200,
        "model": "gpt-5.6",
        "status": status,
        "output": [],
        "usage": null,
        "error": null,
        "incomplete_details": null,
        "reasoning": null
    })
}

fn completed_function_decoder(arguments: &str) -> ResponsesStreamDecoder {
    completed_function_decoder_with_caller(arguments, None)
}

fn partial_message_decoder(prefix: &str) -> ResponsesStreamDecoder {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    for event in [
        json!({
            "type": "response.created",
            "sequence_number": 0,
            "response": progress_response("in_progress")
        }),
        json!({
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "msg_partial",
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": []
            }
        }),
        json!({
            "type": "response.output_text.delta",
            "sequence_number": 2,
            "item_id": "msg_partial",
            "output_index": 0,
            "content_index": 0,
            "delta": prefix
        }),
    ] {
        decoder.decode(&event.to_string()).unwrap();
    }
    decoder
}

fn completed_reasoning_decoder(encrypted_content: &str) -> ResponsesStreamDecoder {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    for event in [
        json!({
            "type": "response.created",
            "sequence_number": 0,
            "response": progress_response("in_progress")
        }),
        json!({
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "reasoning_reconcile",
                "type": "reasoning",
                "status": "in_progress",
                "summary": [],
                "content": []
            }
        }),
        json!({
            "type": "response.output_item.done",
            "sequence_number": 2,
            "output_index": 0,
            "item": {
                "id": "reasoning_reconcile",
                "type": "reasoning",
                "status": "completed",
                "summary": [{
                    "type": "summary_text",
                    "text": "checked inventory",
                    "provider_marker": "stream-metadata-sentinel"
                }],
                "content": [],
                "encrypted_content": encrypted_content
            }
        }),
    ] {
        decoder.decode(&event.to_string()).unwrap();
    }
    decoder
}

fn completed_message_decoder() -> ResponsesStreamDecoder {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    decoder
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap();
    decoder
        .decode(
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "id": "msg_reconcile",
                    "type": "message",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": []
                }
            })
            .to_string(),
        )
        .unwrap();
    decoder
        .decode(
            &json!({
                "type": "response.output_item.done",
                "sequence_number": 2,
                "output_index": 0,
                "item": {
                    "id": "msg_reconcile",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": "done",
                        "annotations": []
                    }]
                }
            })
            .to_string(),
        )
        .unwrap();
    decoder
}

fn completed_message_decoder_with_provider_metadata() -> ResponsesStreamDecoder {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    decoder
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap();
    decoder
        .decode(
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "id": "msg_reconcile",
                    "type": "message",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": []
                }
            })
            .to_string(),
        )
        .unwrap();
    decoder
        .decode(
            &json!({
                "type": "response.output_item.done",
                "sequence_number": 2,
                "output_index": 0,
                "item": {
                    "id": "msg_reconcile",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "phase": "final_answer",
                    "content": [{
                        "type": "output_text",
                        "text": "done",
                        "annotations": [{
                            "type": "url_citation",
                            "url": "https://example.com/source",
                            "title": "Source",
                            "start_index": 0,
                            "end_index": 4
                        }],
                        "logprobs": [{"token": "done", "logprob": -0.1}]
                    }]
                }
            })
            .to_string(),
        )
        .unwrap();
    decoder
}

fn completed_function_decoder_with_caller(
    arguments: &str,
    caller: Option<Value>,
) -> ResponsesStreamDecoder {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    decoder
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap();
    let mut added = json!({
        "id": "fc_reconcile",
        "type": "function_call",
        "status": "in_progress",
        "call_id": "call_reconcile",
        "name": "lookup",
        "arguments": ""
    });
    let mut done = json!({
        "id": "fc_reconcile",
        "type": "function_call",
        "status": "completed",
        "call_id": "call_reconcile",
        "name": "lookup",
        "arguments": arguments
    });
    if let Some(caller) = caller {
        added["caller"] = caller.clone();
        done["caller"] = caller;
    }
    decoder
        .decode(
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": added
            })
            .to_string(),
        )
        .unwrap();
    let events = decoder
        .decode(
            &json!({
                "type": "response.output_item.done",
                "sequence_number": 2,
                "output_index": 0,
                "item": done
            })
            .to_string(),
        )
        .unwrap();
    assert!(
        events
            .iter()
            .all(|event| !matches!(event, LanguageStreamEvent::ToolCall(_)))
    );
    decoder
}

fn completed_native_item_decoder(added: Value, done: Value) -> ResponsesStreamDecoder {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    decoder
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap();
    decoder
        .decode(
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": added
            })
            .to_string(),
        )
        .unwrap();
    let events = decoder
        .decode(
            &json!({
                "type": "response.output_item.done",
                "sequence_number": 2,
                "output_index": 0,
                "item": done
            })
            .to_string(),
        )
        .unwrap();
    assert!(
        events
            .iter()
            .all(|event| !matches!(event, LanguageStreamEvent::ToolCall(_)))
    );
    decoder
}

fn completed_function_response(sequence_number: u64, output: Value) -> String {
    json!({
        "type": "response.completed",
        "sequence_number": sequence_number,
        "response": {
            "id": "resp_stream",
            "created_at": 1785811200,
            "model": "gpt-5.6",
            "status": "completed",
            "output": output,
            "usage": null,
            "error": null,
            "incomplete_details": null,
            "reasoning": null
        }
    })
    .to_string()
}

#[test]
fn repository_response_fixtures_round_trip_native_items_losslessly() {
    for (name, body) in [
        (
            "encrypted reasoning",
            include_str!("../../tests/fixtures/responses/reasoning-encrypted-content.json"),
        ),
        (
            "web search",
            include_str!("../../tests/fixtures/responses/web-search-tool.json"),
        ),
        (
            "apply patch",
            include_str!("../../tests/fixtures/responses/apply-patch-tool.json"),
        ),
    ] {
        let original = serde_json::from_str::<Value>(body).unwrap();
        let requested_model = ModelId::new(original["model"].as_str().unwrap()).unwrap();
        let decoded = decode_response(body.as_bytes(), &scope(), &requested_model)
            .unwrap_or_else(|error| panic!("{name} fixture failed: {error}"));
        let (native, portable) = decoded.into_parts();
        let canonical = portable.expect("fixture is a successful portable response");
        let round_trip = serde_json::to_value(&native).unwrap();

        assert_eq!(round_trip["output"], original["output"], "{name}");
        assert!(canonical.content().iter().any(|part| {
            matches!(part, ContentPart::ProviderOpaque(item) if item.kind() == OPENAI_RESPONSES_OPAQUE_KIND)
        }));
    }
}

#[test]
fn native_response_debug_redacts_provider_payloads() {
    let sentinel = "response-debug-sentinel";
    let body = serde_json::to_vec(&json!({
        "id": "resp_debug",
        "created_at": 1,
        "model": "gpt-5.6",
        "status": "completed",
        "output": [
            {
                "id": "msg_debug",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{
                    "type": "output_text",
                    "text": sentinel,
                    "annotations": []
                }]
            },
            {
                "id": "future_debug",
                "type": "future_provider_tool_call",
                "private_payload": sentinel
            }
        ],
        "usage": null,
        "error": null,
        "incomplete_details": null,
        "reasoning": null,
        "private_top_level": sentinel
    }))
    .unwrap();

    let decoded = decode_response(&body, &scope(), &model()).unwrap();
    assert!(!format!("{decoded:?}").contains(sentinel));
    assert!(!format!("{:?}", decoded.native()).contains(sentinel));
    for item in &decoded.native().output {
        assert!(!format!("{item:?}").contains(sentinel));
    }

    let wire = StreamEventWire {
        kind: "response.future".to_string(),
        sequence_number: Some(1),
        fields: BTreeMap::from([("private_payload".to_string(), json!(sentinel))]),
    };
    assert!(!format!("{wire:?}").contains(sentinel));
}

fn terminal_frame(
    event_type: &str,
    status: &str,
    incomplete_details: Value,
    error: Value,
) -> String {
    json!({
        "type": event_type,
        "sequence_number": 0,
        "response": {
            "id": format!("resp_{status}"),
            "created_at": 1785811200,
            "model": "gpt-5.6",
            "status": status,
            "output": [
                {
                    "id": format!("msg_{status}"),
                    "type": "message",
                    "role": "assistant",
                    "status": if status == "completed" { "completed" } else { "incomplete" },
                    "content": [{
                        "type": "output_text",
                        "text": format!("partial {status}"),
                        "annotations": []
                    }]
                },
                {
                    "id": format!("rs_{status}"),
                    "type": "reasoning",
                    "summary": [{
                        "type": "summary_text",
                        "text": format!("reasoning {status}")
                    }],
                    "content": []
                }
            ],
            "usage": {
                "input_tokens": 5,
                "output_tokens": 2,
                "total_tokens": 7
            },
            "error": error,
            "incomplete_details": incomplete_details,
            "reasoning": null
        }
    })
    .to_string()
}

#[test]
fn function_tool_options_match_declarations_and_are_skipped_with_tools_disabled() {
    use super::request::{
        FunctionToolEncodingOptions, RequestEncodingOptions, encode_request_with_options,
    };
    use super::{API_MODE_ID, OPENAI_RESPONSES_PROTOCOL};
    use siumai_core::{
        ApiModeId, ErrorKind, LanguageRequest, Message, MessageRole, ModelId, ProtocolId,
        ProviderId, ProviderScope, ToolSpec,
    };

    let scope = ProviderScope::new(ProviderId::new("openai").unwrap())
        .with_protocol(ProtocolId::new(OPENAI_RESPONSES_PROTOCOL).unwrap())
        .with_api_mode(ApiModeId::new(API_MODE_ID).unwrap());
    let model = ModelId::new("fixture-model").unwrap();
    let request =
        LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")]).with_tools([
            ToolSpec::new("declared_tool", None, serde_json::json!({"type": "object"})).unwrap(),
        ]);
    let options = RequestEncodingOptions::new(false).with_function_tool_options(
        "declared_tool",
        FunctionToolEncodingOptions::default().with_strict(true),
    );
    let body = encode_request_with_options(&scope, &model, &request, &options).unwrap();
    assert_eq!(body["tools"][0]["strict"], true);
    let unmatched =
        options.with_function_tool_options("absent_tool", FunctionToolEncodingOptions::default());
    let error = encode_request_with_options(&scope, &model, &request, &unmatched).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(error.message().contains("absent"));
    let suppressed = unmatched.with_tools_disabled(true);
    let body = encode_request_with_options(&scope, &model, &request, &suppressed).unwrap();
    assert!(body.get("tools").is_none());
}

fn decoder_with_open_item(item: &Value) -> ResponsesStreamDecoder {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    for frame in [
        json!({"type":"response.created","sequence_number":0,"response":progress_response("in_progress")}),
        json!({"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":item}),
    ] {
        decoder.decode(&frame.to_string()).unwrap();
    }
    decoder
}

#[test]
fn nullable_terminal_collections_match_empty_completed_items() {
    for (item, terminal) in [
        (
            json!({"id":"i","type":"message","role":"assistant","content":[]}),
            json!({"content":null}),
        ),
        (
            json!({"id":"i","type":"reasoning","summary":[],"content":[]}),
            json!({"summary":null,"content":null}),
        ),
        (
            json!({"id":"i","type":"message","role":"assistant","content":[{"type":"output_text","text":"ok","annotations":[]}]}),
            json!({"content":[{"type":"output_text","text":"ok","annotations":null}]}),
        ),
    ] {
        let mut decoder = decoder_with_open_item(&item);
        decoder.decode(&json!({"type":"response.output_item.done","sequence_number":2,"output_index":0,"item":item}).to_string()).unwrap();
        let mut completed = progress_response("completed");
        completed["output"] = json!([item]);
        completed["output"][0]
            .as_object_mut()
            .unwrap()
            .extend(terminal.as_object().unwrap().clone());
        let events = decoder
            .decode(
                &json!({"type":"response.completed","sequence_number":3,"response":completed})
                    .to_string(),
            )
            .unwrap();
        assert!(matches!(
            events.last(),
            Some(LanguageStreamEvent::Terminal(
                StreamTerminal::Completed { .. }
            ))
        ));
    }
}

#[test]
fn null_content_cannot_drop_completed_text_but_partial_terminals_keep_it() {
    for status in ["completed", "failed", "cancelled"] {
        let mut item = json!({"id":"i","type":"message","role":"assistant","content":[]});
        let mut decoder = decoder_with_open_item(&item);
        item["content"] = json!([{"type":"output_text","text":"draft","annotations":[]}]);
        decoder.decode(&json!({"type":"response.output_item.done","sequence_number":2,"output_index":0,"item":item}).to_string()).unwrap();
        let mut terminal = progress_response(status);
        item["content"] = Value::Null;
        terminal["output"] = json!([item]);
        if status == "failed" {
            terminal["error"] = json!({"code":"server_error","message":"error"});
        }
        let result = decoder.decode(
            &json!({"type":format!("response.{status}"),"sequence_number":3,"response":terminal})
                .to_string(),
        );
        if status == "completed" {
            assert_eq!(result.unwrap_err().kind(), ErrorKind::Protocol);
            continue;
        }
        let events = result.unwrap();
        let Some(LanguageStreamEvent::Terminal(
            StreamTerminal::Failed {
                partial: Some(partial),
                ..
            }
            | StreamTerminal::Cancelled {
                partial: Some(partial),
                ..
            },
        )) = events.last()
        else {
            panic!("missing partial")
        };
        assert!(!partial.content().is_empty());
    }
}

#[test]
fn empty_done_closes_text_and_reasoning_without_visible_events() {
    for (kind, field, part) in [
        ("output_text", "content", "output_text"),
        ("reasoning_text", "content", "reasoning_text"),
        ("reasoning_summary_text", "summary", "summary_text"),
    ] {
        let item = if kind == "output_text" {
            json!({"id":"i","type":"message","role":"assistant","content":[]})
        } else {
            json!({"id":"i","type":"reasoning","summary":[],"content":[]})
        };
        for omit in [false, true] {
            let mut decoder = decoder_with_open_item(&item);
            let mut done = json!({"type":format!("response.{kind}.done"),"sequence_number":2,"item_id":"i","output_index":0});
            if !omit {
                done["text"] = json!("");
            }
            assert!(decoder.decode(&done.to_string()).unwrap().is_empty());
            let late = json!({"type":format!("response.{kind}.delta"),"sequence_number":3,"item_id":"i","output_index":0,"delta":"late"});
            assert_eq!(
                decoder.decode(&late.to_string()).unwrap_err().kind(),
                ErrorKind::Protocol
            );
        }
        for backfill in [true, false] {
            let mut decoder = decoder_with_open_item(&item);
            let mut full = item.clone();
            full[field] = json!([{"type":part,"text":""}]);
            let mut events = Vec::new();
            if !backfill {
                events.extend(decoder.decode(&json!({"type":"response.output_item.done","sequence_number":2,"output_index":0,"item":full}).to_string()).unwrap());
            }
            let mut response = progress_response("completed");
            response["output"] = json!([full]);
            events.extend(decoder.decode(&json!({"type":"response.completed","sequence_number":3,"response":response}).to_string()).unwrap());
            assert!(!events.iter().any(|e| matches!(
                e,
                LanguageStreamEvent::TextStart { .. }
                    | LanguageStreamEvent::TextDelta { .. }
                    | LanguageStreamEvent::TextEnd { .. }
                    | LanguageStreamEvent::ReasoningStart { .. }
                    | LanguageStreamEvent::ReasoningDelta { .. }
                    | LanguageStreamEvent::ReasoningEnd { .. }
            )));
        }
    }
}

#[test]
fn split_orchestration_snapshots_match_buffered_usage() {
    for (input, output, total, expected) in [
        (3, Some(2), None, Some(5)),
        (u64::MAX, Some(1), Some(42), None),
        (3, None, Some(9), Some(9)),
        (3, None, None, None),
    ] {
        let mut decoder = ResponsesStreamDecoder::new(scope(), model());
        let mut progress = progress_response("in_progress");
        progress["usage"] = json!({"input_tokens_details":{"orchestration_input_tokens":input}});
        decoder
            .decode(
                &json!({"type":"response.in_progress","sequence_number":0,"response":progress})
                    .to_string(),
            )
            .unwrap();
        let mut completed = progress_response("completed");
        completed["usage"] = json!({"output_tokens_details":{"orchestration_output_tokens":output},"orchestration_tokens":total});
        let events = decoder
            .decode(
                &json!({"type":"response.completed","sequence_number":1,"response":completed})
                    .to_string(),
            )
            .unwrap();
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            events.last()
        else {
            panic!("missing completion")
        };
        completed["usage"]["input_tokens_details"] =
            progress["usage"]["input_tokens_details"].clone();
        let decoded =
            decode_response(completed.to_string().as_bytes(), &scope(), &model()).unwrap();
        assert_eq!(response.usage(), decoded.portable().unwrap().usage());
        assert_eq!(response.usage().orchestration_tokens.value(), expected);
    }
}

#[test]
fn request_wires_tool_strict_rejects_unsupported_controls_and_encodes_multipart_tool_output() {
    let tool = ToolSpec::new(
        "inspect",
        Some("Inspect asset".to_string()),
        json!({"type": "object"}),
    )
    .unwrap()
    .with_strict(true);

    let request = LanguageRequest::new(vec![
        Message::user("check"),
        Message::tool_result(ToolResult {
            call_id: "call_mm_1".to_string(),
            name: "inspect".to_string(),
            outcome: ToolOutcome::Parts {
                parts: vec![
                    siumai_core::ToolResultPart::text("caption"),
                    siumai_core::ToolResultPart::json(json!({"score": 9})),
                    siumai_core::ToolResultPart::media(MediaPart::url(
                        "image/png",
                        "https://example.com/a.png",
                    )),
                    siumai_core::ToolResultPart::media(
                        MediaPart::bytes("application/pdf", vec![1, 2, 3]).with_name("doc.pdf"),
                    ),
                ],
            },
        }),
    ])
    .with_tools(vec![tool]);

    let wire = encode_request(&scope(), &model(), &request, false, &BTreeMap::new()).unwrap();
    assert_eq!(wire["tools"][0]["strict"], true);
    assert_eq!(
        wire["input"][1],
        json!({
            "type": "function_call_output",
            "call_id": "call_mm_1",
            "output": [
                {"type": "input_text", "text": "caption"},
                {"type": "input_text", "text": "{\"score\":9}"},
                {"type": "input_image", "image_url": "https://example.com/a.png"},
                {"type": "input_file", "filename": "doc.pdf", "file_data": "data:application/pdf;base64,AQID"}
            ]
        })
    );

    for generation in [
        GenerationConfig::default().with_top_k(10),
        GenerationConfig::default().with_presence_penalty(0.2),
        GenerationConfig::default().with_frequency_penalty(0.3),
    ] {
        let invalid = LanguageRequest::new(vec![Message::user("hi")]).with_generation(generation);
        let err =
            encode_request(&scope(), &model(), &invalid, false, &BTreeMap::new()).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Unsupported);
    }
}

#[test]
fn client_tool_search_call_and_custom_tool_call_terminate_with_tool_calls_in_buffered_and_stream() {
    let client_search_response = json!({
        "id": "resp_ts_client",
        "model": "gpt-5.6",
        "status": "completed",
        "output": [{
            "id": "ts_1",
            "type": "tool_search_call",
            "call_id": "call_ts_1",
            "execution": "client",
            "arguments": {"query": "weather"},
            "status": "completed"
        }]
    });
    let decoded = decode_response(
        &serde_json::to_vec(&client_search_response).unwrap(),
        &scope(),
        &model(),
    )
    .unwrap();
    let portable = decoded.portable().unwrap();
    assert_eq!(
        portable.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
    );
    assert!(portable.content().iter().any(|part| matches!(
        part,
        ContentPart::ToolCall(call)
            if call.id() == "call_ts_1"
                && call.name() == "tool_search"
                && call.arguments() == &json!({"query": "weather"})
    )));

    let history = portable.project_assistant_history().into_message().unwrap();
    let followup = LanguageRequest::new(vec![
        history,
        Message::tool_result(ToolResult {
            call_id: "call_ts_1".to_string(),
            name: "tool_search".to_string(),
            outcome: ToolOutcome::Success {
                value: json!([{"type": "function", "name": "get_weather"}]),
            },
        }),
    ]);
    let followup_wire =
        encode_request(&scope(), &model(), &followup, false, &BTreeMap::new()).unwrap();
    assert_eq!(followup_wire["input"][0]["type"], "tool_search_call");
    assert_eq!(followup_wire["input"][1]["type"], "tool_search_output");
    assert_eq!(followup_wire["input"][1]["execution"], "client");

    let mut stream = ResponsesStreamDecoder::new(scope(), model());
    stream
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": progress_response("in_progress")
            })
            .to_string(),
        )
        .unwrap();
    let added = stream
        .decode(
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "id": "ts_1",
                    "type": "tool_search_call",
                    "call_id": "call_ts_1",
                    "execution": "client",
                    "status": "in_progress"
                }
            })
            .to_string(),
        )
        .unwrap();
    assert!(matches!(
        added.as_slice(),
        [LanguageStreamEvent::ToolInputStart { id, name, owner: ExecutionOwner::Local }]
            if id == "call_ts_1" && name == "tool_search"
    ));
    let done = stream
        .decode(
            &json!({
                "type": "response.output_item.done",
                "sequence_number": 2,
                "output_index": 0,
                "item": {
                    "id": "ts_1",
                    "type": "tool_search_call",
                    "call_id": "call_ts_1",
                    "execution": "client",
                    "arguments": {"query": "weather"},
                    "status": "completed"
                }
            })
            .to_string(),
        )
        .unwrap();
    assert!(matches!(
        done.as_slice(),
        [LanguageStreamEvent::ToolInputDelta { id, .. }] if id == "call_ts_1"
    ));
    let completed = stream
        .decode(
            &json!({
                "type": "response.completed",
                "sequence_number": 3,
                "response": {
                    "id": "resp_stream",
                    "model": "gpt-5.6",
                    "status": "completed",
                    "output": [{
                        "id": "ts_1",
                        "type": "tool_search_call",
                        "call_id": "call_ts_1",
                        "execution": "client",
                        "arguments": {"query": "weather"},
                        "status": "completed"
                    }]
                }
            })
            .to_string(),
        )
        .unwrap();
    assert!(completed.iter().any(|event| matches!(
        event,
        LanguageStreamEvent::ToolCall(call) if call.id() == "call_ts_1" && call.name() == "tool_search"
    )));
    assert!(matches!(
        completed.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.termination()
                == &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
    ));

    let server_search = json!({
        "id": "resp_ts_server",
        "model": "gpt-5.6",
        "status": "completed",
        "output": [{
            "id": "ts_srv",
            "type": "tool_search_call",
            "execution": "server",
            "arguments": {"query": "weather"},
            "status": "completed"
        }]
    });
    let server_decoded = decode_response(
        &serde_json::to_vec(&server_search).unwrap(),
        &scope(),
        &model(),
    )
    .unwrap();
    assert_eq!(
        server_decoded.portable().unwrap().termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::Stop)
    );
}

#[test]
fn open_responses_parity_preserves_metadata_usage_extra_phase_and_system_message_modes() {
    let raw = json!({
        "id": "resp_open_1",
        "model": "gpt-5.6",
        "status": "completed",
        "service_tier": "priority",
        "output": [{
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "phase": "final_answer",
            "content": [{
                "type": "output_text",
                "text": "hello",
                "annotations": [],
                "logprobs": [{"token": "hello", "logprob": -0.05}]
            }]
        }],
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "cost": 0.0012,
            "cost_details": {"upstream_inference_cost": 0.001}
        }
    });
    let decoded = decode_response(&serde_json::to_vec(&raw).unwrap(), &scope(), &model()).unwrap();
    let portable = decoded.portable().unwrap();
    let meta = &portable.provider_metadata()[OPENAI_RESPONSES_PROTOCOL];
    assert_eq!(meta["service_tier"], "priority");
    assert_eq!(meta["phase"], "final_answer");
    assert_eq!(meta["message_phases"], json!(["final_answer"]));
    assert_eq!(meta["logprobs"][0]["token"], "hello");
    assert_eq!(portable.usage().provider["cost"], json!(0.0012));

    let assistant_with_phase = Message::assistant("thinking aloud")
        .with_provider_annotation(&ResponsesMessagePhase::commentary())
        .unwrap();
    let request = LanguageRequest::new(vec![
        Message::system("You are concise."),
        Message::user("hi"),
        assistant_with_phase,
    ]);

    let hoisted = encode_request_with_options(
        &scope(),
        &model(),
        &request,
        &RequestEncodingOptions::new(false)
            .with_system_message_mode(SystemMessageMode::Instructions)
            .with_extra(BTreeMap::from([(
                "stream_options".to_string(),
                json!({"include_obfuscation": false}),
            )])),
    )
    .unwrap();
    assert_eq!(hoisted["instructions"], "You are concise.");
    assert_eq!(hoisted["input"].as_array().unwrap().len(), 2);
    assert_eq!(hoisted["input"][1]["phase"], "commentary");
    assert!(hoisted.get("stream_options").is_none());

    let streaming = encode_request_with_options(
        &scope(),
        &model(),
        &request,
        &RequestEncodingOptions::new(true)
            .with_system_message_mode(SystemMessageMode::Developer)
            .with_extra(BTreeMap::from([(
                "stream_options".to_string(),
                json!({"include_obfuscation": false}),
            )])),
    )
    .unwrap();
    assert_eq!(streaming["input"][0]["role"], "developer");
    assert_eq!(streaming["stream_options"]["include_obfuscation"], false);

    let removed = encode_request_with_options(
        &scope(),
        &model(),
        &request,
        &RequestEncodingOptions::new(false).with_system_message_mode(SystemMessageMode::Remove),
    )
    .unwrap();
    assert_eq!(removed["input"].as_array().unwrap().len(), 2);
    assert!(removed.get("instructions").is_none());

    let inbound = decode_responses_request(
        br#"{"model":"gpt-5.6","input":[{"type":"message","role":"assistant","phase":"commentary","content":[{"type":"output_text","text":"working"}]}]}"#,
    )
    .unwrap();
    assert_eq!(
        inbound.request.messages[0]
            .annotations()
            .decode::<ResponsesMessagePhase>()
            .unwrap(),
        Some(ResponsesMessagePhase::commentary())
    );
}

#[test]
fn responses_stream_tolerates_keepalives_model_drift_and_nullable_output_or_arguments() {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    assert!(decoder.decode("").unwrap().is_empty());
    assert!(decoder.decode("   \t ").unwrap().is_empty());

    let mut created = progress_response("in_progress");
    created["model"] = json!("gpt-5.6");
    created["output"] = Value::Null;
    let started = decoder
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": created
            })
            .to_string(),
        )
        .unwrap();
    assert!(matches!(
        started.as_slice(),
        [LanguageStreamEvent::Started {
            id: Some(id),
            model: Some(model)
        }] if id == "resp_stream" && model.as_str() == "gpt-5.6"
    ));

    assert!(decoder.decode(" ").unwrap().is_empty());

    // Function call item on output_item.added with null arguments should decode as empty string.
    let added = decoder
        .decode(
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "id": "fc_null_args",
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": "call_null_args",
                    "name": "lookup",
                    "arguments": null
                }
            })
            .to_string(),
        )
        .unwrap();
    assert!(matches!(
        added.as_slice(),
        [LanguageStreamEvent::ToolInputStart { id, name, .. }]
            if id == "call_null_args" && name == "lookup"
    ));
    decoder
        .decode(
            &json!({
                "type": "response.function_call_arguments.delta",
                "sequence_number": 2,
                "item_id": "fc_null_args",
                "output_index": 0,
                "delta": "{\"q\":\"tea\"}"
            })
            .to_string(),
        )
        .unwrap();
    decoder
        .decode(
            &json!({
                "type": "response.function_call_arguments.done",
                "sequence_number": 3,
                "item_id": "fc_null_args",
                "output_index": 0,
                "arguments": "{\"q\":\"tea\"}"
            })
            .to_string(),
        )
        .unwrap();
    let done_item = json!({
        "id": "fc_null_args",
        "type": "function_call",
        "status": "completed",
        "call_id": "call_null_args",
        "name": "lookup",
        "arguments": "{\"q\":\"tea\"}"
    });
    decoder
        .decode(
            &json!({
                "type": "response.output_item.done",
                "sequence_number": 4,
                "output_index": 0,
                "item": done_item
            })
            .to_string(),
        )
        .unwrap();

    // Terminal response carries a different model snapshot string (relay/snapshot drift).
    let mut completed = progress_response("completed");
    completed["model"] = json!("gpt-5.6-2026-06-01");
    completed["output"] = json!([done_item]);
    let terminal = decoder
        .decode(
            &json!({
                "type": "response.completed",
                "sequence_number": 5,
                "response": completed
            })
            .to_string(),
        )
        .unwrap();
    assert!(matches!(
        terminal.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.id() == Some("resp_stream")
                && response.content().iter().any(|part| matches!(
                    part,
                    ContentPart::ToolCall(call)
                        if call.id() == "call_null_args"
                            && call.arguments() == &json!({"q": "tea"})
                ))
    ));
    assert!(decoder.decode("").is_err());

    // Empty model on created is allowed and populated on completed; response_id mismatch still fails.
    let mut empty_model = ResponsesStreamDecoder::new(scope(), model());
    let mut created_empty = progress_response("in_progress");
    created_empty["model"] = json!("");
    let started = empty_model
        .decode(
            &json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": created_empty
            })
            .to_string(),
        )
        .unwrap();
    assert!(matches!(
        started.as_slice(),
        [LanguageStreamEvent::Started {
            id: Some(id),
            model: None
        }] if id == "resp_stream"
    ));
    let mut drifted_id = progress_response("completed");
    drifted_id["id"] = json!("resp_other");
    drifted_id["output"] = Value::Null;
    assert_eq!(
        empty_model
            .decode(
                &json!({
                    "type": "response.completed",
                    "sequence_number": 1,
                    "response": drifted_id
                })
                .to_string(),
            )
            .unwrap_err()
            .kind(),
        ErrorKind::Protocol
    );

    // Null output on completed response without streamed items decodes as empty output.
    let mut null_output_decoder = ResponsesStreamDecoder::new(scope(), model());
    let mut completed_null = progress_response("completed");
    completed_null["output"] = Value::Null;
    let events = null_output_decoder
        .decode(
            &json!({
                "type": "response.completed",
                "sequence_number": 0,
                "response": completed_null
            })
            .to_string(),
        )
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.content().is_empty()
    ));
}
