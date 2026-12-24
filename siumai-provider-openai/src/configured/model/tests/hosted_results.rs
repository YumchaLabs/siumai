use super::*;
use crate::{
    OpenAiWebSearchContentType, OpenAiWebSearchResponseExt, OpenAiWebSearchResult,
    OpenAiWebSearchTool,
};
use wiremock::matchers::body_partial_json;

#[test]
fn image_search_appends_one_include_after_caller_entries() {
    assert_eq!(crate::GPT_LIVE_1_2, "gpt-live-1.2");
    let model = provider().responses(GPT_5_6_SOL).unwrap();
    let body = |kind, include, disabled| {
        let typed = OpenAiResponsesOptions {
            tools: vec![OpenAiResponsesTool::WebSearch(OpenAiWebSearchTool {
                search_content_types: vec![kind],
                ..Default::default()
            })],
            include,
            ..Default::default()
        };
        let options = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap()
            .with_tools_disabled(disabled);
        let merged = model
            .runtime
            .merge_options_for(&model, OpenAiApiMode::Responses, &options)
            .unwrap();
        model.http_body(&request(), false, merged).unwrap()
    };
    use OpenAiResponseInclude::{FileSearchResults, WebSearchActionSources, WebSearchResults};
    use OpenAiWebSearchContentType::{Image, Text};
    assert_eq!(
        body(
            Image,
            vec![WebSearchActionSources, FileSearchResults],
            false
        )["include"],
        json!([
            "web_search_call.action.sources",
            "file_search_call.results",
            "web_search_call.results"
        ])
    );
    assert_eq!(
        body(
            Image,
            vec![WebSearchResults, FileSearchResults, WebSearchResults],
            false
        )["include"],
        json!(["web_search_call.results", "file_search_call.results"])
    );
    assert_eq!(
        body(Text, vec![FileSearchResults], false)["include"],
        json!(["file_search_call.results"])
    );
    assert!(body(Image, vec![], true).get("include").is_none());
}

#[tokio::test]
async fn store_false_replays_interleaved_code_outputs_and_search_results_once() {
    let server = MockServer::start().await;
    let model = provider_for(&server).await.responses(GPT_5_6_SOL).unwrap();
    let options = CallOptions::default()
        .with_provider_options_for(
            &model,
            &OpenAiResponsesOptions {
                store: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
    let output = vec![
        json!({"type":"code_interpreter_call","id":"ci_1","status":"completed","container_id":"cn_1","code":"print(1)","outputs":[{"type":"logs","logs":"1"},{"type":"image","url":"https://example.test/chart.png"}]}),
        json!({"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{}","status":"completed"}),
        json!({"type":"code_interpreter_call","id":"ci_2","status":"completed","container_id":"cn_1","code":"pass","outputs":null}),
        json!({"type":"web_search_call","id":"ws_1","status":"completed","results":[
            {"type":"image_result","image_url":"https://example.test/i","source_website_url":"https://example.test/","thumbnail_url":"thumb","caption":"private","image_width":640,"image_height":480,"thumbnail_width":64,"thumbnail_height":48},
            {"type":"future_result"},{"type":"image_result","image_url":"incomplete"},
            {"type":"text_result","title":"title","snippet":"excerpt","url":"source"},
            {"type":"image_result","image_url":"image","source_website_url":"source"}, {"type":"text_result"}]}),
    ];
    let response = json!({"id":"resp_1","model":GPT_5_6_SOL,"status":"completed","output":output});
    let mut sse = String::new();
    for (index, item) in output.iter().enumerate() {
        for kind in ["response.output_item.added", "response.output_item.done"] {
            let event = json!({"type":kind,"output_index":index,"item":item});
            sse.push_str(&format!("data: {event}\n\n"));
        }
    }
    let terminal = json!({"type":"response.completed","response":response});
    sse.push_str(&format!("data: {terminal}\n\n"));
    for (stream, template) in [
        (false, ResponseTemplate::new(200).set_body_json(response)),
        (
            true,
            ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"),
        ),
    ] {
        Mock::given(path("/v1/responses"))
            .and(body_partial_json(json!({"store":false,"stream":stream})))
            .respond_with(template)
            .expect(1)
            .mount(&server)
            .await;
    }
    let buffered = model.generate(request(), options.clone()).await.unwrap();
    let events = model
        .stream(request(), options.clone())
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response: streamed })) =
        events.last()
    else {
        panic!("missing terminal {events:?}")
    };
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, LanguageStreamEvent::ToolCall(_)))
            .count(),
        1
    );
    for response in [&buffered, streamed.as_ref()] {
        let results = response.openai_web_search_results().collect::<Vec<_>>();
        assert!(matches!(
            results.as_slice(),
            [
                OpenAiWebSearchResult::Image {
                    image_url: "https://example.test/i",
                    source_website_url: "https://example.test/",
                    thumbnail_url: Some("thumb"),
                    caption: Some("private"),
                    image_width: Some(640),
                    image_height: Some(480),
                    thumbnail_width: Some(64),
                    thumbnail_height: Some(48)
                },
                OpenAiWebSearchResult::Text {
                    title: Some("title"),
                    snippet: Some("excerpt"),
                    url: Some("source")
                },
                OpenAiWebSearchResult::Image {
                    thumbnail_url: None,
                    caption: None,
                    ..
                },
                OpenAiWebSearchResult::Text {
                    title: None,
                    snippet: None,
                    url: None
                }
            ]
        ));
        assert!(!format!("{results:?}").contains("private"));
        let history = response.project_assistant_history().into_message().unwrap();
        let replay = LanguageRequest::new(vec![
            history,
            Message::tool_result(ToolResult {
                call_id: "call_1".into(),
                name: "lookup".into(),
                outcome: ToolOutcome::Success {
                    value: json!({"ok":true}),
                },
            }),
        ]);
        let merged = model
            .runtime
            .merge_options_for(&model, OpenAiApiMode::Responses, &options)
            .unwrap();
        let body = model.http_body(&replay, false, merged).unwrap();
        assert_eq!(body["store"], false);
        let input = body["input"].as_array().unwrap();
        assert_eq!(input.len(), 5);
        assert_eq!(&input[..4], output.as_slice());
        assert_eq!(input[4]["type"], "function_call_output");
        assert_eq!(input[4]["call_id"], "call_1");
    }
}

#[test]
fn image_preview_search_replaces_raw_null_include_only_when_enabled() {
    use crate::OpenAiWebSearchPreviewTool;
    let model = provider().responses(GPT_5_6_SOL).unwrap();
    for mut preview in [
        OpenAiWebSearchPreviewTool::default(),
        OpenAiWebSearchPreviewTool::versioned_2025_03_11(),
    ] {
        preview
            .search_content_types
            .push(OpenAiWebSearchContentType::Image);
        let typed = OpenAiResponsesOptions {
            tools: vec![OpenAiResponsesTool::WebSearchPreview(preview)],
            ..Default::default()
        };
        for disabled in [false, true] {
            let options = CallOptions::default()
                .with_provider_options_for(&model, &typed)
                .unwrap()
                .with_raw_provider_options_for(&model, json!({"include":null}))
                .unwrap()
                .with_tools_disabled(disabled);
            let merged = model
                .runtime
                .merge_options_for(&model, OpenAiApiMode::Responses, &options)
                .unwrap();
            let body = model.http_body(&request(), false, merged).unwrap();
            if disabled {
                assert!(body["include"].is_null());
                assert!(body.get("tools").is_none());
            } else {
                assert_eq!(body["include"], json!(["web_search_call.results"]));
            }
        }
    }
}
