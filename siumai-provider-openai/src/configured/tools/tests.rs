use super::*;
use crate::OpenAiReasoningEffort;
use serde_json::{Number, json};

#[test]
fn typed_tools_round_trip_current_wire_shapes() {
    let tool = OpenAiResponsesTool::WebSearch(OpenAiWebSearchTool {
        external_web_access: Some(true),
        filters: Some(OpenAiWebSearchFilters {
            allowed_domains: vec!["example.com".to_string()],
            blocked_domains: Vec::new(),
        }),
        search_context_size: Some(OpenAiWebSearchContextSize::High),
        return_token_budget: Some(OpenAiWebSearchReturnTokenBudget::Unlimited),
        search_content_types: vec![
            OpenAiWebSearchContentType::Text,
            OpenAiWebSearchContentType::Image,
        ],
        image_settings: Some(OpenAiWebSearchImageSettings {
            max_results: Some(4),
            caption: Some(true),
        }),
        user_location: Some(OpenAiApproximateLocation::new()),
    });
    let value = serde_json::to_value(&tool).unwrap();
    assert_eq!(value["type"], "web_search");
    assert_eq!(value["filters"]["allowed_domains"][0], "example.com");
    assert_eq!(value["return_token_budget"], "unlimited");
    assert_eq!(value["image_settings"]["max_results"], 4);
    assert_eq!(
        serde_json::from_value::<OpenAiResponsesTool>(value).unwrap(),
        tool
    );
}

#[test]
fn bounded_hosted_tool_increment_has_exact_wire_shapes() {
    let computer =
        OpenAiResponsesTool::computer_use_preview(1440, 900, OpenAiComputerEnvironment::Browser);
    let computer_wire = computer.clone().into_value().unwrap();
    assert_eq!(
        computer_wire,
        json!({
            "type": "computer_use_preview",
            "display_height": 900,
            "display_width": 1440,
            "environment": "browser",
        })
    );
    assert_eq!(
        serde_json::from_value::<OpenAiResponsesTool>(computer_wire).unwrap(),
        computer
    );

    let local_shell = OpenAiResponsesTool::local_shell();
    let local_shell_wire = local_shell.clone().into_value().unwrap();
    assert_eq!(local_shell_wire, json!({"type": "local_shell"}));
    assert_eq!(
        serde_json::from_value::<OpenAiResponsesTool>(local_shell_wire).unwrap(),
        local_shell
    );

    let namespace = OpenAiToolNamespace::new("crm", "Customer relationship tools");
    namespace.validate().unwrap();
    assert_eq!(
        serde_json::to_value(&namespace).unwrap(),
        json!({
            "name": "crm",
            "description": "Customer relationship tools",
        })
    );
    assert_eq!(
        serde_json::from_value::<OpenAiToolNamespace>(serde_json::to_value(&namespace).unwrap())
            .unwrap(),
        namespace
    );

    let mut location = OpenAiApproximateLocation::new();
    location.country = Some("US".to_string());
    let mut preview_options = OpenAiWebSearchPreviewTool::versioned_2025_03_11()
        .with_search_context_size(OpenAiWebSearchContextSize::Low)
        .with_user_location(location);
    preview_options.search_content_types = vec![OpenAiWebSearchContentType::Image];
    let preview = OpenAiResponsesTool::WebSearchPreview(preview_options);
    let preview_wire = preview.clone().into_value().unwrap();
    assert_eq!(
        preview_wire,
        json!({
            "type": "web_search_preview_2025_03_11",
            "search_content_types": ["image"],
            "search_context_size": "low",
            "user_location": {"type": "approximate", "country": "US"},
        })
    );
    assert_eq!(
        serde_json::from_value::<OpenAiResponsesTool>(preview_wire).unwrap(),
        preview
    );

    assert_eq!(
        OpenAiResponsesTool::web_search_preview()
            .into_value()
            .unwrap(),
        json!({"type": "web_search_preview"})
    );
}

#[test]
fn versioned_web_search_uses_the_same_validated_controls() {
    assert_eq!(
        OpenAiResponsesTool::web_search_2025_08_26()
            .into_value()
            .unwrap(),
        json!({
            "type": "web_search_2025_08_26"
        })
    );
    let wire = json!({
        "type": "web_search_2025_08_26", "search_context_size": "low",
        "user_location": {"type": "approximate", "city": "Fixture City"}
    });
    let tool = serde_json::from_value::<OpenAiResponsesTool>(wire.clone()).unwrap();
    assert!(matches!(&tool, OpenAiResponsesTool::WebSearch20250826(_)));
    assert!(!format!("{tool:?}").contains("Fixture City"));
    assert_eq!(tool.into_value().unwrap(), wire);

    let invalid = json!({"type": "web_search_2025_08_26", "user_location": {"type": "invalid"}});
    assert!(serde_json::from_value::<OpenAiResponsesTool>(invalid).is_err());
}

#[test]
fn response_image_tools_encode_native_gif_and_svg_controls() {
    let gif = OpenAiImageGenerationTool {
        complexity: Some(OpenAiImageComplexity::Medium),
        output_format: Some(OpenAiImageOutputFormat::Gif),
        frame_count: Some(16),
        frame_duration_ms: Some(2_000),
        quality: Some(OpenAiImageQuality::Xhigh),
        ..OpenAiImageGenerationTool::default()
    };
    assert_eq!(
        OpenAiResponsesTool::from(gif.clone()).into_value().unwrap(),
        json!({
            "type": "image_generation", "output_format": "gif", "complexity": "medium",
            "frame_count": 16, "frame_duration_ms": 2000, "quality": "xhigh"
        })
    );
    for invalid in [
        OpenAiImageGenerationTool {
            frame_duration_ms: Some(2_001),
            ..gif.clone()
        },
        OpenAiImageGenerationTool {
            partial_images: Some(1),
            ..gif.clone()
        },
        OpenAiImageGenerationTool {
            output_compression: Some(75),
            ..gif
        },
    ] {
        assert!(OpenAiResponsesTool::from(invalid).into_value().is_err());
    }

    let svg = OpenAiImageGenerationTool {
        output_format: Some(OpenAiImageOutputFormat::Svg),
        svg: Some(
            OpenAiImageSvgOptions::new("gpt-6.2-sol").with_effort(OpenAiReasoningEffort::Low),
        ),
        ..OpenAiImageGenerationTool::default()
    };
    assert_eq!(
        OpenAiResponsesTool::from(svg.clone()).into_value().unwrap(),
        json!({
            "type": "image_generation", "output_format": "svg",
            "svg": {"model": "gpt-6.2-sol", "reasoning": {"effort": "low"}}
        })
    );
    assert!(
        OpenAiResponsesTool::from(OpenAiImageGenerationTool {
            output_format: Some(OpenAiImageOutputFormat::Png),
            ..svg
        })
        .into_value()
        .is_err()
    );
}

#[test]
fn unknown_tool_round_trips_through_bounded_raw_escape_hatch() {
    for value in [
        json!({
            "type": "future_tool",
            "new_option": {"nested": true},
        }),
        json!({
            "type": "local_shell",
            "future_option": true,
        }),
    ] {
        let tool = OpenAiResponsesTool::raw(value.clone()).unwrap();
        assert!(matches!(tool, OpenAiResponsesTool::Raw(_)));
        assert_eq!(serde_json::to_value(tool).unwrap(), value);
    }
}

#[test]
fn known_tool_with_additive_field_deserializes_as_bounded_raw() {
    let value = json!({
        "type": "web_search",
        "future_option": {"mode": "next"},
    });

    let tool = serde_json::from_value::<OpenAiResponsesTool>(value.clone()).unwrap();

    assert!(matches!(tool, OpenAiResponsesTool::Raw(_)));
    assert_eq!(serde_json::to_value(tool).unwrap(), value);
}

#[test]
fn known_tool_with_nested_additive_field_deserializes_as_bounded_raw() {
    let value = json!({
        "type": "file_search",
        "vector_store_ids": ["vs_123"],
        "ranking_options": {
            "ranker": "auto",
            "score_threshold": 0.5,
            "future": {"mode": "next"},
        },
    });

    let tool = serde_json::from_value::<OpenAiResponsesTool>(value.clone()).unwrap();

    assert!(matches!(tool, OpenAiResponsesTool::Raw(_)));
    assert_eq!(serde_json::to_value(tool).unwrap(), value);
}

#[test]
fn known_tool_additive_fields_do_not_bypass_typed_validation() {
    let invalid_cases = [
        (
            json!({
                "type": "file_search",
                "vector_store_ids": ["vs_123"],
                "max_num_results": 51,
                "future_option": true,
            }),
            "between 1 and 50",
        ),
        (
            json!({
                "type": "file_search",
                "vector_store_ids": ["vs_123"],
                "ranking_options": {
                    "score_threshold": 2.0,
                    "future_option": true,
                },
            }),
            "between 0 and 1",
        ),
        (
            json!({
                "type": "mcp",
                "server_label": "",
                "server_url": "https://mcp.example.test",
                "future_option": true,
            }),
            "tools.server_label",
        ),
    ];

    for (value, expected) in invalid_cases {
        let error = serde_json::from_value::<OpenAiResponsesTool>(value).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[test]
fn known_tool_structure_errors_stay_invalid_with_additive_fields() {
    for value in [
        json!({
            "type": "file_search",
            "future_option": true,
        }),
        json!({
            "type": "file_search",
            "vector_store_ids": ["vs_123"],
            "ranking_options": [],
            "future_option": true,
        }),
        json!({
            "type": "file_search",
            "vector_store_ids": ["vs_123"],
            "filters": {
                "type": "future_comparison",
                "future_option": true,
            },
            "future_option": true,
        }),
    ] {
        assert!(serde_json::from_value::<OpenAiResponsesTool>(value).is_err());
    }
}

#[test]
fn secret_tool_debug_is_redacted() {
    let mut mcp = OpenAiMcpTool::server(
        "server-label-secret",
        "https://mcp.example.test/connect?signature=url-secret",
    )
    .with_authorization("oauth-secret")
    .with_approval(OpenAiMcpApproval::Never);
    mcp.allowed_tools = Some(OpenAiMcpAllowedTools::Names(vec![
        "tenant-tool-name-secret".to_string(),
    ]));
    mcp.headers.insert(
        "tenant-header-name-secret".to_string(),
        "nested-header-secret".to_string(),
    );
    let debug = format!("{mcp:?}");
    for secret in [
        "server-label-secret",
        "tenant-tool-name-secret",
        "tenant-header-name-secret",
        "oauth-secret",
        "url-secret",
        "nested-header-secret",
    ] {
        assert!(!debug.contains(secret));
    }
    assert!(debug.contains("redacted"));
    let wire = serde_json::to_value(&mcp).unwrap();
    assert_eq!(
        wire["server_url"],
        "https://mcp.example.test/connect?signature=url-secret"
    );
    assert_eq!(serde_json::from_value::<OpenAiMcpTool>(wire).unwrap(), mcp);

    let shell = OpenAiShellTool {
        environment: Some(OpenAiShellEnvironment::ContainerAuto {
            file_ids: Vec::new(),
            memory_limit: None,
            network_policy: Some(OpenAiContainerNetworkPolicy::Allowlist {
                allowed_domains: vec!["api.example.test".to_string()],
                domain_secrets: vec![OpenAiDomainSecret {
                    domain: "api.example.test".to_string(),
                    name: "TOKEN".to_string(),
                    value: "shell-secret".to_string(),
                }],
            }),
            skills: Vec::new(),
        }),
        allowed_callers: Vec::new(),
    };
    let debug = format!("{shell:?}");
    assert!(!debug.contains("shell-secret"));
    assert!(debug.contains("redacted"));

    let mask = OpenAiImageInputMask {
        file_id: None,
        image_url: Some("data:image/png;base64,mask-secret".to_string()),
    };
    assert!(!format!("{mask:?}").contains("mask-secret"));

    let skill = OpenAiLocalShellSkill {
        name: "local".to_string(),
        description: "Local skill".to_string(),
        path: "/private/tenant/path-secret".to_string(),
    };
    assert!(!format!("{skill:?}").contains("path-secret"));

    let namespace =
        OpenAiToolNamespace::new("namespace-name-secret", "namespace-description-secret");
    let debug = format!("{namespace:?}");
    assert!(!debug.contains("namespace-name-secret"));
    assert!(!debug.contains("namespace-description-secret"));
    assert!(debug.contains("redacted"));

    let invalid = OpenAiToolNamespace::new("private\nnamespace", "description-secret");
    let error = invalid.validate().unwrap_err().to_string();
    assert!(error.contains("function_tool_options.namespace.name"));
    assert!(!error.contains("private"));
    assert!(!error.contains("description-secret"));
}

#[test]
fn provider_native_hosted_tools_do_not_use_the_portable_function_slot() {
    for tool in [
        OpenAiResponsesTool::computer_use_preview(1024, 768, OpenAiComputerEnvironment::Linux),
        OpenAiResponsesTool::local_shell(),
        OpenAiResponsesTool::web_search_preview_2025_03_11(),
    ] {
        let wire = tool.into_value().unwrap();
        assert_ne!(wire["type"], "function");
    }
}

#[test]
fn current_hosted_tool_contracts_are_typed_and_fail_closed() {
    let file_search = OpenAiResponsesTool::FileSearch(OpenAiFileSearchTool {
        vector_store_ids: vec!["vs_123".to_string()],
        max_num_results: Some(50),
        ranking_options: Some(OpenAiFileSearchRankingOptions {
            ranker: Some("auto".to_string()),
            score_threshold: Some(0.25),
            hybrid_search: Some(OpenAiFileSearchHybridSearch {
                embedding_weight: 0.7,
                text_weight: 0.3,
            }),
        }),
        filters: Some(OpenAiFileSearchFilter::In {
            key: "year".to_string(),
            value: OpenAiFileSearchFilterList::Numbers(vec![Number::from(2026)]),
        }),
    })
    .into_value()
    .unwrap();
    assert_eq!(file_search["max_num_results"], 50);
    assert_eq!(
        file_search["ranking_options"]["hybrid_search"]["text_weight"],
        0.3
    );

    let image = OpenAiResponsesTool::ImageGeneration(OpenAiImageGenerationTool {
        action: Some(OpenAiImageAction::Edit),
        moderation: Some(OpenAiImageModeration::Low),
        size: Some(OpenAiImageSize::new("2048x1024").unwrap()),
        ..OpenAiImageGenerationTool::default()
    })
    .into_value()
    .unwrap();
    assert_eq!(image["action"], "edit");
    assert_eq!(image["size"], "2048x1024");

    let combined = [
        OpenAiResponsesTool::ApplyPatch(OpenAiApplyPatchTool {
            allowed_callers: vec![OpenAiToolCaller::Programmatic],
        }),
        OpenAiResponsesTool::ToolSearch(OpenAiToolSearchTool::client(
            "Search tools",
            json!({"type": "object"}),
        )),
        OpenAiResponsesTool::Custom(OpenAiCustomTool {
            name: "command".to_string(),
            description: None,
            format: Some(OpenAiCustomToolFormat::Text),
            allowed_callers: vec![OpenAiToolCaller::Direct],
            defer_loading: Some(true),
        }),
    ];
    for tool in combined {
        tool.into_value().unwrap();
    }

    let error = OpenAiResponsesTool::FileSearch(OpenAiFileSearchTool {
        vector_store_ids: vec!["vs_123".to_string()],
        max_num_results: Some(51),
        ranking_options: None,
        filters: None,
    })
    .into_value()
    .unwrap_err();
    assert!(error.to_string().contains("between 1 and 50"));
}

#[test]
fn unit_tools_with_additive_fields_use_bounded_raw_fidelity() {
    let value = json!({
        "type": "computer",
        "future": true,
    });
    let tool = serde_json::from_value::<OpenAiResponsesTool>(value.clone()).unwrap();

    assert!(matches!(tool, OpenAiResponsesTool::Raw(_)));
    assert_eq!(serde_json::to_value(tool).unwrap(), value);
}

#[test]
fn raw_tool_rejects_oversized_payload() {
    let error = OpenAiResponsesTool::raw(json!({
        "type": "future_tool",
        "payload": "x".repeat(MAX_RAW_TOOL_BYTES),
    }))
    .unwrap_err();
    assert!(error.to_string().contains("1 MiB"));
}
