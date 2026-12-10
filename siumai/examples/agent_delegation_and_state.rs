//! Delegate a library-hours lookup and retain the result for a follow-up turn.
//!
//! `cargo run -p siumai --example agent_delegation_and_state --no-default-features --features runtime,macros`

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::json;
use siumai::prelude::*;
use siumai::testing::MockLanguageModel;
use siumai::{MessageRole, ToolOutcome};

/// Look up the closing time for a library branch.
#[siumai::tool(read_only, revision = "branch-hours-v1")]
fn closing_time(branch: String, #[state] hours: Arc<BTreeMap<String, String>>) -> Option<String> {
    hours.get(&branch).cloned()
}

#[tokio::main]
async fn main() -> Result<(), Error> {
    let hours = Arc::new(BTreeMap::from([("Central".into(), "18:00".into())]));
    let lookup = MockLanguageModel::new()
        .with_tool_call("closing_time", json!({"branch": "Central"}))
        .with_text("Central closes at 18:00.");
    let specialist = Agent::builder(lookup.clone())
        .instructions("Check the branch directory for closing times.")
        .tool(closing_time_tool(hours))
        .build()?;

    let desk_model = MockLanguageModel::new()
        .with_tool_call(
            "ask_librarian",
            json!({"prompt": "When does Central close?"}),
        )
        .with_text("Central closes at 18:00.")
        .with_text("Arrive by 17:45 for a 15-minute visit.");
    let desk = Agent::builder(desk_model.clone())
        .instructions("Delegate branch-hours questions to the librarian.")
        .tool(specialist.as_tool("ask_librarian", "Look up library branch hours"))
        .max_steps(4)
        .build()?;

    let mut conversation = Conversation::new();
    let first = conversation
        .send_with_agent(&desk, "When does Central close?")
        .await?;
    let follow_up = conversation
        .send_with_agent(&desk, "When should I arrive for a 15-minute visit?")
        .await?;

    // The specialist's second request contains the result from the host's directory.
    assert!(lookup.last_request().is_some_and(|request| {
        request
            .messages
            .iter()
            .flat_map(|message| message.content())
            .any(|part| {
                matches!(
                    part.content(),
                    ContentPart::ToolResult(result)
                        if result.outcome == ToolOutcome::Success { value: json!("18:00") }
                )
            })
    }));
    // The next turn reuses the prior assistant answer and tool history.
    assert!(desk_model.last_request().is_some_and(|request| {
        request.messages.contains(&Message::assistant(first.text()))
            && request
                .messages
                .iter()
                .any(|message| message.role() == MessageRole::Tool)
    }));
    println!("{}\n{}", first.text(), follow_up.text());
    Ok(())
}
