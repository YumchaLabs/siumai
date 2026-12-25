#![deny(unsafe_code)]

#[cfg(feature = "json-schema")]
#[path = "runtime_contract/agent_contract.rs"]
mod agent_contract;
#[path = "runtime_contract/audit_runtime_helpers.rs"]
mod audit_runtime_helpers;
#[path = "runtime_contract/batch_contract.rs"]
mod batch_contract;
#[path = "runtime_contract/conversation_contract.rs"]
mod conversation_contract;
#[path = "runtime_contract/decide_contract.rs"]
mod decide_contract;
#[path = "runtime_contract/delegation_contract.rs"]
mod delegation_contract;
#[cfg(feature = "json-schema")]
#[path = "runtime_contract/fallback_contract.rs"]
mod fallback_contract;
#[path = "runtime_contract/history_contract.rs"]
mod history_contract;
#[path = "runtime_contract/model_switching_contract.rs"]
mod model_switching_contract;
#[path = "runtime_contract/output_contract.rs"]
mod output_contract;
#[path = "runtime_contract/review_regression_contract.rs"]
mod review_regression_contract;
#[path = "runtime_contract/run_contract.rs"]
mod run_contract;
#[path = "runtime_contract/runtime.rs"]
mod runtime;
#[cfg(feature = "json-schema")]
#[path = "runtime_contract/structured_run_contract.rs"]
mod structured_run_contract;
#[path = "runtime_contract/tool_contract.rs"]
mod tool_contract;
#[path = "runtime_contract/tool_search_contract.rs"]
mod tool_search_contract;
#[cfg(feature = "json-schema")]
#[path = "runtime_contract/v013_contract.rs"]
mod v013_contract;
