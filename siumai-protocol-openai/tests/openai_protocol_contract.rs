#[path = "openai_protocol_contract/chat_bidirectional.rs"]
mod chat_bidirectional;
#[cfg(feature = "openai-responses")]
#[path = "openai_protocol_contract/responses_bidirectional.rs"]
mod responses_bidirectional;
