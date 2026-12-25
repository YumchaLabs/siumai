//! Everyday tools, model calls, and feature-gated vendor selectors.

pub use crate::rerank::fluent::rerank;
pub use crate::{
    CallOptions, Cancellation, ConnectionProbe, ContentPart, Error, Message, RemoteModelCatalog,
    RemoteModelInfo, Siumai, ToolResultPart, Usage, cosine_similarity, edit_image, embed_many,
    embed_text, generate_image, generate_speech, generate_video, list_models, list_models_page,
    probe_connection, start_video, transcribe, video_status, wait_for_video,
};

#[cfg(feature = "registry")]
pub use crate::registry::{ModelReference, Registry};
#[cfg(feature = "json-schema")]
pub use crate::runtime::decide_typed;
#[cfg(feature = "runtime")]
pub use crate::runtime::{
    Agent, Conversation, Output, RunBudget, RunEvent, RunOutcome, RunResult, RunStream, StopWhen,
    Tool, ToolContext, ToolError, ToolOutput, decide, decide_bool, generate_object, generate_text,
    stream_object, stream_text,
};
#[cfg(feature = "macros")]
pub use crate::tool;

#[cfg(feature = "alibaba")]
pub use crate::alibaba;

#[cfg(feature = "anthropic")]
pub use crate::anthropic;

#[cfg(feature = "azure-openai")]
pub use crate::azure_openai;

#[cfg(feature = "aws-bedrock")]
pub use crate::bedrock;

#[cfg(feature = "cerebras")]
pub use crate::cerebras;

#[cfg(feature = "cohere")]
pub use crate::cohere;

#[cfg(feature = "deepgram")]
pub use crate::deepgram;

#[cfg(feature = "deepinfra")]
pub use crate::deepinfra;

#[cfg(feature = "deepseek")]
pub use crate::deepseek;

#[cfg(feature = "elevenlabs")]
pub use crate::elevenlabs;

#[cfg(feature = "fireworks")]
pub use crate::fireworks;

#[cfg(feature = "google")]
pub use crate::gemini;

#[cfg(feature = "google")]
pub use crate::google;

#[cfg(feature = "groq")]
pub use crate::groq;

#[cfg(feature = "lmstudio")]
pub use crate::lmstudio;

#[cfg(feature = "minimax")]
pub use crate::minimax;

#[cfg(feature = "mistral")]
pub use crate::mistral;

#[cfg(feature = "moonshotai")]
pub use crate::moonshotai;

#[cfg(feature = "nvidia")]
pub use crate::nvidia;

#[cfg(feature = "ollama")]
pub use crate::ollama;

#[cfg(feature = "openai")]
pub use crate::openai;

#[cfg(feature = "openrouter")]
pub use crate::openrouter;

#[cfg(feature = "perplexity")]
pub use crate::perplexity;

#[cfg(feature = "siliconflow")]
pub use crate::siliconflow;

#[cfg(feature = "together")]
pub use crate::together;

#[cfg(feature = "google-vertex-gemini")]
pub use crate::vertex_gemini;

#[cfg(feature = "vllm")]
pub use crate::vllm;

#[cfg(feature = "volcengine")]
pub use crate::volcengine;

#[cfg(feature = "xai")]
pub use crate::xai;
