//! Native OpenAI Responses protocol codec.
//!
//! This module deliberately does not reuse the Chat Completions converter.
//! Responses output items are retained as native opaque history alongside their
//! portable projection so stateless reasoning and programmatic tool calling can
//! be replayed without identity loss.

mod content;
mod inbound;
mod media;
mod outbound;
mod replay;
mod request;
mod response;
mod sse;
mod stream;
mod video;
mod video_audio;
mod wire;

pub use crate::inbound::{AssistantRefusal, FunctionToolStrict, MAX_INBOUND_REQUEST_BYTES};
pub use content::{
    ResponsesAudioFormat, ResponsesCacheBreakpoint, ResponsesContentAnnotationResolver,
    ResponsesContentNodeOptions, ResponsesFileReference, ResponsesMediaIntent,
    ResponsesMessagePhase, ResponsesVideoReference,
};
pub use inbound::{DecodedResponsesRequest, decode_responses_request};
pub use media::ResponsesMediaDialect;
pub use outbound::encode_responses_response;
pub use sse::ResponsesSseEncoder;

pub use replay::{
    MAX_NATIVE_RESPONSES_INPUT_BYTES, MAX_NATIVE_RESPONSES_ITEM_BYTES, validate_native_output,
};
#[doc(hidden)]
pub use request::validate_tools_disabled_input;
pub use request::{
    FunctionToolCaller, FunctionToolEncodingOptions, RequestEncodingOptions, SystemMessageMode,
    TEXT_VERBOSITY_OPTION, encode_request, encode_request_with_content_resolver,
    encode_request_with_options, encode_request_with_options_and_resolver,
    is_protected_option_field,
};
#[doc(hidden)]
pub use request::{
    ResponsesContinuationItem, ResponsesInputInsertion, ResponsesNativeInput,
    encode_request_with_native_input,
};
pub use response::{DecodedResponse, decode_response, decode_response_resource};
pub use stream::{
    DecodedResponsesStreamFrame, ResponsesReplayStatus, ResponsesStreamDecoder,
    ResponsesStreamEvent, ResponsesStreamEventKind, ResponsesWireDialect,
};
pub use video::{
    ResponsesClientVideoOutput, ResponsesVideoAudio, ResponsesVideoCrop, ResponsesVideoExecution,
    ResponsesVideoFrame, ResponsesVideoFrameOptions, ResponsesVideoFrameSize, ResponsesVideoId,
    ResponsesVideoItem, ResponsesVideoMedia, ResponsesVideoMetadata, ResponsesVideoMetadataCall,
    ResponsesVideoMetadataCallOutput, ResponsesVideoModality, ResponsesVideoReadCall,
    ResponsesVideoReadCallOutput, ResponsesVideoResult, VideoItemWire,
};
pub use wire::{
    AnnotationWire, CustomToolCallItemWire, FunctionCallItemWire, IncompleteDetailsWire,
    InputTokenDetailsWire, ItemStatus, MessageItemWire, OutputContentPart, OutputItem,
    OutputRefusalWire, OutputTextWire, OutputTokenDetailsWire, ProgramItemWire,
    ProgramOutputItemWire, ProviderToolItemWire, ReasoningItemWire, ReasoningTextWire,
    ResponseErrorWire, ResponseReasoningConfigWire, ResponseStatus, ResponseUsageWire,
    ResponseWire, StreamEventWire, ToolCallerWire, UnknownContentPartWire, UnknownOutputItemWire,
};

/// Stable provenance marker for same-protocol history replay.
pub const OPENAI_RESPONSES_PROTOCOL: &str = "openai.responses";

/// Stable API-mode identity for the Responses operation.
pub const API_MODE_ID: &str = "responses";

/// Relative OpenAI transport target for Responses generation.
pub const RESPONSES_TARGET: &str = "responses";

/// Opaque item kind used for full native output item envelopes.
pub const OPENAI_RESPONSES_OPAQUE_KIND: &str = "response.output_item";

#[cfg(test)]
mod tests;
