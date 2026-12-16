//! siumai-provider-openai
//!
//! Rust-first configured OpenAI provider with complementary portable and
//! provider-owned surfaces.
//!
//! [`OpenAiProvider`] is configured once and creates lightweight model handles:
//!
//! - [`OpenAiProvider::language_model`] and [`OpenAiProvider::responses`] use
//!   Responses for the portable language contract;
//! - [`OpenAiProvider::chat_completions`] keeps the explicit Chat Completions
//!   protocol path;
//! - embedding, image generation, image editing, buffered speech, and final-result transcription use the
//!   corresponding portable model-family traits.
//!
//! Product-specific lifecycles remain owned by this crate. Use
//! [`OpenAiProvider::responses_resource`], [`OpenAiProvider::conversations`],
//! [`OpenAiProvider::files`], [`OpenAiProvider::batches`], and
//! [`OpenAiProvider::vector_stores`] directly.
//! Skills remain an experimental provider resource exposed through
//! [`experimental::skills::OpenAiSkillsProviderExt`]. Hosted/server tools are
//! provider-executed wire data and never become caller-owned portable tool
//! calls.
//!
//! ## OpenAI API controls
//!
//! The model constants and [`model_shutdown_advisory`] expose dated OpenAI catalog
//! information. Retired and newly introduced IDs remain constructible with
//! caller-supplied model strings. [Official shutdown schedule][shutdown]
//!
//! Use `provider.models().list().await?` or `provider.models().retrieve(id).await?`
//! through [`OpenAiProvider::models`] to query the configured endpoint explicitly.
//! [`siumai_core::RemoteModelCatalog`] applies a requested limit locally. Leave
//! the page size unset in [`siumai_core::list_all_models`] to collect the whole list.
//!
//! [`OpenAiResponsesOptions`] supports reasoning summaries, response includes,
//! a 12-hour minimum prompt-cache lifetime, and the access-controlled Ultrafast
//! tier. [`OpenAiChatCompletionsOptions::with_web_search`] sets hosted web search
//! for Chat Completions. Set `CallOptions::with_tools_disabled(true)` to omit
//! hosted and caller-defined tools from either language request. Tool suppression
//! returns an unsupported error for dedicated Chat search models and Responses
//! requests that restore server-side history via `conversation` or `previous_response_id`.
//! [Responses API][responses-api] · [Chat Completions API][chat-api]
//! [OpenAI web search guide][web-search]
//!
//! [`GPT_6_3_ASTRA`] accepts direct audio on Responses. Use inline audio bytes or a base64 data
//! URL as a media part. Attach [`OpenAiResponsesContentOptions`] for raw PCM format metadata,
//! scope-bound uploaded file IDs, and per-part cache TTL overrides. [Audio understanding][audio-input]
//! Use [`OpenAiVideoReference`] with [`OpenAiVideoReadTool`] for hosted or client video reads.
//! [`OpenAiResponsesInput`] carries ordered native continuation, including video results that
//! cannot fit the portable history budget. Persistent Reasoning is opt-in under
//! [`experimental::responses`]. [Video understanding][video-input]
//!
//! [`OpenAiImageOptions`] supports GIF frame settings and SVG author selection
//! for supported models and projects. [`OpenAiSpeechOptions::with_custom_voice`]
//! selects an existing voice resource. [`OpenAiTranscriptionOptions`] supports
//! chunking, known speakers, token logprobs, and keyword and language hints
//! according to the model. [Images API][images-api] · [Speech API][speech-api]
//! · [Transcriptions API][transcription-api]
//! [`OpenAiProvider::image_edit`] uploads image bytes and an optional transparent-is-editable
//! PNG mask. Configure the edit with [`OpenAiImageEditOptions`]. The mask applies to the first
//! image when a request includes multiple inputs. [Image Edits API][image-edits-api]
//!
//! [shutdown]: https://developers.openai.com/api/docs/deprecations
//! [responses-api]: https://developers.openai.com/api/reference/resources/responses/methods/create
//! [chat-api]: https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
//! [web-search]: https://developers.openai.com/api/docs/guides/tools-web-search#chat-completions
//! [audio-input]: https://developers.openai.com/api/docs/guides/audio-understanding
//! [video-input]: https://developers.openai.com/api/docs/guides/tools-video-understanding
//! [images-api]: https://developers.openai.com/api/reference/resources/images/methods/generate
//! [image-edits-api]: https://developers.openai.com/api/reference/resources/images/methods/edit
//! [speech-api]: https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create
//! [transcription-api]: https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create
//!
//! The optional `openai-realtime` and `openai-responses-websocket` features are
//! independent provider-native session surfaces. Realtime is not a Responses
//! transport alias, and Responses WebSocket is not a provider-neutral session
//! family.
#![deny(unsafe_code)]

/// Rust-first configured OpenAI runtime and explicit API-mode models.
pub mod configured;

pub use configured::*;

/// Typed prompt-cache controls shared by Chat Completions and Responses.
pub mod prompt_cache {
    pub use crate::configured::{
        OpenAiContentOptions, OpenAiPromptCacheMode, OpenAiPromptCacheOptions,
        OpenAiPromptCacheRetention, OpenAiPromptCacheTtl,
    };
}
