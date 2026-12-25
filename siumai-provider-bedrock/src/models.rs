//! Bedrock model identifiers from AWS model cards and Rerank documentation.
//! The Claude and image lifecycle advisories are dated 2026-12-10.
//!
//! These identifiers are advisory. Availability and inference profile selection
//! belong to the caller. For model cards, see AWS's [model documentation].
//!
//! [model documentation]: https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html

/// [Claude Opus 5.6](https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html) model ID, verified on 2026-12-24.
pub const CLAUDE_OPUS_5_6: &str = "anthropic.claude-opus-5-6";
/// [Claude Sonnet 5.6](https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html) model ID, verified on 2026-12-24.
pub const CLAUDE_SONNET_5_6: &str = "anthropic.claude-sonnet-5-6";
pub const CLAUDE_SONNET_5_5: &str = "anthropic.claude-sonnet-5-5";
pub const CLAUDE_OPUS_5_5: &str = "anthropic.claude-opus-5-5";
pub const CLAUDE_HAIKU_5_5: &str = "anthropic.claude-haiku-5-5";
pub const CLAUDE_FABLE_5_2: &str = "anthropic.claude-fable-5-2";
pub const CLAUDE_MYTHOS_5_2: &str = "anthropic.claude-mythos-5-2";
pub const CLAUDE_OPUS_5: &str = "anthropic.claude-opus-5";
pub const CLAUDE_SONNET_5: &str = "anthropic.claude-sonnet-5";
pub const CLAUDE_SONNET_4_6: &str = "anthropic.claude-sonnet-4-6";
pub const CLAUDE_OPUS_4_6: &str = "anthropic.claude-opus-4-6-v1";
pub const CLAUDE_OPUS_4_7: &str = "anthropic.claude-opus-4-7";
pub const CLAUDE_OPUS_4_8: &str = "anthropic.claude-opus-4-8";
pub const CLAUDE_HAIKU_4_5: &str = "anthropic.claude-haiku-4-5-20251001-v1:0";
pub const AMAZON_NOVA_PRO: &str = "amazon.nova-pro-v1:0";
pub const AMAZON_NOVA_LITE: &str = "amazon.nova-lite-v1:0";
pub const AMAZON_NOVA_MICRO: &str = "amazon.nova-micro-v1:0";
pub const AMAZON_NOVA_2_LITE: &str = "amazon.nova-2-lite-v1:0";
pub const AMAZON_TITAN_EMBED_TEXT_V1: &str = "amazon.titan-embed-text-v1";
pub const AMAZON_TITAN_EMBED_TEXT_V2: &str = "amazon.titan-embed-text-v2:0";
pub const COHERE_EMBED_ENGLISH_V3: &str = "cohere.embed-english-v3";
pub const COHERE_EMBED_MULTILINGUAL_V3: &str = "cohere.embed-multilingual-v3";
pub const COHERE_EMBED_V4: &str = "cohere.embed-v4:0";
pub const AMAZON_RERANK_1_0: &str = "amazon.rerank-v1:0";
pub const COHERE_RERANK_3_5: &str = "cohere.rerank-v3-5:0";
/// Historical Nova Canvas model ID. AWS retired it on 2026-09-30.
pub const AMAZON_NOVA_CANVAS: &str = "amazon.nova-canvas-v1:0";
/// Historical Titan Image Generator G1 v2 model ID. AWS ended its lifecycle on 2026-06-30.
pub const AMAZON_TITAN_IMAGE_GENERATOR_V2: &str = "amazon.titan-image-generator-v2:0";

use crate::BedrockModelFamily;

pub(crate) fn matches_model_prefix(model: &str, base: &str) -> bool {
    model == base
        || model
            .strip_prefix(base)
            .is_some_and(|rest| rest.starts_with('-') || rest.starts_with(':'))
}

pub(crate) fn is_claude_model(model: &str, family: Option<BedrockModelFamily>) -> bool {
    family == Some(BedrockModelFamily::Anthropic) || model.starts_with("anthropic.claude-")
}

pub(crate) fn is_nova_v1_understanding(model: &str) -> bool {
    matches!(
        model,
        AMAZON_NOVA_LITE | AMAZON_NOVA_MICRO | AMAZON_NOVA_PRO | "amazon.nova-premier-v1:0"
    )
}

pub(crate) fn is_known_non_anthropic(model: &str) -> bool {
    matches!(
        model,
        AMAZON_NOVA_PRO
            | AMAZON_NOVA_LITE
            | AMAZON_NOVA_MICRO
            | AMAZON_NOVA_2_LITE
            | "amazon.nova-premier-v1:0"
            | AMAZON_TITAN_EMBED_TEXT_V1
            | AMAZON_TITAN_EMBED_TEXT_V2
            | COHERE_EMBED_ENGLISH_V3
            | COHERE_EMBED_MULTILINGUAL_V3
            | COHERE_EMBED_V4
            | AMAZON_RERANK_1_0
            | COHERE_RERANK_3_5
            | AMAZON_NOVA_CANVAS
            | AMAZON_TITAN_IMAGE_GENERATOR_V2
    )
}

pub(crate) fn supports_strict_tools(model: &str, family: Option<BedrockModelFamily>) -> bool {
    if family == Some(BedrockModelFamily::AmazonNova) || is_known_non_anthropic(model) {
        return false;
    }
    if [
        CLAUDE_OPUS_4_7,
        CLAUDE_OPUS_4_8,
        CLAUDE_FABLE_5_2,
        CLAUDE_MYTHOS_5_2,
        "anthropic.claude-fable-5",
        "anthropic.claude-fable-5-1",
        "anthropic.claude-mythos-5",
        "anthropic.claude-mythos-5-1",
    ]
    .into_iter()
    .any(|known| matches_model_prefix(model, known))
    {
        return false;
    }
    true
}

/// Identify the model portion of a documented model ARN or inference profile.
pub(crate) fn base_model(id: &str) -> &str {
    let id = if id.starts_with("arn:") {
        id.split_once('/').map_or(id, |(_, resource)| resource)
    } else {
        id
    };
    id.split_once('.')
        .filter(|(prefix, _)| {
            matches!(
                *prefix,
                "us" | "eu" | "apac" | "global" | "au" | "jp" | "in" | "us-gov" | "ca"
            )
        })
        .map_or(id, |(_, model)| model)
}
