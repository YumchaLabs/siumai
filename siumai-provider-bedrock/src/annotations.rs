use std::marker::PhantomData;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use siumai_core::{
    Error, MessageAnnotationTarget, ProviderAnnotationError, ProviderAnnotationTarget,
    ProviderAnnotations, TypedProviderAnnotation,
};

use crate::models::{
    AMAZON_NOVA_2_LITE, AMAZON_NOVA_LITE, AMAZON_NOVA_MICRO, AMAZON_NOVA_PRO, CLAUDE_HAIKU_4_5,
    CLAUDE_HAIKU_5_5, CLAUDE_OPUS_4_6, CLAUDE_OPUS_4_8, CLAUDE_OPUS_5_5, CLAUDE_OPUS_5_6,
    CLAUDE_SONNET_4_6, CLAUDE_SONNET_5_5, CLAUDE_SONNET_5_6, matches_model_prefix,
};
use crate::{BEDROCK_CONVERSE_API_MODE_ID, BedrockModelFamily};

/// Optional S3 source metadata attached to a media part whose data is an `s3://` URI.
///
/// Use [`Self::with_bucket_owner`] to send `s3Location.bucketOwner` for cross-account S3 access.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BedrockS3SourceAnnotation {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bucket_owner: Option<String>,
}

impl BedrockS3SourceAnnotation {
    pub const fn new() -> Self {
        Self { bucket_owner: None }
    }

    pub fn with_bucket_owner(mut self, bucket_owner: impl Into<String>) -> Self {
        self.bucket_owner = Some(bucket_owner.into());
        self
    }

    pub fn bucket_owner(&self) -> Option<&str> {
        self.bucket_owner.as_deref()
    }
}

impl TypedProviderAnnotation for BedrockS3SourceAnnotation {
    type Target = siumai_core::ContentAnnotationTarget;
    const NAMESPACE: &'static str = "bedrock-s3-source";
    const API_MODE: Option<&'static str> = Some(BEDROCK_CONVERSE_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderAnnotationError> {
        if let Some(owner) = &self.bucket_owner
            && (owner.len() != 12 || !owner.bytes().all(|byte| byte.is_ascii_digit()))
        {
            return Err(ProviderAnnotationError::Rejected {
                path: "bucket_owner".to_owned(),
                reason: "AWS S3 bucket_owner must be a 12-digit AWS account ID".to_owned(),
            });
        }
        Ok(())
    }
}

/// Enable [document citations](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_DocumentBlock.html)
/// on a user document part. Plain text must be UTF-8 and is sent as source.text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct BedrockDocumentCitations {}

impl BedrockDocumentCitations {
    pub const fn enabled() -> Self {
        Self {}
    }
}

impl TypedProviderAnnotation for BedrockDocumentCitations {
    type Target = siumai_core::ContentAnnotationTarget;
    const NAMESPACE: &'static str = "bedrock-document-citations";
    const API_MODE: Option<&'static str> = Some(BEDROCK_CONVERSE_API_MODE_ID);
}

/// Lifetime requested for a prompt cache checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BedrockCacheTtl {
    #[serde(rename = "5m")]
    FiveMinutes,
    #[serde(rename = "1h")]
    OneHour,
}

/// Append a cache checkpoint after an annotated message, content block, or tool.
///
/// ```
/// use siumai_core::{Message, MessagePart};
/// use siumai_provider_bedrock::{BedrockCachePoint, BedrockCacheTtl};
///
/// let message = Message::system("Reference material")
///     .with_provider_annotation(&BedrockCachePoint::default())?;
/// let part = MessagePart::text("Context")
///     .with_provider_annotation(&BedrockCachePoint::default().with_ttl(BedrockCacheTtl::OneHour))?;
/// # Ok::<(), siumai_core::ProviderAnnotationError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound = "")]
pub struct BedrockCachePoint<Target = MessageAnnotationTarget> {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ttl: Option<BedrockCacheTtl>,
    #[serde(skip)]
    target: PhantomData<Target>,
}

impl<Target: ProviderAnnotationTarget> Default for BedrockCachePoint<Target> {
    fn default() -> Self {
        Self {
            ttl: None,
            target: PhantomData,
        }
    }
}

impl<Target: ProviderAnnotationTarget> BedrockCachePoint<Target> {
    pub const fn with_ttl(mut self, ttl: BedrockCacheTtl) -> Self {
        self.ttl = Some(ttl);
        self
    }

    pub const fn ttl(&self) -> Option<BedrockCacheTtl> {
        self.ttl
    }
}

impl<Target: ProviderAnnotationTarget> TypedProviderAnnotation for BedrockCachePoint<Target> {
    type Target = Target;
    const NAMESPACE: &'static str = "bedrock";
    const API_MODE: Option<&'static str> = Some(BEDROCK_CONVERSE_API_MODE_ID);
}

pub(crate) fn cache_point<Target: ProviderAnnotationTarget>(
    annotations: &ProviderAnnotations<Target>,
) -> Result<Option<Value>, Error> {
    let point = annotations
        .decode::<BedrockCachePoint<Target>>()
        .map_err(|source| {
            Error::invalid_input("invalid Bedrock cache point").with_source(source)
        })?;
    Ok(point.map(|point| match point.ttl {
        Some(ttl) => json!({"cachePoint": {"type": "default", "ttl": ttl}}),
        None => json!({"cachePoint": {"type": "default"}}),
    }))
}

pub(crate) fn validate_cache_points(
    model: &str,
    family: Option<BedrockModelFamily>,
    body: &Map<String, Value>,
    additional: &Map<String, Value>,
) -> Result<(), Error> {
    let nova = family == Some(BedrockModelFamily::AmazonNova)
        || matches!(
            model,
            AMAZON_NOVA_2_LITE | AMAZON_NOVA_LITE | AMAZON_NOVA_MICRO | AMAZON_NOVA_PRO
        );
    let claude = family == Some(BedrockModelFamily::Anthropic)
        || [
            CLAUDE_HAIKU_4_5,
            CLAUDE_HAIKU_5_5,
            CLAUDE_OPUS_4_6,
            CLAUDE_OPUS_4_8,
            CLAUDE_OPUS_5_5,
            CLAUDE_OPUS_5_6,
            CLAUDE_SONNET_4_6,
            CLAUDE_SONNET_5_5,
            CLAUDE_SONNET_5_6,
            "anthropic.claude-opus-4-7",
            "anthropic.claude-sonnet-5",
            "anthropic.claude-opus-5",
            "anthropic.claude-opus-4-5-20251101-v1:0",
            "anthropic.claude-fable-5",
            "anthropic.claude-fable-5-1",
            "anthropic.claude-fable-5-2",
            "anthropic.claude-mythos-5",
            "anthropic.claude-mythos-5-1",
            "anthropic.claude-mythos-5-2",
        ]
        .into_iter()
        .any(|known| matches_model_prefix(model, known));
    let claude_ttl_order =
        family == Some(BedrockModelFamily::Anthropic) || model.starts_with("anthropic.claude-");
    let tools = body
        .get("toolConfig")
        .and_then(|config| config.get("tools")?.as_array());
    let system = body.get("system").and_then(Value::as_array);
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten();
    let sections = tools
        .map(|blocks| (true, blocks))
        .into_iter()
        .chain(system.map(|blocks| (false, blocks)))
        .chain(messages.filter_map(|message| Some((false, message.get("content")?.as_array()?))));

    let mut count = 0;
    let mut has_short_ttl = false;
    for (in_tools, blocks) in sections {
        let mut previous_is_checkpoint = false;
        for block in blocks {
            let Some(point) = block.get("cachePoint") else {
                previous_is_checkpoint = false;
                continue;
            };
            if previous_is_checkpoint {
                return Err(Error::invalid_input(
                    "Bedrock cache points require distinct content boundaries",
                ));
            }
            previous_is_checkpoint = true;
            count += 1;
            let ttl = point.get("ttl").and_then(Value::as_str);
            if nova && (in_tools || ttl.is_some()) {
                return Err(Error::unsupported(
                    "Bedrock Nova cache points require system or message placement and an implicit TTL",
                ));
            }
            if claude_ttl_order && ttl == Some("1h") && has_short_ttl {
                return Err(Error::invalid_input(
                    "Bedrock Claude 1h cache points must precede 5m cache points",
                ));
            }
            has_short_ttl |= ttl != Some("1h");
        }
    }
    let automatic = claude
        && additional.get("cache_control").is_some_and(|control| {
            control.get("type").and_then(Value::as_str) == Some("ephemeral")
        });
    if (nova || claude) && count + usize::from(automatic) > 4 {
        return Err(Error::invalid_input(
            "this Bedrock model accepts at most four prompt cache checkpoints",
        ));
    }
    Ok(())
}
