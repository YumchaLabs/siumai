use std::marker::PhantomData;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use siumai_core::{
    Error, MessageAnnotationTarget, ProviderAnnotationTarget, ProviderAnnotations,
    TypedProviderAnnotation,
};

use crate::BEDROCK_CONVERSE_API_MODE_ID;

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
