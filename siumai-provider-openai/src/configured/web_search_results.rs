use serde::Deserialize;
use siumai_core::{ContentPart, LanguageResponse};
use siumai_protocol_openai::responses::{OPENAI_RESPONSES_OPAQUE_KIND, OPENAI_RESPONSES_PROTOCOL};

/// A borrowed [web search result](https://developers.openai.com/api/docs/guides/tools-web-search)
/// from Responses (2026-12-24). URLs and captions are untrusted provider data.
#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(tag = "type")]
#[non_exhaustive]
pub enum OpenAiWebSearchResult<'a> {
    #[serde(rename = "image_result")]
    #[non_exhaustive]
    Image {
        image_url: &'a str,
        source_website_url: &'a str,
        thumbnail_url: Option<&'a str>,
        caption: Option<&'a str>,
        image_width: Option<u64>,
        image_height: Option<u64>,
        thumbnail_width: Option<u64>,
        thumbnail_height: Option<u64>,
    },
    #[serde(rename = "text_result")]
    #[non_exhaustive]
    Text {
        #[serde(borrow)]
        url: Option<&'a str>,
        title: Option<&'a str>,
        snippet: Option<&'a str>,
    },
}

impl std::fmt::Debug for OpenAiWebSearchResult<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(match self {
            Self::Image { .. } => "Image",
            Self::Text { .. } => "Text",
        })
        .finish_non_exhaustive()
    }
}

/// Inspect retained Responses items without modifying their replay representation.
pub trait OpenAiWebSearchResponseExt {
    /// Iterate recognized valid results in call and result order. Unknown or malformed
    /// entries remain available on the original opaque items.
    fn openai_web_search_results(&self) -> impl Iterator<Item = OpenAiWebSearchResult<'_>>;
}

impl OpenAiWebSearchResponseExt for LanguageResponse {
    fn openai_web_search_results(&self) -> impl Iterator<Item = OpenAiWebSearchResult<'_>> {
        self.content()
            .iter()
            .filter_map(|part| {
                let ContentPart::ProviderOpaque(item) = part else {
                    return None;
                };
                if item.kind() != OPENAI_RESPONSES_OPAQUE_KIND
                    || item.provenance().protocol().as_str() != OPENAI_RESPONSES_PROTOCOL
                    || item.data()["type"] != "web_search_call"
                {
                    return None;
                }
                item.data()["results"].as_array()
            })
            .flatten()
            .filter_map(|value| OpenAiWebSearchResult::deserialize(value).ok())
    }
}
