//! Advisory Gemini model IDs. The [Gemini API catalog] was checked on 2026-12-21.
//!
//! [Gemini API catalog]: https://ai.google.dev/gemini-api/docs/models

pub const GEMINI_3_8_FLASH: &str = "gemini-3.8-flash";
/// Deprecated. Effective 2026-12-15, Gemini API requests from existing projects route to Carbon.
pub const GEMINI_4_ARGON: &str = "gemini-4-argon";
pub const GEMINI_4_CARBON: &str = "gemini-4-carbon";
pub const GEMINI_4_HYDROGEN: &str = "gemini-4-hydrogen";
pub const GEMINI_4_NEON: &str = "gemini-4-neon";
/// Active high-efficiency Gemini model supporting all five thinking levels
/// (`minimal`, `low`, `medium`, `high`, `xhigh`) and automatic video processing.
pub const GEMINI_HELIUM: &str = "gemini-helium";
pub const GEMINI_NANO_BANANA_3: &str = "gemini-nano-banana-3";
pub const GEMINI_NANO_BANANA_2_1: &str = "gemini-nano-banana-2.1";

/// Gemini API requests to this ID route to Gemini 3.8 Flash.
pub const GEMINI_3_7_FLASH: &str = "gemini-3.7-flash";
pub const GEMINI_3_6_FLASH: &str = "gemini-3.6-flash";
/// Gemini API requests to this ID route to Gemini 3.6 Flash.
pub const GEMINI_3_5_FLASH: &str = "gemini-3.5-flash";
/// Current cost-efficient Gemini 3.5 Flash Lite model hint.
pub const GEMINI_3_5_FLASH_LITE: &str = "gemini-3.5-flash-lite";

/// Nano Banana 2, superseded by Nano Banana 3.
pub const GEMINI_3_1_FLASH_IMAGE: &str = "gemini-3.1-flash-image";
/// Cost-efficient Nano Banana 2 model.
pub const GEMINI_3_1_FLASH_LITE_IMAGE: &str = "gemini-3.1-flash-lite-image";
/// High-fidelity Nano Banana Pro model.
pub const GEMINI_3_PRO_IMAGE: &str = "gemini-3-pro-image";

pub const GEMINI_3_1_FLASH_IMAGE_PREVIEW: &str = "gemini-3.1-flash-image-preview";
pub const GEMINI_3_PRO_IMAGE_PREVIEW: &str = "gemini-3-pro-image-preview";
pub const GEMINI_2_5_FLASH_IMAGE: &str = "gemini-2.5-flash-image";
pub const GEMINI_3_1_PRO_PREVIEW: &str = "gemini-3.1-pro-preview";
pub const GEMINI_3_1_FLASH_LITE_PREVIEW: &str = "gemini-3.1-flash-lite-preview";
pub const GEMINI_3_1_FLASH_LITE: &str = "gemini-3.1-flash-lite";
pub const GEMINI_3_FLASH_PREVIEW: &str = "gemini-3-flash-preview";
pub const GEMINI_2_5_PRO: &str = "gemini-2.5-pro";
pub const GEMINI_2_5_FLASH: &str = "gemini-2.5-flash";
pub const GEMINI_2_5_FLASH_LITE: &str = "gemini-2.5-flash-lite";
pub const GEMINI_3_PRO_PREVIEW: &str = "gemini-3-pro-preview";
pub const GEMINI_2_0_FLASH: &str = "gemini-2.0-flash";
pub const GEMINI_EMBEDDING_2_PREVIEW: &str = "gemini-embedding-2-preview";

/// Current image-model hints verified from Google documentation on 2026-12-10.
///
/// The list is advisory. Future model IDs remain valid input.
pub const fn current_image_models() -> [&'static str; 4] {
    [
        GEMINI_NANO_BANANA_3,
        GEMINI_NANO_BANANA_2_1,
        GEMINI_3_1_FLASH_LITE_IMAGE,
        GEMINI_3_PRO_IMAGE,
    ]
}

/// Current Gemini 4 Interactions hints verified from Google documentation on 2026-12-21.
///
/// The list is advisory and retains its fixed 0.12.x array length; see [`GEMINI_HELIUM`]
/// for the December 2026 high-efficiency addition. Future model IDs remain valid input.
pub const fn current_interactions_models() -> [&'static str; 3] {
    [GEMINI_4_NEON, GEMINI_4_HYDROGEN, GEMINI_4_CARBON]
}
