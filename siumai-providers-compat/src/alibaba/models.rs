//! Dated Alibaba Model Studio language model identifiers.
//!
//! Callers may also use unlisted and future model IDs.

pub const MODEL_SOURCE: &str =
    "https://www.alibabacloud.com/help/en/model-studio/text-generation-model";
pub const MODEL_LIFECYCLE_SOURCE: &str =
    "https://www.alibabacloud.com/help/en/model-studio/model-depreciation";
pub const MODEL_VERIFIED_ON: &str = "2026-12-07";

pub const QWEN4_MAX: &str = "qwen4-max";
pub const QWEN4_35B_A3B: &str = "qwen4-35b-a3b";
pub const QWEN3_8_MAX: &str = "qwen3.8-max";
pub const QWEN3_8_FLASH: &str = "qwen3.8-flash";
pub const QWEN3_7_MAX: &str = "qwen3.7-max";
pub const QWEN3_7_PLUS: &str = "qwen3.7-plus";
pub const QWEN3_7_FLASH: &str = "qwen3.7-flash";
pub const QWEN3_6_PLUS: &str = "qwen3.6-plus";
pub const QWEN3_6_FLASH: &str = "qwen3.6-flash";
/// Retired October 10, 2026.
pub const QWEN3_MAX: &str = "qwen3-max";
/// Scheduled for retirement March 1, 2027.
pub const QWEN_PLUS: &str = "qwen-plus";
/// Scheduled for retirement March 1, 2027.
pub const QWEN_FLASH: &str = "qwen-flash";
/// Scheduled for retirement March 1, 2027.
pub const QWEN_MAX: &str = "qwen-max";

pub const CURRENT_LANGUAGE: &[&str] = &[
    QWEN4_MAX,
    QWEN4_35B_A3B,
    QWEN3_8_MAX,
    QWEN3_8_FLASH,
    QWEN3_7_MAX,
    QWEN3_7_PLUS,
    QWEN3_7_FLASH,
    QWEN3_6_PLUS,
    QWEN3_6_FLASH,
];
