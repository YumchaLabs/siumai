//! Dated ergonomic hints for Claude models exposed through Vertex AI.

/// Claude Opus 5.6 on Vertex AI, verified on 2026-12-24.
pub const CLAUDE_OPUS_5_6: &str = "claude-opus-5-6";
/// Claude Sonnet 5.6 on Vertex AI, verified on 2026-12-24.
pub const CLAUDE_SONNET_5_6: &str = "claude-sonnet-5-6";
/// Claude Fable 5.2 on Vertex AI, verified on 2026-12-10.
pub const CLAUDE_FABLE_5_2: &str = "claude-fable-5-2";
/// Claude Fable 5.1 on Vertex AI, verified on 2026-12-10.
pub const CLAUDE_FABLE_5_1: &str = "claude-fable-5-1";
/// Claude Opus 5.5 on Vertex AI, verified on 2026-12-10.
pub const CLAUDE_OPUS_5_5: &str = "claude-opus-5-5";
/// Claude Sonnet 5.5 on Vertex AI, verified on 2026-12-10.
pub const CLAUDE_SONNET_5_5: &str = "claude-sonnet-5-5";
/// Claude Haiku 5.5 on Vertex AI, verified on 2026-12-10.
pub const CLAUDE_HAIKU_5_5: &str = "claude-haiku-5-5";
/// Claude Mythos 5.2 on Vertex AI, verified on 2026-12-10.
pub const CLAUDE_MYTHOS_5_2: &str = "claude-mythos-5-2";
/// Claude Mythos 5.1 on Vertex AI, verified on 2026-12-10.
pub const CLAUDE_MYTHOS_5_1: &str = "claude-mythos-5-1";
/// Claude Mythos 5 on Vertex AI, verified on 2026-12-10.
pub const CLAUDE_MYTHOS_5: &str = "claude-mythos-5";

/// Claude Opus 5 on Vertex AI.
pub const CLAUDE_OPUS_5: &str = "claude-opus-5";
/// Claude Sonnet 5 on Vertex AI.
pub const CLAUDE_SONNET_5: &str = "claude-sonnet-5";
/// Claude Fable 5 on Vertex AI.
pub const CLAUDE_FABLE_5: &str = "claude-fable-5";
/// Pinned Claude Haiku 4.5 release on Vertex AI.
pub const CLAUDE_HAIKU_4_5_20251001: &str = "claude-haiku-4-5@20251001";
/// Claude Opus 4.8 on Vertex AI.
pub const CLAUDE_OPUS_4_8: &str = "claude-opus-4-8";
/// Claude Opus 4.7 on Vertex AI.
pub const CLAUDE_OPUS_4_7: &str = "claude-opus-4-7";
/// Claude Opus 4.6 on Vertex AI.
pub const CLAUDE_OPUS_4_6: &str = "claude-opus-4-6";
/// Claude Sonnet 4.6 on Vertex AI.
pub const CLAUDE_SONNET_4_6: &str = "claude-sonnet-4-6";
/// Claude Opus 4.5 on Vertex AI, deprecated on 2026-11-23 with shutdown scheduled for 2027-01-22.
pub const CLAUDE_OPUS_4_5_20251101: &str = "claude-opus-4-5@20251101";
/// Claude Sonnet 4.5 on Vertex AI, deprecated on 2026-09-29 and retired on 2026-11-30.
pub const CLAUDE_SONNET_4_5_20250929: &str = "claude-sonnet-4-5@20250929";

pub(crate) const CLAUDE_OPUS_4_1_20250805: &str = "claude-opus-4-1@20250805";
pub(crate) const CLAUDE_OPUS_4_20250514: &str = "claude-opus-4@20250514";
pub(crate) const CLAUDE_SONNET_4_20250514: &str = "claude-sonnet-4@20250514";

/// Current model hints verified from Google and Anthropic documentation on 2026-12-24.
///
/// The list is advisory. Callers may still select future or pinned model IDs.
pub const fn current_models() -> &'static [&'static str] {
    &[
        CLAUDE_OPUS_5_6,
        CLAUDE_SONNET_5_6,
        CLAUDE_OPUS_5_5,
        CLAUDE_SONNET_5_5,
        CLAUDE_FABLE_5_2,
        CLAUDE_HAIKU_5_5,
        CLAUDE_OPUS_5,
        CLAUDE_SONNET_5,
        CLAUDE_FABLE_5_1,
        CLAUDE_OPUS_4_8,
        CLAUDE_OPUS_4_7,
        CLAUDE_SONNET_4_6,
    ]
}

pub(crate) fn uses_strict_sampling(model: &str) -> bool {
    matches!(
        model,
        CLAUDE_OPUS_5_6
            | CLAUDE_SONNET_5_6
            | CLAUDE_OPUS_5_5
            | CLAUDE_OPUS_5
            | CLAUDE_SONNET_5_5
            | CLAUDE_SONNET_5
            | CLAUDE_HAIKU_5_5
            | CLAUDE_FABLE_5_2
            | CLAUDE_FABLE_5_1
            | CLAUDE_FABLE_5
            | CLAUDE_MYTHOS_5_2
            | CLAUDE_MYTHOS_5_1
            | CLAUDE_MYTHOS_5
            | CLAUDE_OPUS_4_8
            | CLAUDE_OPUS_4_7
    )
}
