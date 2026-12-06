//! SiliconFlow Chat Completions preset.

bearer_preset!(
    /// SiliconFlow language provider.
    SiliconFlowProvider,
    SiliconFlowProviderBuilder,
    "siliconflow",
    "https://api.siliconflow.cn/v1",
    "SILICONFLOW_API_KEY",
    true
);
