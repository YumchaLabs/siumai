//! NVIDIA NIM Chat Completions preset.

bearer_preset!(
    /// NVIDIA NIM language provider.
    NvidiaProvider,
    NvidiaProviderBuilder,
    "nvidia",
    "https://integrate.api.nvidia.com/v1",
    "NVIDIA_API_KEY",
    true
);
