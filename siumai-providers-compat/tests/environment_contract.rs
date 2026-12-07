#![cfg(feature = "all-compat")]

use std::env;
use std::process::Command;

use siumai_core::LanguageModel;
use siumai_providers_compat::{
    AlibabaProvider, AzureOpenAiProvider, AzureOpenAiProviderBuilder, CerebrasProvider,
    CohereProvider, DeepSeekProvider, DeepgramProvider, ElevenLabsProvider, FireworksProvider,
    GroqProvider, MinimaxProvider, MistralProvider, MoonshotProvider, OllamaProvider,
    OllamaProviderBuilder, OpenRouterProvider, OpenRouterProviderBuilder, PerplexityProvider,
    TogetherProvider, VolcengineProvider, XaiProvider,
};

fn assert_verified_tool_suppression() {
    macro_rules! assert_support {
        ($($provider:ident.$lookup:ident),+ $(,)?) => {
            $(
                let model = $provider::from_env().unwrap().$lookup("future-model").unwrap();
                assert!(model.supports_tool_suppression(), stringify!($provider));
            )+
        };
    }
    assert_support!(
        OllamaProvider.language_model,
        AzureOpenAiProvider.language_model,
        MistralProvider.language_model,
        TogetherProvider.language_model,
        FireworksProvider.language_model,
        CerebrasProvider.language_model,
        DeepSeekProvider.chat_completions,
        GroqProvider.chat_completions,
        XaiProvider.chat_completions,
        AlibabaProvider.chat_completions,
        MoonshotProvider.chat_completions,
        VolcengineProvider.chat_completions,
        MinimaxProvider.chat_completions,
    );
}

#[test]
fn environment_constructors_accept_configured_keys_and_reject_missing_keys() {
    const TEST_MODE: &str = "SIUMAI_COMPAT_ENV_CONTRACT";
    type ProviderCheck = (&'static str, fn() -> bool);
    let providers: &[ProviderCheck] = &[
        ("DASHSCOPE_API_KEY", || AlibabaProvider::from_env().is_ok()),
        ("AZURE_OPENAI_API_KEY", || {
            AzureOpenAiProvider::from_env().is_ok()
        }),
        ("CEREBRAS_API_KEY", || CerebrasProvider::from_env().is_ok()),
        ("COHERE_API_KEY", || CohereProvider::from_env().is_ok()),
        ("DEEPGRAM_API_KEY", || DeepgramProvider::from_env().is_ok()),
        ("DEEPSEEK_API_KEY", || DeepSeekProvider::from_env().is_ok()),
        ("ELEVENLABS_API_KEY", || {
            ElevenLabsProvider::from_env().is_ok()
        }),
        ("FIREWORKS_API_KEY", || {
            FireworksProvider::from_env().is_ok()
        }),
        ("GROQ_API_KEY", || GroqProvider::from_env().is_ok()),
        ("MINIMAX_API_KEY", || MinimaxProvider::from_env().is_ok()),
        ("MISTRAL_API_KEY", || MistralProvider::from_env().is_ok()),
        ("MOONSHOT_API_KEY", || MoonshotProvider::from_env().is_ok()),
        ("OPENROUTER_API_KEY", || {
            OpenRouterProvider::from_env().is_ok()
        }),
        ("PERPLEXITY_API_KEY", || {
            PerplexityProvider::from_env().is_ok()
        }),
        ("TOGETHER_API_KEY", || TogetherProvider::from_env().is_ok()),
        ("ARK_API_KEY", || VolcengineProvider::from_env().is_ok()),
        ("XAI_API_KEY", || XaiProvider::from_env().is_ok()),
    ];
    if let Ok(mode) = env::var(TEST_MODE) {
        for (key, can_build) in providers {
            assert_eq!(can_build(), mode == "configured", "{key}");
        }
        assert!(OllamaProvider::from_env().is_ok());
        if mode == "configured" {
            assert_verified_tool_suppression();
            use siumai_transport::{
                HttpTransportRoute, ProviderHttpTransportSettings, ProxyEndpoint,
            };

            let proxy = ProxyEndpoint::local_explicit("http://127.0.0.1:3128").unwrap();
            let trusted = ProviderHttpTransportSettings::default()
                .with_route(HttpTransportRoute::trusted_connect(proxy))
                .unwrap();
            for settings in [ProviderHttpTransportSettings::strict_direct(), trusted] {
                AzureOpenAiProviderBuilder::from_env()
                    .unwrap()
                    .with_http_transport_settings(settings.clone())
                    .build()
                    .unwrap();
                OpenRouterProviderBuilder::from_env()
                    .unwrap()
                    .with_http_transport_settings(settings.clone())
                    .build()
                    .unwrap();
                OllamaProviderBuilder::from_env()
                    .unwrap()
                    .with_base_url("https://relay.example.test/v1")
                    .with_http_transport_settings(settings)
                    .build()
                    .unwrap();
            }
        }
        return;
    }

    for (mode, fixture_key) in [
        ("missing", None),
        ("configured", Some("compat-environment-canary")),
    ] {
        let mut child = Command::new(env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "environment_constructors_accept_configured_keys_and_reject_missing_keys",
            ])
            .env(TEST_MODE, mode)
            .env("AZURE_OPENAI_ENDPOINT", "https://resource.openai.azure.com")
            .env(
                "DASHSCOPE_BASE_URL",
                "https://workspace.example/compatible-mode/v1",
            )
            .env_remove("DASHSCOPE_NATIVE_BASE_URL")
            .env_remove("OLLAMA_BASE_URL")
            .env_remove("OLLAMA_HOST")
            .env_remove("OLLAMA_API_KEY");
        for (key, _) in providers {
            if let Some(value) = fixture_key {
                child.env(key, value);
            } else {
                child.env_remove(key);
            }
        }
        let output = child.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
    }
}
