#![cfg(any(feature = "deepgram", feature = "elevenlabs"))]

use std::env;
use std::process::Command;

#[cfg(feature = "deepgram")]
use siumai_provider_audio::deepgram::DeepgramProvider;
#[cfg(feature = "elevenlabs")]
use siumai_provider_audio::elevenlabs::ElevenLabsProvider;

#[test]
fn audio_environment_constructors_accept_configured_keys_and_reject_missing_keys() {
    const TEST_MODE: &str = "SIUMAI_AUDIO_ENV_CONTRACT";
    type ProviderCheck = (&'static str, fn() -> bool);
    let providers: &[ProviderCheck] = &[
        #[cfg(feature = "deepgram")]
        ("DEEPGRAM_API_KEY", || DeepgramProvider::from_env().is_ok()),
        #[cfg(feature = "elevenlabs")]
        ("ELEVENLABS_API_KEY", || {
            ElevenLabsProvider::from_env().is_ok()
        }),
    ];
    if let Ok(mode) = env::var(TEST_MODE) {
        for (key, can_build) in providers {
            assert_eq!(can_build(), mode == "configured", "{key}");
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
                "audio_environment_constructors_accept_configured_keys_and_reject_missing_keys",
            ])
            .env(TEST_MODE, mode);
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
