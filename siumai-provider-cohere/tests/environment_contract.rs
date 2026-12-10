use std::env;
use std::process::Command;

use siumai_provider_cohere::CohereProvider;

#[test]
fn cohere_environment_constructor_accepts_configured_key_and_rejects_missing_key() {
    const TEST_MODE: &str = "SIUMAI_COHERE_ENV_CONTRACT";
    const API_KEY: &str = "COHERE_API_KEY";
    if let Ok(mode) = env::var(TEST_MODE) {
        assert_eq!(CohereProvider::from_env().is_ok(), mode == "configured");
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
                "cohere_environment_constructor_accepts_configured_key_and_rejects_missing_key",
            ])
            .env(TEST_MODE, mode);
        if let Some(key) = fixture_key {
            child.env(API_KEY, key);
        } else {
            child.env_remove(API_KEY);
        }
        let output = child.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
    }
}
