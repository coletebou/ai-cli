use std::process::Command;

#[test]
fn missing_chatgpt_login_skips_provider_even_with_an_api_key() {
    let dir = std::env::temp_dir().join(format!("ai-cli-subscription-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let config = dir.join("config.toml");
    std::fs::write(
        &config,
        r#"
[providers.openai]
auth_mode = "subscription"
api_key = "fixture-api-key"
base_url = "http://127.0.0.1:1/v1/"
"#,
    )
    .unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_ai"))
        .args(["-p", "openai", "Say OK."])
        .env("AI_CLI_CONFIG", config)
        .env("AI_CLI_LANGFUSE_ENABLED", "false")
        .env("AI_CLI_NO_STALE_CHECK", "1")
        .env("CODEX_HOME", &dir)
        .env("OPENAI_API_KEY", "fixture-env-key")
        .output();
    std::fs::remove_dir_all(dir).unwrap();
    let output = output.unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(!output.status.success());
    assert!(stderr.contains("No providers available."), "{stderr}");
    assert!(
        stderr.contains("no valid subscription login token"),
        "{stderr}"
    );
    assert!(stderr.contains("refresh your login"), "{stderr}");
    assert!(!stderr.contains("fixture-"), "{stderr}");
}
