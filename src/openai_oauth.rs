//! Read-only access to the ChatGPT login saved by Codex CLI.

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use genai::adapter::AdapterKind;
use genai::chat::{
    ChatOptions, ChatRequest, ChatRole, ChatStreamEvent, ReasoningEffort, StopReason, Verbosity,
};
use genai::resolver::{AuthData, Endpoint};
use genai::{ModelIden, ServiceTarget};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const ENDPOINT: &str = "https://chatgpt.com/backend-api/codex/";
const RESPONSES_URL: &str = "https://chatgpt.com/backend-api/codex/responses";
pub const LOGIN_HINT: &str = "run Codex CLI to sign in with ChatGPT or refresh your login";

#[derive(Deserialize)]
struct AuthFile {
    auth_mode: Option<String>,
    tokens: Tokens,
}

#[derive(Deserialize)]
struct Tokens {
    access_token: String,
    account_id: Option<String>,
}

#[derive(Deserialize)]
struct AccessClaims {
    exp: u64,
    #[serde(rename = "https://api.openai.com/auth")]
    auth: Option<AccountClaim>,
}

#[derive(Deserialize)]
struct AccountClaim {
    chatgpt_account_id: Option<String>,
}

pub struct Credentials {
    token: String,
    account_id: String,
}

impl Credentials {
    pub fn load() -> Option<Self> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs();
        Self::from_file(&auth_path()?, now)
    }

    fn from_file(file: &Path, now: u64) -> Option<Self> {
        Self::parse(&std::fs::read(file).ok()?, now)
    }

    fn parse(data: &[u8], now: u64) -> Option<Self> {
        let AuthFile { auth_mode, tokens } = serde_json::from_slice(data).ok()?;
        // Older Codex files can omit auth_mode even when they contain a login.
        if auth_mode.as_deref().is_some_and(|mode| mode != "chatgpt") {
            return None;
        }
        let mut parts = tokens.access_token.split('.');
        let (header, payload, signature) = (parts.next()?, parts.next()?, parts.next()?);
        if parts.next().is_some() || ![header, payload, signature].into_iter().all(header_safe) {
            return None;
        }
        let claims: AccessClaims =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(payload).ok()?).ok()?;
        // This is a local expiry check. The ChatGPT service validates the token.
        if claims.exp <= now {
            return None;
        }
        let account_id = tokens
            .account_id
            .filter(|value| !value.is_empty())
            .or_else(|| claims.auth?.chatgpt_account_id)
            .filter(|value| header_safe(value))?;
        Some(Self {
            token: tokens.access_token,
            account_id,
        })
    }

    pub fn target(&self, model: &str) -> ServiceTarget {
        ServiceTarget {
            model: ModelIden::new(AdapterKind::OpenAIResp, model),
            endpoint: Endpoint::from_static(ENDPOINT),
            auth: AuthData::RequestOverride {
                url: RESPONSES_URL.into(),
                headers: [
                    ("Authorization", format!("Bearer {}", self.token)),
                    ("ChatGPT-Account-ID", self.account_id.clone()),
                    ("Accept", "text/event-stream".into()),
                    (
                        "User-Agent",
                        concat!("ai-cli/", env!("CARGO_PKG_VERSION")).into(),
                    ),
                ]
                .into(),
            },
        }
    }

    pub fn check_event(
        &self,
        event: genai::Result<ChatStreamEvent>,
    ) -> genai::Result<ChatStreamEvent> {
        match event {
            Ok(ChatStreamEvent::End(end)) => {
                // genai also emits End on EOF and response.incomplete.
                // An unfinished turn can contain partial tool arguments.
                if end.captured_response_id.is_none()
                    || !matches!(
                        end.captured_stop_reason,
                        Some(StopReason::Completed(_) | StopReason::ToolCall(_))
                    )
                {
                    return Err(genai::Error::Internal(
                        "ChatGPT subscription stream ended before completion".into(),
                    ));
                }
                Ok(ChatStreamEvent::End(end))
            }
            Err(error) => Err(self.redact_error(&error)),
            other => other,
        }
    }

    pub fn redact_error(&self, error: &genai::Error) -> genai::Error {
        genai::Error::Internal(
            error
                .to_string()
                .replace(&self.token, "[redacted]")
                .replace(&self.account_id, "[redacted]"),
        )
    }
}

fn header_safe(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

fn auth_path() -> Option<PathBuf> {
    let codex_dir = std::env::var_os("CODEX_HOME")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|home| home.join(".codex")))?;
    Some(codex_dir.join("auth.json"))
}

pub fn is_available() -> bool {
    Credentials::load().is_some()
}

pub fn prepare_request(
    request: &mut ChatRequest,
    options: Option<&ChatOptions>,
) -> anyhow::Result<ChatOptions> {
    let mut options = options.cloned().unwrap_or_default();
    if matches!(options.reasoning_effort, Some(ReasoningEffort::Budget(_))) {
        anyhow::bail!("ChatGPT subscription models use named reasoning levels. Use none, low, medium, high, xhigh, or max.");
    }

    // The ChatGPT endpoint takes system instructions separately from input.
    let mut instructions = Vec::new();
    request.messages.retain(|message| {
        if message.role != ChatRole::System {
            return true;
        }
        if let Some(text) = message
            .content
            .joined_texts()
            .filter(|text| !text.is_empty())
        {
            instructions.push(text);
        }
        false
    });
    request.system = Some(if instructions.is_empty() {
        "You are a helpful assistant.".into()
    } else {
        instructions.join("\n\n")
    });
    options = options
        .with_capture_reasoning_content(true)
        .with_verbosity(Verbosity::Low);
    Ok(options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use genai::chat::ChatMessage;
    use serde_json::json;

    fn fixture(auth_mode: Option<&str>, exp: u64, account_id: Option<&str>) -> Vec<u8> {
        let claims = json!({
            "exp": exp,
            "https://api.openai.com/auth": { "chatgpt_account_id": "fixture-claim" }
        });
        let payload = URL_SAFE_NO_PAD.encode(claims.to_string());
        serde_json::to_vec(&json!({
            "auth_mode": auth_mode,
            "tokens": { "access_token": format!("fixture.{payload}.signature"), "account_id": account_id }
        })).unwrap()
    }

    #[test]
    fn reads_current_and_legacy_logins() {
        let data = fixture(Some("chatgpt"), 101, Some("fixture-file"));
        let credentials = Credentials::parse(&data, 100).unwrap();
        assert_eq!(credentials.account_id, "fixture-file");
        let legacy = Credentials::parse(&fixture(None, 101, None), 100).unwrap();
        assert_eq!(legacy.account_id, "fixture-claim");
    }

    #[test]
    fn rejects_expired_malformed_and_api_key_logins() {
        assert!(Credentials::parse(&fixture(Some("chatgpt"), 100, None), 100).is_none());
        assert!(Credentials::parse(&fixture(Some("apikey"), 101, None), 100).is_none());
        assert!(Credentials::parse(&fixture(None, 101, Some("bad\nheader")), 100).is_none());
        assert!(Credentials::parse(b"{\"tokens\":{\"access_token\":\"invalid\"}}", 100).is_none());
        assert!(Credentials::parse(b"{\"OPENAI_API_KEY\":\"fixture\"}", 100).is_none());
    }

    #[test]
    fn targets_chatgpt_and_redacts_credentials_from_errors() {
        let credentials = Credentials::parse(&fixture(None, 101, None), 100).unwrap();
        let target = credentials.target("gpt-5.5");
        assert_eq!(target.model.adapter_kind, AdapterKind::OpenAIResp);
        assert_eq!(target.endpoint.base_url(), ENDPOINT);
        let AuthData::RequestOverride { url, headers } = target.auth else {
            panic!("expected a request override");
        };
        assert_eq!(url, RESPONSES_URL);
        assert!(headers.iter().any(|(name, _)| name == "ChatGPT-Account-ID"));
        let error =
            genai::Error::Internal(format!("{} {}", credentials.token, credentials.account_id));
        let message = credentials.redact_error(&error).to_string();
        assert!(!message.contains(&credentials.token));
        assert!(!message.contains(&credentials.account_id));
    }

    #[test]
    fn moves_system_messages_into_instructions_and_rejects_numeric_reasoning() {
        let mut request = ChatRequest::new(vec![
            ChatMessage::system("Answer briefly."),
            ChatMessage::user("Hello."),
        ]);
        assert!(prepare_request(&mut request, None).is_ok());
        assert_eq!(request.system.as_deref(), Some("Answer briefly."));
        assert_eq!(request.messages.len(), 1);
        let budget = ChatOptions::default().with_reasoning_effort(ReasoningEffort::Budget(1000));
        assert!(prepare_request(&mut request, Some(&budget)).is_err());
    }
}
