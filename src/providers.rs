use crate::anthropic_oauth;
use crate::bedrock::{is_bedrock_base_url, BedrockClient, BedrockOutcome};
use crate::config::{AuthMode, Config, ModelTier, ProviderConfig, RetryConfig};
use crate::openai_oauth;
use crate::retry::{self, Retryable};
use anyhow::{Context, Result};
use colored::Color;
use futures::{Stream, StreamExt};
use genai::adapter::AdapterKind;
use genai::chat::{
    ChatMessage, ChatOptions, ChatRequest, ChatResponse, ChatStream, ChatStreamEvent,
    ReasoningEffort, Tool,
};
use genai::resolver::{AuthData, AuthResolver, Endpoint, ServiceTargetResolver};
use genai::{Client, ClientConfig, ModelIden, ServiceTarget, WebConfig};
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

/// A provider's streamed response, with any events consumed while checking
/// that the request actually succeeded replayed at the front.
pub type ChatEventStream = Pin<Box<dyn Stream<Item = genai::Result<ChatStreamEvent>> + Send>>;

fn adapter_kind_for_provider(name: &str) -> Option<AdapterKind> {
    match name {
        "anthropic" => Some(AdapterKind::Anthropic),
        "openai" => Some(AdapterKind::OpenAI),
        "google" => Some(AdapterKind::Gemini),
        "xai" => Some(AdapterKind::Xai),
        "ollama" => Some(AdapterKind::Ollama),
        _ => None,
    }
}

fn provider_name_for_adapter(kind: &str) -> Option<&'static str> {
    match kind {
        "Anthropic" => Some("anthropic"),
        // genai sends GPT "pro"/"codex" model names to its Responses API
        // adapter; those are still served by the openai provider.
        "OpenAI" | "OpenAIResp" => Some("openai"),
        "Gemini" => Some("google"),
        "Ollama" => Some("ollama"),
        "xAi" => Some("xai"),
        _ => None,
    }
}

/// Provider name that gets the OpenAI-compatible OpenRouter treatment.
const OPENROUTER_PROVIDER: &str = "openrouter";
const OPENROUTER_DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1/";
const OPENROUTER_KEY_ENV: &str = "OPENROUTER_API_KEY";

/// Resolve auth for one provider, honoring `auth_mode`. This is the single
/// place credentials are picked (see `ModelRouter::auth`), so a
/// `subscription`-mode provider can't get silently clobbered back to plain
/// API-key auth by a second resolution pass. The service-target resolver
/// used to re-resolve auth after correcting a misdetected adapter kind; that
/// pass was redundant because the auth resolver already routes by the same
/// model name.
fn resolve_provider_auth(config: &Config, provider_name: &str) -> Option<AuthData> {
    let provider_cfg = config.providers.get(provider_name)?;

    if provider_cfg.auth_mode == AuthMode::Subscription {
        // The OpenAI subscription uses a separate client with a fixed endpoint.
        if provider_name != "anthropic" {
            return None;
        }
        return match anthropic_oauth::subscription_auth_data(provider_cfg.base_url.as_deref()) {
            Ok(auth) => Some(auth),
            Err(err) => {
                crate::diag::warn(format!(
                    "[warn] {} subscription auth unavailable: {}",
                    provider_name, err
                ));
                None
            }
        };
    }

    if let Some(key) = config.get_api_key(provider_name) {
        return Some(AuthData::from_single(key));
    }

    let fallback_env = match provider_name {
        "anthropic" => Some("ANTHROPIC_API_KEY"),
        "openai" => Some("OPENAI_API_KEY"),
        "google" => Some("GEMINI_API_KEY"),
        "xai" => Some("XAI_API_KEY"),
        OPENROUTER_PROVIDER => Some(OPENROUTER_KEY_ENV),
        _ => None,
    };
    fallback_env
        .and_then(|env| std::env::var(env).ok())
        .map(AuthData::from_single)
}

/// The `[providers.<name>]` entry that lists a model, plus the adapter that
/// provider speaks. `adapter` is `None` for provider names we have no fixed
/// adapter for: those keep genai's name-based guess but still get their own
/// base_url and credentials.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ModelOwner {
    provider: String,
    adapter: Option<AdapterKind>,
}

/// Build a map from every configured model name to the provider that lists it.
/// This lets both resolvers route models that genai can't detect from prefixes
/// alone (e.g. Bedrock IDs like "us.anthropic.claude-opus-4-7"), and stops a
/// model configured under one provider from being claimed by another (e.g. a
/// local vLLM's "Qwen/Qwen2.5-7B-Instruct" under `openai` must not go to
/// OpenRouter just because it contains a '/').
///
/// If two providers list the same model name, the winner is deterministic:
/// enabled before disabled, direct providers before OpenRouter (the catch-all
/// aggregator), then by provider name. `config.providers` is a HashMap, so
/// without the sort the winner would change from run to run.
fn build_model_provider_map(config: &Config) -> HashMap<String, ModelOwner> {
    let mut providers: Vec<(&String, &ProviderConfig)> = config.providers.iter().collect();
    providers
        .sort_by_key(|&(name, cfg)| (!cfg.enabled, name == OPENROUTER_PROVIDER, name.as_str()));

    let mut map = HashMap::new();
    for (provider_name, provider_cfg) in providers {
        let adapter = if provider_name == OPENROUTER_PROVIDER {
            Some(AdapterKind::OpenAI)
        } else {
            adapter_kind_for_provider(provider_name)
                .or_else(|| provider_cfg.base_url.as_deref().and_then(mantle_adapter))
        };
        for model in [
            &provider_cfg.default_model,
            provider_cfg.fast_model.as_deref().unwrap_or_default(),
            provider_cfg.smart_model.as_deref().unwrap_or_default(),
        ] {
            if !model.is_empty() {
                map.entry(model.to_string()).or_insert_with(|| ModelOwner {
                    provider: provider_name.clone(),
                    adapter,
                });
            }
        }
    }
    map
}

/// The conventional key variable for a built-in provider. A provider section
/// without `api_key_env` still authenticates with this at request time
/// (genai falls back to it), so availability checks must accept it too —
/// otherwise such a provider is silently dropped even though it would work.
fn standard_key_env(provider_name: &str) -> Option<&'static str> {
    match provider_name {
        "anthropic" => Some("ANTHROPIC_API_KEY"),
        "openai" => Some("OPENAI_API_KEY"),
        "google" => Some("GEMINI_API_KEY"),
        "xai" => Some("XAI_API_KEY"),
        "openrouter" => Some("OPENROUTER_API_KEY"),
        _ => None,
    }
}

fn env_is_set(var: &str) -> bool {
    std::env::var(var).is_ok_and(|v| !v.trim().is_empty())
}

/// Where the list of providers for a query came from. It changes how
/// skipped providers are reported, not which ones are skipped.
#[derive(Debug, Clone, Copy)]
pub enum ProviderRequest<'a> {
    /// Named explicitly with `-p`.
    Explicit(&'a [String]),
    /// From the active mode's config (`single_provider` / `multi_providers`).
    Configured(&'a [String]),
    /// `-a/--all`: every configured provider.
    All,
}

/// Why a requested provider was left out of a query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkipReason {
    /// The name matches no provider or alias in the config.
    Unknown,
    /// `enabled = false` in the provider's config section.
    Disabled,
    /// No API key is available.
    NoCredentials {
        env_var: Option<String>,
    },
    /// `auth_mode = "subscription"` but no usable login token was found
    /// along with instructions for the provider's login flow.
    NoSubscriptionToken {
        login_hint: &'static str,
    },
    SubscriptionUnsupported,
}

impl std::fmt::Display for SkipReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SkipReason::Unknown => write!(f, "not a configured provider or alias"),
            SkipReason::Disabled => write!(
                f,
                "disabled in config (set `enabled = true`, or toggle it in `ai config`)"
            ),
            SkipReason::NoCredentials { env_var: Some(var) } => {
                write!(f, "no API key ({} is not set)", var)
            }
            SkipReason::NoCredentials { env_var: None } => {
                write!(f, "no API key configured (set api_key_env in the config)")
            }
            SkipReason::NoSubscriptionToken { login_hint } => write!(
                f,
                "no valid subscription login token was found ({login_hint})"
            ),
            SkipReason::SubscriptionUnsupported => {
                write!(
                    f,
                    "subscription auth is available for the anthropic and openai providers"
                )
            }
        }
    }
}

pub struct ProviderSelection {
    pub providers: Vec<Provider>,
    /// `(name as requested, reason)` for each provider that was left out.
    pub skipped: Vec<(String, SkipReason)>,
}

/// genai's default base URL for each adapter a `[providers.*]` entry can
/// resolve to. Needed when we override genai's adapter guess, because genai
/// has already picked the default endpoint for the adapter it guessed.
/// (genai's own table, `AdapterDispatcher::default_endpoint`, is
/// crate-private; `default_base_urls_match_genai` keeps these in sync.)
fn default_base_url(kind: AdapterKind) -> Option<&'static str> {
    Some(match kind {
        AdapterKind::Anthropic => "https://api.anthropic.com/v1/",
        AdapterKind::OpenAI | AdapterKind::OpenAIResp => "https://api.openai.com/v1/",
        AdapterKind::Gemini => "https://generativelanguage.googleapis.com/v1beta/",
        AdapterKind::Xai => "https://api.x.ai/v1/",
        AdapterKind::Ollama => "http://localhost:11434/",
        _ => return None,
    })
}

/// Turn a configured `base_url` into the base genai expects. genai joins
/// request paths (`chat/completions`, `messages`, ...) onto it, so it must end
/// in '/'. The Ollama adapter speaks Ollama's OpenAI-compatible API, which
/// lives under `/v1/`: a bare host like the shipped default
/// `http://localhost:11434` would otherwise become
/// `http://localhost:11434/chat/completions`, which Ollama answers with 404.
fn normalize_base_url(url: &str, adapter_kind: AdapterKind) -> String {
    // genai's Ollama adapter speaks Ollama's native API (`/api/chat`) from
    // the server root, so an OpenAI-compatible `/v1` suffix (what genai 0.5
    // wanted, and what many configs and docs still show) is dropped.
    if adapter_kind == AdapterKind::Ollama {
        if let Ok(mut parsed) = reqwest::Url::parse(url) {
            if matches!(parsed.path(), "/v1" | "/v1/") {
                parsed.set_path("/");
                return parsed.to_string();
            }
        }
    }
    ensure_trailing_slash(url.to_string())
}

/// Where one model's requests go. Plain data, so the routing rules can be
/// unit tested without a network or a genai client.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RouteDecision {
    /// `[providers.<name>]` entry whose credentials (and base_url) serve the
    /// model. `None` leaves auth to genai's per-adapter default.
    provider_name: Option<String>,
    /// genai adapter, i.e. the wire protocol to speak.
    adapter_kind: AdapterKind,
    /// Base URL to use instead of the default genai picked for the adapter it
    /// guessed. Always ends in '/'.
    endpoint_override: Option<String>,
    /// Sent to OpenRouter's OpenAI-compatible API.
    via_openrouter: bool,
}

/// Model name -> provider routing shared by the auth and service-target
/// resolvers. genai calls both with the same model name and the same
/// name-based adapter guess, so both reach the same decision, and the auth
/// resolver (which runs first) already picks the credentials of the provider
/// the request will actually be sent to.
struct ModelRouter {
    config: Arc<Config>,
    owners: HashMap<String, ModelOwner>,
    openrouter_enabled: bool,
}

impl ModelRouter {
    fn new(config: Arc<Config>) -> Self {
        let owners = build_model_provider_map(&config);
        let openrouter_enabled = config
            .providers
            .get(OPENROUTER_PROVIDER)
            .is_some_and(|p| p.enabled);
        Self {
            config,
            owners,
            openrouter_enabled,
        }
    }

    /// The model ID to ask genai for so that the request reaches `provider`.
    /// A model the provider lists itself routes by name (the owners table).
    /// Any other one, e.g. picked at runtime with `-m` or the TUI model
    /// picker, is sent as `<provider>::<model>` so [`Self::route`] keeps it
    /// on that provider instead of guessing from the name (an unlisted
    /// `openai.gpt-5.4` on an OpenAI-compatible endpoint would otherwise go
    /// to genai's Ollama fallback on localhost). Every genai adapter strips
    /// the namespace before the request goes out.
    fn model_for(&self, provider: &str, model: &str) -> String {
        let listed_here = self
            .owners
            .get(model)
            .is_some_and(|o| o.provider == provider);
        if listed_here || model.contains("::") || !self.config.providers.contains_key(provider) {
            return model.to_string();
        }
        format!("{provider}::{model}")
    }

    /// The adapter for a model routed to a provider: the provider's fixed
    /// one, else genai's guess from the bare model name.
    fn adapter_for(provider_adapter: Option<AdapterKind>, name_guess: AdapterKind) -> AdapterKind {
        match provider_adapter {
            // genai sends GPT-5 and later (and "pro"/"codex" names) to the
            // Responses API: GPT-6.1 Sol only takes tools there, and
            // /chat/completions rejects the pro/codex models. It's still the
            // openai provider, so keep genai's more specific adapter
            // (`provider_route` drops it again for non-OpenAI endpoints).
            Some(AdapterKind::OpenAI) if name_guess == AdapterKind::OpenAIResp => {
                AdapterKind::OpenAIResp
            }
            Some(kind) => kind,
            // No fixed adapter for this provider name: trust genai, except
            // for its Ollama fallback. genai guesses Ollama for any name it
            // doesn't know, and since 0.7 its Ollama adapter speaks Ollama's
            // native API, so a custom provider's OpenAI-compatible server
            // would get `/api/chat` and a 404. Such providers are
            // OpenAI-compatible (as 0.5's Ollama adapter was on the wire).
            None if name_guess == AdapterKind::Ollama => AdapterKind::OpenAI,
            None => name_guess,
        }
    }

    /// Decide where `model_name` goes. `genai_guess` is the adapter genai
    /// inferred from the name alone (`AdapterKind::from_model`).
    fn route(&self, model_name: &str, genai_guess: AdapterKind) -> RouteDecision {
        // 0. `<provider>::<model>` (from `model_for`) goes to that provider.
        //    genai's own adapter namespaces that share a provider's name
        //    (`openai::`, `anthropic::`, `xai::`, `ollama::`) reach the same
        //    provider as before; others (`groq::`, `gemini::`) fall through.
        if let Some((namespace, bare)) = model_name.split_once("::") {
            if self.config.providers.contains_key(namespace) {
                if namespace == OPENROUTER_PROVIDER {
                    return self.openrouter_route();
                }
                // genai guessed from the namespaced string; for a provider
                // name it doesn't know that's always its Ollama fallback.
                let name_guess = AdapterKind::from_model(bare).unwrap_or(genai_guess);
                let adapter_kind =
                    Self::adapter_for(adapter_kind_for_provider(namespace), name_guess);
                return self.provider_route(namespace, adapter_kind, genai_guess);
            }
        }

        // 1. A configured model goes to the provider that lists it. This runs
        //    before the OpenRouter slash heuristic below so a local vLLM's
        //    "Qwen/Qwen2.5-7B-Instruct" or an Ollama "hf.co/..." tag is never
        //    sent to a third party the user didn't pick.
        if let Some(owner) = self.owners.get(model_name) {
            if owner.provider == OPENROUTER_PROVIDER {
                return self.openrouter_route();
            }
            let adapter_kind = Self::adapter_for(owner.adapter, genai_guess);
            return self.provider_route(&owner.provider, adapter_kind, genai_guess);
        }

        // 2. An unconfigured "vendor/model" name goes to OpenRouter, if the
        //    user enabled it. genai's own "adapter::model" namespaces are an
        //    explicit adapter choice, so those are left alone.
        if self.openrouter_enabled && model_name.contains('/') && !model_name.contains("::") {
            return self.openrouter_route();
        }

        // 3. Otherwise trust genai's guess, with that adapter's provider settings.
        match provider_name_for_adapter(genai_guess.as_str()) {
            Some(provider) => self.provider_route(provider, genai_guess, genai_guess),
            None => RouteDecision {
                provider_name: None,
                adapter_kind: genai_guess,
                endpoint_override: None,
                via_openrouter: false,
            },
        }
    }

    fn provider_route(
        &self,
        provider: &str,
        adapter_kind: AdapterKind,
        genai_guess: AdapterKind,
    ) -> RouteDecision {
        let base_url = self
            .config
            .providers
            .get(provider)
            .and_then(|p| p.base_url.as_deref());
        // Proxies, Azure and self-hosted OpenAI-compatible servers often
        // don't serve /responses: keep them on chat completions.
        let adapter_kind =
            if adapter_kind == AdapterKind::OpenAIResp && !is_openai_api_base_url(base_url) {
                AdapterKind::OpenAI
            } else {
                adapter_kind
            };
        let endpoint_override = match base_url {
            Some(url) => Some(normalize_base_url(url, adapter_kind)),
            // genai picked the default endpoint of the adapter it guessed; if
            // we changed the adapter, the endpoint has to follow.
            None if adapter_kind != genai_guess => default_base_url(adapter_kind).map(String::from),
            None => None,
        };
        RouteDecision {
            provider_name: Some(provider.to_string()),
            adapter_kind,
            endpoint_override,
            via_openrouter: false,
        }
    }

    fn openrouter_route(&self) -> RouteDecision {
        let base_url = self
            .config
            .providers
            .get(OPENROUTER_PROVIDER)
            .and_then(|p| p.base_url.as_deref())
            .unwrap_or(OPENROUTER_DEFAULT_BASE_URL);
        RouteDecision {
            provider_name: Some(OPENROUTER_PROVIDER.to_string()),
            adapter_kind: AdapterKind::OpenAI,
            endpoint_override: Some(ensure_trailing_slash(base_url.to_string())),
            via_openrouter: true,
        }
    }

    /// Credentials for a routed request. `None` (no owning provider) lets
    /// genai use its default for the adapter, which in that case is also the
    /// adapter we route to.
    fn auth(&self, route: &RouteDecision) -> Option<AuthData> {
        let provider = route.provider_name.as_deref()?;
        let auth = resolve_provider_auth(&self.config, provider);
        if self
            .config
            .providers
            .get(provider)
            .is_some_and(|p| p.auth_mode == AuthMode::Subscription)
        {
            return Some(auth.unwrap_or(AuthData::None));
        }
        Some(auth.unwrap_or_else(|| default_auth(route)))
    }
}

/// Fallback credentials when the owning provider has none configured: the
/// default of the adapter we route to, never of the adapter genai guessed
/// from the name. Returning `None` here would make genai use the guess's
/// default, so an Ollama model named like another vendor's ("glm4",
/// "command-r") would demand ZAI_API_KEY / COHERE_API_KEY, or send that
/// vendor's key to the local server.
fn default_auth(route: &RouteDecision) -> AuthData {
    if route.via_openrouter {
        return AuthData::from_env(OPENROUTER_KEY_ENV);
    }
    match route.adapter_kind.default_key_env_name() {
        Some(env) => AuthData::from_env(env),
        // Ollama needs no key; this placeholder is genai's own default.
        None => AuthData::from_single("ollama"),
    }
}

#[derive(Debug, Clone)]
pub struct Provider {
    /// The `[providers.<name>]` key this provider was built from. Routing
    /// that depends on the provider rather than the model (a Bedrock-backed
    /// provider serves any model ID, including one picked at runtime) looks
    /// it up by this name.
    pub name: String,
    pub display_name: String,
    pub model: String,
    pub color: Color,
}

impl Provider {
    pub fn from_config(name: &str, config: &ProviderConfig, tier: &ModelTier) -> Self {
        let display_name = config
            .aliases
            .first()
            .cloned()
            .unwrap_or_else(|| name.to_string())
            .to_uppercase();

        let color = match config.color.to_lowercase().as_str() {
            "red" => Color::Red,
            "green" => Color::Green,
            "blue" => Color::Blue,
            "cyan" => Color::Cyan,
            "magenta" => Color::Magenta,
            "yellow" => Color::Yellow,
            "white" => Color::White,
            _ => Color::White,
        };

        // Select model based on tier
        let model = config.get_model(tier).to_string();

        Provider {
            name: name.to_string(),
            display_name,
            model,
            color,
        }
    }
}

/// HTTP timeouts for every genai request (genai sets none by default, so a
/// provider that accepts the connection and then stalls hangs forever —
/// in non-streaming multi-provider mode that blocks every other answer too).
/// There's deliberately no overall request timeout: a long streamed answer
/// can legitimately run for minutes. The read timeout is per read (idle),
/// and generous because a non-streaming call to a slow reasoning model
/// sends nothing until it's done.
const PROVIDER_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const PROVIDER_READ_TIMEOUT: Duration = Duration::from_secs(600);

fn provider_web_config() -> WebConfig {
    WebConfig {
        connect_timeout: Some(PROVIDER_CONNECT_TIMEOUT),
        read_timeout: Some(PROVIDER_READ_TIMEOUT),
        ..WebConfig::default()
    }
}

/// True for a Bedrock Mantle endpoint (`bedrock-mantle.<region>.api.aws`),
/// Bedrock's OpenAI-compatible gateway, which genai's adapters speak.
fn is_mantle_base_url(url: &str) -> bool {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_ascii_lowercase))
        .is_some_and(|host| host.starts_with("bedrock-mantle.") && host.ends_with(".api.aws"))
}

/// True when `base_url` serves OpenAI's Responses API: unset (genai's
/// default, OpenAI's own API), `api.openai.com`, or Azure OpenAI
/// (`*.openai.azure.com`). Other OpenAI-compatible hosts (proxies, vLLM,
/// LiteLLM, Bedrock Mantle) are assumed to speak only chat completions.
fn is_openai_api_base_url(base_url: Option<&str>) -> bool {
    match base_url {
        None => true,
        Some(url) => reqwest::Url::parse(url)
            .ok()
            .and_then(|u| u.host_str().map(str::to_ascii_lowercase))
            .is_some_and(|host| host == "api.openai.com" || host.ends_with(".openai.azure.com")),
    }
}

/// The protocol a Bedrock Mantle `base_url` speaks, for providers whose
/// name doesn't fix an adapter (e.g. `[providers.bedrock-openai]`): its
/// `/anthropic/` path is the Anthropic Messages API, everything else is
/// OpenAI-compatible. Without this, genai guesses from the model name and
/// sends `openai.gpt-5.6-terra` through its Ollama adapter, which never sends
/// `reasoning_effort`, so tool requests got Mantle's 400.
fn mantle_adapter(base_url: &str) -> Option<AdapterKind> {
    if !is_mantle_base_url(base_url) {
        return None;
    }
    let path = reqwest::Url::parse(base_url)
        .ok()?
        .path()
        .to_ascii_lowercase();
    Some(
        if path.contains("/anthropic/") || path.ends_with("/anthropic") {
            AdapterKind::Anthropic
        } else {
            AdapterKind::OpenAI
        },
    )
}

/// Whether genai sends this Gemini API model a thinking level (Gemini 3 and
/// later, Gemma 4) rather than a token budget (Gemini 2.5, and names without
/// a version). Mirrors genai's private `takes_thinking_level`.
fn gemini_takes_thinking_level(model: &str) -> bool {
    let generation = model.split_once("gemini-").and_then(|(_, rest)| {
        rest.split(|c: char| !c.is_ascii_digit())
            .next()?
            .parse::<u32>()
            .ok()
    });
    generation.is_some_and(|g| g >= 3) || model.contains("gemma-4")
}

fn ensure_trailing_slash(mut url: String) -> String {
    if !url.ends_with('/') {
        url.push('/');
    }
    url
}

pub struct ProviderManager {
    client: Client,
    openai_subscription: Option<Client>,
    config: Arc<Config>,
    /// The routing table the genai resolvers use, kept here so a request can
    /// name its provider (see [`ModelRouter::model_for`]).
    router: Arc<ModelRouter>,
    providers: HashMap<String, Provider>,
    #[allow(dead_code)]
    model_tier: ModelTier,
    /// Map from model name -> Bedrock client. Populated for providers whose
    /// `base_url` points at AWS Bedrock (genai cannot speak Bedrock's wire
    /// protocol, so those requests bypass genai entirely).
    bedrock_by_model: HashMap<String, Arc<BedrockClient>>,
    /// Provider name -> Bedrock client, for the same providers. A Bedrock
    /// provider serves every model its endpoint hosts, not only the ones its
    /// config lists, so a model chosen at runtime (the TUI model picker)
    /// routes through this map.
    bedrock_by_provider: HashMap<String, Arc<BedrockClient>>,
}

impl ProviderManager {
    pub fn new(config: Config, model_tier: ModelTier) -> Result<Self> {
        let config = Arc::new(config);
        let router = Arc::new(ModelRouter::new(Arc::clone(&config)));

        // genai runs the auth resolver first, with the adapter it guessed from
        // the model name, then the service-target resolver. Both route through
        // the same ModelRouter (model→provider table first, so Bedrock-style
        // IDs and slash-named local models land on the provider that lists
        // them), so auth is resolved once per request, for the right provider.
        let auth_router = Arc::clone(&router);
        let auth_resolver = AuthResolver::from_resolver_fn(
            move |model_iden: ModelIden| -> Result<Option<AuthData>, genai::resolver::Error> {
                let route = auth_router.route(&model_iden.model_name, model_iden.adapter_kind);
                Ok(auth_router.auth(&route))
            },
        );

        let target_router = Arc::clone(&router);
        let target_resolver = ServiceTargetResolver::from_resolver_fn(
            move |service_target: ServiceTarget| -> Result<ServiceTarget, genai::resolver::Error> {
                let ServiceTarget {
                    model,
                    endpoint,
                    auth,
                } = service_target;

                let route = target_router.route(&model.model_name, model.adapter_kind);

                // Fix the adapter kind if genai guessed wrong.
                let model = if route.adapter_kind == model.adapter_kind {
                    model
                } else {
                    ModelIden::new(route.adapter_kind, model.model_name)
                };
                let endpoint = route
                    .endpoint_override
                    .map(Endpoint::from_owned)
                    .unwrap_or(endpoint);

                // `auth` already came from the auth resolver's identical route.
                Ok(ServiceTarget {
                    model,
                    endpoint,
                    auth,
                })
            },
        );

        let client_config = ClientConfig::default().with_web_config(provider_web_config());
        let client = Client::builder()
            .with_config(client_config)
            .with_auth_resolver(auth_resolver)
            .with_service_target_resolver(target_resolver)
            .build()
            .context("failed to initialise the HTTP client")?;

        // Keep subscription traffic on a separate HTTP client. Redirects
        // are disabled so subscription headers stay on the ChatGPT endpoint.
        let openai_subscription = config
            .providers
            .get("openai")
            .filter(|p| p.enabled && p.auth_mode == AuthMode::Subscription)
            .map(|_| -> Result<Client> {
                let http = reqwest::Client::builder()
                    .connect_timeout(PROVIDER_CONNECT_TIMEOUT)
                    .read_timeout(PROVIDER_READ_TIMEOUT)
                    .redirect(reqwest::redirect::Policy::none())
                    .build()?;
                Ok(Client::builder().with_reqwest(http).build()?)
            })
            .transpose()
            .context("failed to initialise the ChatGPT subscription client")?;

        // Build provider map
        let mut providers = HashMap::new();
        for (name, provider_config) in &config.providers {
            let provider = Provider::from_config(name, provider_config, &model_tier);
            providers.insert(name.clone(), provider);
        }

        // Build Bedrock clients for any provider whose base_url points at
        // AWS Bedrock. Every configured model for that provider gets mapped
        // to the same shared client so query_single() can dispatch by model.
        let mut bedrock_by_model: HashMap<String, Arc<BedrockClient>> = HashMap::new();
        let mut bedrock_by_provider: HashMap<String, Arc<BedrockClient>> = HashMap::new();
        for (name, p) in &config.providers {
            if !p.enabled || p.auth_mode == AuthMode::Subscription {
                continue;
            }
            let Some(base_url) = p.base_url.as_deref() else {
                continue;
            };
            if !is_bedrock_base_url(base_url) {
                continue;
            }
            // No warning here: this runs on every invocation, even when the
            // Bedrock provider isn't being queried. If it *is* requested,
            // select_providers() reports the missing token.
            let Some(env_var) = p.api_key_env.as_deref() else {
                continue;
            };
            let Some(client) = BedrockClient::from_env(base_url, env_var) else {
                continue;
            };
            let shared = Arc::new(client);
            bedrock_by_provider.insert(name.clone(), Arc::clone(&shared));
            for model in [
                &p.default_model,
                p.fast_model.as_deref().unwrap_or_default(),
                p.smart_model.as_deref().unwrap_or_default(),
            ] {
                if !model.is_empty() {
                    bedrock_by_model.insert(model.to_string(), Arc::clone(&shared));
                }
            }
        }

        Ok(ProviderManager {
            client,
            openai_subscription,
            config,
            router,
            providers,
            model_tier,
            bedrock_by_model,
            bedrock_by_provider,
        })
    }

    /// If this provider's requests are served by Bedrock, return the client
    /// for them. A Bedrock-backed provider sends every model there; the
    /// by-model lookup covers a provider that names a model some Bedrock
    /// provider lists.
    pub fn bedrock_for(&self, provider: &Provider) -> Option<Arc<BedrockClient>> {
        if self
            .config
            .providers
            .get(&provider.name)
            .is_some_and(|p| p.auth_mode == AuthMode::Subscription)
        {
            return None;
        }
        self.bedrock_by_provider
            .get(&provider.name)
            .or_else(|| self.bedrock_by_model.get(&provider.model))
            .cloned()
    }

    /// The Bedrock client of one `[providers.<name>]` entry, if it has one.
    pub fn bedrock_client(&self, provider_name: &str) -> Option<Arc<BedrockClient>> {
        self.bedrock_by_provider.get(provider_name).cloned()
    }

    /// Names of the providers that route to Bedrock (enabled, with a token
    /// set), in panel display order.
    pub fn bedrock_provider_names(&self) -> Vec<String> {
        self.all_providers_in_display_order()
            .into_iter()
            .filter(|name| self.bedrock_by_provider.contains_key(name))
            .collect()
    }

    /// Non-streaming Bedrock Converse invocation with retry on transient errors.
    pub async fn exec_bedrock_converse(
        &self,
        client: &BedrockClient,
        model: &str,
        messages: &[ChatMessage],
        system_prompt: Option<&str>,
        tools: Option<&[Tool]>,
    ) -> Result<BedrockOutcome> {
        let cfg = self.retry_cfg();
        let mut attempt: u32 = 0;
        loop {
            attempt += 1;
            match client.converse(model, messages, system_prompt, tools).await {
                Ok(r) => return Ok(r),
                Err(err) => {
                    if let Some(delay) = should_retry(&err, cfg, attempt) {
                        crate::diag::warn(format!(
                            "[retry] {} attempt {}/{} after {:?}",
                            model, attempt, cfg.max_attempts, delay
                        ));
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    return Err(err).with_context(|| {
                        format!(
                            "Failed to execute Bedrock Converse request for model: {}",
                            model
                        )
                    });
                }
            }
        }
    }

    pub fn resolve_alias(&self, alias: &str) -> Option<String> {
        self.config.resolve_provider_alias(alias)
    }

    /// Resolve which providers a query should go to, and why any requested
    /// ones were left out. Disabled providers and providers without
    /// credentials are skipped; the caller decides how loudly to report
    /// that (silently for the configured multi list, with a note for an
    /// explicit `-p`, and in full when nothing is left).
    pub fn select_providers(&self, request: ProviderRequest<'_>) -> ProviderSelection {
        let mut skipped: Vec<(String, SkipReason)> = Vec::new();

        // (what the user/config asked for, canonical provider name)
        let candidates: Vec<(String, String)> = match request {
            ProviderRequest::Explicit(names) | ProviderRequest::Configured(names) => names
                .iter()
                .filter_map(|alias| match self.resolve_alias(alias) {
                    Some(name) => Some((alias.clone(), name)),
                    None => {
                        skipped.push((alias.clone(), SkipReason::Unknown));
                        None
                    }
                })
                .collect(),
            ProviderRequest::All => self
                .all_providers_in_display_order()
                .into_iter()
                .map(|name| (name.clone(), name))
                .collect(),
        };

        // Dedupe by canonical name while preserving first-seen order. Users
        // commonly list multiple aliases for the same provider (e.g. both
        // "gpt" and "chatgpt"); without this, the TUI would render duplicate
        // panels and fan out the same query twice.
        let mut seen = std::collections::HashSet::new();
        let mut providers = Vec::new();
        for (requested_as, name) in candidates {
            if !seen.insert(name.clone()) {
                continue;
            }
            let (Some(provider), Some(cfg)) =
                (self.providers.get(&name), self.config.providers.get(&name))
            else {
                skipped.push((requested_as, SkipReason::Unknown));
                continue;
            };
            if !cfg.enabled {
                skipped.push((requested_as, SkipReason::Disabled));
                continue;
            }
            let reason = if cfg.auth_mode == AuthMode::Subscription {
                match name.as_str() {
                    "anthropic" => (!anthropic_oauth::is_available()).then_some(
                        SkipReason::NoSubscriptionToken {
                            login_hint: "run Claude Code to sign in with a Claude subscription",
                        },
                    ),
                    "openai" => {
                        (!openai_oauth::is_available()).then_some(SkipReason::NoSubscriptionToken {
                            login_hint: openai_oauth::LOGIN_HINT,
                        })
                    }
                    _ => Some(SkipReason::SubscriptionUnsupported),
                }
            } else {
                // A provider with a configured API-key env var must not fall
                // back to a standard key intended for a different endpoint.
                let available = name == "ollama"
                    || self.config.get_api_key(&name).is_some()
                    || (cfg.api_key_env.is_none()
                        && standard_key_env(&name).is_some_and(env_is_set));
                (!available).then(|| SkipReason::NoCredentials {
                    env_var: cfg
                        .api_key_env
                        .clone()
                        .or_else(|| standard_key_env(&name).map(String::from)),
                })
            };
            if let Some(reason) = reason {
                skipped.push((requested_as, reason));
                continue;
            }
            providers.push(provider.clone());
        }

        ProviderSelection { providers, skipped }
    }

    /// Every configured provider name for `--all`: the `[default].providers`
    /// order first (so panel order stays familiar), then the rest sorted by
    /// name. HashMap iteration order would otherwise reshuffle panels on
    /// every run.
    fn all_providers_in_display_order(&self) -> Vec<String> {
        let mut ordered: Vec<String> = self
            .config
            .default
            .providers
            .iter()
            .filter_map(|alias| self.resolve_alias(alias))
            .collect();
        let mut rest: Vec<String> = self
            .config
            .providers
            .keys()
            .filter(|name| !ordered.contains(name))
            .cloned()
            .collect();
        rest.sort();
        ordered.extend(rest);
        ordered
    }

    /// Names users can pass to `-p`: each provider's aliases (or its name
    /// when it has none), sorted.
    pub fn known_provider_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .config
            .providers
            .iter()
            .flat_map(|(name, cfg)| {
                if cfg.aliases.is_empty() {
                    vec![name.clone()]
                } else {
                    cfg.aliases.clone()
                }
            })
            .collect();
        names.sort();
        names.dedup();
        names
    }

    /// Options for a tool-carrying request to Bedrock Mantle that didn't ask
    /// for a reasoning effort: the same, with `reasoning_effort: none`.
    /// Mantle runs GPT-5.6 with reasoning on by default, and its
    /// `/v1/chat/completions` rejects function tools with any effort but
    /// "none" (HTTP 400 "Function tools with reasoning_effort are not
    /// supported"); `/v1/responses` isn't served for those models.
    ///
    /// OpenAI's own API needs no such help: genai sends GPT-5 and later to
    /// its Responses API, where tools work with reasoning on (and GPT-6.1
    /// Sol, which rejects "none", only takes tools there). Only genai's
    /// OpenAI adapter sends the field, so other adapters are unaffected.
    /// `None` leaves the options as they are.
    fn tool_request_options(
        &self,
        provider: &Provider,
        options: Option<&ChatOptions>,
        has_tools: bool,
    ) -> Option<ChatOptions> {
        if !has_tools || options.is_some_and(|o| o.reasoning_effort.is_some()) {
            return None;
        }
        let config = self.config.providers.get(&provider.name)?;
        if config.auth_mode == AuthMode::Subscription {
            return None;
        }
        let base_url = config.base_url.as_deref();
        // Only Mantle's OpenAI-compatible side: its Anthropic endpoint takes
        // Claude's own thinking settings, and genai 0.7 turns this "none"
        // into `thinking: disabled`, which Opus 5.5 rejects.
        if base_url.and_then(mantle_adapter) != Some(AdapterKind::OpenAI) {
            return None;
        }
        Some(
            options
                .cloned()
                .unwrap_or_default()
                .with_reasoning_effort(ReasoningEffort::Zero),
        )
    }

    /// Options for an xAI request that asked for no reasoning: the same,
    /// without the effort. genai sends `reasoning_effort: none`, which xAI's
    /// reasoning models (grok-4.7) reject with HTTP 400, so the field has to
    /// be left out. `None` leaves the options as they are.
    fn xai_request_options(
        &self,
        provider: &Provider,
        options: Option<&ChatOptions>,
    ) -> Option<ChatOptions> {
        let options = options?;
        if !matches!(options.reasoning_effort, Some(ReasoningEffort::Zero))
            || self.adapter_of(provider) != AdapterKind::Xai
        {
            return None;
        }
        let mut options = options.clone();
        options.reasoning_effort = None;
        Some(options)
    }

    /// The genai adapter that serves this provider's model.
    fn adapter_of(&self, provider: &Provider) -> AdapterKind {
        let model_id = self.router.model_for(&provider.name, &provider.model);
        let guess = AdapterKind::from_model(&model_id).unwrap_or(AdapterKind::OpenAI);
        self.router.route(&model_id, guess).adapter_kind
    }

    /// Whether an explicit `-r` effort is part of the request sent to this
    /// provider. The Bedrock Converse client has no reasoning setting, the
    /// OpenAI-style APIs take named levels but no token budget, "none" is
    /// left out for xAI (see [`Self::xai_request_options`]), and genai's
    /// Gemini adapter leaves out "none", and a budget for the models that take
    /// a thinking level instead.
    fn sends_reasoning(&self, provider: &Provider, effort: &ReasoningEffort) -> bool {
        if self.bedrock_for(provider).is_some() {
            return false;
        }
        match self.adapter_of(provider) {
            AdapterKind::Xai => {
                !matches!(effort, ReasoningEffort::Zero | ReasoningEffort::Budget(_))
            }
            AdapterKind::OpenAI | AdapterKind::OpenAIResp => {
                !matches!(effort, ReasoningEffort::Budget(_))
            }
            AdapterKind::Gemini => match effort {
                ReasoningEffort::Zero => false,
                ReasoningEffort::Budget(_) => !gemini_takes_thinking_level(&provider.model),
                _ => true,
            },
            _ => true,
        }
    }

    /// Footer reasoning labels for an explicit `-r`, by provider display
    /// name: `label`, or "n/a" where the level isn't sent.
    pub fn reasoning_labels(
        &self,
        providers: &[Provider],
        effort: &ReasoningEffort,
        label: &str,
    ) -> HashMap<String, String> {
        providers
            .iter()
            .map(|p| {
                let shown = if self.sends_reasoning(p, effort) {
                    label
                } else {
                    "n/a"
                };
                (p.display_name.clone(), shown.to_string())
            })
            .collect()
    }

    fn retry_cfg(&self) -> &RetryConfig {
        &self.config.retry
    }

    pub async fn exec_chat(
        &self,
        provider: &Provider,
        messages: Vec<ChatMessage>,
        options: Option<&ChatOptions>,
        tools: Option<Vec<Tool>>,
    ) -> Result<ChatResponse> {
        if provider.name == "openai" && self.openai_subscription.is_some() {
            // The subscription endpoint only returns SSE. Accumulate its
            // terminal event for callers that need a non-streaming response.
            let options = options
                .cloned()
                .unwrap_or_default()
                .with_capture_content(true)
                .with_capture_usage(true);
            let mut stream = self
                .exec_chat_stream(provider, messages, Some(&options), tools)
                .await?;
            while let Some(event) = stream.next().await {
                if let ChatStreamEvent::End(end) = event? {
                    let model = ModelIden::new(AdapterKind::OpenAIResp, provider.model.as_str());
                    return Ok(ChatResponse {
                        content: end.captured_content.unwrap_or_default(),
                        reasoning_content: end.captured_reasoning_content,
                        model_iden: model.clone(),
                        provider_model_iden: model,
                        stop_reason: end.captured_stop_reason,
                        usage: end.captured_usage.unwrap_or_default(),
                        captured_raw_body: None,
                        response_id: end.captured_response_id,
                    });
                }
            }
            anyhow::bail!("ChatGPT subscription stream ended before completion");
        }
        let model = provider.model.as_str();
        let model_id = self.router.model_for(&provider.name, model);
        let adjusted_options = self
            .tool_request_options(provider, options, tools.is_some())
            .or_else(|| self.xai_request_options(provider, options));
        let options = adjusted_options.as_ref().or(options);
        let cfg = self.retry_cfg();
        let mut attempt: u32 = 0;
        loop {
            attempt += 1;
            let mut request = ChatRequest::new(messages.clone());
            if let Some(t) = &tools {
                request = request.with_tools(t.clone());
            }
            match self.client.exec_chat(&model_id, request, options).await {
                Ok(r) => return Ok(r),
                Err(e) => {
                    let err = anyhow::Error::from(e);
                    if let Some(delay) = should_retry(&err, cfg, attempt) {
                        crate::diag::warn(format!(
                            "[retry] {} attempt {}/{} after {:?}",
                            model, attempt, cfg.max_attempts, delay
                        ));
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    return Err(err).with_context(|| {
                        format!("Failed to execute chat request for model: {}", model)
                    });
                }
            }
        }
    }

    /// Open a streaming chat request, retrying transient failures.
    ///
    /// genai sends the HTTP request lazily, on the first poll of the stream,
    /// so a 429/5xx or a connect error doesn't come back from
    /// `Client::exec_chat_stream` — it arrives as the first error *item* of
    /// the stream. We therefore poll until the provider has actually
    /// answered (see [`open_stream`]) and retry from here, before any text
    /// has reached the caller.
    pub async fn exec_chat_stream(
        &self,
        provider: &Provider,
        messages: Vec<ChatMessage>,
        options: Option<&ChatOptions>,
        tools: Option<Vec<Tool>>,
    ) -> Result<ChatEventStream> {
        let subscription = self
            .openai_subscription
            .as_ref()
            .filter(|_| provider.name == "openai");
        let credentials = subscription
            .map(|_| {
                openai_oauth::Credentials::load().with_context(|| {
                    format!(
                        "no valid subscription login token was found ({})",
                        openai_oauth::LOGIN_HINT
                    )
                })
            })
            .transpose()?;
        let model = provider.model.as_str();
        let model_id = self.router.model_for(&provider.name, model);
        let adjusted_options = self
            .tool_request_options(provider, options, tools.is_some())
            .or_else(|| self.xai_request_options(provider, options));
        let options = adjusted_options.as_ref().or(options);
        let cfg = self.retry_cfg();
        let mut attempt: u32 = 0;
        loop {
            attempt += 1;
            let mut request = ChatRequest::new(messages.clone());
            if let Some(t) = &tools {
                request = request.with_tools(t.clone());
            }
            let response = if let (Some(client), Some(credentials)) = (subscription, &credentials) {
                let options = openai_oauth::prepare_request(&mut request, options)?;
                client
                    .exec_chat_stream(credentials.target(model), request, Some(&options))
                    .await
            } else {
                self.client
                    .exec_chat_stream(&model_id, request, options)
                    .await
            };
            let err = match response {
                Ok(response) => match open_stream(response.stream).await {
                    Ok(stream) => {
                        return Ok(match credentials {
                            Some(credentials) => {
                                Box::pin(stream.map(move |event| credentials.check_event(event)))
                            }
                            None => stream,
                        });
                    }
                    Err(e) => e,
                },
                Err(e) => e,
            };
            let err = anyhow::Error::from(err);
            if let Some(delay) = should_retry(&err, cfg, attempt) {
                crate::diag::warn(format!(
                    "[retry] {} attempt {}/{} after {:?}",
                    model, attempt, cfg.max_attempts, delay
                ));
                tokio::time::sleep(delay).await;
                continue;
            }
            let err = match (&credentials, err.downcast_ref::<genai::Error>()) {
                (Some(credentials), Some(error)) => {
                    anyhow::Error::from(credentials.redact_error(error))
                }
                _ => err,
            };
            return Err(err).with_context(|| format!("Model: {}", model));
        }
    }

    /// Backoff before retry `attempt` of a failed request, or `None` to give
    /// up (non-transient error, or attempts exhausted).
    pub fn retry_delay(&self, err: &anyhow::Error, attempt: u32) -> Option<Duration> {
        should_retry(err, self.retry_cfg(), attempt)
    }

    pub fn max_attempts(&self) -> u32 {
        self.retry_cfg().max_attempts
    }
}

/// Poll a freshly-opened genai stream until the provider has really
/// responded. genai yields a synthetic `Start` before the request is even
/// sent, so we buffer leading `Start`s; if the next item is an error it's
/// returned (so the caller can retry), otherwise the buffered events are
/// replayed ahead of the rest of the stream.
async fn open_stream(mut stream: ChatStream) -> genai::Result<ChatEventStream> {
    let mut consumed = Vec::new();
    loop {
        match stream.next().await {
            // Events the query layer doesn't show (reasoning, tool-call and
            // thought-signature chunks) keep the retry window open: an error
            // after them still hasn't put anything on the user's screen.
            Some(Ok(
                event @ (ChatStreamEvent::Start
                | ChatStreamEvent::ReasoningChunk(_)
                | ChatStreamEvent::ToolCallChunk(_)
                | ChatStreamEvent::ThoughtSignatureChunk(_)),
            )) => consumed.push(Ok(event)),
            Some(Err(e)) => return Err(e),
            Some(Ok(event)) => {
                consumed.push(Ok(event));
                break;
            }
            None => break,
        }
    }
    Ok(Box::pin(futures::stream::iter(consumed).chain(stream)))
}

/// Decide whether to retry and how long to wait. Returns `None` on give-up:
/// either the error is non-transient, or we've exhausted `max_attempts`.
fn should_retry(
    err: &anyhow::Error,
    cfg: &RetryConfig,
    attempt: u32,
) -> Option<std::time::Duration> {
    if attempt >= cfg.max_attempts {
        return None;
    }
    match retry::classify(err) {
        Retryable::No => None,
        Retryable::Yes { retry_after } => Some(retry::effective_delay(cfg, attempt, retry_after)),
    }
}

#[derive(Debug, Clone)]
pub struct ProviderResponse {
    pub provider: Provider,
    pub model: String,
    pub text: String,
    pub input_tokens: Option<i32>,
    pub output_tokens: Option<i32>,
    pub duration_ms: u64,
    pub error: Option<String>,
}

impl ProviderResponse {
    pub fn success(
        provider: Provider,
        model: String,
        text: String,
        input_tokens: Option<i32>,
        output_tokens: Option<i32>,
        duration_ms: u64,
    ) -> Self {
        ProviderResponse {
            provider,
            model,
            text,
            input_tokens,
            output_tokens,
            duration_ms,
            error: None,
        }
    }

    pub fn error(provider: Provider, model: String, error: String, duration_ms: u64) -> Self {
        ProviderResponse {
            provider,
            model,
            text: String::new(),
            input_tokens: None,
            output_tokens: None,
            duration_ms,
            error: Some(error),
        }
    }

    pub fn is_error(&self) -> bool {
        self.error.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ProviderConfig;

    fn fake_provider_config(aliases: Vec<&str>, color: &str) -> ProviderConfig {
        ProviderConfig {
            enabled: true,
            api_key_env: None,
            api_key: Some("test-key".to_string()),
            default_model: "test".to_string(),
            fast_model: Some("test".to_string()),
            smart_model: Some("test".to_string()),
            aliases: aliases.into_iter().map(String::from).collect(),
            color: color.to_string(),
            base_url: None,
            auth_mode: AuthMode::ApiKey,
        }
    }

    #[test]
    fn duplicate_aliases_for_same_provider_are_deduped() {
        // Real-world bug: a config with `multi_providers = ["gpt", "chatgpt"]`
        // would render two ChatGPT panels because both aliases resolve to
        // "openai" and there was no dedup pass.
        let mut config = Config::default();
        config.providers.clear();
        config.providers.insert(
            "openai".to_string(),
            fake_provider_config(vec!["chatgpt", "gpt"], "green"),
        );
        let manager = ProviderManager::new(config, ModelTier::Fast).unwrap();
        let requested = vec!["gpt".to_string(), "chatgpt".to_string()];
        let providers = manager
            .select_providers(ProviderRequest::Explicit(&requested))
            .providers;
        assert_eq!(providers.len(), 1);
    }

    #[test]
    fn dedup_preserves_first_seen_order() {
        // Stability matters: panel order in the TUI should follow the
        // user's config order, not be reshuffled by the dedup pass.
        let mut config = Config::default();
        config.providers.clear();
        config.providers.insert(
            "openai".to_string(),
            fake_provider_config(vec!["gpt"], "green"),
        );
        config.providers.insert(
            "anthropic".to_string(),
            fake_provider_config(vec!["claude"], "magenta"),
        );
        let manager = ProviderManager::new(config, ModelTier::Fast).unwrap();
        let requested = vec![
            "claude".to_string(),
            "gpt".to_string(),
            "claude".to_string(),
            "gpt".to_string(),
        ];
        let result = manager
            .select_providers(ProviderRequest::Explicit(&requested))
            .providers;
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].display_name, "CLAUDE");
        assert_eq!(result[1].display_name, "GPT");
    }

    fn two_provider_manager(openai_enabled: bool) -> ProviderManager {
        let mut config = Config::default();
        config.providers.clear();
        let mut openai = fake_provider_config(vec!["gpt"], "green");
        openai.enabled = openai_enabled;
        config.providers.insert("openai".to_string(), openai);
        config.providers.insert(
            "anthropic".to_string(),
            fake_provider_config(vec!["claude"], "magenta"),
        );
        ProviderManager::new(config, ModelTier::Fast).unwrap()
    }

    #[test]
    fn disabled_providers_are_skipped_with_a_reason() {
        // `enabled = false` used to be ignored: a disabled provider with a
        // key set was still queried.
        let manager = two_provider_manager(false);
        let requested = vec!["claude".to_string(), "gpt".to_string()];
        let selection = manager.select_providers(ProviderRequest::Configured(&requested));
        assert_eq!(selection.providers.len(), 1);
        assert_eq!(selection.providers[0].display_name, "CLAUDE");
        assert_eq!(
            selection.skipped,
            vec![("gpt".to_string(), SkipReason::Disabled)]
        );
    }

    #[test]
    fn unknown_aliases_are_reported_not_silently_dropped() {
        let manager = two_provider_manager(true);
        let requested = vec!["claud".to_string(), "gpt".to_string()];
        let selection = manager.select_providers(ProviderRequest::Explicit(&requested));
        assert_eq!(selection.providers.len(), 1);
        assert_eq!(
            selection.skipped,
            vec![("claud".to_string(), SkipReason::Unknown)]
        );
    }

    #[test]
    fn missing_credentials_name_the_env_var() {
        let mut config = Config::default();
        config.providers.clear();
        let mut cfg = fake_provider_config(vec!["grok"], "blue");
        cfg.api_key = None;
        cfg.api_key_env = Some("AI_CLI_TEST_DEFINITELY_UNSET_KEY".to_string());
        config.providers.insert("xai".to_string(), cfg);
        let manager = ProviderManager::new(config, ModelTier::Fast).unwrap();
        let requested = vec!["grok".to_string()];
        let selection = manager.select_providers(ProviderRequest::Explicit(&requested));
        assert!(selection.providers.is_empty());
        let (_, reason) = &selection.skipped[0];
        assert!(reason
            .to_string()
            .contains("AI_CLI_TEST_DEFINITELY_UNSET_KEY"));
    }

    #[test]
    fn all_means_every_enabled_provider_in_a_stable_order() {
        // `-a` used to query only `[default].providers`, leaving out
        // openrouter/ollama/custom providers.
        let mut config = Config::default();
        config.providers.clear();
        config.default.providers = vec!["claude".to_string()];
        for (name, alias) in [("zeta", "z"), ("anthropic", "claude"), ("alpha", "a")] {
            config
                .providers
                .insert(name.to_string(), fake_provider_config(vec![alias], "white"));
        }
        let mut off = fake_provider_config(vec!["off"], "white");
        off.enabled = false;
        config.providers.insert("disabled".to_string(), off);
        let manager = ProviderManager::new(config, ModelTier::Fast).unwrap();
        let names: Vec<String> = manager
            .select_providers(ProviderRequest::All)
            .providers
            .into_iter()
            .map(|p| p.display_name)
            .collect();
        // [default].providers first, then the rest alphabetically.
        assert_eq!(names, ["CLAUDE", "A", "Z"]);
    }

    // -- Model routing ------------------------------------------------------

    /// A provider entry with an inline key (so auth never depends on the
    /// environment) listing `fast` and optionally `smart`.
    fn routed_provider(fast: &str, smart: Option<&str>, base_url: Option<&str>) -> ProviderConfig {
        ProviderConfig {
            enabled: true,
            api_key_env: None,
            api_key: Some("test-key".to_string()),
            default_model: fast.to_string(),
            fast_model: Some(fast.to_string()),
            smart_model: smart.map(String::from),
            aliases: Vec::new(),
            color: "white".to_string(),
            base_url: base_url.map(String::from),
            auth_mode: AuthMode::ApiKey,
        }
    }

    fn config_with(providers: Vec<(&str, ProviderConfig)>) -> Config {
        let mut config = Config::default();
        config.providers.clear();
        for (name, provider) in providers {
            config.providers.insert(name.to_string(), provider);
        }
        config
    }

    fn router_for(providers: Vec<(&str, ProviderConfig)>) -> ModelRouter {
        ModelRouter::new(Arc::new(config_with(providers)))
    }

    /// Route `model` the way the resolvers do, with genai's real name-based guess.
    fn route(router: &ModelRouter, model: &str) -> RouteDecision {
        let guess = AdapterKind::from_model(model).unwrap();
        router.route(model, guess)
    }

    fn openrouter() -> ProviderConfig {
        routed_provider(
            "google/gemini-3.1-flash-lite-preview",
            Some("anthropic/claude-opus-4-8"),
            Some("https://openrouter.ai/api/v1"),
        )
    }

    fn assert_key(auth: Option<AuthData>, expected: &str) {
        match auth {
            Some(AuthData::Key(key)) => assert_eq!(key, expected),
            other => panic!("expected AuthData::Key, got {:?}", other),
        }
    }

    #[test]
    fn slash_model_configured_under_openai_stays_on_openai() {
        // Real-world bug: a local vLLM configured as the openai provider was
        // sent to openrouter.ai (a third party) because the model contains '/'.
        let router = router_for(vec![
            (
                "openai",
                routed_provider(
                    "Qwen/Qwen2.5-7B-Instruct",
                    None,
                    Some("http://localhost:8000/v1/"),
                ),
            ),
            ("openrouter", openrouter()),
        ]);
        let r = route(&router, "Qwen/Qwen2.5-7B-Instruct");
        assert_eq!(r.provider_name.as_deref(), Some("openai"));
        assert_eq!(r.adapter_kind, AdapterKind::OpenAI);
        assert_eq!(
            r.endpoint_override.as_deref(),
            Some("http://localhost:8000/v1/")
        );
        assert!(!r.via_openrouter);
    }

    #[test]
    fn slash_model_configured_under_ollama_stays_on_ollama() {
        let router = router_for(vec![
            (
                "ollama",
                routed_provider(
                    "huihui_ai/qwen3:8b",
                    Some("hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M"),
                    Some("http://localhost:11434"),
                ),
            ),
            ("openrouter", openrouter()),
        ]);
        for model in [
            "huihui_ai/qwen3:8b",
            "hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M",
        ] {
            let r = route(&router, model);
            assert_eq!(r.provider_name.as_deref(), Some("ollama"), "{model}");
            assert_eq!(r.adapter_kind, AdapterKind::Ollama, "{model}");
            assert_eq!(
                r.endpoint_override.as_deref(),
                Some("http://localhost:11434/"),
                "{model}"
            );
            assert!(!r.via_openrouter, "{model}");
        }
    }

    #[test]
    fn unknown_slash_model_goes_to_openrouter_only_when_enabled() {
        let model = "meta-llama/llama-3.3-70b-instruct";

        let router = router_for(vec![("openrouter", openrouter())]);
        let r = route(&router, model);
        assert!(r.via_openrouter);
        assert_eq!(r.provider_name.as_deref(), Some("openrouter"));
        assert_eq!(r.adapter_kind, AdapterKind::OpenAI);
        assert_eq!(
            r.endpoint_override.as_deref(),
            Some("https://openrouter.ai/api/v1/")
        );
        assert_key(router.auth(&r), "test-key");

        let mut disabled = openrouter();
        disabled.enabled = false;
        let router = router_for(vec![("openrouter", disabled)]);
        let r = route(&router, model);
        assert!(!r.via_openrouter);
        assert_ne!(r.provider_name.as_deref(), Some("openrouter"));
    }

    #[test]
    fn models_configured_under_openrouter_route_there_even_when_genai_guesses_otherwise() {
        // genai guesses another adapter for "qwen/qwen3-32b" (Groq in 0.5,
        // its Ollama fallback in 0.7); configured under openrouter, it must
        // go to OpenRouter.
        let mut or = openrouter();
        or.smart_model = Some("qwen/qwen3-32b".to_string());
        or.enabled = false; // enabled only gates the unknown-model fallback
        let router = router_for(vec![("openrouter", or)]);
        assert_ne!(
            AdapterKind::from_model("qwen/qwen3-32b").unwrap(),
            AdapterKind::OpenAI
        );
        let r = route(&router, "qwen/qwen3-32b");
        assert!(r.via_openrouter);
        assert_eq!(r.adapter_kind, AdapterKind::OpenAI);
    }

    #[test]
    fn genai_namespaced_models_are_not_sent_to_openrouter() {
        // "adapter::model" is genai's explicit adapter pin; the '/' in the
        // model part must not divert it to OpenRouter.
        let router = router_for(vec![("openrouter", openrouter())]);
        let r = route(&router, "together::meta-llama/Llama-3-8b-chat-hf");
        assert!(!r.via_openrouter);
        assert_eq!(r.adapter_kind, AdapterKind::Together);
    }

    #[test]
    fn bedrock_style_ids_route_to_their_provider() {
        let bedrock = "https://bedrock-runtime.us-east-1.amazonaws.com/v1/";
        let arn =
            "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-opus-4-7";
        let router = router_for(vec![
            (
                "anthropic",
                routed_provider("us.anthropic.claude-opus-4-7", Some(arn), Some(bedrock)),
            ),
            ("openrouter", openrouter()),
        ]);
        for model in ["us.anthropic.claude-opus-4-7", arn] {
            let r = route(&router, model);
            assert_eq!(r.provider_name.as_deref(), Some("anthropic"), "{model}");
            assert_eq!(r.adapter_kind, AdapterKind::Anthropic, "{model}");
            assert_eq!(r.endpoint_override.as_deref(), Some(bedrock), "{model}");
            assert!(!r.via_openrouter, "{model}");
        }
    }

    #[test]
    fn ollama_base_url_is_the_server_root() {
        // genai 0.7's Ollama adapter speaks the native API (`/api/chat`)
        // from the root, so an OpenAI-compat `/v1` suffix is dropped.
        let ollama = AdapterKind::Ollama;
        assert_eq!(
            normalize_base_url("http://localhost:11434", ollama),
            "http://localhost:11434/"
        );
        assert_eq!(
            normalize_base_url("http://localhost:11434/", ollama),
            "http://localhost:11434/"
        );
        assert_eq!(
            normalize_base_url("http://localhost:11434/v1", ollama),
            "http://localhost:11434/"
        );
        assert_eq!(
            normalize_base_url("http://gpu-box:11434/v1/", ollama),
            "http://gpu-box:11434/"
        );
        // An explicit path is the user's choice; only the slash is added.
        assert_eq!(
            normalize_base_url("https://proxy.example/ollama", ollama),
            "https://proxy.example/ollama/"
        );
        // Other adapters never get a path appended.
        assert_eq!(
            normalize_base_url("http://localhost:8000", AdapterKind::OpenAI),
            "http://localhost:8000/"
        );
    }

    #[test]
    fn ollama_models_genai_misdetects_get_ollama_endpoint_and_auth() {
        // genai guesses Zai for "glm4:*" and Cohere for "command-r*". Without
        // a base_url, the endpoint used to stay on api.z.ai / api.cohere.com,
        // and auth fell back to ZAI_API_KEY / COHERE_API_KEY.
        let mut ollama = routed_provider("glm4:9b", Some("command-r"), None);
        ollama.api_key = None;
        let router = router_for(vec![("ollama", ollama)]);
        for model in ["glm4:9b", "command-r"] {
            assert_ne!(
                AdapterKind::from_model(model).unwrap(),
                AdapterKind::Ollama,
                "{model}"
            );
            let r = route(&router, model);
            assert_eq!(r.provider_name.as_deref(), Some("ollama"), "{model}");
            assert_eq!(r.adapter_kind, AdapterKind::Ollama, "{model}");
            assert_eq!(
                r.endpoint_override.as_deref(),
                Some("http://localhost:11434/"),
                "{model}"
            );
            assert_key(router.auth(&r), "ollama");
        }
    }

    #[test]
    fn mantle_hosts_are_recognised_by_host_only() {
        for url in [
            "https://bedrock-mantle.us-gov-west-1.api.aws/v1/",
            "https://BEDROCK-MANTLE.us-east-1.api.aws/openai/v1",
        ] {
            assert!(is_mantle_base_url(url), "{url}");
        }
        for url in [
            "https://bedrock-runtime.us-gov-west-1.amazonaws.com/",
            "https://api.openai.com/v1/",
            "https://proxy.example.com/bedrock-mantle.us-east-1.api.aws/v1/",
            "https://bedrock-mantle.us-east-1.api.aws.evil.example/v1/",
            "not a url",
        ] {
            assert!(!is_mantle_base_url(url), "{url}");
        }
    }

    #[test]
    fn mantle_urls_pick_the_protocol_for_unnamed_providers() {
        assert_eq!(
            mantle_adapter("https://bedrock-mantle.us-gov-west-1.api.aws/v1/"),
            Some(AdapterKind::OpenAI)
        );
        assert_eq!(
            mantle_adapter("https://bedrock-mantle.us-east-1.api.aws/openai/v1"),
            Some(AdapterKind::OpenAI)
        );
        assert_eq!(
            mantle_adapter("https://bedrock-mantle.us-gov-west-1.api.aws/anthropic/v1/"),
            Some(AdapterKind::Anthropic)
        );
        assert_eq!(mantle_adapter("https://api.openai.com/v1/"), None);

        // A custom-named Mantle provider routes its listed model through the
        // OpenAI adapter rather than genai's Ollama guess.
        let mantle = "https://bedrock-mantle.us-gov-west-1.api.aws/v1/";
        let config = config_with(vec![(
            "bedrock-openai",
            routed_provider("openai.gpt-5.6-terra", None, Some(mantle)),
        )]);
        let router = ModelRouter::new(Arc::new(config));
        let decision = route(&router, "openai.gpt-5.6-terra");
        assert_eq!(decision.provider_name.as_deref(), Some("bedrock-openai"));
        assert_eq!(decision.adapter_kind, AdapterKind::OpenAI);
    }

    #[test]
    fn custom_providers_are_openai_compatible_not_genais_ollama_guess() {
        let router = router_for(vec![(
            "together",
            routed_provider(
                "meta-llama/Llama-3.3-70B",
                None,
                Some("https://api.together.xyz/v1"),
            ),
        )]);
        let r = route(&router, "meta-llama/Llama-3.3-70B");
        assert_eq!(r.provider_name.as_deref(), Some("together"));
        assert_eq!(r.adapter_kind, AdapterKind::OpenAI);
        assert_eq!(
            r.endpoint_override.as_deref(),
            Some("https://api.together.xyz/v1/")
        );
        assert!(is_openai_api_base_url(Some(
            "https://my-res.openai.azure.com/openai/v1/"
        )));
    }

    #[test]
    fn openai_api_gpt_models_use_responses_with_reasoning_left_alone() {
        // genai 0.7 sends GPT-5+ to the Responses API, where tools work with
        // reasoning on, so tool requests there are not touched.
        let manager = ProviderManager::new(
            config_with(vec![("openai", routed_provider("gpt-6.1-sol", None, None))]),
            ModelTier::Fast,
        )
        .unwrap();
        let sol = &manager.providers["openai"];
        assert!(manager
            .tool_request_options(sol, Some(&ChatOptions::default()), true)
            .is_none());
        let router = router_for(vec![("openai", routed_provider("gpt-6.1-sol", None, None))]);
        assert_eq!(
            route(&router, "gpt-6.1-sol").adapter_kind,
            AdapterKind::OpenAIResp
        );

        // The `openai` provider pointed at someone else's endpoint (a proxy,
        // Azure, vLLM) stays on chat completions.
        let router = router_for(vec![(
            "openai",
            routed_provider("gpt-6.1-sol", None, Some("https://proxy.example.com/v1/")),
        )]);
        assert_eq!(
            route(&router, "gpt-6.1-sol").adapter_kind,
            AdapterKind::OpenAI
        );
        assert!(is_openai_api_base_url(Some("https://api.openai.com/v1/")));
        assert!(!is_openai_api_base_url(Some(
            "https://api.openai.com.evil.example/v1/"
        )));
    }

    #[test]
    fn tool_requests_to_mantle_turn_reasoning_off_unless_asked() {
        let mantle = "https://bedrock-mantle.us-gov-west-1.api.aws/v1/";
        let manager = ProviderManager::new(
            config_with(vec![
                (
                    "openai",
                    routed_provider("openai.gpt-5.6-terra", None, Some(mantle)),
                ),
                ("direct", routed_provider("gpt-5-nano", None, None)),
            ]),
            ModelTier::Fast,
        )
        .unwrap();
        let on_mantle = &manager.providers["openai"];
        let direct = &manager.providers["direct"];
        let plain = ChatOptions::default().with_capture_usage(true);

        let adjusted = manager
            .tool_request_options(on_mantle, Some(&plain), true)
            .expect("tools on Mantle get reasoning off");
        assert!(matches!(
            adjusted.reasoning_effort,
            Some(ReasoningEffort::Zero)
        ));
        assert_eq!(adjusted.capture_usage, Some(true), "other options kept");
        assert!(manager
            .tool_request_options(on_mantle, None, true)
            .is_some());

        // Claude on Mantle's Anthropic endpoint keeps its own thinking.
        let claude = ProviderManager::new(
            config_with(vec![(
                "anthropic",
                routed_provider(
                    "anthropic.claude-opus-5-5",
                    None,
                    Some("https://bedrock-mantle.us-gov-west-1.api.aws/anthropic/v1/"),
                ),
            )]),
            ModelTier::Fast,
        )
        .unwrap();
        assert!(claude
            .tool_request_options(&claude.providers["anthropic"], Some(&plain), true)
            .is_none());

        // No tools, an explicit effort, or a non-Mantle endpoint: unchanged.
        assert!(manager
            .tool_request_options(on_mantle, Some(&plain), false)
            .is_none());
        let high = plain.clone().with_reasoning_effort(ReasoningEffort::High);
        assert!(manager
            .tool_request_options(on_mantle, Some(&high), true)
            .is_none());
        assert!(manager
            .tool_request_options(direct, Some(&plain), true)
            .is_none());
    }

    #[test]
    fn xai_requests_leave_out_reasoning_none_and_keep_levels() {
        let manager = ProviderManager::new(
            config_with(vec![
                ("xai", routed_provider("grok-4.7", None, None)),
                ("openai", routed_provider("gpt-5-nano", None, None)),
            ]),
            ModelTier::Fast,
        )
        .unwrap();
        let xai = &manager.providers["xai"];
        let none = ChatOptions::default()
            .with_capture_usage(true)
            .with_reasoning_effort(ReasoningEffort::Zero);

        let adjusted = manager
            .xai_request_options(xai, Some(&none))
            .expect("xAI rejects reasoning_effort: none");
        assert!(adjusted.reasoning_effort.is_none());
        assert_eq!(adjusted.capture_usage, Some(true), "other options kept");

        // Also for a model picked at runtime with -m.
        let mut unlisted = xai.clone();
        unlisted.model = "grok-next".to_string();
        assert!(manager
            .xai_request_options(&unlisted, Some(&none))
            .is_some());

        // Real levels, no options and other providers: unchanged.
        let high = ChatOptions::default().with_reasoning_effort(ReasoningEffort::High);
        assert!(manager.xai_request_options(xai, Some(&high)).is_none());
        assert!(manager.xai_request_options(xai, None).is_none());
        assert!(manager
            .xai_request_options(&manager.providers["openai"], Some(&none))
            .is_none());
    }

    #[test]
    fn reasoning_labels_say_na_where_the_level_is_not_sent() {
        // The Bedrock client only needs its token variable to be set; PATH
        // always is, and nothing is sent.
        let mut bedrock = routed_provider(
            "us.amazon.nova-pro-v1:0",
            None,
            Some("https://bedrock-runtime.us-east-1.amazonaws.com"),
        );
        bedrock.api_key_env = Some("PATH".to_string());
        let manager = ProviderManager::new(
            config_with(vec![
                ("xai", routed_provider("grok-4.7", None, None)),
                ("openai", routed_provider("gpt-5-nano", None, None)),
                ("anthropic", routed_provider("claude-haiku-4-5", None, None)),
                ("google", routed_provider("gemini-3.5-flash", None, None)),
                ("bedrock", bedrock),
            ]),
            ModelTier::Fast,
        )
        .unwrap();
        let label = |name: &str, effort: ReasoningEffort| {
            let provider = manager.providers[name].clone();
            let key = provider.display_name.clone();
            let labels = manager.reasoning_labels(&[provider], &effort, "asked");
            labels[&key].clone()
        };
        assert_eq!(label("xai", ReasoningEffort::High), "asked");
        assert_eq!(label("xai", ReasoningEffort::Zero), "n/a");
        assert_eq!(label("xai", ReasoningEffort::Budget(4096)), "n/a");
        assert_eq!(label("openai", ReasoningEffort::Zero), "asked");
        assert_eq!(label("openai", ReasoningEffort::Budget(4096)), "n/a");
        assert_eq!(label("anthropic", ReasoningEffort::Budget(4096)), "asked");
        assert_eq!(label("google", ReasoningEffort::High), "asked");
        assert_eq!(label("google", ReasoningEffort::Zero), "n/a");
        assert_eq!(label("google", ReasoningEffort::Budget(4096)), "n/a");
        assert_eq!(label("bedrock", ReasoningEffort::High), "n/a");

        // Gemini 2.5 takes the budget itself.
        assert!(gemini_takes_thinking_level("gemini-3.1-pro-preview"));
        assert!(gemini_takes_thinking_level("gemma-4-31b-it"));
        assert!(!gemini_takes_thinking_level("gemini-2.5-flash"));
        assert!(!gemini_takes_thinking_level("gemini-flash-latest"));
    }

    #[test]
    fn a_model_picked_at_runtime_stays_on_its_provider() {
        // `-p gpt -m openai.gpt-5.4` against an OpenAI-compatible endpoint
        // (Bedrock Mantle): the ID isn't listed anywhere and genai guesses
        // Ollama from it, which used to send it to localhost:11434.
        let mantle = "https://bedrock-mantle.us-gov-west-1.api.aws/v1/";
        let mut gemma = routed_provider("google.gemma-4-31b", None, Some(mantle));
        gemma.api_key = Some("gemma-key".into());
        let router = router_for(vec![
            (
                "openai",
                routed_provider("openai.gpt-5.6-terra", None, Some(mantle)),
            ),
            ("gemma", gemma),
            ("ollama", routed_provider("qwen3:8b", None, None)),
        ]);
        let unlisted = "openai.gpt-5.4";
        assert_eq!(
            AdapterKind::from_model(unlisted).unwrap(),
            AdapterKind::Ollama
        );

        let id = router.model_for("openai", unlisted);
        assert_eq!(id, "openai::openai.gpt-5.4");
        let r = route(&router, &id);
        assert_eq!(r.provider_name.as_deref(), Some("openai"));
        assert_eq!(r.adapter_kind, AdapterKind::OpenAI);
        assert_eq!(r.endpoint_override.as_deref(), Some(mantle));
        assert_key(router.auth(&r), "test-key");

        // A provider name genai doesn't know: the adapter comes from the bare
        // model name, not from genai's guess on the namespaced string.
        let id = router.model_for("gemma", "claude-haiku-4-5");
        assert_eq!(id, "gemma::claude-haiku-4-5");
        let r = route(&router, &id);
        assert_eq!(r.provider_name.as_deref(), Some("gemma"));
        assert_eq!(r.adapter_kind, AdapterKind::Anthropic);
        assert_eq!(r.endpoint_override.as_deref(), Some(mantle));
        assert_key(router.auth(&r), "gemma-key");
    }

    #[test]
    fn listed_and_already_namespaced_models_are_sent_unchanged() {
        let router = router_for(vec![
            ("openai", routed_provider("gpt-5-nano", None, None)),
            ("anthropic", routed_provider("claude-opus-4-8", None, None)),
        ]);
        assert_eq!(router.model_for("openai", "gpt-5-nano"), "gpt-5-nano");
        assert_eq!(router.model_for("openai", "groq::llama"), "groq::llama");
        // Listed, but by another provider: namespace it to this one.
        assert_eq!(
            router.model_for("openai", "claude-opus-4-8"),
            "openai::claude-opus-4-8"
        );
        // Not a configured provider: nothing to route to, leave it to genai.
        assert_eq!(router.model_for("nope", "x"), "x");

        // genai adapter namespaces that aren't provider names fall through to
        // genai's own choice, as before.
        let r = route(&router, "groq::llama-3.1-8b-instant");
        assert_eq!(r.adapter_kind, AdapterKind::Groq);
        assert_eq!(r.provider_name, None);
    }

    #[test]
    fn gpt_pro_and_codex_models_keep_the_responses_api() {
        let router = router_for(vec![(
            "openai",
            routed_provider("gpt-5-nano", Some("gpt-5-pro"), None),
        )]);
        let r = route(&router, "gpt-5-pro");
        assert_eq!(r.adapter_kind, AdapterKind::OpenAIResp);
        assert_eq!(r.provider_name.as_deref(), Some("openai"));
        // genai's default endpoint for OpenAIResp is already OpenAI's.
        assert_eq!(r.endpoint_override, None);

        // genai 0.7 sends every GPT-5+ model to the Responses API.
        let r = route(&router, "gpt-5-nano");
        assert_eq!(r.adapter_kind, AdapterKind::OpenAIResp);

        // Unconfigured Responses-API models still use the openai provider's settings.
        let r = route(&router, "gpt-5.1-codex");
        assert_eq!(r.adapter_kind, AdapterKind::OpenAIResp);
        assert_eq!(r.provider_name.as_deref(), Some("openai"));
        assert_eq!(provider_name_for_adapter("OpenAIResp"), Some("openai"));
    }

    #[test]
    fn duplicate_model_names_resolve_deterministically() {
        let shared = "acme/shared-model";

        // Direct provider beats OpenRouter when both are enabled.
        let router = router_for(vec![
            (
                "openai",
                routed_provider(shared, None, Some("http://vllm:8000/v1")),
            ),
            ("openrouter", routed_provider(shared, None, None)),
        ]);
        assert_eq!(
            route(&router, shared).provider_name.as_deref(),
            Some("openai")
        );

        // Enabled beats disabled.
        let mut disabled = routed_provider(shared, None, Some("http://vllm:8000/v1"));
        disabled.enabled = false;
        let router = router_for(vec![
            ("openai", disabled),
            ("openrouter", routed_provider(shared, None, None)),
        ]);
        assert!(route(&router, shared).via_openrouter);
    }

    #[test]
    fn configured_provider_auth_wins_over_adapter_default() {
        let router = router_for(vec![(
            "anthropic",
            routed_provider("us.anthropic.claude-opus-4-7", None, None),
        )]);
        let r = route(&router, "us.anthropic.claude-opus-4-7");
        // No base_url: the corrected adapter's default endpoint replaces the
        // one genai picked for its (Ollama) guess.
        assert_eq!(
            r.endpoint_override.as_deref(),
            Some("https://api.anthropic.com/v1/")
        );
        assert_key(router.auth(&r), "test-key");
    }

    #[tokio::test]
    async fn default_base_urls_match_genai() {
        // default_base_url() mirrors genai's crate-private endpoint table; a
        // resolver-less client exposes those defaults.
        let client = Client::new().unwrap();
        for model in [
            "claude-haiku-4-5",
            "gpt-5-nano",
            "gpt-5-pro",
            "gemini-3.5-flash",
            "grok-4",
            "qwen3:8b",
        ] {
            let target = client.resolve_service_target(model).await.unwrap();
            assert_eq!(
                default_base_url(target.model.adapter_kind),
                Some(target.endpoint.base_url()),
                "{model}"
            );
        }
    }

    #[tokio::test]
    async fn genai_client_resolves_through_the_router() {
        // End to end through genai's resolver pipeline (no network).
        let config = config_with(vec![
            (
                "openai",
                routed_provider(
                    "Qwen/Qwen2.5-7B-Instruct",
                    Some("gpt-5-pro"),
                    Some("http://localhost:8000/v1"),
                ),
            ),
            (
                "ollama",
                routed_provider("qwen3:8b", None, Some("http://localhost:11434")),
            ),
            ("openrouter", openrouter()),
        ]);
        let manager = ProviderManager::new(config, ModelTier::Fast).unwrap();

        let target = manager
            .client
            .resolve_service_target("Qwen/Qwen2.5-7B-Instruct")
            .await
            .unwrap();
        assert_eq!(target.model.adapter_kind, AdapterKind::OpenAI);
        assert_eq!(target.endpoint.base_url(), "http://localhost:8000/v1/");
        assert_key(Some(target.auth), "test-key");

        let target = manager
            .client
            .resolve_service_target("gpt-5-pro")
            .await
            .unwrap();
        // genai picks the Responses API for it, but a local OpenAI-compatible
        // server isn't OpenAI's API, so it stays on chat completions.
        assert_eq!(target.model.adapter_kind, AdapterKind::OpenAI);
        assert_eq!(target.endpoint.base_url(), "http://localhost:8000/v1/");

        let target = manager
            .client
            .resolve_service_target("qwen3:8b")
            .await
            .unwrap();
        assert_eq!(target.model.adapter_kind, AdapterKind::Ollama);
        assert_eq!(target.endpoint.base_url(), "http://localhost:11434/");

        let target = manager
            .client
            .resolve_service_target("anthropic/claude-opus-4-8")
            .await
            .unwrap();
        assert_eq!(target.model.adapter_kind, AdapterKind::OpenAI);
        assert_eq!(target.endpoint.base_url(), "https://openrouter.ai/api/v1/");
    }
}
