use std::path::PathBuf;

/// The OpenAI-compatible gateway opencode v2 serves its models from.
pub const OPENCODE_GATEWAY: &str = "https://opencode.ai/inference/openai/v1";

/// The gateway reserved for an OpenCode Go subscription.
pub const OPENCODE_GO_GATEWAY: &str = "https://opencode.ai/inference/go/openai/v1";

/// The model rupi asks for when opencode mode names none.
///
/// One id both gateways serve. A `-free` id exists only on the ordinary gateway
/// and only inside a usage limit, so it is not a default a Go subscriber can
/// use. Any hardcoded id goes stale as the line-up turns over, so this is a
/// starting point and not a promise: `--list-opencode-models` names the rest.
pub const OPENCODE_DEFAULT_MODEL: &str = "deepseek-v4.1-flash";

/// The model Anthropic mode uses when the config names none.
pub const ANTHROPIC_DEFAULT_MODEL: &str = "claude-opus-5-5";

/// Configuration loaded from ~/.config/rupi.json
#[derive(Debug, Clone, Default, serde::Deserialize)]
pub struct RupiConfig {
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub model_tag: Option<String>,
    #[serde(rename = "opencode_api_key", default)]
    pub opencode_api_key: Option<String>,
    #[serde(rename = "opencode_provider", default)]
    pub opencode_provider: Option<String>,
    /// Use opencode's own signed-in account, without naming a key here.
    ///
    /// Opencode v2 no longer hands out a static key to paste: it signs in
    /// through a device-code flow and keeps a rotating token of its own. Setting
    /// this says "ask opencode", and leaves the credential where opencode can
    /// still refresh it.
    #[serde(rename = "opencode", default)]
    pub opencode: bool,

    /// Talk to Anthropic's own Messages API.
    ///
    /// Not an OpenAI-compatible endpoint: the protocol differs in the system
    /// prompt, the tool schemas, how a tool call and its result are carried,
    /// and the stream itself. Setting this points rupi at `api.anthropic.com`
    /// and picks the client that speaks it.
    #[serde(rename = "anthropic", default)]
    pub anthropic: bool,

    /// Other providers, by name, for a subagent to be sent to.
    ///
    /// A session runs on one provider. A task it hands to a subagent may belong
    /// somewhere else: a cheap model for a wide search, a stronger one for the
    /// part that has to be right, an account with quota left. Declaring them
    /// here means the agent names a provider and never handles a credential.
    #[serde(default)]
    pub providers: std::collections::BTreeMap<String, NamedProvider>,
}

/// A provider a subagent can be sent to by name.
///
/// `opencode` and `anthropic` take their endpoint and credential from what this
/// machine is signed in to; anything else names its own. `api_key` accepts the
/// same forms the top-level key does, so a value can stay in the environment or
/// behind a command rather than in the file.
#[derive(Debug, Clone, Default, serde::Deserialize)]
pub struct NamedProvider {
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default, alias = "model_tag")]
    pub model: Option<String>,
    #[serde(default)]
    pub opencode: bool,
    #[serde(default)]
    pub anthropic: bool,
}

impl RupiConfig {
    pub fn load() -> Result<Self, String> {
        let path = config_path().ok_or_else(|| "Could not determine home directory".to_string())?;
        Self::load_from(&path)
    }

    /// Load and validate the config at an explicit path.
    ///
    /// Split out from `load` so the real resolution, parsing, and validation can be
    /// tested. Previously the only test hand-rolled a `serde_json::from_str` and
    /// never called this code at all, so every error message and every validation
    /// rule here was uncovered.
    /// Read the file without asking whether it can run a session on its own.
    ///
    /// The three session fields are commonly given on the command line instead,
    /// and a file that holds only a `providers` map is a valid file. Validating
    /// it as a session config throws the map away and reports nothing.
    pub fn parse_unvalidated(path: &std::path::Path) -> Result<Self, String> {
        let contents = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
        serde_json::from_str(&contents)
            .map_err(|e| format!("Failed to parse {}: {}", path.display(), e))
    }

    pub fn load_from(path: &std::path::Path) -> Result<Self, String> {
        if !path.exists() {
            return Err(format!(
                "Config file not found at {}. Create it with:\n{{\n  \"base_url\": \"...\",\n  \"api_key\": \"...\",\n  \"model_tag\": \"...\"\n}}",
                path.display()
            ));
        }
        let contents = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
        let config: RupiConfig = serde_json::from_str(&contents)
            .map_err(|e| format!("Failed to parse {}: {}", path.display(), e))?;

        // Opencode mode brings its own base URL and its own credential, so the
        // three standard fields are not the ones that have to be there.
        if config.is_opencode() {
            return Ok(config);
        }

        if config.base_url.as_deref().unwrap_or("").is_empty() {
            return Err("base_url cannot be empty in config".into());
        }
        if config.api_key.as_deref().unwrap_or("").is_empty() {
            return Err("api_key cannot be empty in config".into());
        }
        if config.model_tag.as_deref().unwrap_or("").is_empty() {
            return Err("model_tag cannot be empty in config".into());
        }
        Ok(config)
    }

    /// Resolve the effective API key — uses opencode_api_key if present.
    pub fn effective_api_key(&self) -> &str {
        self.opencode_api_key
            .as_deref()
            .unwrap_or(self.api_key.as_deref().unwrap_or(""))
    }

    /// Whether this config asks for Anthropic's own API.
    pub fn is_anthropic(&self) -> bool {
        self.anthropic
            || self
                .base_url
                .as_deref()
                .is_some_and(crate::provider::anthropic::is_anthropic_url)
    }

    /// Whether this config asks for opencode's hosted models.
    pub fn is_opencode(&self) -> bool {
        self.opencode || self.opencode_api_key.is_some()
    }

    /// Resolve the effective base URL — an opencode gateway in opencode mode.
    ///
    /// Opencode v2 serves inference under `/inference`, in two gateways: one for
    /// the models any account may call, one for an OpenCode Go subscription. The
    /// `zen` URLs this used to choose between are retired, and the old `go` one
    /// now refuses any request that carries no `x-opencode-session` header,
    /// which is not a header rupi sends. As before, opencode mode answers with
    /// its own gateway and not with a `base_url` left in the file.
    pub fn effective_base_url(&self) -> &str {
        if self.is_opencode() {
            return opencode_gateway(self.opencode_provider.as_deref());
        }
        if self.anthropic && self.base_url.is_none() {
            return crate::provider::anthropic::DEFAULT_BASE_URL;
        }
        self.base_url.as_deref().unwrap_or("")
    }
}

/// The gateway a provider name selects.
///
/// `zen` is accepted and answered with the ordinary gateway: it names a service
/// that no longer exists, and refusing an old config file outright would be a
/// worse answer than serving the models that replaced it.
pub fn opencode_gateway(provider: Option<&str>) -> &'static str {
    opencode_gateway_named(provider, None)
}

/// The gateway for a signed-in account, when no provider was named.
pub fn opencode_gateway_for(account: &crate::opencode_auth::Account) -> &'static str {
    if account.go {
        OPENCODE_GO_GATEWAY
    } else {
        OPENCODE_GATEWAY
    }
}

/// The gateway a provider name selects, or the one the account is entitled to.
///
/// A named provider wins: it is the user's own choice, and the way to reach the
/// other gateway on purpose. With nothing named, `go` decides. Defaulting to
/// the ordinary gateway for a Go subscriber refuses the models the subscription
/// pays for, with a 402 about an empty balance.
pub fn opencode_gateway_named(provider: Option<&str>, go: Option<bool>) -> &'static str {
    match opencode_provider_id(provider, go) {
        "opencode-go" => OPENCODE_GO_GATEWAY,
        _ => OPENCODE_GATEWAY,
    }
}

/// The provider this run uses, as both gateways and catalogs name it.
///
/// One normalisation for the gateway and the model list, so the list cannot
/// name models the gateway will not serve. `zen` named a retired service and
/// resolves to the ordinary provider.
pub fn opencode_provider_id(provider: Option<&str>, go: Option<bool>) -> &'static str {
    match provider.map(str::trim) {
        Some("go" | "opencode-go") => "opencode-go",
        Some("opencode" | "zen") => "opencode",
        // Nothing named, or a name this version does not know: the account
        // decides, because only one of the two gateways will bill it.
        _ => {
            if go == Some(true) {
                "opencode-go"
            } else {
                "opencode"
            }
        }
    }
}

/// Return the path to ~/.config/rupi.json
pub fn config_path() -> Option<PathBuf> {
    let home = dirs::home_dir()?;
    Some(home.join(".config").join("rupi.json"))
}

/// Return the path to ~/.config/rupi/skills/
pub fn skills_dir() -> Option<PathBuf> {
    let home = dirs::home_dir()?;
    Some(home.join(".config").join("rupi").join("skills"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_path() {
        let path = config_path();
        assert!(path.is_some());
        let p = path.unwrap();
        assert!(p.ends_with(".config/rupi.json"));
    }

    #[test]
    fn test_skills_dir() {
        let path = skills_dir();
        assert!(path.is_some());
        let p = path.unwrap();
        assert!(p.ends_with(".config/rupi/skills"));
    }

    fn scratch_config(name: &str, body: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rupi-config-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rupi.json");
        std::fs::write(&path, body).unwrap();
        path
    }

    #[test]
    fn load_from_accepts_a_complete_config() {
        let path = scratch_config(
            "valid",
            r#"{"base_url":"https://api.test/v1","api_key":"sk-test","model_tag":"m"}"#,
        );
        let config = RupiConfig::load_from(&path).unwrap();
        assert_eq!(config.base_url.as_deref(), Some("https://api.test/v1"));
        assert_eq!(config.api_key.as_deref(), Some("sk-test"));
        assert_eq!(config.model_tag.as_deref(), Some("m"));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn load_from_reports_a_missing_file_with_a_usable_message() {
        let missing = std::env::temp_dir().join("rupi-config-does-not-exist.json");
        let _ = std::fs::remove_file(&missing);
        let error = RupiConfig::load_from(&missing).unwrap_err();
        assert!(error.contains("Config file not found"), "{}", error);
        // The message has to show the user what to write, not just complain.
        assert!(error.contains("base_url"), "{}", error);
        assert!(error.contains("api_key"), "{}", error);
        assert!(error.contains("model_tag"), "{}", error);
    }

    #[test]
    fn load_from_rejects_malformed_json() {
        let path = scratch_config("malformed", "{not json");
        let error = RupiConfig::load_from(&path).unwrap_err();
        assert!(error.contains("Failed to parse"), "{}", error);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn load_from_validates_every_required_field() {
        let cases = [
            (
                r#"{"base_url":"","api_key":"k","model_tag":"m"}"#,
                "base_url",
            ),
            (r#"{"api_key":"k","model_tag":"m"}"#, "base_url"),
            (
                r#"{"base_url":"u","api_key":"","model_tag":"m"}"#,
                "api_key",
            ),
            (r#"{"base_url":"u","model_tag":"m"}"#, "api_key"),
            (
                r#"{"base_url":"u","api_key":"k","model_tag":""}"#,
                "model_tag",
            ),
            (r#"{"base_url":"u","api_key":"k"}"#, "model_tag"),
        ];
        for (body, expected) in cases {
            let path = scratch_config("invalid", body);
            let error = RupiConfig::load_from(&path).unwrap_err();
            assert!(
                error.contains(expected),
                "{} did not report {}: {}",
                body,
                expected,
                error
            );
            let _ = std::fs::remove_dir_all(path.parent().unwrap());
        }
    }

    #[test]
    fn an_opencode_key_bypasses_the_standard_fields() {
        let path = scratch_config("opencode", r#"{"opencode_api_key":"oc-test"}"#);
        let config = RupiConfig::load_from(&path).unwrap();
        assert_eq!(config.opencode_api_key.as_deref(), Some("oc-test"));
        assert!(config.base_url.is_none());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn test_load_partial_config_succeeds_with_defaults() {
        // With only base_url, the other fields default to None
        let config: RupiConfig =
            serde_json::from_str(r#"{"base_url":"https://example.com"}"#).unwrap();
        assert_eq!(config.base_url.as_deref(), Some("https://example.com"));
        assert_eq!(config.api_key, None);
        assert_eq!(config.model_tag, None);
        assert_eq!(config.opencode_api_key, None);
    }

    #[test]
    fn test_config_empty_validation() {
        let config = RupiConfig {
            base_url: Some("".into()),
            api_key: Some("sk-test".into()),
            model_tag: Some("gpt-4".into()),
            opencode_api_key: None,
            opencode_provider: None,
            opencode: false,
            anthropic: false,
            providers: Default::default(),
        };
        assert!(config.base_url.as_deref().unwrap_or("").is_empty());
    }

    #[test]
    fn test_opencode_config_overrides() {
        let config = RupiConfig {
            base_url: Some("https://old.example.com".into()),
            api_key: Some("old-key".into()),
            model_tag: Some("old-model".into()),
            opencode_api_key: Some("oc_key".into()),
            opencode_provider: Some("go".into()),
            opencode: false,
            anthropic: false,
            providers: Default::default(),
        };
        assert_eq!(config.effective_api_key(), "oc_key");
        assert_eq!(config.effective_base_url(), OPENCODE_GO_GATEWAY);
    }

    #[test]
    fn test_opencode_config_omits_standard_fields() {
        // Simulate a config that has ONLY opencode fields (what the user would write)
        let config = RupiConfig {
            base_url: None,
            api_key: None,
            model_tag: None,
            opencode_api_key: Some("oc_key".into()),
            opencode_provider: Some("zen".into()),
            opencode: false,
            anthropic: false,
            providers: Default::default(),
        };
        assert_eq!(config.effective_api_key(), "oc_key");
        // `zen` named a service that no longer exists.
        assert_eq!(config.effective_base_url(), OPENCODE_GATEWAY);
    }

    #[test]
    fn test_opencode_config_defaults() {
        let config = RupiConfig {
            base_url: Some("https://old.example.com".into()),
            api_key: Some("old-key".into()),
            model_tag: Some("old-model".into()),
            opencode_api_key: None,
            opencode_provider: None,
            opencode: false,
            anthropic: false,
            providers: Default::default(),
        };
        assert_eq!(config.effective_api_key(), "old-key");
        assert_eq!(config.effective_base_url(), "https://old.example.com");
        assert!(!config.is_opencode());
    }

    #[test]
    fn the_account_picks_the_gateway_when_no_provider_is_named() {
        // The two gateways bill different places. Sending a Go subscriber to
        // the ordinary one is answered 402 about an empty balance, for a model
        // the subscription pays for.
        assert_eq!(
            opencode_gateway_named(None, Some(true)),
            "https://opencode.ai/inference/go/openai/v1"
        );
        assert_eq!(
            opencode_gateway_named(None, Some(false)),
            "https://opencode.ai/inference/openai/v1"
        );
        // Nothing known is not the same as known to have no subscription, but
        // the ordinary gateway is the one that refuses with a message naming
        // the subscription, so it is the safer of the two to guess.
        assert_eq!(
            opencode_gateway_named(None, None),
            "https://opencode.ai/inference/openai/v1"
        );
    }

    #[test]
    fn a_named_provider_beats_the_account() {
        // Naming one is how the other gateway is reached on purpose.
        assert_eq!(
            opencode_gateway_named(Some("opencode"), Some(true)),
            "https://opencode.ai/inference/openai/v1"
        );
        assert_eq!(
            opencode_gateway_named(Some("opencode-go"), Some(false)),
            "https://opencode.ai/inference/go/openai/v1"
        );
        assert_eq!(
            opencode_gateway_named(Some("go"), None),
            "https://opencode.ai/inference/go/openai/v1"
        );
    }

    #[test]
    fn the_catalog_and_the_gateway_agree_on_the_provider() {
        // One normalisation for both, or `--list-opencode-models` names models
        // the gateway refuses. The old code mapped everything except `zen` to
        // the Go catalog, so a user without a subscription was shown a list
        // they could not call.
        for (named, go) in [
            (None, Some(true)),
            (None, Some(false)),
            (None, None),
            (Some("go"), None),
            (Some("opencode-go"), Some(false)),
            (Some("opencode"), Some(true)),
            (Some("zen"), Some(true)),
            (Some("something-new"), Some(true)),
        ] {
            let id = opencode_provider_id(named, go);
            let gateway = opencode_gateway_named(named, go);
            let expected = if id == "opencode-go" {
                OPENCODE_GO_GATEWAY
            } else {
                OPENCODE_GATEWAY
            };
            assert_eq!(gateway, expected, "{:?} {:?} -> {}", named, go, id);
        }
        assert_eq!(opencode_provider_id(Some("zen"), None), "opencode");
    }

    #[test]
    fn the_default_model_is_one_both_gateways_serve() {
        // A `-free` id exists only on the ordinary gateway, inside a usage
        // limit, so it is not a default a Go subscriber can use.
        assert_eq!(OPENCODE_DEFAULT_MODEL, "deepseek-v4.1-flash");
        assert!(!OPENCODE_DEFAULT_MODEL.ends_with("-free"));
    }

    #[test]
    fn the_v2_gateways_are_the_urls_opencode_serves() {
        // Spelled out, not compared against the constants: a test that reads
        // `effective_base_url() == OPENCODE_GATEWAY` passes whatever the
        // constant says, including the retired `zen` paths it replaced.
        assert_eq!(OPENCODE_GATEWAY, "https://opencode.ai/inference/openai/v1");
        assert_eq!(
            OPENCODE_GO_GATEWAY,
            "https://opencode.ai/inference/go/openai/v1"
        );
        assert_eq!(
            opencode_gateway(None),
            "https://opencode.ai/inference/openai/v1"
        );
        assert_eq!(
            opencode_gateway(Some("opencode-go")),
            "https://opencode.ai/inference/go/openai/v1"
        );
        // A retired name is served, not refused.
        assert_eq!(
            opencode_gateway(Some("zen")),
            "https://opencode.ai/inference/openai/v1"
        );
    }

    #[test]
    fn the_default_opencode_gateway_is_the_one_any_account_may_call() {
        // Not the Go gateway: a subscription is what that one answers to, and
        // defaulting there refuses every account that does not hold one.
        let config = RupiConfig {
            base_url: None,
            api_key: None,
            model_tag: None,
            opencode_api_key: Some("k".into()),
            opencode_provider: None,
            opencode: false,
            anthropic: false,
            providers: Default::default(),
        };
        assert_eq!(config.effective_base_url(), OPENCODE_GATEWAY);
    }

    #[test]
    fn opencode_mode_needs_no_key_in_the_file() {
        // Opencode v2 hands out no static key to paste. `"opencode": true` is
        // the whole configuration, and the credential comes from opencode.
        let path = scratch_config("opencode-true", r#"{"opencode":true}"#);
        let config = RupiConfig::load_from(&path).expect("opencode mode needs no other field");
        assert!(config.is_opencode());
        assert_eq!(config.effective_api_key(), "");
        assert_eq!(config.effective_base_url(), OPENCODE_GATEWAY);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_go_subscription_is_named_by_its_provider() {
        for provider in ["go", "opencode-go", " go "] {
            let config = RupiConfig {
                base_url: None,
                api_key: None,
                model_tag: None,
                opencode_api_key: None,
                opencode_provider: Some(provider.into()),
                opencode: true,
                anthropic: false,
                providers: Default::default(),
            };
            assert_eq!(
                config.effective_base_url(),
                OPENCODE_GO_GATEWAY,
                "{}",
                provider
            );
        }
    }
}
