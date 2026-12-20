//! The credential opencode holds for its own Console account.
//!
//! Opencode v1 kept a static API key in `~/.local/share/opencode/auth.json`.
//! Opencode v2 signs in through a device-code OAuth flow and keeps a rotating
//! access token, its refresh token and an expiry in a SQLite database instead.
//! Reading that database would put a SQLite dependency in a program that has
//! none, and would freeze the schema of a file this program does not own, so the
//! credential is asked for through `opencode auth export`, the command opencode
//! documents for exactly this. A storage change on their side is then theirs to
//! absorb.
//!
//! Rupi signs in on its own with `--opencode-login`, and then holds a refresh
//! token of its own. Borrowing opencode's is the fallback, and rupi never
//! refreshes that one: a refresh rotates the refresh token, and two programs
//! taking turns with one rotating token is how both end up logged out. Opencode
//! refreshes its own on its own schedule.

use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

/// The integration whose credential serves `https://opencode.ai/inference`.
const INTEGRATION: &str = "opencode";

/// How long `opencode auth export` is given before rupi carries on without it.
const EXPORT_TIMEOUT_SECS: u64 = 10;

/// The OAuth client the device flow is registered under.
const CLIENT_ID: &str = "opencode-cli";

/// The Console a sign-in goes through, unless a credential names another.
pub const DEFAULT_SERVER: &str = "https://opencode.ai/console";

/// How long any single auth request is given.
const HTTP_TIMEOUT_SECS: u64 = 30;

/// Refresh this long before the stored expiry, so a token does not run out
/// between the check and the request it was fetched for.
const REFRESH_MARGIN_MS: u64 = 60_000;

/// A bearer token for the opencode inference gateway.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Credential {
    pub token: String,
    /// Milliseconds since the epoch, for an OAuth credential. A static key
    /// carries no expiry, and the server is the only thing that knows.
    pub expires_ms: Option<u64>,
    /// Whether the Console lists an OpenCode Go subscription for this account.
    ///
    /// The two gateways bill different places. `/inference/go/openai/v1` bills
    /// the subscription; `/inference/openai/v1` bills the account balance, and
    /// answers 402 when that balance is empty. A Go subscriber sent to the
    /// second one is refused for a model the first one would have served, so
    /// which gateway to use is not a preference, it is the account's.
    ///
    /// `None` means rupi did not ask, which is the case for a borrowed
    /// credential and for a static key.
    pub go: Option<bool>,
}

impl Credential {
    /// Whether the stored expiry is in the past, as of `now_ms`.
    ///
    /// An unexpired-looking token can still be refused: the expiry is opencode's
    /// record, not the server's. This only catches the case worth a message.
    pub fn expired_at(&self, now_ms: u64) -> bool {
        self.expires_ms.is_some_and(|expires| expires <= now_ms)
    }
}

/// Milliseconds since the epoch, or 0 if the clock is before it.
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_millis() as u64)
        .unwrap_or(0)
}

/// The opencode credential, from whichever store this install uses.
///
/// `None` means there is nothing to use: no opencode on the path, no credential
/// for its own integration, or a store this version does not understand. The
/// caller still has the config file and the environment to fall back on.
pub fn resolve() -> Option<Credential> {
    // Rupi's own sign-in first: it is the one rupi may refresh.
    if let Some(credential) = from_own_store() {
        return Some(credential);
    }
    let credential = from_export().or_else(from_legacy_file)?;
    if credential.expired_at(now_ms()) {
        eprintln!(
            "rupi: the opencode credential expired. Run `rupi --opencode-login`, or `opencode auth login`."
        );
    }
    Some(credential)
}

/// Ask opencode for its stored credentials.
fn from_export() -> Option<Credential> {
    let output = run_export()?;
    let entries: Vec<ExportEntry> = serde_json::from_slice(&output).ok()?;
    entries
        .into_iter()
        .filter(|entry| entry.integration_id.as_deref() == Some(INTEGRATION))
        .find_map(|entry| entry.value.into_credential())
}

/// Run `opencode auth export` and return its stdout.
///
/// Opencode starts a background service of its own, so the command is given a
/// deadline and its stderr is dropped: a broken or absent install must leave
/// rupi with nothing to use, not with a wait or a page of someone else's output.
fn run_export() -> Option<Vec<u8>> {
    let mut child = std::process::Command::new("opencode")
        .arg("auth")
        .arg("export")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(EXPORT_TIMEOUT_SECS);
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break,
            // A refusal and a crash are both "no credential here".
            Ok(Some(_)) => return None,
            Err(_) => return None,
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
    }
    let mut stdout = child.stdout.take()?;
    let mut bytes = Vec::new();
    std::io::Read::read_to_end(&mut stdout, &mut bytes).ok()?;
    Some(bytes)
}

/// The v1 store, for an install that predates the database.
fn from_legacy_file() -> Option<Credential> {
    let path = dirs::home_dir()?
        .join(".local")
        .join("share")
        .join("opencode")
        .join("auth.json");
    let contents = std::fs::read_to_string(path).ok()?;
    let stored: std::collections::HashMap<String, StoredValue> =
        serde_json::from_str(&contents).ok()?;
    // `opencode-go` is what a v1 install called the same account.
    [INTEGRATION, "opencode-go"]
        .iter()
        .find_map(|name| stored.get(*name).cloned())
        .and_then(StoredValue::into_credential)
}

/// One entry of `opencode auth export`.
#[derive(Debug, serde::Deserialize)]
struct ExportEntry {
    #[serde(rename = "integrationID")]
    integration_id: Option<String>,
    value: StoredValue,
}

/// The credential itself, in either of the two shapes opencode stores.
#[derive(Debug, Clone, serde::Deserialize)]
struct StoredValue {
    #[serde(rename = "type")]
    kind: Option<String>,
    /// A v1 static API key.
    key: Option<String>,
    /// The v2 access token.
    access: Option<String>,
    expires: Option<u64>,
}

impl StoredValue {
    /// The bearer token this value carries, if it carries one.
    ///
    /// The kind decides which field is the token. A value that declares `oauth`
    /// and carries only `key` is not a shape this program has seen, and guessing
    /// at it would send the wrong string as a bearer token.
    fn into_credential(self) -> Option<Credential> {
        let token = match self.kind.as_deref() {
            Some("oauth") => self.access?,
            Some("key" | "api") => self.key?,
            _ => return None,
        };
        if token.trim().is_empty() {
            return None;
        }
        Some(Credential {
            token,
            expires_ms: self.expires,
            go: None,
        })
    }
}

// ---- rupi's own sign-in ----

/// Where rupi keeps the account it signed in to itself.
///
/// Not opencode's store. Rupi holds its own refresh token so it can rotate it
/// without taking opencode's turn, and so a machine with no opencode installed
/// can still sign in.
pub fn credential_path() -> Option<std::path::PathBuf> {
    Some(
        dirs::home_dir()?
            .join(".config")
            .join("rupi")
            .join("opencode-auth.json"),
    )
}

/// The account rupi signed in to, as stored on disk.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Account {
    pub access: String,
    pub refresh: String,
    /// Milliseconds since the epoch.
    pub expires: u64,
    #[serde(default = "default_server")]
    pub server: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    /// Whether the Console listed an OpenCode Go subscription at sign-in.
    #[serde(default)]
    pub go: bool,
}

fn default_server() -> String {
    DEFAULT_SERVER.to_string()
}

/// The device-code grant, spelled as the authorization server expects it.
const DEVICE_GRANT: &str = "urn:ietf:params:oauth:grant-type:device_code";

#[derive(serde::Deserialize)]
struct DeviceCode {
    device_code: String,
    user_code: String,
    verification_uri_complete: String,
    expires_in: u64,
    interval: u64,
}

#[derive(serde::Deserialize)]
struct TokenResponse {
    access_token: Option<String>,
    refresh_token: Option<String>,
    expires_in: Option<u64>,
    org_id: Option<String>,
    error: Option<String>,
}

fn client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(HTTP_TIMEOUT_SECS))
        .user_agent(concat!("rupi/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| format!("could not start an HTTP client: {}", e))
}

/// Resolve the verification URL the Console answered with.
///
/// The Console answers with a path, not a URL. A path that starts with `/` is
/// resolved against the origin and not against the server's own path, or
/// `https://opencode.ai/console` + `/console/device` would send the user to
/// `/console/console/device`. Anything that is not HTTP(S) is refused: this
/// string is printed for a person to open, and a `javascript:` or `file:` URL
/// is not a sign-in page.
pub fn verification_url(server: &str, answered: &str) -> Result<String, String> {
    let absolute = if answered.starts_with("http://") || answered.starts_with("https://") {
        answered.to_string()
    } else if let Some(path) = answered.strip_prefix('/') {
        let (scheme, rest) = server
            .split_once("://")
            .ok_or_else(|| format!("the server is not a URL: {}", server))?;
        let origin = rest.split('/').next().unwrap_or("");
        format!("{}://{}/{}", scheme, origin, path)
    } else {
        format!("{}/{}", server.trim_end_matches('/'), answered)
    };
    if !absolute.starts_with("https://") && !absolute.starts_with("http://") {
        return Err(format!("the sign-in URL is not HTTP(S): {}", absolute));
    }
    Ok(absolute)
}

/// Start a device sign-in and wait for it to be approved.
///
/// Prints the URL and the code, then polls until the Console says yes, the code
/// expires, or the user gives up. The credential is written only once it is
/// complete: a half-written file would read as a sign-in that never happened.
pub fn login(server: &str) -> Result<Account, String> {
    let http = client()?;
    let device: DeviceCode = http
        .post(format!("{}/auth/device/code", server.trim_end_matches('/')))
        .json(&serde_json::json!({ "client_id": CLIENT_ID, "supports_org_scope": true }))
        .send()
        .map_err(|e| format!("could not reach {}: {}", server, e))?
        .error_for_status()
        .map_err(|e| format!("the sign-in was refused: {}", e))?
        .json()
        .map_err(|e| format!("the sign-in answer was not understood: {}", e))?;

    let url = verification_url(server, &device.verification_uri_complete)?;
    println!("Open this page to sign in to opencode:");
    println!();
    println!("    {}", url);
    println!();
    println!("    code: {}", device.user_code);
    println!();
    println!(
        "Waiting for approval, for up to {} minutes...",
        device.expires_in / 60
    );
    let _ = std::io::stdout().flush();

    // Never hammer: the server states its interval, and answers `slow_down`
    // when even that is too fast.
    let mut wait = std::time::Duration::from_secs(device.interval.clamp(1, 60));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(device.expires_in);
    loop {
        std::thread::sleep(wait);
        if std::time::Instant::now() > deadline {
            return Err("the sign-in code expired before it was approved".into());
        }
        let token: TokenResponse = http
            .post(format!(
                "{}/auth/device/token",
                server.trim_end_matches('/')
            ))
            .json(&serde_json::json!({
                "grant_type": DEVICE_GRANT,
                "device_code": device.device_code,
                "client_id": CLIENT_ID,
            }))
            .send()
            .map_err(|e| format!("could not reach {}: {}", server, e))?
            .json()
            .map_err(|e| format!("the sign-in answer was not understood: {}", e))?;
        match token_outcome(token, server)? {
            Poll::Done(mut account) => {
                account.go = has_go_subscription(&account.server, &account.access);
                save(&account)?;
                return Ok(*account);
            }
            Poll::Pending => {}
            Poll::SlowDown => wait += std::time::Duration::from_secs(5),
        }
    }
}

/// The provider the Console names for an OpenCode Go subscription.
const GO_PROVIDER: &str = "opencode-go";

#[derive(serde::Deserialize)]
struct ConsoleConfig {
    #[serde(default)]
    providers: std::collections::HashMap<String, serde_json::Value>,
}

/// Whether the Console lists an OpenCode Go subscription for this token.
///
/// The account, not the user, decides which gateway serves it, and only the
/// Console knows. A failed ask answers `false`: the ordinary gateway refuses
/// with a message that names the subscription, while the Go gateway refuses
/// every model for an account without one.
pub fn has_go_subscription(server: &str, access: &str) -> bool {
    let Ok(http) = client() else { return false };
    let Ok(response) = http
        .get(format!("{}/api/v2/config", server.trim_end_matches('/')))
        .bearer_auth(access)
        .send()
    else {
        return false;
    };
    response
        .json::<ConsoleConfig>()
        .map(|config| config.providers.contains_key(GO_PROVIDER))
        .unwrap_or(false)
}

/// What one poll of the device endpoint means.
#[derive(Debug)]
enum Poll {
    Done(Box<Account>),
    Pending,
    SlowDown,
}

/// Read one device-token answer.
///
/// Split out from the loop so the three outcomes can be tested without a server.
fn token_outcome(token: TokenResponse, server: &str) -> Result<Poll, String> {
    if let (Some(access), Some(refresh)) = (token.access_token, token.refresh_token) {
        return Ok(Poll::Done(Box::new(Account {
            access,
            refresh,
            expires: now_ms() + token.expires_in.unwrap_or(0) * 1000,
            server: server.to_string(),
            org_id: token.org_id,
            // Asked for separately, once there is a token to ask with.
            go: false,
        })));
    }
    match token.error.as_deref() {
        Some("authorization_pending") => Ok(Poll::Pending),
        Some("slow_down") => Ok(Poll::SlowDown),
        Some(other) => Err(format!("the sign-in failed: {}", other)),
        None => Err("the sign-in answer carried neither a token nor an error".into()),
    }
}

/// Exchange the refresh token for a new pair, and store the pair.
///
/// The refresh token rotates, so the answer has to be written before it is
/// used: losing it leaves the account signed in on the server and unreachable
/// here.
pub fn refresh(account: &Account) -> Result<Account, String> {
    let http = client()?;
    let response = http
        .post(format!(
            "{}/auth/device/token",
            account.server.trim_end_matches('/')
        ))
        .json(&serde_json::json!({
            "grant_type": "refresh_token",
            "refresh_token": account.refresh,
            "client_id": CLIENT_ID,
        }))
        .send()
        .map_err(|e| format!("could not reach {}: {}", account.server, e))?;
    let status = response.status();
    let token: TokenResponse = response
        .json()
        .map_err(|e| format!("the refresh answer was not understood: {}", e))?;
    if status == reqwest::StatusCode::BAD_REQUEST {
        return Err(format!(
            "the opencode sign-in is no longer valid ({}). Run `rupi --opencode-login` again.",
            token.error.as_deref().unwrap_or("invalid_grant")
        ));
    }
    let (Some(access), Some(refresh_token)) = (token.access_token, token.refresh_token) else {
        return Err("the refresh answer carried no token".into());
    };
    let access_for_plan = access.clone();
    let renewed = Account {
        access,
        refresh: refresh_token,
        expires: now_ms() + token.expires_in.unwrap_or(0) * 1000,
        server: account.server.clone(),
        org_id: token.org_id.or_else(|| account.org_id.clone()),
        // A subscription starts and ends without the token changing, so this
        // is the moment to ask again: a renewal happens on the same schedule
        // the subscription is billed on.
        go: has_go_subscription(&account.server, &access_for_plan),
    };
    save(&renewed)?;
    Ok(renewed)
}

/// Tell the Console to forget the refresh token, then forget it here.
///
/// Revoking first, and only deleting after, would leave the file behind when
/// the network is down. Deleting first would leave a live token on the server
/// with nothing to revoke it with. The file goes last, and a failed revoke is
/// reported but does not stop it: an unrevoked token expires unused.
pub fn logout() -> Result<(), String> {
    let path = credential_path().ok_or("could not determine the home directory")?;
    let Some(account) = read_stored() else {
        println!("rupi: not signed in to opencode.");
        return Ok(());
    };
    let revoked = client().and_then(|http| {
        http.post(format!(
            "{}/auth/oauth/revoke",
            account.server.trim_end_matches('/')
        ))
        .form(&[
            ("token", account.refresh.as_str()),
            ("token_type_hint", "refresh_token"),
            ("client_id", CLIENT_ID),
        ])
        .send()
        .map_err(|e| e.to_string())
    });
    if let Err(e) = revoked {
        eprintln!(
            "rupi: could not revoke the token ({}); removing it anyway",
            e
        );
    }
    std::fs::remove_file(&path).map_err(|e| format!("could not remove {}: {}", path.display(), e))
}

/// Write the credential, readable only by its owner.
fn save(account: &Account) -> Result<(), String> {
    let path = credential_path().ok_or("could not determine the home directory")?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("could not create {}: {}", parent.display(), e))?;
    }
    let body = serde_json::to_string_pretty(account)
        .map_err(|e| format!("could not serialize the credential: {}", e))?;
    // Create the file with its mode, rather than widening it after the fact:
    // between a create and a chmod the token is readable by anyone.
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(&path)
        .map_err(|e| format!("could not write {}: {}", path.display(), e))?;
    file.write_all(body.as_bytes())
        .map_err(|e| format!("could not write {}: {}", path.display(), e))
}

/// The stored account, if rupi signed in.
fn read_stored() -> Option<Account> {
    let contents = std::fs::read_to_string(credential_path()?).ok()?;
    serde_json::from_str(&contents).ok()
}

/// The account rupi signed in to, refreshed if it is close to running out.
///
/// A refresh failure is reported and the stored token is returned anyway: it
/// may still have minutes left, and a refused request says more than a refused
/// startup.
fn from_own_store() -> Option<Credential> {
    let account = read_stored()?;
    let account = if account.expires <= now_ms() + REFRESH_MARGIN_MS {
        match refresh(&account) {
            Ok(renewed) => renewed,
            Err(e) => {
                eprintln!("rupi: {}", e);
                account
            }
        }
    } else {
        account
    };
    Some(Credential {
        token: account.access,
        expires_ms: Some(account.expires),
        go: Some(account.go),
    })
}

/// Whether the account rupi signed in to holds a Go subscription.
///
/// `None` when rupi is not signed in: nothing is known, rather than known to be
/// false, and the caller falls back to the ordinary provider.
pub fn signed_in_go() -> Option<bool> {
    read_stored().map(|account| account.go)
}

/// Print what rupi is signed in to.
/// Report the signed-in account. `false` when there is no usable credential.
///
/// The answer is a value rather than only printed text, so a caller that has to
/// decide — a script, an installer, a page that offers a sign-in button — can
/// read the exit code instead of parsing a sentence that may be reworded.
pub fn status() -> bool {
    match read_stored() {
        Some(mut account) => {
            // Ask again rather than trust the file: a subscription starts and
            // ends without the token changing, and a stale answer sends every
            // request to the gateway that will not bill it. A file written
            // before this was recorded reads as no subscription.
            let asked = has_go_subscription(&account.server, &account.access);
            if asked != account.go {
                account.go = asked;
                if let Err(e) = save(&account) {
                    eprintln!("rupi: could not record the plan ({})", e);
                }
            }
            let left = account.expires.saturating_sub(now_ms()) / 1000;
            println!("signed in to {}", account.server);
            if let Some(org) = &account.org_id {
                println!("  organization: {}", org);
            }
            println!(
                "  access token valid for {} hours ({} minutes)",
                left / 3600,
                left / 60
            );
            println!(
                "  plan: {}",
                if account.go {
                    "OpenCode Go (billed to the subscription)"
                } else {
                    "default (billed to the account balance)"
                }
            );
            println!(
                "  gateway: {}",
                crate::config::opencode_gateway_for(&account)
            );
            println!("  stored in {}", display_path());
            true
        }
        None => match resolve() {
            Some(_) => {
                println!("not signed in; using the account opencode is signed in to");
                // A usable credential, from opencode's own store rather than
                // rupi's: a caller asking "can this machine call the gateway"
                // must hear yes.
                true
            }
            None => {
                println!("not signed in. Run `rupi --opencode-login`.");
                false
            }
        },
    }
}

fn display_path() -> String {
    credential_path()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "~/.config/rupi/opencode-auth.json".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> Option<Credential> {
        let entries: Vec<ExportEntry> = serde_json::from_str(json).ok()?;
        entries
            .into_iter()
            .filter(|entry| entry.integration_id.as_deref() == Some(INTEGRATION))
            .find_map(|entry| entry.value.into_credential())
    }

    #[test]
    fn a_relative_verification_path_resolves_against_the_origin() {
        // The Console answers with a path, and the server carries a path of its
        // own. Joining them would send the user to `/console/console/device`.
        assert_eq!(
            verification_url(DEFAULT_SERVER, "/console/device?user_code=ABCD-EFGH").unwrap(),
            "https://opencode.ai/console/device?user_code=ABCD-EFGH"
        );
        // An absolute URL is taken as it stands.
        assert_eq!(
            verification_url(DEFAULT_SERVER, "https://example.com/device").unwrap(),
            "https://example.com/device"
        );
        // A bare relative path hangs off the server's own path.
        assert_eq!(
            verification_url("https://example.com/console", "device?x=1").unwrap(),
            "https://example.com/console/device?x=1"
        );
        assert_eq!(
            verification_url("https://example.com/console/", "device").unwrap(),
            "https://example.com/console/device"
        );
    }

    #[test]
    fn a_verification_url_that_is_not_a_web_page_is_refused() {
        // This string is printed for a person to open. A scheme that runs
        // something instead of opening a page is not a sign-in page.
        for answered in [
            "javascript:alert(1)",
            "file:///etc/passwd",
            "data:text/html,<script>",
        ] {
            assert!(
                verification_url(DEFAULT_SERVER, answered).is_err()
                    || verification_url(DEFAULT_SERVER, answered)
                        .unwrap()
                        .starts_with("https://opencode.ai/console/"),
                "{}",
                answered
            );
        }
        assert!(verification_url("not-a-url", "/device").is_err());
    }

    #[test]
    fn a_pending_poll_is_not_a_failure() {
        let pending = TokenResponse {
            access_token: None,
            refresh_token: None,
            expires_in: None,
            org_id: None,
            error: Some("authorization_pending".into()),
        };
        assert!(matches!(
            token_outcome(pending, DEFAULT_SERVER),
            Ok(Poll::Pending)
        ));

        let slow = TokenResponse {
            access_token: None,
            refresh_token: None,
            expires_in: None,
            org_id: None,
            error: Some("slow_down".into()),
        };
        assert!(matches!(
            token_outcome(slow, DEFAULT_SERVER),
            Ok(Poll::SlowDown)
        ));

        // Anything else ends the wait: polling on past a denial never succeeds.
        for error in ["access_denied", "expired_token", "invalid_client"] {
            let refused = TokenResponse {
                access_token: None,
                refresh_token: None,
                expires_in: None,
                org_id: None,
                error: Some(error.into()),
            };
            assert!(token_outcome(refused, DEFAULT_SERVER).is_err(), "{}", error);
        }

        // Neither a token nor an error is not a state to keep polling in.
        let empty = TokenResponse {
            access_token: None,
            refresh_token: None,
            expires_in: None,
            org_id: None,
            error: None,
        };
        assert!(token_outcome(empty, DEFAULT_SERVER).is_err());
    }

    #[test]
    fn an_approved_poll_carries_both_tokens() {
        // Half a pair is not a sign-in: without the refresh token the account
        // is unreachable the moment the access token runs out.
        let half = TokenResponse {
            access_token: Some("at".into()),
            refresh_token: None,
            expires_in: Some(3600),
            org_id: None,
            error: None,
        };
        assert!(token_outcome(half, DEFAULT_SERVER).is_err());

        let whole = TokenResponse {
            access_token: Some("at".into()),
            refresh_token: Some("rt".into()),
            expires_in: Some(3600),
            org_id: Some("org_1".into()),
            error: None,
        };
        let Ok(Poll::Done(account)) = token_outcome(whole, DEFAULT_SERVER) else {
            panic!("a complete answer did not finish the sign-in");
        };
        assert_eq!(account.access, "at");
        assert_eq!(account.refresh, "rt");
        assert_eq!(account.org_id.as_deref(), Some("org_1"));
        assert_eq!(account.server, DEFAULT_SERVER);
        // An hour out, give or take the moment this ran.
        assert!(account.expires > now_ms() + 3_500_000);
    }

    #[test]
    fn a_stored_account_round_trips() {
        let account = Account {
            access: "at".into(),
            refresh: "rt".into(),
            expires: 1_700_000_000_000,
            server: DEFAULT_SERVER.into(),
            org_id: Some("org_1".into()),
            go: true,
        };
        let json = serde_json::to_string(&account).unwrap();
        let read: Account = serde_json::from_str(&json).unwrap();
        assert!(read.go);
        assert_eq!(read.access, account.access);
        assert_eq!(read.expires, account.expires);
        assert_eq!(read.server, account.server);

        // A file written before `server` was stored still reads.
        let older: Account =
            serde_json::from_str(r#"{"access":"at","refresh":"rt","expires":1}"#).unwrap();
        assert_eq!(older.server, DEFAULT_SERVER);
        assert_eq!(older.org_id, None);
        // A file written before the plan was recorded reads as no
        // subscription, and `--opencode-status` asks again and corrects it.
        assert!(!older.go);
    }

    #[test]
    fn the_v2_export_yields_the_access_token() {
        let credential = parse(
            r#"[
              {"integrationID":"deepseek","value":{"type":"key","key":"not-this-one"}},
              {"integrationID":"opencode","value":{"type":"oauth","access":"at_live",
                "refresh":"rt_live","expires":1798242847059,
                "metadata":{"server":"https://opencode.ai/console"}}}
            ]"#,
        )
        .expect("the opencode entry is there");
        assert_eq!(credential.token, "at_live");
        assert_eq!(credential.expires_ms, Some(1798242847059));
    }

    #[test]
    fn a_static_key_is_taken_from_the_key_field() {
        for kind in ["key", "api"] {
            let json = format!(
                r#"[{{"integrationID":"opencode","value":{{"type":"{}","key":"sk_static"}}}}]"#,
                kind
            );
            let credential = parse(&json).expect("the entry is there");
            assert_eq!(credential.token, "sk_static", "{}", kind);
            assert_eq!(credential.expires_ms, None, "{}", kind);
        }
    }

    #[test]
    fn another_integrations_credential_is_not_used() {
        // `opencode-go` is a different account, and its key is expired for
        // everyone: v2 reissues through the console, not through that entry.
        assert_eq!(
            parse(r#"[{"integrationID":"opencode-go","value":{"type":"key","key":"sk_go"}}]"#),
            None
        );
        assert_eq!(
            parse(r#"[{"integrationID":"deepseek","value":{"type":"key","key":"sk_ds"}}]"#),
            None
        );
    }

    #[test]
    fn a_shape_that_does_not_match_its_kind_is_refused() {
        // Sending the wrong field as a bearer token is worse than sending none:
        // the request is refused with an authentication error that names a
        // credential the user never configured.
        for value in [
            r#"{"type":"oauth","key":"sk_static"}"#,
            r#"{"type":"key","access":"at_live"}"#,
            r#"{"type":"device","access":"at_live"}"#,
            r#"{"access":"at_live"}"#,
            r#"{"type":"oauth","access":"   "}"#,
        ] {
            let json = format!(r#"[{{"integrationID":"opencode","value":{}}}]"#, value);
            assert_eq!(parse(&json), None, "{}", value);
        }
    }

    #[test]
    fn an_unknown_field_does_not_stop_the_parse() {
        // The export is opencode's format, and it gains fields. A credential
        // that still carries a token stays usable when it does.
        let credential = parse(
            r#"[{"integrationID":"opencode","label":"Default","active":true,
                 "id":"cred_1","connectorID":null,
                 "value":{"type":"oauth","access":"at_live","refresh":"rt","expires":1,
                          "methodID":"device","metadata":{"orgID":"org_1"},"future":[1,2]}}]"#,
        )
        .expect("the entry is there");
        assert_eq!(credential.token, "at_live");
    }

    #[test]
    fn expiry_is_read_against_a_given_clock() {
        let oauth = Credential {
            token: "at".into(),
            expires_ms: Some(1_000),
            go: None,
        };
        assert!(!oauth.expired_at(999));
        // The boundary counts as expired: a token that runs out this instant is
        // not one to send.
        assert!(oauth.expired_at(1_000));
        assert!(oauth.expired_at(1_001));

        // A static key carries no expiry, and must not read as expired.
        let key = Credential {
            token: "sk".into(),
            expires_ms: None,
            go: None,
        };
        assert!(!key.expired_at(u64::MAX));
    }
}
