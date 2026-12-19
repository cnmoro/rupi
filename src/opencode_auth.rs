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
//! Rupi reads the access token and never refreshes it. A refresh rotates the
//! refresh token, and two programs taking turns with one rotating token is how
//! both end up logged out. Opencode refreshes on its own schedule; rupi reads
//! whatever is current at startup, and says so when that token has expired.

use std::time::{SystemTime, UNIX_EPOCH};

/// The integration whose credential serves `https://opencode.ai/inference`.
const INTEGRATION: &str = "opencode";

/// How long `opencode auth export` is given before rupi carries on without it.
const EXPORT_TIMEOUT_SECS: u64 = 10;

/// A bearer token for the opencode inference gateway.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Credential {
    pub token: String,
    /// Milliseconds since the epoch, for an OAuth credential. A static key
    /// carries no expiry, and the server is the only thing that knows.
    pub expires_ms: Option<u64>,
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
    let credential = from_export().or_else(from_legacy_file)?;
    if credential.expired_at(now_ms()) {
        eprintln!(
            "rupi: the opencode credential expired. Run `opencode auth login` to sign in again."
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
        })
    }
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
        };
        assert!(!key.expired_at(u64::MAX));
    }
}
