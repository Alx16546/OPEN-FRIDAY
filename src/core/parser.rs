//! Strict parser for assistant output.
//!
//! The model must reply with EITHER plain text OR a single JSON object describing one
//! [`AssistantAction`]. Anything that looks like an action (`{"action": ...}`) is deserialised
//! strictly: unknown actions, unknown fields, missing fields and wrong types are all errors,
//! never "best effort" guesses. Plain text never triggers any tool.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Hard limit on the size of an action payload; real actions are tiny.
pub const MAX_ACTION_JSON_BYTES: usize = 16 * 1024;
pub const MAX_NOTE_CHARS: usize = 4000;
pub const MAX_URL_CHARS: usize = 2048;

/// Which slice of system statistics the user asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StatsKind {
    #[default]
    All,
    Cpu,
    Memory,
    Disk,
    Network,
    Battery,
}

/// The complete allowlist of things the assistant can ask the host to do.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum AssistantAction {
    /// Launch an application registered in `tools.apps` by its short name.
    OpenApp { name: String },
    /// Open an http(s)/mailto URL in the default handler (subject to scheme/domain allowlist).
    OpenUrl { url: String },
    /// Read the clipboard text; optionally ask the model to summarise it.
    ReadClipboard {
        #[serde(default)]
        summarize: bool,
    },
    /// Report live system statistics.
    SystemStats {
        #[serde(default)]
        kind: StatsKind,
    },
    /// Create a note, optionally with a reminder time (RFC 3339 or `YYYY-MM-DD HH:MM` local).
    CreateNote {
        text: String,
        #[serde(default)]
        remind_at: Option<String>,
    },
    /// List stored notes.
    ListNotes {},
    /// Delete a note by id.
    DeleteNote { id: u64 },
}

impl AssistantAction {
    /// Stable machine name, identical to the JSON tag.
    pub fn name(&self) -> &'static str {
        match self {
            AssistantAction::OpenApp { .. } => "open_app",
            AssistantAction::OpenUrl { .. } => "open_url",
            AssistantAction::ReadClipboard { .. } => "read_clipboard",
            AssistantAction::SystemStats { .. } => "system_stats",
            AssistantAction::CreateNote { .. } => "create_note",
            AssistantAction::ListNotes {} => "list_notes",
            AssistantAction::DeleteNote { .. } => "delete_note",
        }
    }

    /// Human readable one-liner for confirmations and logs.
    pub fn describe(&self) -> String {
        match self {
            AssistantAction::OpenApp { name } => format!("Launch application '{name}'"),
            AssistantAction::OpenUrl { url } => format!("Open URL {url}"),
            AssistantAction::ReadClipboard { summarize: true } => {
                "Read and summarise clipboard text".to_owned()
            }
            AssistantAction::ReadClipboard { summarize: false } => "Read clipboard text".to_owned(),
            AssistantAction::SystemStats { kind } => format!("Query system stats ({kind:?})"),
            AssistantAction::CreateNote { text, remind_at } => {
                let preview: String = text.chars().take(60).collect();
                let ellipsis = if text.chars().count() > 60 { "…" } else { "" };
                match remind_at {
                    Some(t) => format!("Create reminder for {t}: \"{preview}{ellipsis}\""),
                    None => format!("Create note: \"{preview}{ellipsis}\""),
                }
            }
            AssistantAction::ListNotes {} => "List notes".to_owned(),
            AssistantAction::DeleteNote { id } => format!("Delete note #{id}"),
        }
    }

    /// Whether this action modifies local files or state and therefore always needs explicit
    /// user confirmation in the HUD.
    pub fn is_state_changing(&self) -> bool {
        matches!(
            self,
            AssistantAction::CreateNote { .. } | AssistantAction::DeleteNote { .. }
        )
    }

    /// Whether this action launches an external process.
    pub fn is_launch(&self) -> bool {
        matches!(
            self,
            AssistantAction::OpenApp { .. } | AssistantAction::OpenUrl { .. }
        )
    }

    /// Structural validation independent of runtime allowlists.
    pub fn validate(&self) -> Result<(), ParseError> {
        let bad = |m: String| Err(ParseError::InvalidArgument(m));
        match self {
            AssistantAction::OpenApp { name } => {
                if !crate::config::is_valid_app_name(name) {
                    return bad(format!("app name '{}' is not a valid registered name", sanitize(name)));
                }
            }
            AssistantAction::OpenUrl { url } => {
                if url.is_empty() || url.chars().count() > MAX_URL_CHARS {
                    return bad("url must be 1–2048 characters".to_owned());
                }
                if url.chars().any(|c| c.is_control() || c.is_whitespace()) {
                    return bad("url must not contain whitespace or control characters".to_owned());
                }
            }
            AssistantAction::CreateNote { text, remind_at } => {
                let trimmed = text.trim();
                if trimmed.is_empty() {
                    return bad("note text must not be empty".to_owned());
                }
                if trimmed.chars().count() > MAX_NOTE_CHARS {
                    return bad(format!("note text exceeds {MAX_NOTE_CHARS} characters"));
                }
                if trimmed.chars().any(|c| c.is_control() && c != '\n' && c != '\t') {
                    return bad("note text contains control characters".to_owned());
                }
                if let Some(t) = remind_at {
                    if t.len() > 64 {
                        return bad("remind_at is too long".to_owned());
                    }
                }
            }
            AssistantAction::DeleteNote { id } => {
                if *id == 0 {
                    return bad("note id must be positive".to_owned());
                }
            }
            AssistantAction::ReadClipboard { .. }
            | AssistantAction::SystemStats { .. }
            | AssistantAction::ListNotes {} => {}
        }
        Ok(())
    }
}

/// Result of interpreting one complete model reply.
#[derive(Debug, Clone, PartialEq)]
pub enum ParsedResponse {
    Text(String),
    Action(AssistantAction),
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ParseError {
    #[error("the assistant returned an empty response")]
    Empty,
    #[error("action payload is too large ({0} bytes)")]
    TooLarge(usize),
    #[error("malformed action JSON: {0}")]
    InvalidAction(String),
    #[error("invalid action argument: {0}")]
    InvalidArgument(String),
}

/// Parse a complete model reply into text or a validated action.
pub fn parse_response(raw: &str) -> Result<ParsedResponse, ParseError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ParseError::Empty);
    }
    let candidate = strip_code_fence(trimmed).unwrap_or(trimmed);

    if !(candidate.starts_with('{') && candidate.ends_with('}')) {
        return Ok(ParsedResponse::Text(trimmed.to_owned()));
    }

    let value: serde_json::Value = match serde_json::from_str(candidate) {
        Ok(v) => v,
        Err(e) => {
            // Brace-wrapped text that is not JSON: only an error if it claims to be an action.
            if looks_like_action(candidate) {
                return Err(ParseError::InvalidAction(e.to_string()));
            }
            return Ok(ParsedResponse::Text(trimmed.to_owned()));
        }
    };
    let is_action = value
        .as_object()
        .is_some_and(|obj| obj.contains_key("action"));
    if !is_action {
        return Ok(ParsedResponse::Text(trimmed.to_owned()));
    }
    if candidate.len() > MAX_ACTION_JSON_BYTES {
        return Err(ParseError::TooLarge(candidate.len()));
    }
    let action: AssistantAction =
        serde_json::from_value(value).map_err(|e| ParseError::InvalidAction(e.to_string()))?;
    action.validate()?;
    Ok(ParsedResponse::Action(action))
}

/// If the entire reply is one fenced code block (```json ... ``` or ``` ... ```), return its body.
fn strip_code_fence(s: &str) -> Option<&str> {
    let rest = s.strip_prefix("```")?;
    let body = rest.strip_suffix("```")?;
    // Drop an optional language tag on the opening line.
    let body = match body.find('\n') {
        Some(idx) => {
            let tag = body[..idx].trim();
            if tag.is_empty() || tag.eq_ignore_ascii_case("json") {
                &body[idx + 1..]
            } else {
                return None;
            }
        }
        None => body,
    };
    if body.contains("```") {
        return None;
    }
    Some(body.trim())
}

fn looks_like_action(s: &str) -> bool {
    let compact: String = s.chars().filter(|c| !c.is_whitespace()).take(16).collect();
    compact.starts_with("{\"action\"")
}

fn sanitize(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_control())
        .take(40)
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn action(json: &str) -> AssistantAction {
        match parse_response(json) {
            Ok(ParsedResponse::Action(a)) => a,
            other => panic!("expected action for {json}, got {other:?}"),
        }
    }

    #[test]
    fn plain_text_is_text() {
        assert_eq!(
            parse_response("  Hello there!  ").unwrap(),
            ParsedResponse::Text("Hello there!".to_owned())
        );
    }

    #[test]
    fn empty_is_error() {
        assert_eq!(parse_response("   \n ").unwrap_err(), ParseError::Empty);
    }

    #[test]
    fn parses_every_variant() {
        assert_eq!(
            action(r#"{"action":"open_app","name":"notepad"}"#),
            AssistantAction::OpenApp { name: "notepad".into() }
        );
        assert_eq!(
            action(r#"{"action":"open_url","url":"https://example.com"}"#),
            AssistantAction::OpenUrl { url: "https://example.com".into() }
        );
        assert_eq!(
            action(r#"{"action":"read_clipboard"}"#),
            AssistantAction::ReadClipboard { summarize: false }
        );
        assert_eq!(
            action(r#"{"action":"read_clipboard","summarize":true}"#),
            AssistantAction::ReadClipboard { summarize: true }
        );
        assert_eq!(
            action(r#"{"action":"system_stats"}"#),
            AssistantAction::SystemStats { kind: StatsKind::All }
        );
        assert_eq!(
            action(r#"{"action":"system_stats","kind":"battery"}"#),
            AssistantAction::SystemStats { kind: StatsKind::Battery }
        );
        assert_eq!(
            action(r#"{"action":"create_note","text":"buy milk"}"#),
            AssistantAction::CreateNote { text: "buy milk".into(), remind_at: None }
        );
        assert_eq!(
            action(r#"{"action":"create_note","text":"call","remind_at":"2030-01-01 09:00"}"#),
            AssistantAction::CreateNote {
                text: "call".into(),
                remind_at: Some("2030-01-01 09:00".into())
            }
        );
        assert_eq!(action(r#"{"action":"list_notes"}"#), AssistantAction::ListNotes {});
        assert_eq!(
            action(r#"{"action":"delete_note","id":3}"#),
            AssistantAction::DeleteNote { id: 3 }
        );
    }

    #[test]
    fn accepts_fenced_json() {
        assert_eq!(
            action("```json\n{\"action\":\"list_notes\"}\n```"),
            AssistantAction::ListNotes {}
        );
        assert_eq!(
            action("```\n{ \"action\": \"open_app\", \"name\": \"calculator\" }\n```"),
            AssistantAction::OpenApp { name: "calculator".into() }
        );
    }

    #[test]
    fn rejects_unknown_action() {
        let err = parse_response(r#"{"action":"format_disk","drive":"C"}"#).unwrap_err();
        assert!(matches!(err, ParseError::InvalidAction(_)), "{err:?}");
    }

    #[test]
    fn rejects_shell_like_action() {
        let err = parse_response(r#"{"action":"run_command","command":"del /s C:\\"}"#).unwrap_err();
        assert!(matches!(err, ParseError::InvalidAction(_)));
    }

    #[test]
    fn rejects_unknown_fields() {
        let err = parse_response(r#"{"action":"open_app","name":"notepad","args":"/c calc"}"#)
            .unwrap_err();
        assert!(matches!(err, ParseError::InvalidAction(_)), "{err:?}");
        let err = parse_response(r#"{"action":"list_notes","filter":"x"}"#).unwrap_err();
        assert!(matches!(err, ParseError::InvalidAction(_)), "{err:?}");
    }

    #[test]
    fn rejects_missing_and_mistyped_fields() {
        assert!(matches!(
            parse_response(r#"{"action":"open_app"}"#).unwrap_err(),
            ParseError::InvalidAction(_)
        ));
        assert!(matches!(
            parse_response(r#"{"action":"delete_note","id":"3"}"#).unwrap_err(),
            ParseError::InvalidAction(_)
        ));
        assert!(matches!(
            parse_response(r#"{"action":"delete_note","id":-1}"#).unwrap_err(),
            ParseError::InvalidAction(_)
        ));
        assert!(matches!(
            parse_response(r#"{"action":"system_stats","kind":"gpu"}"#).unwrap_err(),
            ParseError::InvalidAction(_)
        ));
    }

    #[test]
    fn rejects_invalid_arguments() {
        assert!(matches!(
            parse_response(r#"{"action":"open_app","name":"..\\..\\cmd"}"#).unwrap_err(),
            ParseError::InvalidArgument(_)
        ));
        assert!(matches!(
            parse_response(r#"{"action":"create_note","text":"   "}"#).unwrap_err(),
            ParseError::InvalidArgument(_)
        ));
        assert!(matches!(
            parse_response(r#"{"action":"delete_note","id":0}"#).unwrap_err(),
            ParseError::InvalidArgument(_)
        ));
        assert!(matches!(
            parse_response(r#"{"action":"open_url","url":"https://a.com/ x"}"#).unwrap_err(),
            ParseError::InvalidArgument(_)
        ));
    }

    #[test]
    fn malformed_action_json_is_error_not_text() {
        let err = parse_response(r#"{"action": "open_app", "name": }"#).unwrap_err();
        assert!(matches!(err, ParseError::InvalidAction(_)));
    }

    #[test]
    fn non_action_json_and_braced_text_are_text() {
        assert!(matches!(
            parse_response(r#"{"answer": 42}"#).unwrap(),
            ParsedResponse::Text(_)
        ));
        assert!(matches!(
            parse_response("{ this is just a thought }").unwrap(),
            ParsedResponse::Text(_)
        ));
    }

    #[test]
    fn text_mentioning_json_is_not_executed() {
        let reply = r#"Sure! I would send {"action":"open_app","name":"notepad"} but you asked me not to."#;
        assert!(matches!(parse_response(reply).unwrap(), ParsedResponse::Text(_)));
    }

    #[test]
    fn rejects_non_object_and_arrays() {
        assert!(matches!(
            parse_response(r#"[{"action":"list_notes"}]"#).unwrap(),
            ParsedResponse::Text(_)
        ));
    }

    #[test]
    fn rejects_oversized_payload() {
        let text = "a".repeat(MAX_ACTION_JSON_BYTES);
        let json = format!(r#"{{"action":"create_note","text":"{text}"}}"#);
        assert!(matches!(parse_response(&json).unwrap_err(), ParseError::TooLarge(_)));
    }

    #[test]
    fn serialisation_roundtrips() {
        let all = [
            AssistantAction::OpenApp { name: "paint".into() },
            AssistantAction::OpenUrl { url: "https://rust-lang.org".into() },
            AssistantAction::ReadClipboard { summarize: true },
            AssistantAction::SystemStats { kind: StatsKind::Network },
            AssistantAction::CreateNote { text: "x".into(), remind_at: None },
            AssistantAction::ListNotes {},
            AssistantAction::DeleteNote { id: 9 },
        ];
        for a in all {
            let json = serde_json::to_string(&a).unwrap();
            assert_eq!(action(&json), a);
            assert!(json.contains(a.name()));
        }
    }

    #[test]
    fn state_changing_classification() {
        assert!(AssistantAction::DeleteNote { id: 1 }.is_state_changing());
        assert!(AssistantAction::CreateNote { text: "a".into(), remind_at: None }.is_state_changing());
        assert!(!AssistantAction::ListNotes {}.is_state_changing());
        assert!(!AssistantAction::OpenApp { name: "notepad".into() }.is_state_changing());
        assert!(AssistantAction::OpenApp { name: "notepad".into() }.is_launch());
    }
}
