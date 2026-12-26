//! Whitelisted action executor.
//!
//! Flow: `AssistantAction` (already strictly parsed) → [`ToolWhitelist::check`] (runtime
//! allowlist: registered apps, URL schemes/domains) → optional HUD confirmation →
//! [`Executor::execute`]. Nothing here ever invokes a shell, and every blocking operation runs
//! on tokio's blocking pool so neither the UI nor the async workers stall.

use std::collections::BTreeMap;
use std::sync::Arc;

use chrono::{Local, Utc};
use thiserror::Error;
use tokio::sync::watch;
use url::Url;

use crate::config::{AppEntry, ToolsConfig};
use crate::core::parser::{AssistantAction, StatsKind, MAX_URL_CHARS};
use crate::tools::clipboard::ClipboardReader;
use crate::tools::launcher::Launcher;
use crate::tools::notes::{self, Note, NotesError, NotesStore};
use crate::tools::telemetry::{format_bytes, format_rate, format_uptime, TelemetrySnapshot};

#[derive(Debug, Error)]
pub enum ToolError {
    #[error("not allowed: {0}")]
    NotAllowed(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("failed to launch: {0}")]
    Launch(#[source] std::io::Error),
    #[error("clipboard error: {0}")]
    Clipboard(String),
    #[error(transparent)]
    Notes(#[from] NotesError),
    #[error("live telemetry is not available yet, try again in a moment")]
    TelemetryUnavailable,
    #[error("background task failed: {0}")]
    Join(String),
}

/// Runtime allowlist derived from validated config.
#[derive(Debug, Clone)]
pub struct ToolWhitelist {
    apps: BTreeMap<String, AppEntry>,
    schemes: Vec<String>,
    domains: Vec<String>,
    confirm_launches: bool,
}

impl ToolWhitelist {
    pub fn from_config(cfg: &ToolsConfig) -> Self {
        Self {
            apps: cfg.apps.clone(),
            schemes: cfg.url_schemes.clone(),
            domains: cfg.url_domains.clone(),
            confirm_launches: cfg.confirm_launches,
        }
    }

    pub fn app_names(&self) -> Vec<String> {
        self.apps.keys().cloned().collect()
    }

    pub fn apps(&self) -> &BTreeMap<String, AppEntry> {
        &self.apps
    }

    /// Exact (case-insensitive) lookup of a registered app. No fuzzy matching, no paths.
    pub fn resolve_app(&self, name: &str) -> Result<&AppEntry, ToolError> {
        let key = name.trim().to_ascii_lowercase();
        self.apps.get(&key).ok_or_else(|| {
            ToolError::NotAllowed(format!(
                "'{}' is not a registered application (registered: {})",
                name.chars().filter(|c| !c.is_control()).take(40).collect::<String>(),
                self.app_names().join(", ")
            ))
        })
    }

    /// Parse and validate a URL against the scheme/domain allowlist.
    pub fn validate_url(&self, raw: &str) -> Result<Url, ToolError> {
        let raw = raw.trim();
        if raw.is_empty() || raw.chars().count() > MAX_URL_CHARS {
            return Err(ToolError::InvalidArgument("URL length out of range".to_owned()));
        }
        if raw.chars().any(|c| c.is_control() || c.is_whitespace()) {
            return Err(ToolError::InvalidArgument(
                "URL contains whitespace or control characters".to_owned(),
            ));
        }
        let url = Url::parse(raw)
            .map_err(|e| ToolError::InvalidArgument(format!("unparseable URL: {e}")))?;
        let scheme = url.scheme().to_ascii_lowercase();
        if !self.schemes.contains(&scheme) {
            return Err(ToolError::NotAllowed(format!(
                "URL scheme '{scheme}' is not allowed (allowed: {})",
                self.schemes.join(", ")
            )));
        }
        if scheme == "http" || scheme == "https" {
            if !url.username().is_empty() || url.password().is_some() {
                return Err(ToolError::NotAllowed(
                    "URLs with embedded credentials are not allowed".to_owned(),
                ));
            }
            let host = url
                .host_str()
                .ok_or_else(|| ToolError::InvalidArgument("URL has no host".to_owned()))?
                .to_ascii_lowercase();
            if !self.domains.is_empty()
                && !self
                    .domains
                    .iter()
                    .any(|d| host == *d || host.ends_with(&format!(".{d}")))
            {
                return Err(ToolError::NotAllowed(format!(
                    "domain '{host}' is not in the allowed domain list"
                )));
            }
        }
        Ok(url)
    }

    /// Validate an action against the runtime allowlist (before confirmation / execution).
    pub fn check(&self, action: &AssistantAction) -> Result<(), ToolError> {
        action
            .validate()
            .map_err(|e| ToolError::InvalidArgument(e.to_string()))?;
        match action {
            AssistantAction::OpenApp { name } => self.resolve_app(name).map(|_| ()),
            AssistantAction::OpenUrl { url } => self.validate_url(url).map(|_| ()),
            AssistantAction::CreateNote {
                remind_at: Some(t), ..
            } => notes::parse_remind_at(t, Utc::now())
                .map(|_| ())
                .map_err(ToolError::from),
            _ => Ok(()),
        }
    }

    /// Whether the HUD must ask the user before running this action.
    pub fn needs_confirmation(&self, action: &AssistantAction) -> bool {
        action.is_state_changing() || (self.confirm_launches && action.is_launch())
    }
}

/// Result of a successful tool run.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolOutcome {
    /// Shown in the HUD feed and stored in history.
    pub summary: String,
    /// If set, data to feed back to the model for a natural-language follow-up answer.
    pub followup: Option<String>,
}

impl ToolOutcome {
    fn text(summary: impl Into<String>) -> Self {
        Self {
            summary: summary.into(),
            followup: None,
        }
    }
}

pub struct Executor {
    whitelist: Arc<ToolWhitelist>,
    launcher: Arc<dyn Launcher>,
    clipboard: Arc<dyn ClipboardReader>,
    notes: Arc<NotesStore>,
    telemetry: watch::Receiver<Option<Arc<TelemetrySnapshot>>>,
    clipboard_max_chars: usize,
}

impl Executor {
    pub fn new(
        whitelist: Arc<ToolWhitelist>,
        launcher: Arc<dyn Launcher>,
        clipboard: Arc<dyn ClipboardReader>,
        notes: Arc<NotesStore>,
        telemetry: watch::Receiver<Option<Arc<TelemetrySnapshot>>>,
        clipboard_max_chars: usize,
    ) -> Self {
        Self {
            whitelist,
            launcher,
            clipboard,
            notes,
            telemetry,
            clipboard_max_chars,
        }
    }

    pub fn whitelist(&self) -> &ToolWhitelist {
        &self.whitelist
    }

    pub fn notes(&self) -> &NotesStore {
        &self.notes
    }

    /// Execute an action. Re-checks the allowlist so callers can never skip validation.
    pub async fn execute(&self, action: &AssistantAction) -> Result<ToolOutcome, ToolError> {
        self.whitelist.check(action)?;
        match action {
            AssistantAction::OpenApp { name } => {
                let entry = self.whitelist.resolve_app(name)?.clone();
                let launcher = Arc::clone(&self.launcher);
                tokio::task::spawn_blocking(move || launcher.launch_app(&entry))
                    .await
                    .map_err(|e| ToolError::Join(e.to_string()))?
                    .map_err(ToolError::Launch)?;
                Ok(ToolOutcome::text(format!("Launched {name}.")))
            }
            AssistantAction::OpenUrl { url } => {
                let parsed = self.whitelist.validate_url(url)?;
                let shown = parsed.to_string();
                let launcher = Arc::clone(&self.launcher);
                tokio::task::spawn_blocking(move || launcher.open_url(&parsed))
                    .await
                    .map_err(|e| ToolError::Join(e.to_string()))?
                    .map_err(ToolError::Launch)?;
                Ok(ToolOutcome::text(format!("Opened {shown}.")))
            }
            AssistantAction::ReadClipboard { summarize } => {
                let reader = Arc::clone(&self.clipboard);
                let max = self.clipboard_max_chars;
                let clip = tokio::task::spawn_blocking(move || reader.read_text(max))
                    .await
                    .map_err(|e| ToolError::Join(e.to_string()))?
                    .map_err(ToolError::Clipboard)?;
                if clip.text.trim().is_empty() {
                    return Ok(ToolOutcome::text("The clipboard contains no text."));
                }
                let preview: String = clip.text.chars().take(280).collect();
                let more = if clip.total_chars > 280 { "…" } else { "" };
                let trunc_note = if clip.truncated {
                    format!(" (truncated to {} chars)", self.clipboard_max_chars)
                } else {
                    String::new()
                };
                let summary = format!(
                    "Clipboard: {} characters{trunc_note}.\n\"{preview}{more}\"",
                    clip.total_chars
                );
                Ok(ToolOutcome {
                    summary,
                    followup: summarize.then_some(clip.text),
                })
            }
            AssistantAction::SystemStats { kind } => {
                let snap = self
                    .telemetry
                    .borrow()
                    .clone()
                    .ok_or(ToolError::TelemetryUnavailable)?;
                Ok(ToolOutcome::text(format_stats(&snap, *kind)))
            }
            AssistantAction::CreateNote { text, remind_at } => {
                let when = match remind_at {
                    Some(t) => Some(notes::parse_remind_at(t, Utc::now())?),
                    None => None,
                };
                let note = self.notes.create(text.clone(), when).await?;
                Ok(ToolOutcome::text(match note.remind_at {
                    Some(t) => format!(
                        "Saved reminder #{} for {}.",
                        note.id,
                        t.with_timezone(&Local).format("%Y-%m-%d %H:%M")
                    ),
                    None => format!("Saved note #{}.", note.id),
                }))
            }
            AssistantAction::ListNotes {} => {
                let notes = self.notes.list().await?;
                Ok(ToolOutcome::text(format_notes(&notes)))
            }
            AssistantAction::DeleteNote { id } => {
                let note = self.notes.delete(*id).await?;
                let preview: String = note.text.chars().take(60).collect();
                Ok(ToolOutcome::text(format!("Deleted note #{}: \"{preview}\".", note.id)))
            }
        }
    }
}

pub fn format_notes(notes: &[Note]) -> String {
    if notes.is_empty() {
        return "You have no notes.".to_owned();
    }
    let mut out = format!("{} note(s):", notes.len());
    for n in notes {
        out.push_str(&format!("\n  #{} — {}", n.id, n.text));
        if let Some(t) = n.remind_at {
            let state = if n.notified { "done" } else { "pending" };
            out.push_str(&format!(
                "  [reminder {} · {state}]",
                t.with_timezone(&Local).format("%Y-%m-%d %H:%M")
            ));
        }
    }
    out
}

pub fn format_stats(s: &TelemetrySnapshot, kind: StatsKind) -> String {
    let cpu = format!("CPU: {:.1}% across {} logical cores", s.cpu_percent, s.core_count);
    let mem = format!(
        "Memory: {} / {} ({:.0}%), swap {} / {}",
        format_bytes(s.mem_used_bytes),
        format_bytes(s.mem_total_bytes),
        s.mem_fraction() * 100.0,
        format_bytes(s.swap_used_bytes),
        format_bytes(s.swap_total_bytes)
    );
    let disk = if s.disks.is_empty() {
        "Storage: no disks reported".to_owned()
    } else {
        let parts: Vec<String> = s
            .disks
            .iter()
            .map(|d| {
                format!(
                    "{} {} free of {} ({:.0}% used)",
                    d.mount,
                    format_bytes(d.available_bytes),
                    format_bytes(d.total_bytes),
                    d.used_fraction() * 100.0
                )
            })
            .collect();
        format!("Storage: {}", parts.join("; "))
    };
    let net = format!(
        "Network: ↓ {}  ↑ {}",
        format_rate(s.net_rx_bytes_per_sec),
        format_rate(s.net_tx_bytes_per_sec)
    );
    let battery = match s.battery {
        None => "Battery: no battery detected".to_owned(),
        Some(b) => {
            let pct = b.percent.map_or("unknown".to_owned(), |p| format!("{p}%"));
            let src = match (b.on_ac_power, b.charging) {
                (_, true) => "charging",
                (Some(true), false) => "on AC power",
                (Some(false), false) => "on battery",
                (None, false) => "power source unknown",
            };
            let remaining = b
                .seconds_remaining
                .map(|secs| format!(", ~{} remaining", format_uptime(u64::from(secs))))
                .unwrap_or_default();
            format!("Battery: {pct}, {src}{remaining}")
        }
    };
    match kind {
        StatsKind::Cpu => cpu,
        StatsKind::Memory => mem,
        StatsKind::Disk => disk,
        StatsKind::Network => net,
        StatsKind::Battery => battery,
        StatsKind::All => format!(
            "{cpu}\n{mem}\n{disk}\n{net}\n{battery}\nUptime: {}",
            format_uptime(s.uptime_secs)
        ),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::config::AppConfig;
    use crate::tools::clipboard::ClipboardText;
    use std::sync::Mutex;

    #[derive(Default)]
    struct RecordingLauncher {
        apps: Mutex<Vec<String>>,
        urls: Mutex<Vec<String>>,
    }

    impl Launcher for RecordingLauncher {
        fn launch_app(&self, entry: &AppEntry) -> std::io::Result<()> {
            self.apps.lock().unwrap().push(entry.path.clone());
            Ok(())
        }
        fn open_url(&self, url: &Url) -> std::io::Result<()> {
            self.urls.lock().unwrap().push(url.to_string());
            Ok(())
        }
    }

    struct FakeClipboard(String);

    impl ClipboardReader for FakeClipboard {
        fn read_text(&self, max: usize) -> Result<ClipboardText, String> {
            Ok(crate::tools::clipboard::truncate(self.0.clone(), max))
        }
    }

    fn whitelist_with(f: impl FnOnce(&mut ToolsConfig)) -> ToolWhitelist {
        let mut cfg = AppConfig::default();
        f(&mut cfg.tools);
        cfg.validate().unwrap();
        ToolWhitelist::from_config(&cfg.tools)
    }

    fn sample_snapshot() -> TelemetrySnapshot {
        TelemetrySnapshot {
            cpu_percent: 12.5,
            core_count: 8,
            mem_used_bytes: 4 * 1024 * 1024 * 1024,
            mem_total_bytes: 16 * 1024 * 1024 * 1024,
            swap_used_bytes: 0,
            swap_total_bytes: 0,
            disks: vec![crate::tools::telemetry::DiskStat {
                mount: "C:\\".into(),
                total_bytes: 1000,
                available_bytes: 250,
            }],
            net_rx_bytes_per_sec: 2048,
            net_tx_bytes_per_sec: 1024,
            uptime_secs: 7200,
            battery: None,
        }
    }

    fn executor(
        dir: &std::path::Path,
        snapshot: Option<TelemetrySnapshot>,
    ) -> (Executor, Arc<RecordingLauncher>) {
        let launcher = Arc::new(RecordingLauncher::default());
        let (_tx, rx) = watch::channel(snapshot.map(Arc::new));
        let exec = Executor::new(
            Arc::new(whitelist_with(|_| {})),
            launcher.clone(),
            Arc::new(FakeClipboard("hello clipboard".into())),
            Arc::new(NotesStore::new(dir)),
            rx,
            8000,
        );
        (exec, launcher)
    }

    #[test]
    fn app_whitelist_is_exact() {
        let wl = whitelist_with(|_| {});
        assert_eq!(wl.resolve_app("notepad").unwrap().path, "notepad.exe");
        assert_eq!(wl.resolve_app("NotePad").unwrap().path, "notepad.exe");
        assert!(matches!(wl.resolve_app("cmd"), Err(ToolError::NotAllowed(_))));
        assert!(matches!(wl.resolve_app("notepad.exe"), Err(ToolError::NotAllowed(_))));
        assert!(matches!(wl.resolve_app("note"), Err(ToolError::NotAllowed(_))));
        assert!(matches!(
            wl.check(&AssistantAction::OpenApp { name: "powershell".into() }),
            Err(ToolError::NotAllowed(_))
        ));
    }

    #[test]
    fn url_whitelist_enforces_scheme_and_credentials() {
        let wl = whitelist_with(|_| {});
        assert!(wl.validate_url("https://www.rust-lang.org/learn").is_ok());
        assert!(wl.validate_url("http://example.com").is_ok());
        for bad in [
            "file:///C:/Windows/System32/cmd.exe",
            "javascript:alert(1)",
            "ms-settings:privacy",
            "mailto:a@b.c",
            "https://user:pass@example.com",
            "C:\\Windows\\System32\\cmd.exe",
            "\\\\server\\share\\evil.exe",
        ] {
            assert!(wl.validate_url(bad).is_err(), "{bad} should be rejected");
        }
        assert!(matches!(
            wl.validate_url("https://exa mple.com"),
            Err(ToolError::InvalidArgument(_))
        ));
    }

    #[test]
    fn url_domain_allowlist_matches_subdomains_only() {
        let wl = whitelist_with(|t| t.url_domains = vec!["example.com".into()]);
        assert!(wl.validate_url("https://example.com/").is_ok());
        assert!(wl.validate_url("https://docs.example.com/x").is_ok());
        assert!(wl.validate_url("https://evilexample.com/").is_err());
        assert!(wl.validate_url("https://example.com.evil.net/").is_err());
    }

    #[test]
    fn confirmation_policy() {
        let wl = whitelist_with(|_| {});
        assert!(wl.needs_confirmation(&AssistantAction::DeleteNote { id: 1 }));
        assert!(wl.needs_confirmation(&AssistantAction::CreateNote {
            text: "a".into(),
            remind_at: None
        }));
        assert!(!wl.needs_confirmation(&AssistantAction::OpenApp { name: "notepad".into() }));
        assert!(!wl.needs_confirmation(&AssistantAction::ListNotes {}));
        let strict = whitelist_with(|t| t.confirm_launches = true);
        assert!(strict.needs_confirmation(&AssistantAction::OpenApp { name: "notepad".into() }));
        assert!(strict.needs_confirmation(&AssistantAction::OpenUrl { url: "https://a.io".into() }));
    }

    #[test]
    fn check_rejects_bad_reminder_time() {
        let wl = whitelist_with(|_| {});
        assert!(wl
            .check(&AssistantAction::CreateNote {
                text: "x".into(),
                remind_at: Some("someday".into())
            })
            .is_err());
    }

    #[tokio::test]
    async fn executes_allowed_launches_and_blocks_others() {
        let dir = tempfile::tempdir().unwrap();
        let (exec, launcher) = executor(dir.path(), None);
        exec.execute(&AssistantAction::OpenApp { name: "calculator".into() })
            .await
            .unwrap();
        exec.execute(&AssistantAction::OpenUrl { url: "https://example.com".into() })
            .await
            .unwrap();
        assert!(exec
            .execute(&AssistantAction::OpenApp { name: "regedit".into() })
            .await
            .is_err());
        assert!(exec
            .execute(&AssistantAction::OpenUrl { url: "file:///etc/passwd".into() })
            .await
            .is_err());
        assert_eq!(*launcher.apps.lock().unwrap(), vec!["calc.exe".to_owned()]);
        assert_eq!(*launcher.urls.lock().unwrap(), vec!["https://example.com/".to_owned()]);
    }

    #[tokio::test]
    async fn clipboard_summary_requests_followup() {
        let dir = tempfile::tempdir().unwrap();
        let (exec, _) = executor(dir.path(), None);
        let out = exec
            .execute(&AssistantAction::ReadClipboard { summarize: true })
            .await
            .unwrap();
        assert_eq!(out.followup.as_deref(), Some("hello clipboard"));
        let out = exec
            .execute(&AssistantAction::ReadClipboard { summarize: false })
            .await
            .unwrap();
        assert!(out.followup.is_none());
        assert!(out.summary.contains("hello clipboard"));
    }

    #[tokio::test]
    async fn stats_need_telemetry() {
        let dir = tempfile::tempdir().unwrap();
        let (exec, _) = executor(dir.path(), None);
        assert!(matches!(
            exec.execute(&AssistantAction::SystemStats { kind: StatsKind::All }).await,
            Err(ToolError::TelemetryUnavailable)
        ));
        let (exec, _) = executor(dir.path(), Some(sample_snapshot()));
        let out = exec
            .execute(&AssistantAction::SystemStats { kind: StatsKind::Cpu })
            .await
            .unwrap();
        assert!(out.summary.contains("12.5%"));
        let all = exec
            .execute(&AssistantAction::SystemStats { kind: StatsKind::All })
            .await
            .unwrap();
        assert!(all.summary.contains("Memory") && all.summary.contains("Storage"));
    }

    #[tokio::test]
    async fn notes_lifecycle_through_executor() {
        let dir = tempfile::tempdir().unwrap();
        let (exec, _) = executor(dir.path(), None);
        exec.execute(&AssistantAction::CreateNote { text: "water plants".into(), remind_at: None })
            .await
            .unwrap();
        let list = exec.execute(&AssistantAction::ListNotes {}).await.unwrap();
        assert!(list.summary.contains("water plants"));
        exec.execute(&AssistantAction::DeleteNote { id: 1 }).await.unwrap();
        assert!(exec.execute(&AssistantAction::DeleteNote { id: 1 }).await.is_err());
        assert!(dir.path().join("notes.json").exists());
    }
}
