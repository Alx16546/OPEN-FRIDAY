//! Typed configuration loader and validator.
//!
//! Resolution order (later wins):
//! 1. Built-in defaults (`AppConfig::default()`), which run fully offline using the mock LLM.
//! 2. `config.json` (path from `OPEN_FRIDAY_CONFIG`, else `./config.json`, else next to the exe).
//! 3. Environment overrides (`OPEN_FRIDAY_PROVIDER`, `OPEN_FRIDAY_BASE_URL`, `OPEN_FRIDAY_MODEL`,
//!    `OPEN_FRIDAY_API_KEY`, and the provider key variable named by `llm.api_key_env`).
//!
//! Unknown JSON fields are rejected so typos surface as readable errors instead of being ignored.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Executables that may never be registered as launchable apps, even by the user's config:
/// they are generic interpreters that would turn the app allowlist into arbitrary code execution.
const FORBIDDEN_EXECUTABLES: &[&str] = &[
    "cmd", "powershell", "pwsh", "wscript", "cscript", "mshta", "rundll32", "regsvr32", "bash",
    "sh", "wsl", "python", "pythonw", "node", "msiexec", "reg", "schtasks", "certutil",
];

/// URL schemes that may ever be enabled. `file:`, `javascript:` and friends are never allowed.
const PERMITTED_URL_SCHEMES: &[&str] = &["https", "http", "mailto"];

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config file '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid JSON in config file '{path}': {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("invalid configuration: {0}")]
    Invalid(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    /// Built-in pure-Rust local AI engine (`candle` + GGUF). Zero external apps required.
    #[serde(alias = "builtin", alias = "local")]
    Embedded,
    /// Offline rule-based responder. Always available for testing or ultra-lightweight fallback.
    Mock,
    /// Any OpenAI-compatible `/chat/completions` endpoint (OpenAI, LM Studio, vLLM, llama.cpp...).
    #[serde(alias = "openai_compatible")]
    OpenAi,
    /// Native Ollama `/api/chat` endpoint.
    Ollama,
}

#[allow(clippy::derivable_impls)]
impl Default for Provider {
    fn default() -> Self {
        #[cfg(feature = "embedded-llm")]
        {
            Provider::Embedded
        }
        #[cfg(not(feature = "embedded-llm"))]
        {
            Provider::Mock
        }
    }
}

impl Provider {
    pub fn default_base_url(self) -> &'static str {
        match self {
            Provider::Embedded | Provider::Mock => "",
            Provider::OpenAi => "https://api.openai.com/v1",
            Provider::Ollama => "http://localhost:11434",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Provider::Embedded => "Built-in",
            Provider::Ollama => "Ollama",
            Provider::OpenAi => "OpenAI",
            Provider::Mock => "Mock",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "embedded" | "builtin" | "local" => Some(Provider::Embedded),
            "mock" => Some(Provider::Mock),
            "openai" | "open_ai" | "openai_compatible" => Some(Provider::OpenAi),
            "ollama" => Some(Provider::Ollama),
            _ => None,
        }
    }
}

/// Curated compact quantized models supported out of the box by the built-in engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum EmbeddedPreset {
    #[default]
    #[serde(rename = "qwen2.5-0.5b")]
    Qwen25_05b,
    #[serde(rename = "qwen2.5-1.5b")]
    Qwen25_15b,
    #[serde(rename = "llama3.2-1b")]
    Llama32_1b,
}

impl EmbeddedPreset {
    pub fn id(self) -> &'static str {
        match self {
            EmbeddedPreset::Qwen25_05b => "qwen2.5-0.5b",
            EmbeddedPreset::Qwen25_15b => "qwen2.5-1.5b",
            EmbeddedPreset::Llama32_1b => "llama3.2-1b",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmbeddedLlmConfig {
    pub preset: EmbeddedPreset,
    /// Optional custom local `.gguf` model path (overrides `preset` download).
    pub model_path: Option<PathBuf>,
    /// Optional custom local `tokenizer.json` path (overrides `preset` download).
    pub tokenizer_path: Option<PathBuf>,
    /// Automatically download the preset weights & tokenizer on first use if missing.
    pub auto_download: bool,
    pub top_p: f64,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub max_context_tokens: usize,
    pub seed: u64,
}

impl Default for EmbeddedLlmConfig {
    fn default() -> Self {
        Self {
            preset: EmbeddedPreset::Qwen25_05b,
            model_path: None,
            tokenizer_path: None,
            auto_download: true,
            top_p: 0.9,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            max_context_tokens: 2048,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LlmConfig {
    pub provider: Provider,
    /// Empty string means "use the provider default".
    pub base_url: String,
    pub model: String,
    /// Dedicated Ollama boost endpoint so live switching keeps both configs ready.
    pub ollama_base_url: String,
    /// Dedicated Ollama boost model name.
    pub ollama_model: String,
    /// Inline API key. Prefer `api_key_env` so secrets stay out of files.
    pub api_key: Option<String>,
    /// Name of the environment variable holding the API key.
    pub api_key_env: String,
    pub temperature: f32,
    pub max_tokens: u32,
    pub connect_timeout_secs: u64,
    pub request_timeout_secs: u64,
    /// Number of most recent chat entries sent as context.
    pub context_messages: usize,
    /// Settings for the built-in pure-Rust local AI engine.
    pub embedded: EmbeddedLlmConfig,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            provider: Provider::default(),
            base_url: String::new(),
            model: "gpt-4o-mini".to_owned(),
            ollama_base_url: "http://localhost:11434".to_owned(),
            ollama_model: "llama3.2".to_owned(),
            api_key: None,
            api_key_env: "OPENAI_API_KEY".to_owned(),
            temperature: 0.3,
            max_tokens: 1024,
            connect_timeout_secs: 10,
            request_timeout_secs: 120,
            context_messages: 20,
            embedded: EmbeddedLlmConfig::default(),
        }
    }
}

impl LlmConfig {
    /// Base URL for the currently selected provider (without trailing slash).
    pub fn effective_base_url(&self) -> String {
        self.effective_base_url_for(self.provider)
    }

    /// Base URL for a target provider, enabling live Power-Boost switching without losing settings.
    pub fn effective_base_url_for(&self, provider: Provider) -> String {
        let raw = match provider {
            Provider::Embedded | Provider::Mock => "",
            Provider::Ollama => {
                if self.provider == Provider::Ollama && !self.base_url.trim().is_empty() {
                    self.base_url.trim()
                } else if !self.ollama_base_url.trim().is_empty() {
                    self.ollama_base_url.trim()
                } else {
                    provider.default_base_url()
                }
            }
            Provider::OpenAi => {
                let b = self.base_url.trim();
                let is_ollama_default = b.trim_end_matches('/') == "http://localhost:11434";
                if !b.is_empty() && !(self.provider != Provider::OpenAi && is_ollama_default) {
                    b
                } else {
                    provider.default_base_url()
                }
            }
        };
        raw.trim_end_matches('/').to_owned()
    }

    /// Model identifier for a target provider.
    pub fn effective_model_for(&self, provider: Provider) -> String {
        match provider {
            Provider::Embedded => self.embedded.preset.id().to_owned(),
            Provider::Mock => "mock".to_owned(),
            Provider::Ollama => {
                if self.provider == Provider::Ollama && !self.model.trim().is_empty() {
                    self.model.trim().to_owned()
                } else if !self.ollama_model.trim().is_empty() {
                    self.ollama_model.trim().to_owned()
                } else {
                    "llama3.2".to_owned()
                }
            }
            Provider::OpenAi => {
                if !self.model.trim().is_empty() {
                    self.model.trim().to_owned()
                } else {
                    "gpt-4o-mini".to_owned()
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TelemetryConfig {
    pub interval_ms: u64,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self { interval_ms: 1500 }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppEntry {
    /// Executable name (resolved via PATH) or absolute path. Never run through a shell.
    pub path: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub description: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ToolsConfig {
    /// Allowlisted applications keyed by the short name the assistant uses.
    pub apps: BTreeMap<String, AppEntry>,
    /// Allowed URL schemes (subset of https/http/mailto).
    pub url_schemes: Vec<String>,
    /// Optional domain allowlist. Empty means any domain (subdomains match their parent).
    pub url_domains: Vec<String>,
    /// Ask for confirmation before launching apps / opening URLs too.
    pub confirm_launches: bool,
    /// Maximum clipboard characters read by the clipboard tool.
    pub clipboard_max_chars: usize,
}

impl Default for ToolsConfig {
    fn default() -> Self {
        let mut apps = BTreeMap::new();
        let mut add = |name: &str, path: &str, desc: &str| {
            apps.insert(
                name.to_owned(),
                AppEntry {
                    path: path.to_owned(),
                    args: Vec::new(),
                    description: Some(desc.to_owned()),
                },
            );
        };
        add("notepad", "notepad.exe", "Windows Notepad");
        add("calculator", "calc.exe", "Windows Calculator");
        add("explorer", "explorer.exe", "File Explorer");
        add("paint", "mspaint.exe", "Microsoft Paint");
        add("taskmgr", "taskmgr.exe", "Task Manager");
        Self {
            apps,
            url_schemes: vec!["https".to_owned(), "http".to_owned()],
            url_domains: Vec::new(),
            confirm_launches: false,
            clipboard_max_chars: 8000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DataConfig {
    /// Relative paths are resolved against the config file's directory (or the exe directory).
    pub dir: PathBuf,
    pub max_history: usize,
    pub max_tool_log: usize,
}

impl Default for DataConfig {
    fn default() -> Self {
        Self {
            dir: PathBuf::from("data"),
            max_history: 500,
            max_tool_log: 500,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UiConfig {
    pub width: f32,
    pub height: f32,
    pub always_on_top: bool,
    /// Background panel opacity (0.3 – 1.0).
    pub opacity: f32,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            width: 1040.0,
            height: 700.0,
            always_on_top: false,
            opacity: 0.92,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SttProvider {
    #[default]
    Auto,
    WhisperApi,
    Mock,
    Disabled,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VoiceConfig {
    pub tts_enabled: bool,
    pub tts_rate: f32,
    pub tts_volume: f32,
    pub stt_provider: SttProvider,
    /// Optional OpenAI-compatible `/audio/transcriptions` endpoint. Empty derives from LLM config.
    pub stt_url: String,
    pub stt_model: String,
    pub stt_language: Option<String>,
    pub max_record_secs: u64,
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            tts_enabled: true,
            tts_rate: 1.0,
            tts_volume: 1.0,
            stt_provider: SttProvider::Auto,
            stt_url: String::new(),
            stt_model: "whisper-1".to_owned(),
            stt_language: None,
            max_record_secs: 30,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TrayConfig {
    pub enabled: bool,
    pub hotkey: String,
    pub minimize_to_tray: bool,
    pub start_minimized: bool,
}

impl Default for TrayConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            hotkey: "Alt+Space".to_owned(),
            minimize_to_tray: true,
            start_minimized: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct AppConfig {
    pub llm: LlmConfig,
    pub telemetry: TelemetryConfig,
    pub voice: VoiceConfig,
    pub tray: TrayConfig,
    pub tools: ToolsConfig,
    pub data: DataConfig,
    pub ui: UiConfig,
}

/// Result of loading: the validated config plus where it came from.
#[derive(Debug, Clone)]
pub struct LoadedConfig {
    pub config: AppConfig,
    /// The config file used, if any.
    pub source: Option<PathBuf>,
    /// Absolute data directory.
    pub data_dir: PathBuf,
}

impl AppConfig {
    /// Parse a JSON document (strict: unknown fields are errors).
    pub fn from_json_str(json: &str, origin: &Path) -> Result<Self, ConfigError> {
        serde_json::from_str(json).map_err(|source| ConfigError::Parse {
            path: origin.to_path_buf(),
            source,
        })
    }

    /// Load from a file. A missing file yields defaults; any other read error is reported.
    pub fn from_file(path: &Path) -> Result<Option<Self>, ConfigError> {
        match std::fs::read_to_string(path) {
            Ok(text) => Self::from_json_str(&text, path).map(Some),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(source) => Err(ConfigError::Io {
                path: path.to_path_buf(),
                source,
            }),
        }
    }

    /// Apply environment overrides using an injectable lookup (testable without touching the
    /// process environment).
    pub fn apply_env(&mut self, lookup: &dyn Fn(&str) -> Option<String>) -> Result<(), ConfigError> {
        let non_empty = |key: &str| lookup(key).filter(|v| !v.trim().is_empty());

        if let Some(p) = non_empty("OPEN_FRIDAY_PROVIDER") {
            self.llm.provider = Provider::parse(&p).ok_or_else(|| {
                ConfigError::Invalid(format!(
                    "OPEN_FRIDAY_PROVIDER='{p}' is not one of: embedded, mock, openai, ollama"
                ))
            })?;
        }
        if let Some(url) = non_empty("OPEN_FRIDAY_BASE_URL") {
            self.llm.base_url = url;
        }
        if let Some(model) = non_empty("OPEN_FRIDAY_MODEL") {
            self.llm.model = model;
        }
        // Explicit app-specific key wins, then inline config key, then the provider env var.
        if let Some(key) = non_empty("OPEN_FRIDAY_API_KEY") {
            self.llm.api_key = Some(key);
        } else if self.llm.api_key.as_deref().is_none_or(|k| k.trim().is_empty()) {
            let env_name = self.llm.api_key_env.trim().to_owned();
            self.llm.api_key = if env_name.is_empty() {
                None
            } else {
                non_empty(&env_name)
            };
        }
        Ok(())
    }

    /// Validate and normalise values. Returns a descriptive error for the first problem found.
    pub fn validate(&mut self) -> Result<(), ConfigError> {
        let invalid = |msg: String| Err(ConfigError::Invalid(msg));

        // LLM
        if !matches!(self.llm.provider, Provider::Mock | Provider::Embedded) {
            let base = self.llm.effective_base_url();
            match url::Url::parse(&base) {
                Ok(u) if matches!(u.scheme(), "http" | "https") && u.host().is_some() => {}
                _ => return invalid(format!("llm.base_url '{base}' must be an http(s) URL")),
            }
            if self.llm.model.trim().is_empty() {
                return invalid("llm.model must not be empty".to_owned());
            }
        }
        let ollama_url = self.llm.ollama_base_url.trim();
        if !ollama_url.is_empty() {
            match url::Url::parse(ollama_url) {
                Ok(u) if matches!(u.scheme(), "http" | "https") && u.host().is_some() => {}
                _ => {
                    return invalid(format!(
                        "llm.ollama_base_url '{ollama_url}' must be an http(s) URL"
                    ))
                }
            }
        }
        // Embedded LLM parameters
        let emb = &self.llm.embedded;
        if !(0.05..=1.0).contains(&emb.top_p) {
            return invalid(format!(
                "llm.embedded.top_p must be within 0.05–1.0 (got {})",
                emb.top_p
            ));
        }
        if !(1.0..=2.0).contains(&emb.repeat_penalty) {
            return invalid(format!(
                "llm.embedded.repeat_penalty must be within 1.0–2.0 (got {})",
                emb.repeat_penalty
            ));
        }
        if emb.repeat_last_n > 512 {
            return invalid("llm.embedded.repeat_last_n must be within 0–512".to_owned());
        }
        if !(256..=16_384).contains(&emb.max_context_tokens) {
            return invalid("llm.embedded.max_context_tokens must be within 256–16384".to_owned());
        }
        if !(0.0..=2.0).contains(&self.llm.temperature) {
            return invalid(format!(
                "llm.temperature must be within 0.0–2.0 (got {})",
                self.llm.temperature
            ));
        }
        if !(16..=32_768).contains(&self.llm.max_tokens) {
            return invalid(format!(
                "llm.max_tokens must be within 16–32768 (got {})",
                self.llm.max_tokens
            ));
        }
        if !(1..=120).contains(&self.llm.connect_timeout_secs) {
            return invalid("llm.connect_timeout_secs must be within 1–120".to_owned());
        }
        if !(5..=900).contains(&self.llm.request_timeout_secs) {
            return invalid("llm.request_timeout_secs must be within 5–900".to_owned());
        }
        if !(1..=200).contains(&self.llm.context_messages) {
            return invalid("llm.context_messages must be within 1–200".to_owned());
        }
        if let Some(key) = &self.llm.api_key {
            if key.trim().is_empty() {
                self.llm.api_key = None;
            }
        }

        // Telemetry
        if !(500..=10_000).contains(&self.telemetry.interval_ms) {
            return invalid(format!(
                "telemetry.interval_ms must be within 500–10000 (got {})",
                self.telemetry.interval_ms
            ));
        }

        // Voice
        if !(0.5..=2.0).contains(&self.voice.tts_rate) {
            return invalid(format!(
                "voice.tts_rate must be within 0.5–2.0 (got {})",
                self.voice.tts_rate
            ));
        }
        if !(0.0..=1.0).contains(&self.voice.tts_volume) {
            return invalid(format!(
                "voice.tts_volume must be within 0.0–1.0 (got {})",
                self.voice.tts_volume
            ));
        }
        let stt_url = self.voice.stt_url.trim();
        if !stt_url.is_empty() {
            match url::Url::parse(stt_url) {
                Ok(u) if matches!(u.scheme(), "http" | "https") && u.host().is_some() => {}
                _ => return invalid(format!("voice.stt_url '{stt_url}' must be an http(s) URL")),
            }
        }
        if !(2..=120).contains(&self.voice.max_record_secs) {
            return invalid("voice.max_record_secs must be within 2–120".to_owned());
        }

        // Tray
        if self.tray.enabled {
            crate::tray::HotkeySpec::parse(&self.tray.hotkey)
                .map_err(|e| ConfigError::Invalid(format!("tray.hotkey: {e}")))?;
        }

        // Tools
        for (name, entry) in &self.tools.apps {
            if !is_valid_app_name(name) {
                return invalid(format!(
                    "tools.apps key '{name}' must be 1–32 chars of a-z, 0-9, '-' or '_'"
                ));
            }
            let path = entry.path.trim();
            if path.is_empty() {
                return invalid(format!("tools.apps.{name}.path must not be empty"));
            }
            if is_forbidden_executable(path) {
                return invalid(format!(
                    "tools.apps.{name}.path '{path}' is a shell/script interpreter and cannot be allowlisted"
                ));
            }
            if entry.args.iter().any(|a| a.contains('\0')) {
                return invalid(format!("tools.apps.{name}.args must not contain NUL bytes"));
            }
        }
        let mut schemes = Vec::new();
        for s in &self.tools.url_schemes {
            let s = s.trim().to_ascii_lowercase();
            if !PERMITTED_URL_SCHEMES.contains(&s.as_str()) {
                return invalid(format!(
                    "tools.url_schemes entry '{s}' is not permitted (allowed: https, http, mailto)"
                ));
            }
            if !schemes.contains(&s) {
                schemes.push(s);
            }
        }
        self.tools.url_schemes = schemes;
        let mut domains = Vec::new();
        for d in &self.tools.url_domains {
            let d = d.trim().trim_start_matches("*.").trim_matches('.').to_ascii_lowercase();
            if d.is_empty() || d.contains(['/', ':', ' ', '@']) {
                return invalid(format!("tools.url_domains entry '{d}' is not a bare domain"));
            }
            domains.push(d);
        }
        self.tools.url_domains = domains;
        if !(64..=200_000).contains(&self.tools.clipboard_max_chars) {
            return invalid("tools.clipboard_max_chars must be within 64–200000".to_owned());
        }

        // Data
        if self.data.dir.as_os_str().is_empty() {
            return invalid("data.dir must not be empty".to_owned());
        }
        if !(10..=100_000).contains(&self.data.max_history) {
            return invalid("data.max_history must be within 10–100000".to_owned());
        }
        if !(10..=100_000).contains(&self.data.max_tool_log) {
            return invalid("data.max_tool_log must be within 10–100000".to_owned());
        }

        // UI
        if !(0.3..=1.0).contains(&self.ui.opacity) {
            return invalid(format!("ui.opacity must be within 0.3–1.0 (got {})", self.ui.opacity));
        }
        if !(480.0..=7680.0).contains(&self.ui.width) || !(360.0..=4320.0).contains(&self.ui.height)
        {
            return invalid("ui.width/ui.height are out of range".to_owned());
        }
        Ok(())
    }
}

pub fn is_valid_app_name(name: &str) -> bool {
    (1..=32).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
}

fn is_forbidden_executable(path: &str) -> bool {
    let file = path.rsplit(['\\', '/']).next().unwrap_or(path).to_ascii_lowercase();
    let stem = file
        .strip_suffix(".exe")
        .or_else(|| file.strip_suffix(".com"))
        .or_else(|| file.strip_suffix(".bat"))
        .or_else(|| file.strip_suffix(".cmd"))
        .unwrap_or(&file);
    // Batch/script files are interpreters in disguise.
    let script_ext = [".bat", ".cmd", ".ps1", ".vbs", ".js", ".wsf", ".hta", ".lnk", ".msi"]
        .iter()
        .any(|ext| file.ends_with(ext));
    script_ext || FORBIDDEN_EXECUTABLES.contains(&stem)
}

/// Locate, load, override from the environment and validate the configuration.
pub fn load() -> Result<LoadedConfig, ConfigError> {
    let env_lookup = |k: &str| std::env::var(k).ok();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let cwd = std::env::current_dir().ok();
    load_with(env_lookup, cwd.as_deref(), exe_dir.as_deref())
}

/// Testable core of [`load`].
pub fn load_with(
    env: impl Fn(&str) -> Option<String>,
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
) -> Result<LoadedConfig, ConfigError> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(explicit) = env("OPEN_FRIDAY_CONFIG").filter(|v| !v.trim().is_empty()) {
        // An explicitly requested file must exist.
        let path = PathBuf::from(explicit);
        let path = match (path.is_relative(), cwd) {
            (true, Some(c)) => c.join(path),
            _ => path,
        };
        return match AppConfig::from_file(&path)? {
            Some(cfg) => finish(Some((cfg, path)), &env, cwd, exe_dir),
            None => Err(ConfigError::Io {
                path,
                source: std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "OPEN_FRIDAY_CONFIG points to a missing file",
                ),
            }),
        };
    }
    if let Some(c) = cwd {
        candidates.push(c.join("config.json"));
    }
    if let Some(e) = exe_dir {
        candidates.push(e.join("config.json"));
    }
    for candidate in &candidates {
        if let Some(cfg) = AppConfig::from_file(candidate)? {
            return finish(Some((cfg, candidate.clone())), &env, cwd, exe_dir);
        }
    }
    finish(None, &env, cwd, exe_dir)
}

fn finish(
    found: Option<(AppConfig, PathBuf)>,
    env: &dyn Fn(&str) -> Option<String>,
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
) -> Result<LoadedConfig, ConfigError> {
    let (mut config, source) = match found {
        Some((c, p)) => (c, Some(p)),
        None => (AppConfig::default(), None),
    };
    config.apply_env(env)?;
    config.validate()?;
    let base = source
        .as_deref()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .or_else(|| exe_dir.map(Path::to_path_buf))
        .or_else(|| cwd.map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let data_dir = if config.data.dir.is_absolute() {
        config.data.dir.clone()
    } else {
        base.join(&config.data.dir)
    };
    Ok(LoadedConfig {
        config,
        source,
        data_dir,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn no_env(_: &str) -> Option<String> {
        None
    }

    fn env_map(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |k: &str| map.get(k).cloned()
    }

    #[test]
    fn defaults_are_valid_and_offline() {
        let mut cfg = AppConfig::default();
        cfg.validate().unwrap();
        #[cfg(feature = "embedded-llm")]
        assert_eq!(cfg.llm.provider, Provider::Embedded);
        #[cfg(not(feature = "embedded-llm"))]
        assert_eq!(cfg.llm.provider, Provider::Mock);
        assert!(cfg.tools.apps.contains_key("notepad"));
        assert_eq!(cfg.telemetry.interval_ms, 1500);
    }

    #[test]
    fn missing_file_yields_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let loaded = load_with(no_env, Some(dir.path()), None).unwrap();
        assert!(loaded.source.is_none());
        #[cfg(feature = "embedded-llm")]
        assert_eq!(loaded.config.llm.provider, Provider::Embedded);
        #[cfg(not(feature = "embedded-llm"))]
        assert_eq!(loaded.config.llm.provider, Provider::Mock);
        assert_eq!(loaded.data_dir, dir.path().join("data"));
    }

    #[test]
    fn loads_partial_file_and_fills_defaults() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{ "llm": { "provider": "ollama", "model": "llama3.2" }, "telemetry": { "interval_ms": 1000 } }"#,
        )
        .unwrap();
        let loaded = load_with(no_env, Some(dir.path()), None).unwrap();
        assert_eq!(loaded.config.llm.provider, Provider::Ollama);
        assert_eq!(loaded.config.llm.model, "llama3.2");
        assert_eq!(loaded.config.llm.effective_base_url(), "http://localhost:11434");
        assert_eq!(loaded.config.telemetry.interval_ms, 1000);
        assert_eq!(loaded.config.llm.max_tokens, 1024);
        assert_eq!(loaded.source.as_deref(), Some(dir.path().join("config.json").as_path()));
    }

    #[test]
    fn rejects_unknown_fields() {
        let err = AppConfig::from_json_str(r#"{ "llm": { "modle": "x" } }"#, Path::new("c.json"))
            .unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }), "{err}");
    }

    #[test]
    fn rejects_malformed_json() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), "{ not json").unwrap();
        let err = load_with(no_env, Some(dir.path()), None).unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }));
    }

    #[test]
    fn rejects_out_of_range_values() {
        let mut cfg = AppConfig::default();
        cfg.telemetry.interval_ms = 50;
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.llm.temperature = 3.5;
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.ui.opacity = 0.0;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_shell_interpreters_in_app_allowlist() {
        for bad in [
            "cmd.exe",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
            "pwsh",
            "evil.bat",
            "script.ps1",
            "mshta.exe",
        ] {
            let mut cfg = AppConfig::default();
            cfg.tools.apps.insert(
                "bad".to_owned(),
                AppEntry {
                    path: bad.to_owned(),
                    args: vec![],
                    description: None,
                },
            );
            assert!(cfg.validate().is_err(), "{bad} should be rejected");
        }
    }

    #[test]
    fn rejects_invalid_app_names_and_schemes() {
        let mut cfg = AppConfig::default();
        cfg.tools.apps.insert(
            "Bad Name".to_owned(),
            AppEntry {
                path: "notepad.exe".to_owned(),
                args: vec![],
                description: None,
            },
        );
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.tools.url_schemes = vec!["file".to_owned()];
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.tools.url_schemes = vec!["javascript".to_owned()];
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn normalises_schemes_and_domains() {
        let mut cfg = AppConfig::default();
        cfg.tools.url_schemes = vec!["HTTPS".to_owned(), "https".to_owned()];
        cfg.tools.url_domains = vec!["*.Example.com".to_owned()];
        cfg.validate().unwrap();
        assert_eq!(cfg.tools.url_schemes, vec!["https".to_owned()]);
        assert_eq!(cfg.tools.url_domains, vec!["example.com".to_owned()]);
    }

    #[test]
    fn env_overrides_apply() {
        let dir = tempfile::tempdir().unwrap();
        let env = env_map(&[
            ("OPEN_FRIDAY_PROVIDER", "openai"),
            ("OPEN_FRIDAY_MODEL", "gpt-test"),
            ("OPEN_FRIDAY_BASE_URL", "http://127.0.0.1:1234/v1/"),
            ("OPENAI_API_KEY", "sk-from-env"),
        ]);
        let loaded = load_with(env, Some(dir.path()), None).unwrap();
        let llm = &loaded.config.llm;
        assert_eq!(llm.provider, Provider::OpenAi);
        assert_eq!(llm.model, "gpt-test");
        assert_eq!(llm.effective_base_url(), "http://127.0.0.1:1234/v1");
        assert_eq!(llm.api_key.as_deref(), Some("sk-from-env"));
    }

    #[test]
    fn app_specific_key_wins_over_inline_key() {
        let mut cfg = AppConfig::default();
        cfg.llm.api_key = Some("inline".to_owned());
        cfg.apply_env(&env_map(&[("OPEN_FRIDAY_API_KEY", "override")])).unwrap();
        assert_eq!(cfg.llm.api_key.as_deref(), Some("override"));

        let mut cfg = AppConfig::default();
        cfg.llm.api_key = Some("inline".to_owned());
        cfg.apply_env(&env_map(&[("OPENAI_API_KEY", "provider")])).unwrap();
        assert_eq!(cfg.llm.api_key.as_deref(), Some("inline"));
    }

    #[test]
    fn invalid_provider_env_is_reported() {
        let mut cfg = AppConfig::default();
        let err = cfg
            .apply_env(&env_map(&[("OPEN_FRIDAY_PROVIDER", "skynet")]))
            .unwrap_err();
        assert!(err.to_string().contains("skynet"));
    }

    #[test]
    fn explicit_missing_config_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let env = env_map(&[("OPEN_FRIDAY_CONFIG", "nope.json")]);
        assert!(load_with(env, Some(dir.path()), None).is_err());
    }

    #[test]
    fn example_config_is_valid() {
        let text = include_str!("../config.example.json");
        let mut cfg = AppConfig::from_json_str(text, Path::new("config.example.json")).unwrap();
        cfg.validate().unwrap();
        assert!(!cfg.tools.apps.is_empty());
        assert_eq!(cfg.llm.provider, Provider::Embedded);
    }

    #[test]
    fn embedded_env_and_validation() {
        let dir = tempfile::tempdir().unwrap();
        let loaded = load_with(
            env_map(&[("OPEN_FRIDAY_PROVIDER", "embedded")]),
            Some(dir.path()),
            None,
        )
        .unwrap();
        assert_eq!(loaded.config.llm.provider, Provider::Embedded);
        assert_eq!(
            loaded.config.llm.effective_base_url_for(Provider::Ollama),
            "http://localhost:11434"
        );
        assert_eq!(
            loaded.config.llm.effective_base_url_for(Provider::OpenAi),
            "https://api.openai.com/v1"
        );

        let mut cfg = AppConfig::default();
        cfg.llm.embedded.top_p = 1.5;
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.llm.embedded.repeat_penalty = 0.5;
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.llm.embedded.max_context_tokens = 128;
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.llm.ollama_base_url = "ftp://localhost:11434".to_owned();
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn voice_and_tray_validation() {
        let mut cfg = AppConfig::default();
        cfg.voice.tts_rate = 3.0;
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.voice.tts_volume = -0.1;
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.voice.stt_url = "file:///tmp/x".to_owned();
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.voice.max_record_secs = 1;
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.tray.hotkey = "Space".to_owned();
        assert!(cfg.validate().is_err());

        cfg.tray.enabled = false;
        assert!(cfg.validate().is_ok());
    }
}
