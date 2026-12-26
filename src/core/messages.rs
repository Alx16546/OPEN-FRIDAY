//! Message types exchanged between the UI thread and background workers, plus persisted
//! history records. The UI only ever `try_send`s [`UiCommand`]s and `try_recv`s
//! [`WorkerEvent`]s, so the render loop never blocks.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::config::Provider;
use crate::core::parser::AssistantAction;
use crate::tools::notes::Note;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    User,
    Assistant,
    Tool,
    System,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatEntry {
    pub role: Role,
    pub content: String,
    pub timestamp: DateTime<Utc>,
}

impl ChatEntry {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            timestamp: Utc::now(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolStatus {
    Executed,
    Failed,
    Denied,
    Rejected,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolLogEntry {
    pub timestamp: DateTime<Utc>,
    pub action: String,
    pub description: String,
    pub status: ToolStatus,
    pub detail: String,
}

/// An action waiting for the user's approval in the HUD.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingAction {
    pub id: u64,
    pub action: AssistantAction,
    pub description: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssistantStatus {
    Idle,
    Listening,
    Transcribing,
    Downloading,
    Thinking,
    Streaming,
    Executing,
    AwaitingConfirmation,
}

impl AssistantStatus {
    pub fn label(self) -> &'static str {
        match self {
            AssistantStatus::Idle => "STANDBY",
            AssistantStatus::Listening => "LISTENING",
            AssistantStatus::Transcribing => "TRANSCRIBING",
            AssistantStatus::Downloading => "DOWNLOADING AI",
            AssistantStatus::Thinking => "THINKING",
            AssistantStatus::Streaming => "RESPONDING",
            AssistantStatus::Executing => "EXECUTING",
            AssistantStatus::AwaitingConfirmation => "AWAITING APPROVAL",
        }
    }
}

/// Lifecycle state of the embedded pure-Rust local AI model.
#[cfg_attr(not(feature = "embedded-llm"), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelState {
    NotDownloaded {
        preset: String,
        size_mb: u32,
    },
    Downloading {
        file: String,
        downloaded_bytes: u64,
        total_bytes: Option<u64>,
    },
    Cached {
        preset: String,
    },
    Loading {
        preset: String,
    },
    Ready {
        preset: String,
        arch: String,
    },
    #[cfg_attr(feature = "embedded-llm", allow(dead_code))]
    Unavailable(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoticeLevel {
    Info,
    Warning,
    Error,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Notice {
    pub level: NoticeLevel,
    pub text: String,
    pub timestamp: DateTime<Utc>,
}

impl Notice {
    pub fn new(level: NoticeLevel, text: impl Into<String>) -> Self {
        Self {
            level,
            text: text.into(),
            timestamp: Utc::now(),
        }
    }
}

/// UI → worker.
#[derive(Debug, Clone, PartialEq)]
pub enum UiCommand {
    Submit(String),
    ResolveAction { id: u64, approved: bool },
    Cancel,
    WipeHistory,
    SwitchProvider(Provider),
    DownloadEmbeddedModel,
    UnloadEmbeddedModel,
    ToggleVoiceListening,
    SetTtsEnabled(bool),
    #[allow(dead_code)]
    StopSpeaking,
}

/// Worker → UI.
#[derive(Debug, Clone, PartialEq)]
pub enum WorkerEvent {
    HistoryLoaded {
        chat: Vec<ChatEntry>,
        tools: Vec<ToolLogEntry>,
    },
    Status(AssistantStatus),
    StreamStarted,
    StreamDelta(String),
    StreamFinished,
    Chat(ChatEntry),
    ActionPending(PendingAction),
    ActionCleared(u64),
    ToolLog(ToolLogEntry),
    Reminder(Note),
    HistoryWiped,
    Notice(Notice),
    ProviderChanged {
        provider: Provider,
        label: String,
    },
    ModelState(ModelState),
    AudioLevel(f32),
    TtsStateChanged(bool),
}
