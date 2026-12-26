//! Background orchestrator worker.
//!
//! Owns conversation history, tool audit log, pending confirmation state, cancellable LLM
//! streaming/download tasks, voice STT/TTS coordination, live provider switching, and
//! reminder polling. The UI communicates with this worker exclusively via bounded channels.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use chrono::{Local, Utc};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

use crate::config::{LlmConfig, Provider};
use crate::core::client::{
    self, ChatMessage, ChatRole, ClientError, LlmClient, TOOL_RESULT_PREFIX,
};
use crate::core::embedded::ModelStateCallback;
use crate::core::executor::Executor;
use crate::core::messages::{
    AssistantStatus, ChatEntry, ModelState, Notice, NoticeLevel, PendingAction, Role,
    ToolLogEntry, ToolStatus, UiCommand, WorkerEvent,
};
use crate::core::parser::{self, AssistantAction, ParseError, ParsedResponse};
use crate::storage;
use crate::tools::telemetry::Repaint;
use crate::voice::{VoiceController, VoiceError};

const HISTORY_FILE: &str = "history.json";
const TOOL_LOG_FILE: &str = "tool_log.json";
const REMINDER_POLL_SECS: u64 = 15;
const DELTA_CHANNEL_CAPACITY: usize = 64;
const TASK_DONE_CAPACITY: usize = 8;

/// Dependencies required to start the background worker.
pub struct WorkerDeps {
    pub llm_cfg: LlmConfig,
    pub client: Arc<LlmClient>,
    pub executor: Arc<Executor>,
    pub voice: VoiceController,
    pub data_dir: PathBuf,
    pub context_messages: usize,
    pub max_history: usize,
    pub max_tool_log: usize,
    pub initial_notices: Vec<Notice>,
}

struct GenDone {
    id: u64,
    allow_actions: bool,
    result: Result<String, ClientError>,
}

struct DownloadDone {
    id: u64,
    result: Result<(), ClientError>,
}

struct SttDone {
    id: u64,
    result: Result<String, VoiceError>,
}

struct WorkerState {
    deps: WorkerDeps,
    event_tx: mpsc::Sender<WorkerEvent>,
    repaint: Repaint,
    gen_done_tx: mpsc::Sender<GenDone>,
    download_done_tx: mpsc::Sender<DownloadDone>,
    stt_done_tx: mpsc::Sender<SttDone>,
    history_path: PathBuf,
    tool_log_path: PathBuf,
    history: Vec<ChatEntry>,
    tool_log: Vec<ToolLogEntry>,
    active_gen: Option<(u64, Arc<AtomicBool>, JoinHandle<()>)>,
    active_download: Option<(u64, Arc<AtomicBool>, JoinHandle<()>)>,
    active_stt: Option<(u64, JoinHandle<()>)>,
    next_task_id: u64,
    pending_action: Option<PendingAction>,
    next_action_id: u64,
}

impl WorkerState {
    fn next_id(&mut self) -> u64 {
        self.next_task_id = self.next_task_id.wrapping_add(1);
        self.next_task_id
    }

    fn model_state_callback(&self) -> ModelStateCallback {
        let tx = self.event_tx.clone();
        let repaint = Arc::clone(&self.repaint);
        Arc::new(move |state: ModelState| {
            let _ = tx.try_send(WorkerEvent::ModelState(state));
            repaint();
        })
    }

    async fn emit(&self, event: WorkerEvent) {
        if self.event_tx.send(event).await.is_ok() {
            (self.repaint)();
        }
    }

    async fn emit_notice(&self, level: NoticeLevel, text: impl Into<String>) {
        self.emit(WorkerEvent::Notice(Notice::new(level, text)))
            .await;
    }

    async fn set_status(&self, status: AssistantStatus) {
        self.emit(WorkerEvent::Status(status)).await;
    }

    async fn emit_client_state(&self) {
        self.emit(WorkerEvent::ProviderChanged {
            provider: self.deps.client.provider(),
            label: self.deps.client.label().to_owned(),
        })
        .await;
        if let Some(engine) = self.deps.client.embedded() {
            self.emit(WorkerEvent::ModelState(engine.initial_state()))
                .await;
        }
    }

    async fn push_chat(&mut self, entry: ChatEntry) {
        self.history.push(entry.clone());
        trim_front(&mut self.history, self.deps.max_history);
        let snapshot = self.history.clone();
        let path = self.history_path.clone();
        self.persist_json(path, snapshot, "history").await;
        self.emit(WorkerEvent::Chat(entry)).await;
    }

    async fn push_tool_log(
        &mut self,
        action: impl Into<String>,
        description: impl Into<String>,
        status: ToolStatus,
        detail: impl Into<String>,
    ) {
        let entry = ToolLogEntry {
            timestamp: Utc::now(),
            action: action.into(),
            description: description.into(),
            status,
            detail: detail.into(),
        };
        self.tool_log.push(entry.clone());
        trim_front(&mut self.tool_log, self.deps.max_tool_log);
        let snapshot = self.tool_log.clone();
        let path = self.tool_log_path.clone();
        self.persist_json(path, snapshot, "tool log").await;
        self.emit(WorkerEvent::ToolLog(entry)).await;
    }

    async fn persist_json<T: serde::Serialize + Send + 'static>(
        &self,
        path: PathBuf,
        value: T,
        label: &str,
    ) {
        let res = tokio::task::spawn_blocking(move || storage::write_json(&path, &value)).await;
        match res {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                tracing::error!("failed to save {label}: {err}");
                self.emit_notice(NoticeLevel::Error, format!("Failed to save {label}: {err}"))
                    .await;
            }
            Err(err) => {
                tracing::error!("{label} save task panicked: {err}");
                self.emit_notice(
                    NoticeLevel::Error,
                    format!("Failed to save {label}: background task failed"),
                )
                .await;
            }
        }
    }

    async fn abort_generation(&mut self) {
        if let Some((_id, cancel, handle)) = self.active_gen.take() {
            cancel.store(true, Ordering::Relaxed);
            handle.abort();
            let _ = handle.await;
            self.emit(WorkerEvent::StreamFinished).await;
        }
    }

    async fn abort_download(&mut self) {
        if let Some((_id, cancel, handle)) = self.active_download.take() {
            cancel.store(true, Ordering::Relaxed);
            handle.abort();
            let _ = handle.await;
        }
    }

    async fn abort_stt(&mut self) {
        if let Some((_id, handle)) = self.active_stt.take() {
            handle.abort();
            let _ = handle.await;
        }
    }

    async fn abort_all_tasks(&mut self) {
        self.abort_generation().await;
        self.abort_download().await;
        self.abort_stt().await;
        if let Some(rec) = self.deps.voice.stop_listening() {
            drop(rec);
            self.emit(WorkerEvent::AudioLevel(0.0)).await;
        }
    }

    async fn clear_pending_action(&mut self) {
        if let Some(pending) = self.pending_action.take() {
            self.emit(WorkerEvent::ActionCleared(pending.id)).await;
        }
    }

    fn build_context(&self, history_slice: &[ChatEntry]) -> Vec<ChatMessage> {
        let apps: Vec<(String, Option<String>)> = self
            .deps
            .executor
            .whitelist()
            .apps()
            .iter()
            .map(|(name, entry)| (name.clone(), entry.description.clone()))
            .collect();
        let now_local = Local::now().format("%Y-%m-%d %H:%M %Z").to_string();
        let mut messages = Vec::with_capacity(self.deps.context_messages.saturating_add(2));
        messages.push(ChatMessage::new(
            ChatRole::System,
            client::build_system_prompt(&apps, &now_local),
        ));

        let start = history_slice
            .len()
            .saturating_sub(self.deps.context_messages);
        for entry in &history_slice[start..] {
            match entry.role {
                Role::User => messages.push(ChatMessage::new(ChatRole::User, &entry.content)),
                Role::Assistant => {
                    messages.push(ChatMessage::new(ChatRole::Assistant, &entry.content));
                }
                Role::Tool => messages.push(ChatMessage::new(
                    ChatRole::User,
                    format!("{TOOL_RESULT_PREFIX}\n{}", entry.content),
                )),
                Role::System => {}
            }
        }
        messages
    }

    async fn start_generation(&mut self, messages: Vec<ChatMessage>, allow_actions: bool) {
        self.abort_generation().await;
        let id = self.next_id();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_for_task = Arc::clone(&cancel);

        let client = Arc::clone(&self.deps.client);
        let event_tx = self.event_tx.clone();
        let repaint = Arc::clone(&self.repaint);
        let gen_done_tx = self.gen_done_tx.clone();
        let on_model_state = self.model_state_callback();

        let handle = tokio::spawn(async move {
            emit_raw(&event_tx, &repaint, WorkerEvent::Status(AssistantStatus::Thinking)).await;
            emit_raw(&event_tx, &repaint, WorkerEvent::StreamStarted).await;

            let (delta_tx, mut delta_rx) = mpsc::channel::<String>(DELTA_CHANNEL_CAPACITY);
            let stream_fut = async move {
                let res = client
                    .stream_chat(&messages, &delta_tx, cancel_for_task, on_model_state)
                    .await;
                drop(delta_tx);
                res
            };
            let forward_fut = async {
                let mut streaming_emitted = false;
                while let Some(chunk) = delta_rx.recv().await {
                    if !streaming_emitted {
                        streaming_emitted = true;
                        emit_raw(
                            &event_tx,
                            &repaint,
                            WorkerEvent::Status(AssistantStatus::Streaming),
                        )
                        .await;
                    }
                    emit_raw(&event_tx, &repaint, WorkerEvent::StreamDelta(chunk)).await;
                }
            };
            // Running both futures inside the same task ensures `handle.abort()` cancels
            // the stream and delta forwarder together.
            let (result, ()) = tokio::join!(stream_fut, forward_fut);
            let _ = gen_done_tx
                .send(GenDone {
                    id,
                    allow_actions,
                    result,
                })
                .await;
        });

        self.active_gen = Some((id, cancel, handle));
    }

    async fn submit_text(&mut self, raw: &str) {
        let text = raw.trim();
        if text.is_empty() {
            return;
        }
        self.abort_all_tasks().await;
        self.deps.voice.stop_speaking();
        self.clear_pending_action().await;
        self.push_chat(ChatEntry::new(Role::User, text)).await;
        let messages = self.build_context(&self.history);
        self.start_generation(messages, true).await;
    }

    async fn load_initial_state(&mut self) {
        let history_path = self.history_path.clone();
        let tool_log_path = self.tool_log_path.clone();

        let loaded = tokio::task::spawn_blocking(move || {
            let history_res = storage::read_json_or_quarantine::<Vec<ChatEntry>>(&history_path);
            let tools_res = storage::read_json_or_quarantine::<Vec<ToolLogEntry>>(&tool_log_path);
            (history_res, tools_res)
        })
        .await;

        let mut warnings = Vec::new();
        match loaded {
            Ok((history_res, tools_res)) => {
                match history_res {
                    Ok((mut chat, warning)) => {
                        trim_front(&mut chat, self.deps.max_history);
                        self.history = chat;
                        if let Some(w) = warning {
                            warnings.push(w);
                        }
                    }
                    Err(err) => {
                        tracing::error!("failed to load history: {err}");
                        warnings.push(format!("Could not load conversation history: {err}"));
                    }
                }
                match tools_res {
                    Ok((mut tools, warning)) => {
                        trim_front(&mut tools, self.deps.max_tool_log);
                        self.tool_log = tools;
                        if let Some(w) = warning {
                            warnings.push(w);
                        }
                    }
                    Err(err) => {
                        tracing::error!("failed to load tool log: {err}");
                        warnings.push(format!("Could not load tool audit log: {err}"));
                    }
                }
            }
            Err(err) => {
                tracing::error!("startup load task panicked: {err}");
                warnings.push("Background storage loader failed at startup.".to_owned());
            }
        }

        self.emit(WorkerEvent::HistoryLoaded {
            chat: self.history.clone(),
            tools: self.tool_log.clone(),
        })
        .await;
        self.emit_client_state().await;
        self.emit(WorkerEvent::TtsStateChanged(self.deps.voice.tts_enabled()))
            .await;

        for w in warnings {
            self.emit_notice(NoticeLevel::Warning, w).await;
        }
        let notices = std::mem::take(&mut self.deps.initial_notices);
        for notice in notices {
            self.emit(WorkerEvent::Notice(notice)).await;
        }
    }

    async fn handle_command(&mut self, cmd: UiCommand) {
        match cmd {
            UiCommand::Submit(raw) => {
                self.submit_text(&raw).await;
            }
            UiCommand::ResolveAction { id, approved } => {
                let matches = self.pending_action.as_ref().is_some_and(|p| p.id == id);
                if !matches {
                    return;
                }
                let Some(pending) = self.pending_action.take() else {
                    return;
                };
                self.emit(WorkerEvent::ActionCleared(pending.id)).await;
                if !approved {
                    self.push_tool_log(
                        pending.action.name(),
                        pending.description.clone(),
                        ToolStatus::Denied,
                        "Denied by user",
                    )
                    .await;
                    self.push_chat(ChatEntry::new(
                        Role::System,
                        format!("Denied: {}", pending.description),
                    ))
                    .await;
                    self.set_status(AssistantStatus::Idle).await;
                    return;
                }
                self.execute_action(pending.action).await;
            }
            UiCommand::Cancel => {
                let had_active = self.active_gen.is_some()
                    || self.active_download.is_some()
                    || self.active_stt.is_some()
                    || self.deps.voice.is_listening();
                let had_pending = self.pending_action.is_some();
                self.abort_all_tasks().await;
                self.deps.voice.stop_speaking();
                self.clear_pending_action().await;
                self.set_status(AssistantStatus::Idle).await;
                if let Some(engine) = self.deps.client.embedded() {
                    self.emit(WorkerEvent::ModelState(engine.initial_state()))
                        .await;
                }
                if had_active || had_pending {
                    self.emit_notice(NoticeLevel::Info, "Cancelled.").await;
                }
            }
            UiCommand::WipeHistory => {
                self.abort_all_tasks().await;
                self.deps.voice.stop_speaking();
                self.clear_pending_action().await;
                self.history.clear();
                self.tool_log.clear();

                let h_path = self.history_path.clone();
                let t_path = self.tool_log_path.clone();
                let res = tokio::task::spawn_blocking(move || {
                    storage::remove_file_if_exists(&h_path)?;
                    storage::remove_file_if_exists(&t_path)
                })
                .await;
                match res {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        tracing::error!("failed to remove history files: {err}");
                        self.emit_notice(
                            NoticeLevel::Error,
                            format!("Failed to delete persisted history files: {err}"),
                        )
                        .await;
                    }
                    Err(err) => {
                        tracing::error!("wipe task panicked: {err}");
                        self.emit_notice(
                            NoticeLevel::Error,
                            "Failed to delete persisted history files: background task failed",
                        )
                        .await;
                    }
                }
                self.emit(WorkerEvent::HistoryWiped).await;
                self.set_status(AssistantStatus::Idle).await;
                self.emit_notice(
                    NoticeLevel::Info,
                    "Conversation history and tool logs cleared.",
                )
                .await;
            }
            UiCommand::SwitchProvider(target) => {
                self.switch_provider(target).await;
            }
            UiCommand::DownloadEmbeddedModel => {
                self.start_model_download().await;
            }
            UiCommand::UnloadEmbeddedModel => {
                if let Some(engine) = self.deps.client.embedded().cloned() {
                    self.abort_generation().await;
                    engine.unload().await;
                    self.emit(WorkerEvent::ModelState(engine.initial_state()))
                        .await;
                    self.emit_notice(NoticeLevel::Info, "Built-in model unloaded from RAM.")
                        .await;
                }
            }
            UiCommand::ToggleVoiceListening => {
                self.toggle_voice_listening().await;
            }
            UiCommand::SetTtsEnabled(enabled) => {
                self.deps.voice.set_tts_enabled(enabled);
                self.emit(WorkerEvent::TtsStateChanged(enabled)).await;
            }
            UiCommand::StopSpeaking => {
                self.deps.voice.stop_speaking();
            }
        }
    }

    async fn switch_provider(&mut self, target: Provider) {
        self.abort_all_tasks().await;
        self.deps.voice.stop_speaking();
        self.clear_pending_action().await;

        if self.deps.client.provider() == Provider::Embedded && target != Provider::Embedded {
            if let Some(engine) = self.deps.client.embedded() {
                engine.unload().await;
            }
        }

        let apps = self.deps.executor.whitelist().app_names();
        match LlmClient::for_provider(&self.deps.llm_cfg, target, &self.deps.data_dir, apps) {
            Ok((new_client, warning)) => {
                let label = new_client.label().to_owned();
                let effective = new_client.provider();
                self.deps.client = Arc::new(new_client);
                self.emit_client_state().await;
                self.set_status(AssistantStatus::Idle).await;
                if let Some(w) = warning {
                    self.emit_notice(NoticeLevel::Warning, w).await;
                } else {
                    self.emit_notice(
                        NoticeLevel::Info,
                        format!("Switched AI engine to {} ({label}).", effective.display_name()),
                    )
                    .await;
                }
            }
            Err(err) => {
                self.emit_notice(
                    NoticeLevel::Error,
                    format!("Could not switch to {}: {err}", target.display_name()),
                )
                .await;
                self.set_status(AssistantStatus::Idle).await;
            }
        }
    }

    async fn start_model_download(&mut self) {
        let Some(engine) = self.deps.client.embedded().cloned() else {
            self.emit_notice(
                NoticeLevel::Info,
                "Switch to 'Built-in' to download the embedded local model.",
            )
            .await;
            return;
        };
        if self.active_download.is_some() {
            return;
        }
        self.abort_generation().await;

        let id = self.next_id();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_task = Arc::clone(&cancel);
        let on_state = self.model_state_callback();
        let done_tx = self.download_done_tx.clone();
        self.set_status(AssistantStatus::Downloading).await;

        let handle = tokio::spawn(async move {
            let result = engine
                .ensure_downloaded(&on_state, &cancel_task)
                .await
                .map(|_| ());
            let _ = done_tx.send(DownloadDone { id, result }).await;
        });
        self.active_download = Some((id, cancel, handle));
    }

    async fn toggle_voice_listening(&mut self) {
        if let Some(recorder) = self.deps.voice.stop_listening() {
            self.emit(WorkerEvent::AudioLevel(0.0)).await;
            self.set_status(AssistantStatus::Transcribing).await;
            let stt = self.deps.voice.stt_engine();
            let id = self.next_id();
            let done_tx = self.stt_done_tx.clone();

            let handle = tokio::spawn(async move {
                let result = match tokio::task::spawn_blocking(move || recorder.stop()).await {
                    Ok(Ok(audio)) => stt.transcribe(audio).await,
                    Ok(Err(err)) => Err(err),
                    Err(err) => Err(VoiceError::Audio(format!("recorder join failed: {err}"))),
                };
                let _ = done_tx.send(SttDone { id, result }).await;
            });
            self.active_stt = Some((id, handle));
            return;
        }

        // Starting a new capture cancels any running reply/download/STT cleanly.
        self.abort_all_tasks().await;
        self.deps.voice.stop_speaking();

        let tx = self.event_tx.clone();
        let repaint = Arc::clone(&self.repaint);
        let on_level = Arc::new(move |level: f32| {
            let _ = tx.try_send(WorkerEvent::AudioLevel(level));
            repaint();
        });

        match self.deps.voice.start_listening(on_level) {
            Ok(()) => self.set_status(AssistantStatus::Listening).await,
            Err(err) => {
                self.emit_notice(NoticeLevel::Error, format!("Microphone error: {err}"))
                    .await;
                self.set_status(AssistantStatus::Idle).await;
            }
        }
    }

    async fn handle_download_done(&mut self, done: DownloadDone) {
        let is_current = self
            .active_download
            .as_ref()
            .is_some_and(|(id, _, _)| *id == done.id);
        if !is_current {
            return;
        }
        self.active_download = None;
        match done.result {
            Ok(()) => {
                self.emit_notice(NoticeLevel::Info, "Built-in AI model downloaded and ready.")
                    .await;
            }
            Err(ClientError::Cancelled) => {
                self.emit_notice(NoticeLevel::Info, "Model download cancelled.")
                    .await;
            }
            Err(err) => {
                self.emit_notice(NoticeLevel::Error, format!("Model download failed: {err}"))
                    .await;
            }
        }
        if let Some(engine) = self.deps.client.embedded() {
            self.emit(WorkerEvent::ModelState(engine.initial_state()))
                .await;
        }
        self.set_status(AssistantStatus::Idle).await;
    }

    async fn handle_stt_done(&mut self, done: SttDone) {
        let is_current = self
            .active_stt
            .as_ref()
            .is_some_and(|(id, _)| *id == done.id);
        if !is_current {
            return;
        }
        self.active_stt = None;

        match done.result {
            Ok(transcript) => {
                let text = transcript.trim();
                if text.is_empty() {
                    self.emit_notice(NoticeLevel::Info, "No speech detected.")
                        .await;
                    self.set_status(AssistantStatus::Idle).await;
                } else {
                    self.submit_text(text).await;
                }
            }
            Err(VoiceError::Disabled) => {
                self.emit_notice(NoticeLevel::Info, "Speech-to-text is disabled.")
                    .await;
                self.set_status(AssistantStatus::Idle).await;
            }
            Err(err) => {
                self.emit_notice(NoticeLevel::Warning, format!("Voice transcription: {err}"))
                    .await;
                self.set_status(AssistantStatus::Idle).await;
            }
        }
    }

    async fn handle_gen_done(&mut self, done: GenDone) {
        let is_current = self
            .active_gen
            .as_ref()
            .is_some_and(|(id, _, _)| *id == done.id);
        if !is_current {
            return;
        }
        self.active_gen = None;
        self.emit(WorkerEvent::StreamFinished).await;

        match done.result {
            Err(ClientError::Cancelled) => {
                self.set_status(AssistantStatus::Idle).await;
            }
            Err(err) => {
                let msg = format!("LLM error: {err}");
                tracing::warn!("{msg}");
                self.emit_notice(NoticeLevel::Error, msg).await;
                self.push_chat(ChatEntry::new(Role::System, format!("Error: {err}")))
                    .await;
                self.set_status(AssistantStatus::Idle).await;
            }
            Ok(raw) => {
                if !done.allow_actions {
                    // Prompt-injection defense: tool follow-up replies are never parsed as actions.
                    let text = raw.trim();
                    if text.is_empty() {
                        self.emit_notice(
                            NoticeLevel::Warning,
                            "Assistant returned an empty summary.",
                        )
                        .await;
                    } else {
                        self.push_chat(ChatEntry::new(Role::Assistant, text)).await;
                        self.deps.voice.speak(text);
                    }
                    self.set_status(AssistantStatus::Idle).await;
                    return;
                }
                match parser::parse_response(&raw) {
                    Ok(ParsedResponse::Text(text)) => {
                        self.push_chat(ChatEntry::new(Role::Assistant, &text)).await;
                        self.deps.voice.speak(&text);
                        self.set_status(AssistantStatus::Idle).await;
                    }
                    Ok(ParsedResponse::Action(action)) => {
                        let description = action.describe();
                        if let Err(err) = self.deps.executor.whitelist().check(&action) {
                            let detail = err.to_string();
                            self.push_tool_log(
                                action.name(),
                                description,
                                ToolStatus::Rejected,
                                detail.clone(),
                            )
                            .await;
                            self.emit_notice(
                                NoticeLevel::Warning,
                                format!("Blocked action '{}': {detail}", action.name()),
                            )
                            .await;
                            self.push_chat(ChatEntry::new(
                                Role::System,
                                format!("Blocked action ({}): {detail}", action.name()),
                            ))
                            .await;
                            self.set_status(AssistantStatus::Idle).await;
                            return;
                        }
                        if self.deps.executor.whitelist().needs_confirmation(&action) {
                            self.next_action_id = self.next_action_id.wrapping_add(1);
                            let pending = PendingAction {
                                id: self.next_action_id,
                                action,
                                description,
                            };
                            self.pending_action = Some(pending.clone());
                            self.emit(WorkerEvent::ActionPending(pending)).await;
                            self.set_status(AssistantStatus::AwaitingConfirmation).await;
                        } else {
                            self.execute_action(action).await;
                        }
                    }
                    Err(ParseError::Empty) => {
                        self.emit_notice(
                            NoticeLevel::Warning,
                            "Assistant returned an empty response.",
                        )
                        .await;
                        self.set_status(AssistantStatus::Idle).await;
                    }
                    Err(err) => {
                        let detail = err.to_string();
                        self.push_tool_log(
                            "invalid",
                            "Malformed assistant action",
                            ToolStatus::Rejected,
                            detail.clone(),
                        )
                        .await;
                        self.emit_notice(
                            NoticeLevel::Warning,
                            format!("Rejected invalid action: {detail}"),
                        )
                        .await;
                        self.set_status(AssistantStatus::Idle).await;
                    }
                }
            }
        }
    }

    async fn execute_action(&mut self, action: AssistantAction) {
        let description = action.describe();
        let action_name = action.name();
        self.set_status(AssistantStatus::Executing).await;

        match self.deps.executor.execute(&action).await {
            Ok(outcome) => {
                self.push_tool_log(
                    action_name,
                    description,
                    ToolStatus::Executed,
                    outcome.summary.clone(),
                )
                .await;
                let history_before = self.history.len();
                self.push_chat(ChatEntry::new(Role::Tool, outcome.summary))
                    .await;
                if let Some(data) = outcome.followup {
                    // Build context without the truncated tool preview so the model receives the
                    // full tool output once as the trailing data message.
                    let slice = &self.history[..history_before.min(self.history.len())];
                    let mut messages = self.build_context(slice);
                    messages.push(ChatMessage::new(
                        ChatRole::User,
                        format!(
                            "{TOOL_RESULT_PREFIX}\n{data}\n\n\
                             Provide a concise plain-text summary for the user."
                        ),
                    ));
                    self.start_generation(messages, false).await;
                } else {
                    self.set_status(AssistantStatus::Idle).await;
                }
            }
            Err(err) => {
                let detail = err.to_string();
                self.push_tool_log(action_name, description, ToolStatus::Failed, detail.clone())
                    .await;
                self.emit_notice(NoticeLevel::Error, format!("Tool failed: {detail}"))
                    .await;
                self.push_chat(ChatEntry::new(
                    Role::System,
                    format!("Tool failed ({action_name}): {detail}"),
                ))
                .await;
                self.set_status(AssistantStatus::Idle).await;
            }
        }
    }

    async fn check_reminders(&mut self) {
        match self.deps.executor.notes().take_due(Utc::now()).await {
            Ok(due) => {
                for note in due {
                    self.emit(WorkerEvent::Reminder(note.clone())).await;
                    self.push_chat(ChatEntry::new(
                        Role::System,
                        format!("Reminder #{}: {}", note.id, note.text),
                    ))
                    .await;
                }
            }
            Err(err) => {
                tracing::warn!("reminder check failed: {err}");
                self.emit_notice(
                    NoticeLevel::Warning,
                    format!("Reminder check failed: {err}"),
                )
                .await;
            }
        }
    }
}

async fn emit_raw(tx: &mpsc::Sender<WorkerEvent>, repaint: &Repaint, event: WorkerEvent) {
    if tx.send(event).await.is_ok() {
        (repaint)();
    }
}

fn trim_front<T>(vec: &mut Vec<T>, max_len: usize) {
    if vec.len() > max_len {
        let excess = vec.len() - max_len;
        vec.drain(0..excess);
    }
}

/// Spawn the background orchestrator task. Stops when `shutdown` flips to `true` or `cmd_rx`
/// closes.
pub fn spawn_worker(
    deps: WorkerDeps,
    mut cmd_rx: mpsc::Receiver<UiCommand>,
    event_tx: mpsc::Sender<WorkerEvent>,
    repaint: Repaint,
    mut shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    let (gen_done_tx, mut gen_done_rx) = mpsc::channel::<GenDone>(TASK_DONE_CAPACITY);
    let (download_done_tx, mut download_done_rx) =
        mpsc::channel::<DownloadDone>(TASK_DONE_CAPACITY);
    let (stt_done_tx, mut stt_done_rx) = mpsc::channel::<SttDone>(TASK_DONE_CAPACITY);
    let history_path = deps.data_dir.join(HISTORY_FILE);
    let tool_log_path = deps.data_dir.join(TOOL_LOG_FILE);

    let mut state = WorkerState {
        deps,
        event_tx,
        repaint,
        gen_done_tx,
        download_done_tx,
        stt_done_tx,
        history_path,
        tool_log_path,
        history: Vec::new(),
        tool_log: Vec::new(),
        active_gen: None,
        active_download: None,
        active_stt: None,
        next_task_id: 0,
        pending_action: None,
        next_action_id: 0,
    };

    tokio::spawn(async move {
        state.load_initial_state().await;

        let mut reminder_ticker = tokio::time::interval(Duration::from_secs(REMINDER_POLL_SECS));
        reminder_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // Skip the immediate initial tick so reminders wait until the UI has settled.
        reminder_ticker.tick().await;

        loop {
            tokio::select! {
                cmd = cmd_rx.recv() => {
                    match cmd {
                        Some(cmd) => state.handle_command(cmd).await,
                        None => break,
                    }
                }
                Some(done) = gen_done_rx.recv() => {
                    state.handle_gen_done(done).await;
                }
                Some(done) = download_done_rx.recv() => {
                    state.handle_download_done(done).await;
                }
                Some(done) = stt_done_rx.recv() => {
                    state.handle_stt_done(done).await;
                }
                _ = reminder_ticker.tick() => {
                    state.check_reminders().await;
                }
                changed = shutdown.changed() => {
                    if changed.is_err() || *shutdown.borrow() {
                        break;
                    }
                }
            }
        }
        state.abort_all_tasks().await;
        state.deps.voice.stop_speaking();
        tracing::debug!("worker task stopped");
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::config::{AppConfig, AppEntry};
    use crate::core::executor::ToolWhitelist;
    use crate::tools::clipboard::{ClipboardReader, ClipboardText};
    use crate::tools::launcher::Launcher;
    use crate::tools::notes::NotesStore;
    use crate::voice::stt::MockStt;
    use crate::voice::tts::MockTts;
    use std::io;
    use url::Url;

    struct NoopLauncher;
    impl Launcher for NoopLauncher {
        fn launch_app(&self, _entry: &AppEntry) -> io::Result<()> {
            Ok(())
        }
        fn open_url(&self, _url: &Url) -> io::Result<()> {
            Ok(())
        }
    }

    struct StubClipboard;
    impl ClipboardReader for StubClipboard {
        fn read_text(&self, max_chars: usize) -> Result<ClipboardText, String> {
            Ok(crate::tools::clipboard::truncate(
                "alpha beta gamma".to_owned(),
                max_chars,
            ))
        }
    }

    struct TestHarness {
        _dir: tempfile::TempDir,
        data_dir: PathBuf,
        cmd_tx: mpsc::Sender<UiCommand>,
        event_rx: mpsc::Receiver<WorkerEvent>,
        tts: Arc<MockTts>,
        shutdown_tx: watch::Sender<bool>,
        handle: JoinHandle<()>,
    }

    impl TestHarness {
        async fn start() -> Self {
            Self::start_with_stt("hello from mic").await
        }

        async fn start_with_stt(transcript: &str) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let data_dir = dir.path().to_path_buf();
            let mut cfg = AppConfig::default();
            cfg.llm.provider = Provider::Mock;
            let whitelist = Arc::new(ToolWhitelist::from_config(&cfg.tools));
            let (client, _) =
                LlmClient::from_config_with_dir(&cfg.llm, &data_dir, whitelist.app_names()).unwrap();
            let (_tel_tx, tel_rx) = watch::channel(None);
            let executor = Arc::new(Executor::new(
                whitelist,
                Arc::new(NoopLauncher),
                Arc::new(StubClipboard),
                Arc::new(NotesStore::new(&data_dir)),
                tel_rx,
                cfg.tools.clipboard_max_chars,
            ));

            let tts = Arc::new(MockTts::default());
            let voice = VoiceController::with_engines(
                Arc::new(MockStt::new(transcript)),
                tts.clone(),
                true,
            );

            let (cmd_tx, cmd_rx) = mpsc::channel(32);
            let (event_tx, event_rx) = mpsc::channel(128);
            let (shutdown_tx, shutdown_rx) = watch::channel(false);

            let handle = spawn_worker(
                WorkerDeps {
                    llm_cfg: cfg.llm.clone(),
                    client: Arc::new(client),
                    executor,
                    voice,
                    data_dir: data_dir.clone(),
                    context_messages: cfg.llm.context_messages,
                    max_history: cfg.data.max_history,
                    max_tool_log: cfg.data.max_tool_log,
                    initial_notices: Vec::new(),
                },
                cmd_rx,
                event_tx,
                Arc::new(|| {}),
                shutdown_rx,
            );

            let mut harness = Self {
                _dir: dir,
                data_dir,
                cmd_tx,
                event_rx,
                tts,
                shutdown_tx,
                handle,
            };
            // Wait for initial HistoryLoaded event.
            harness
                .wait_for(|e| matches!(e, WorkerEvent::HistoryLoaded { .. }))
                .await;
            harness
        }

        async fn wait_for(
            &mut self,
            mut pred: impl FnMut(&WorkerEvent) -> bool,
        ) -> WorkerEvent {
            tokio::time::timeout(Duration::from_secs(10), async {
                loop {
                    let ev = self.event_rx.recv().await.expect("worker event channel closed");
                    if pred(&ev) {
                        return ev;
                    }
                }
            })
            .await
            .expect("timed out waiting for worker event")
        }

        async fn wait_for_collect(
            &mut self,
            mut done: impl FnMut(&WorkerEvent) -> bool,
        ) -> Vec<WorkerEvent> {
            let mut events = Vec::new();
            tokio::time::timeout(Duration::from_secs(10), async {
                loop {
                    let ev = self.event_rx.recv().await.expect("worker event channel closed");
                    let finished = done(&ev);
                    events.push(ev);
                    if finished {
                        break;
                    }
                }
            })
            .await
            .expect("timed out waiting for worker events");
            events
        }

        async fn stop(self) {
            let _ = self.shutdown_tx.send(true);
            tokio::time::timeout(Duration::from_secs(5), self.handle)
                .await
                .unwrap()
                .unwrap();
        }
    }

    #[tokio::test]
    async fn plain_text_streams_and_persists_history() {
        let mut h = TestHarness::start().await;
        h.cmd_tx
            .send(UiCommand::Submit("hello friday".to_owned()))
            .await
            .unwrap();

        let events = h
            .wait_for_collect(|e| matches!(e, WorkerEvent::Status(AssistantStatus::Idle)))
            .await;

        assert!(events.iter().any(|e| matches!(e, WorkerEvent::StreamStarted)));
        assert!(events
            .iter()
            .any(|e| matches!(e, WorkerEvent::StreamDelta(d) if !d.is_empty())));
        assert!(events.iter().any(|e| matches!(e, WorkerEvent::StreamFinished)));
        assert!(events.iter().any(|e| matches!(
            e,
            WorkerEvent::Chat(c) if c.role == Role::Assistant && c.content.contains("mock mode")
        )));
        assert_eq!(h.tts.spoken.lock().unwrap().len(), 1);

        let history_path = h.data_dir.join(HISTORY_FILE);
        assert!(history_path.exists());
        let saved: Vec<ChatEntry> = storage::read_json(&history_path).unwrap();
        assert_eq!(saved.len(), 2);
        assert_eq!(saved[0].role, Role::User);
        assert_eq!(saved[1].role, Role::Assistant);

        h.stop().await;
    }

    #[tokio::test]
    async fn state_changing_action_waits_for_approval_then_executes() {
        let mut h = TestHarness::start().await;
        h.cmd_tx
            .send(UiCommand::Submit("note buy milk".to_owned()))
            .await
            .unwrap();

        let ev = h
            .wait_for(|e| matches!(e, WorkerEvent::ActionPending(_)))
            .await;
        let WorkerEvent::ActionPending(pending) = ev else {
            unreachable!()
        };
        assert_eq!(pending.action.name(), "create_note");
        assert!(!h.data_dir.join("notes.json").exists());

        h.cmd_tx
            .send(UiCommand::ResolveAction {
                id: pending.id,
                approved: true,
            })
            .await
            .unwrap();

        let events = h
            .wait_for_collect(|e| matches!(e, WorkerEvent::Status(AssistantStatus::Idle)))
            .await;
        assert!(events
            .iter()
            .any(|e| matches!(e, WorkerEvent::ActionCleared(id) if *id == pending.id)));
        assert!(events.iter().any(|e| matches!(
            e,
            WorkerEvent::ToolLog(entry)
                if entry.action == "create_note" && entry.status == ToolStatus::Executed
        )));
        assert!(h.data_dir.join("notes.json").exists());

        h.stop().await;
    }

    #[tokio::test]
    async fn denying_pending_action_logs_denied_and_skips_write() {
        let mut h = TestHarness::start().await;
        h.cmd_tx
            .send(UiCommand::Submit("note secret".to_owned()))
            .await
            .unwrap();

        let ev = h
            .wait_for(|e| matches!(e, WorkerEvent::ActionPending(_)))
            .await;
        let WorkerEvent::ActionPending(pending) = ev else {
            unreachable!()
        };

        h.cmd_tx
            .send(UiCommand::ResolveAction {
                id: pending.id,
                approved: false,
            })
            .await
            .unwrap();

        let events = h
            .wait_for_collect(|e| matches!(e, WorkerEvent::Status(AssistantStatus::Idle)))
            .await;
        assert!(events.iter().any(|e| matches!(
            e,
            WorkerEvent::ToolLog(entry) if entry.status == ToolStatus::Denied
        )));
        assert!(!h.data_dir.join("notes.json").exists());

        h.stop().await;
    }

    #[tokio::test]
    async fn wipe_history_deletes_files_and_emits_event() {
        let mut h = TestHarness::start().await;
        h.cmd_tx
            .send(UiCommand::Submit("note to wipe".to_owned()))
            .await
            .unwrap();
        let ev = h
            .wait_for(|e| matches!(e, WorkerEvent::ActionPending(_)))
            .await;
        let WorkerEvent::ActionPending(pending) = ev else {
            unreachable!()
        };
        h.cmd_tx
            .send(UiCommand::ResolveAction {
                id: pending.id,
                approved: false,
            })
            .await
            .unwrap();
        h.wait_for(|e| matches!(e, WorkerEvent::Status(AssistantStatus::Idle)))
            .await;

        assert!(h.data_dir.join(HISTORY_FILE).exists());
        assert!(h.data_dir.join(TOOL_LOG_FILE).exists());

        h.cmd_tx.send(UiCommand::WipeHistory).await.unwrap();
        h.wait_for(|e| matches!(e, WorkerEvent::HistoryWiped))
            .await;

        assert!(!h.data_dir.join(HISTORY_FILE).exists());
        assert!(!h.data_dir.join(TOOL_LOG_FILE).exists());

        h.stop().await;
    }

    #[tokio::test]
    async fn switch_provider_emits_provider_changed_and_model_state() {
        let mut h = TestHarness::start().await;
        h.cmd_tx
            .send(UiCommand::SwitchProvider(Provider::Embedded))
            .await
            .unwrap();
        let ev = h
            .wait_for(|e| matches!(e, WorkerEvent::ProviderChanged { provider: Provider::Embedded, .. }))
            .await;
        let WorkerEvent::ProviderChanged { label, .. } = ev else {
            unreachable!()
        };
        assert!(label.starts_with("built-in"));
        h.wait_for(|e| matches!(e, WorkerEvent::ModelState(_))).await;

        h.cmd_tx
            .send(UiCommand::SwitchProvider(Provider::Mock))
            .await
            .unwrap();
        h.wait_for(|e| matches!(e, WorkerEvent::ProviderChanged { provider: Provider::Mock, .. }))
            .await;
        h.stop().await;
    }

    #[tokio::test]
    async fn voice_toggle_transcribes_and_submits_and_tts_toggle_mutes() {
        let mut h = TestHarness::start_with_stt("hello via voice").await;

        h.cmd_tx
            .send(UiCommand::SetTtsEnabled(false))
            .await
            .unwrap();
        h.wait_for(|e| matches!(e, WorkerEvent::TtsStateChanged(false)))
            .await;

        h.cmd_tx
            .send(UiCommand::ToggleVoiceListening)
            .await
            .unwrap();
        h.wait_for(|e| matches!(e, WorkerEvent::Status(AssistantStatus::Listening)))
            .await;

        h.cmd_tx
            .send(UiCommand::ToggleVoiceListening)
            .await
            .unwrap();
        let events = h
            .wait_for_collect(|e| matches!(e, WorkerEvent::Status(AssistantStatus::Idle)))
            .await;
        assert!(events
            .iter()
            .any(|e| matches!(e, WorkerEvent::Status(AssistantStatus::Transcribing))));
        assert!(events.iter().any(|e| matches!(
            e,
            WorkerEvent::Chat(c) if c.role == Role::User && c.content == "hello via voice"
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            WorkerEvent::Chat(c) if c.role == Role::Assistant
        )));
        assert!(h.tts.spoken.lock().unwrap().is_empty());

        h.stop().await;
    }
}
