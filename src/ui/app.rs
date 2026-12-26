//! Main HUD window (`eframe::App`).
//!
//! Strictly non-blocking: `logic()` drains background, telemetry, and tray channels using
//! `try_recv()` only and user actions dispatch via `try_send()`.

use std::collections::VecDeque;

use chrono::Local;
use eframe::egui::{
    self, Align, Align2, Button, CentralPanel, Color32, CornerRadius, Frame, Key, Layout, Margin,
    Panel, Pos2, Rect, ResizeDirection, RichText, ScrollArea, Sense, Stroke, StrokeKind,
    TextEdit, Vec2, ViewportCommand, WindowLevel,
};
use tokio::sync::{mpsc, watch};

use crate::config::Provider;
use crate::core::messages::{
    AssistantStatus, ChatEntry, ModelState, Notice, NoticeLevel, PendingAction, Role,
    ToolLogEntry, ToolStatus, UiCommand, WorkerEvent,
};
use crate::tools::telemetry::{format_bytes, format_rate, format_uptime, TelemetrySnapshot};
use crate::tray::{TrayController, TrayEvent};
use crate::ui::indicator;
use crate::ui::theme::Palette;

const CPU_HISTORY_LEN: usize = 40;
const MAX_VISIBLE_NOTICES: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FeedTab {
    Chat,
    AuditLog,
}

pub struct HudApp {
    cmd_tx: mpsc::Sender<UiCommand>,
    event_rx: mpsc::Receiver<WorkerEvent>,
    telemetry_rx: mpsc::Receiver<TelemetrySnapshot>,
    tray_rx: mpsc::Receiver<TrayEvent>,
    tray: Option<TrayController>,
    shutdown_tx: watch::Sender<bool>,
    palette: Palette,
    active_provider: Provider,
    provider_label: String,
    model_state: Option<ModelState>,
    audio_level: f32,
    tts_enabled: bool,
    always_on_top: bool,
    minimize_to_tray: bool,
    hud_visible: bool,
    allow_close: bool,
    hotkey_label: String,
    status: AssistantStatus,
    chat: Vec<ChatEntry>,
    tool_log: Vec<ToolLogEntry>,
    streaming: Option<String>,
    pending_action: Option<PendingAction>,
    notices: Vec<Notice>,
    telemetry: Option<TelemetrySnapshot>,
    cpu_history: VecDeque<f32>,
    input: String,
    focus_input: bool,
    active_tab: FeedTab,
    confirm_wipe: bool,
    quick_apps: Vec<String>,
}

impl HudApp {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cmd_tx: mpsc::Sender<UiCommand>,
        event_rx: mpsc::Receiver<WorkerEvent>,
        telemetry_rx: mpsc::Receiver<TelemetrySnapshot>,
        tray_rx: mpsc::Receiver<TrayEvent>,
        tray: Option<TrayController>,
        shutdown_tx: watch::Sender<bool>,
        active_provider: Provider,
        provider_label: String,
        tts_enabled: bool,
        opacity: f32,
        always_on_top: bool,
        minimize_to_tray: bool,
        start_minimized: bool,
        hotkey_label: String,
        quick_apps: Vec<String>,
    ) -> Self {
        let hud_visible = !(start_minimized && tray.is_some());
        Self {
            cmd_tx,
            event_rx,
            telemetry_rx,
            tray_rx,
            tray,
            shutdown_tx,
            palette: Palette::from_opacity(opacity),
            active_provider,
            provider_label,
            model_state: None,
            audio_level: 0.0,
            tts_enabled,
            always_on_top,
            minimize_to_tray,
            hud_visible,
            allow_close: false,
            hotkey_label,
            status: AssistantStatus::Idle,
            chat: Vec::new(),
            tool_log: Vec::new(),
            streaming: None,
            pending_action: None,
            notices: Vec::new(),
            telemetry: None,
            cpu_history: VecDeque::with_capacity(CPU_HISTORY_LEN),
            input: String::new(),
            focus_input: hud_visible,
            active_tab: FeedTab::Chat,
            confirm_wipe: false,
            quick_apps,
        }
    }

    fn show_hud(&mut self, ctx: &egui::Context) {
        self.hud_visible = true;
        self.focus_input = true;
        ctx.send_viewport_cmd(ViewportCommand::Visible(true));
        ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
        ctx.send_viewport_cmd(ViewportCommand::Focus);
        ctx.request_repaint();
    }

    fn hide_hud(&mut self, ctx: &egui::Context) {
        self.hud_visible = false;
        ctx.send_viewport_cmd(ViewportCommand::Visible(false));
    }

    fn drain_tray(&mut self, ctx: &egui::Context) {
        while let Ok(ev) = self.tray_rx.try_recv() {
            match ev {
                TrayEvent::ToggleHud => {
                    if self.hud_visible {
                        self.hide_hud(ctx);
                    } else {
                        self.show_hud(ctx);
                    }
                }
                TrayEvent::ShowHud => self.show_hud(ctx),
                TrayEvent::HideHud => self.hide_hud(ctx),
                TrayEvent::ToggleAlwaysOnTop => {
                    self.always_on_top = !self.always_on_top;
                    let level = if self.always_on_top {
                        WindowLevel::AlwaysOnTop
                    } else {
                        WindowLevel::Normal
                    };
                    ctx.send_viewport_cmd(ViewportCommand::WindowLevel(level));
                }
                TrayEvent::Quit => {
                    self.allow_close = true;
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }
            }
        }

        if self.minimize_to_tray
            && self.tray.is_some()
            && !self.allow_close
            && ctx.input(|i| i.viewport().close_requested())
        {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            self.hide_hud(ctx);
        }
    }

    fn drain_channels(&mut self) {
        while let Ok(event) = self.event_rx.try_recv() {
            match event {
                WorkerEvent::HistoryLoaded { chat, tools } => {
                    self.chat = chat;
                    self.tool_log = tools;
                }
                WorkerEvent::Status(status) => {
                    self.status = status;
                    if status != AssistantStatus::Listening {
                        self.audio_level = 0.0;
                    }
                }
                WorkerEvent::StreamStarted => {
                    self.streaming = Some(String::new());
                }
                WorkerEvent::StreamDelta(chunk) => {
                    if let Some(buf) = &mut self.streaming {
                        buf.push_str(&chunk);
                    } else {
                        self.streaming = Some(chunk);
                    }
                }
                WorkerEvent::StreamFinished => {
                    self.streaming = None;
                }
                WorkerEvent::Chat(entry) => {
                    self.chat.push(entry);
                }
                WorkerEvent::ActionPending(pending) => {
                    self.pending_action = Some(pending);
                }
                WorkerEvent::ActionCleared(id) => {
                    if self.pending_action.as_ref().is_some_and(|p| p.id == id) {
                        self.pending_action = None;
                    }
                }
                WorkerEvent::ToolLog(entry) => {
                    self.tool_log.push(entry);
                }
                WorkerEvent::Reminder(note) => {
                    self.push_notice(Notice::new(
                        NoticeLevel::Info,
                        format!("Reminder #{}: {}", note.id, note.text),
                    ));
                }
                WorkerEvent::HistoryWiped => {
                    self.chat.clear();
                    self.tool_log.clear();
                    self.streaming = None;
                    self.pending_action = None;
                }
                WorkerEvent::Notice(notice) => {
                    self.push_notice(notice);
                }
                WorkerEvent::ProviderChanged { provider, label } => {
                    self.active_provider = provider;
                    self.provider_label = label;
                    if provider != Provider::Embedded {
                        self.model_state = None;
                    }
                }
                WorkerEvent::ModelState(state) => {
                    self.model_state = Some(state);
                }
                WorkerEvent::AudioLevel(level) => {
                    self.audio_level = level.clamp(0.0, 1.0);
                }
                WorkerEvent::TtsStateChanged(enabled) => {
                    self.tts_enabled = enabled;
                }
            }
        }

        while let Ok(snap) = self.telemetry_rx.try_recv() {
            if self.cpu_history.len() == CPU_HISTORY_LEN {
                self.cpu_history.pop_front();
            }
            self.cpu_history.push_back(snap.cpu_percent);
            self.telemetry = Some(snap);
        }
    }

    fn push_notice(&mut self, notice: Notice) {
        self.notices.push(notice);
        if self.notices.len() > MAX_VISIBLE_NOTICES {
            let excess = self.notices.len() - MAX_VISIBLE_NOTICES;
            self.notices.drain(0..excess);
        }
    }

    fn send_command(&mut self, cmd: UiCommand) {
        match self.cmd_tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.push_notice(Notice::new(
                    NoticeLevel::Warning,
                    "Command queue is busy — please wait a moment.",
                ));
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                self.push_notice(Notice::new(
                    NoticeLevel::Error,
                    "Background worker is offline.",
                ));
            }
        }
    }

    fn submit_input(&mut self) {
        let text = self.input.trim().to_owned();
        if text.is_empty() {
            return;
        }
        self.input.clear();
        self.active_tab = FeedTab::Chat;
        self.focus_input = true;
        self.send_command(UiCommand::Submit(text));
    }

    fn render_header(&mut self, ui: &mut egui::Ui) {
        let p = self.palette;
        let frame = Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(12, 18, 32, 225))
            .inner_margin(Margin::symmetric(14, 9))
            .stroke(Stroke::new(1.0, p.border_subtle))
            .corner_radius(CornerRadius {
                nw: 14,
                ne: 14,
                sw: 0,
                se: 0,
            });

        Panel::top("hud_header").frame(frame).show(ui, |ui| {
            ui.horizontal(|ui| {
                indicator::paint_status_orb(ui, &p, self.status, self.audio_level, 30.0);
                ui.add_space(4.0);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("OPEN FRIDAY")
                                .strong()
                                .size(14.5)
                                .color(p.text_primary),
                        );
                        ui.add_space(4.0);
                        status_pill(ui, &p, self.status);
                    });
                    ui.label(
                        RichText::new(&self.provider_label)
                            .monospace()
                            .size(10.5)
                            .color(p.text_muted),
                    );
                });

                // Reserve draggable space between brand cluster and window controls.
                let controls_reserve = if self.tray.is_some() { 445.0 } else { 400.0 };
                let drag_width = (ui.available_width() - controls_reserve).max(16.0);
                let (_drag_rect, drag_resp) =
                    ui.allocate_exact_size(Vec2::new(drag_width, 28.0), Sense::click_and_drag());
                if drag_resp.drag_started() {
                    ui.ctx().send_viewport_cmd(ViewportCommand::StartDrag);
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;

                    if ui
                        .add(
                            Button::new(RichText::new("×").size(14.0).color(p.accent_red))
                                .min_size(Vec2::new(26.0, 24.0)),
                        )
                        .on_hover_text(if self.minimize_to_tray && self.tray.is_some() {
                            "Hide to system tray"
                        } else {
                            "Close OPEN FRIDAY"
                        })
                        .clicked()
                    {
                        ui.ctx().send_viewport_cmd(ViewportCommand::Close);
                    }

                    if ui
                        .add(
                            Button::new(RichText::new("–").size(13.0).color(p.text_primary))
                                .min_size(Vec2::new(26.0, 24.0)),
                        )
                        .on_hover_text("Minimize")
                        .clicked()
                    {
                        ui.ctx()
                            .send_viewport_cmd(ViewportCommand::Minimized(true));
                    }

                    if self.tray.is_some()
                        && ui
                            .add(
                                Button::new(RichText::new("Hide").size(10.0).color(p.text_muted))
                                    .min_size(Vec2::new(38.0, 24.0)),
                            )
                            .on_hover_text(format!(
                                "Hide to tray (restore with {})",
                                self.hotkey_label
                            ))
                            .clicked()
                    {
                        let ctx = ui.ctx().clone();
                        self.hide_hud(&ctx);
                    }

                    let pin_color = if self.always_on_top {
                        p.accent_cyan
                    } else {
                        p.text_muted
                    };
                    if ui
                        .add(
                            Button::new(RichText::new("PIN").size(10.0).color(pin_color))
                                .stroke(Stroke::new(
                                    1.0,
                                    if self.always_on_top {
                                        p.border_glow
                                    } else {
                                        p.border_subtle
                                    },
                                ))
                                .min_size(Vec2::new(34.0, 24.0)),
                        )
                        .on_hover_text("Toggle always on top")
                        .clicked()
                    {
                        self.always_on_top = !self.always_on_top;
                        let level = if self.always_on_top {
                            WindowLevel::AlwaysOnTop
                        } else {
                            WindowLevel::Normal
                        };
                        ui.ctx()
                            .send_viewport_cmd(ViewportCommand::WindowLevel(level));
                    }

                    let tts_color = if self.tts_enabled {
                        p.accent_mint
                    } else {
                        p.text_muted
                    };
                    if ui
                        .add(
                            Button::new(RichText::new("TTS").size(10.0).color(tts_color))
                                .stroke(Stroke::new(
                                    1.0,
                                    if self.tts_enabled {
                                        p.accent_mint
                                    } else {
                                        p.border_subtle
                                    },
                                ))
                                .min_size(Vec2::new(34.0, 24.0)),
                        )
                        .on_hover_text(if self.tts_enabled {
                            "Voice replies enabled (click to mute)"
                        } else {
                            "Voice replies muted (click to enable)"
                        })
                        .clicked()
                    {
                        let next = !self.tts_enabled;
                        self.send_command(UiCommand::SetTtsEnabled(next));
                    }

                    if self.confirm_wipe {
                        if ui
                            .add(
                                Button::new(RichText::new("Cancel").size(11.0))
                                    .min_size(Vec2::new(48.0, 24.0)),
                            )
                            .clicked()
                        {
                            self.confirm_wipe = false;
                        }
                        if ui
                            .add(
                                Button::new(
                                    RichText::new("Confirm").size(11.0).color(p.accent_red),
                                )
                                .stroke(Stroke::new(1.0, p.accent_red))
                                .min_size(Vec2::new(54.0, 24.0)),
                            )
                            .clicked()
                        {
                            self.confirm_wipe = false;
                            self.send_command(UiCommand::WipeHistory);
                        }
                    } else if ui
                        .add(
                            Button::new(RichText::new("Wipe").size(11.0).color(p.text_muted))
                                .min_size(Vec2::new(42.0, 24.0)),
                        )
                        .on_hover_text("Clear saved conversation history and tool logs")
                        .clicked()
                    {
                        self.confirm_wipe = true;
                    }

                    let audit_label = format!("Audit ({})", self.tool_log.len());
                    if tab_button(ui, &p, &audit_label, self.active_tab == FeedTab::AuditLog) {
                        self.active_tab = FeedTab::AuditLog;
                    }
                    if tab_button(ui, &p, "Feed", self.active_tab == FeedTab::Chat) {
                        self.active_tab = FeedTab::Chat;
                    }
                });
            });
        });
    }

    fn render_telemetry_panel(&mut self, ui: &mut egui::Ui) {
        let p = self.palette;
        let frame = Frame::NONE
            .fill(p.bg_panel)
            .inner_margin(Margin::same(12))
            .stroke(Stroke::new(1.0, p.border_subtle));

        Panel::right("hud_telemetry")
            .exact_size(258.0)
            .resizable(false)
            .show_separator_line(false)
            .frame(frame)
            .show(ui, |ui| {
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("TELEMETRY")
                                    .strong()
                                    .size(11.0)
                                    .color(p.accent_cyan),
                            );
                            if let Some(snap) = &self.telemetry {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(format!("up {}", format_uptime(snap.uptime_secs)))
                                            .monospace()
                                            .size(10.0)
                                            .color(p.text_muted),
                                    );
                                });
                            }
                        });
                        ui.add_space(6.0);

                        if let Some(snap) = self.telemetry.clone() {
                            // CPU card + sparkline.
                            metric_card(ui, &p, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("CPU").size(10.5).color(p.text_muted),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            RichText::new(format!("{:.1}%", snap.cpu_percent))
                                                .monospace()
                                                .strong()
                                                .size(13.0)
                                                .color(p.accent_cyan),
                                        );
                                    });
                                });
                                paint_sparkline(ui, &p, &self.cpu_history, 36.0);
                                ui.label(
                                    RichText::new(format!("{} logical cores", snap.core_count))
                                        .size(10.0)
                                        .color(p.text_muted),
                                );
                            });

                            ui.add_space(6.0);

                            // RAM card.
                            let mem_frac = snap.mem_fraction();
                            metric_card(ui, &p, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("RAM").size(10.5).color(p.text_muted),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            RichText::new(format!("{:.0}%", mem_frac * 100.0))
                                                .monospace()
                                                .strong()
                                                .size(12.5)
                                                .color(p.accent_mint),
                                        );
                                    });
                                });
                                paint_progress_bar(ui, mem_frac, p.accent_mint);
                                ui.label(
                                    RichText::new(format!(
                                        "{} / {}",
                                        format_bytes(snap.mem_used_bytes),
                                        format_bytes(snap.mem_total_bytes)
                                    ))
                                    .monospace()
                                    .size(10.0)
                                    .color(p.text_muted),
                                );
                                if snap.swap_total_bytes > 0 {
                                    ui.label(
                                        RichText::new(format!(
                                            "swap {} / {}",
                                            format_bytes(snap.swap_used_bytes),
                                            format_bytes(snap.swap_total_bytes)
                                        ))
                                        .monospace()
                                        .size(9.5)
                                        .color(p.text_muted),
                                    );
                                }
                            });

                            ui.add_space(6.0);

                            // Network card.
                            metric_card(ui, &p, |ui| {
                                ui.label(
                                    RichText::new("NETWORK").size(10.5).color(p.text_muted),
                                );
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "↓ {}",
                                            format_rate(snap.net_rx_bytes_per_sec)
                                        ))
                                        .monospace()
                                        .size(11.0)
                                        .color(p.accent_cyan),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "↑ {}",
                                                format_rate(snap.net_tx_bytes_per_sec)
                                            ))
                                            .monospace()
                                            .size(11.0)
                                            .color(p.accent_amber),
                                        );
                                    });
                                });
                            });

                            // Disks (top 3 mounts).
                            if !snap.disks.is_empty() {
                                ui.add_space(6.0);
                                metric_card(ui, &p, |ui| {
                                    ui.label(
                                        RichText::new("STORAGE").size(10.5).color(p.text_muted),
                                    );
                                    for disk in snap.disks.iter().take(3) {
                                        let used = disk.used_fraction();
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(&disk.mount)
                                                    .monospace()
                                                    .size(10.5)
                                                    .color(p.text_primary),
                                            );
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "{} free",
                                                            format_bytes(disk.available_bytes)
                                                        ))
                                                        .monospace()
                                                        .size(9.5)
                                                        .color(p.text_muted),
                                                    );
                                                },
                                            );
                                        });
                                        paint_progress_bar(ui, used, p.accent_cyan);
                                    }
                                });
                            }

                            // Battery (when present).
                            if let Some(b) = snap.battery {
                                ui.add_space(6.0);
                                metric_card(ui, &p, |ui| {
                                    let pct = b
                                        .percent
                                        .map_or("?".to_owned(), |v| format!("{v}%"));
                                    let state = if b.charging {
                                        "charging"
                                    } else if b.on_ac_power == Some(true) {
                                        "AC"
                                    } else {
                                        "battery"
                                    };
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new("BATTERY")
                                                .size(10.5)
                                                .color(p.text_muted),
                                        );
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                ui.label(
                                                    RichText::new(format!("{pct} · {state}"))
                                                        .monospace()
                                                        .size(10.5)
                                                        .color(p.accent_mint),
                                                );
                                            },
                                        );
                                    });
                                });
                            }
                        } else {
                            metric_card(ui, &p, |ui| {
                                ui.label(
                                    RichText::new("Sampling system metrics…")
                                        .size(11.5)
                                        .color(p.text_muted),
                                );
                            });
                        }

                        // AI Engine switcher card (Built-in default + Ollama/OpenAI Power Boost).
                        ui.add_space(12.0);
                        ui.label(
                            RichText::new("AI ENGINE")
                                .strong()
                                .size(11.0)
                                .color(p.accent_cyan),
                        );
                        ui.add_space(4.0);
                        self.render_engine_card(ui);

                        ui.add_space(12.0);
                        ui.label(
                            RichText::new("QUICK ACTIONS")
                                .strong()
                                .size(11.0)
                                .color(p.accent_cyan),
                        );
                        ui.add_space(4.0);

                        let mut trigger: Option<String> = None;
                        for (label, cmd) in [
                            ("System Stats", "system stats"),
                            ("List Notes", "list notes"),
                            ("Read Clipboard", "summarize clipboard"),
                        ] {
                            if ui
                                .add_sized(
                                    Vec2::new(ui.available_width(), 26.0),
                                    Button::new(RichText::new(label).size(11.5)),
                                )
                                .clicked()
                            {
                                trigger = Some(cmd.to_owned());
                            }
                        }

                        let apps: Vec<String> = self.quick_apps.iter().take(3).cloned().collect();
                        for app in apps {
                            let label = format!("Open {}", capitalize(&app));
                            if ui
                                .add_sized(
                                    Vec2::new(ui.available_width(), 26.0),
                                    Button::new(RichText::new(label).size(11.5)),
                                )
                                .clicked()
                            {
                                trigger = Some(format!("open {app}"));
                            }
                        }

                        if let Some(cmd) = trigger {
                            self.active_tab = FeedTab::Chat;
                            self.send_command(UiCommand::Submit(cmd));
                        }
                    });
            });
    }

    fn render_engine_card(&mut self, ui: &mut egui::Ui) {
        let p = self.palette;
        let mut switch_to: Option<Provider> = None;
        let mut action_cmd: Option<UiCommand> = None;

        metric_card(ui, &p, |ui| {
            let cell_w = ((ui.available_width() - 6.0) * 0.5).max(70.0);
            ui.horizontal(|ui| {
                if engine_pill(
                    ui,
                    &p,
                    "Built-in",
                    self.active_provider == Provider::Embedded,
                    cell_w,
                ) {
                    switch_to = Some(Provider::Embedded);
                }
                if engine_pill(
                    ui,
                    &p,
                    "Ollama ⚡",
                    self.active_provider == Provider::Ollama,
                    cell_w,
                ) {
                    switch_to = Some(Provider::Ollama);
                }
            });
            ui.horizontal(|ui| {
                if engine_pill(
                    ui,
                    &p,
                    "OpenAI ⚡",
                    self.active_provider == Provider::OpenAi,
                    cell_w,
                ) {
                    switch_to = Some(Provider::OpenAi);
                }
                if engine_pill(
                    ui,
                    &p,
                    "Mock",
                    self.active_provider == Provider::Mock,
                    cell_w,
                ) {
                    switch_to = Some(Provider::Mock);
                }
            });

            if self.active_provider == Provider::Embedded {
                if let Some(state) = self.model_state.clone() {
                    ui.add_space(4.0);
                    match state {
                        ModelState::NotDownloaded { preset, size_mb } => {
                            ui.label(
                                RichText::new(format!("{preset} · not downloaded (~{size_mb} MB)"))
                                    .size(10.0)
                                    .color(p.accent_amber),
                            );
                            if ui
                                .add_sized(
                                    Vec2::new(ui.available_width(), 24.0),
                                    Button::new(
                                        RichText::new("Download AI")
                                            .strong()
                                            .size(11.0)
                                            .color(Color32::from_rgb(8, 16, 24)),
                                    )
                                    .fill(p.accent_cyan),
                                )
                                .clicked()
                            {
                                action_cmd = Some(UiCommand::DownloadEmbeddedModel);
                            }
                        }
                        ModelState::Downloading {
                            file,
                            downloaded_bytes,
                            total_bytes,
                        } => {
                            let frac = total_bytes
                                .filter(|&t| t > 0)
                                .map_or(0.15, |t| downloaded_bytes as f32 / t as f32);
                            let total_txt = total_bytes
                                .map_or("…".to_owned(), format_bytes);
                            ui.label(
                                RichText::new(format!(
                                    "Downloading {file}: {} / {total_txt}",
                                    format_bytes(downloaded_bytes)
                                ))
                                .monospace()
                                .size(9.5)
                                .color(p.accent_cyan),
                            );
                            paint_progress_bar(ui, frac, p.accent_cyan);
                            if ui
                                .add_sized(
                                    Vec2::new(ui.available_width(), 22.0),
                                    Button::new(
                                        RichText::new("Cancel download")
                                            .size(10.5)
                                            .color(p.accent_amber),
                                    ),
                                )
                                .clicked()
                            {
                                action_cmd = Some(UiCommand::Cancel);
                            }
                        }
                        ModelState::Cached { preset } => {
                            ui.label(
                                RichText::new(format!("{preset} · cached (loads on first chat)"))
                                    .size(10.0)
                                    .color(p.accent_mint),
                            );
                        }
                        ModelState::Loading { preset } => {
                            ui.label(
                                RichText::new(format!("Loading {preset} into RAM…"))
                                    .size(10.0)
                                    .color(p.accent_cyan),
                            );
                        }
                        ModelState::Ready { preset, arch } => {
                            ui.label(
                                RichText::new(format!("{preset} · ready ({arch})"))
                                    .size(10.0)
                                    .color(p.accent_mint),
                            );
                            if ui
                                .add_sized(
                                    Vec2::new(ui.available_width(), 22.0),
                                    Button::new(
                                        RichText::new("Unload RAM")
                                            .size(10.5)
                                            .color(p.text_muted),
                                    ),
                                )
                                .clicked()
                            {
                                action_cmd = Some(UiCommand::UnloadEmbeddedModel);
                            }
                        }
                        ModelState::Unavailable(reason) => {
                            ui.label(
                                RichText::new(reason)
                                    .size(9.5)
                                    .color(p.accent_amber),
                            );
                        }
                    }
                }
            } else if matches!(self.active_provider, Provider::Ollama | Provider::OpenAi) {
                ui.label(
                    RichText::new("Power Boost active · external endpoint")
                        .size(9.5)
                        .color(p.text_muted),
                );
            }
        });

        if let Some(target) = switch_to {
            if target != self.active_provider {
                self.send_command(UiCommand::SwitchProvider(target));
            }
        }
        if let Some(cmd) = action_cmd {
            self.send_command(cmd);
        }
    }

    fn render_input_bar(&mut self, ui: &mut egui::Ui) {
        let p = self.palette;
        let frame = Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(12, 18, 32, 232))
            .inner_margin(Margin::symmetric(14, 10))
            .stroke(Stroke::new(1.0, p.border_subtle))
            .corner_radius(CornerRadius {
                nw: 0,
                ne: 0,
                sw: 14,
                se: 14,
            });

        Panel::bottom("hud_input").frame(frame).show(ui, |ui| {
            let listening = self.status == AssistantStatus::Listening;
            let busy = matches!(
                self.status,
                AssistantStatus::Thinking
                    | AssistantStatus::Streaming
                    | AssistantStatus::Executing
                    | AssistantStatus::Downloading
                    | AssistantStatus::Transcribing
            );

            if listening {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("MIC LIVE")
                            .strong()
                            .size(9.5)
                            .color(p.accent_mint),
                    );
                    paint_progress_bar(ui, self.audio_level.max(0.05), p.accent_mint);
                });
                ui.add_space(4.0);
            }

            ui.horizontal(|ui| {
                let ptt_label = if listening { "REC" } else { "PTT" };
                let ptt_color = if listening {
                    Color32::from_rgb(8, 22, 16)
                } else {
                    p.text_muted
                };
                let ptt_btn = Button::new(RichText::new(ptt_label).strong().size(11.0).color(ptt_color))
                    .fill(if listening {
                        p.accent_mint
                    } else {
                        Color32::from_rgba_unmultiplied(22, 33, 54, 195)
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if listening {
                            p.accent_mint
                        } else {
                            p.border_subtle
                        },
                    ))
                    .min_size(Vec2::new(46.0, 32.0));

                if ui
                    .add(ptt_btn)
                    .on_hover_text(if listening {
                        "Click to stop recording and transcribe"
                    } else {
                        "Push-to-talk: click to start listening"
                    })
                    .clicked()
                {
                    self.send_command(UiCommand::ToggleVoiceListening);
                }

                let input_box = Frame::NONE
                    .fill(p.bg_input)
                    .inner_margin(Margin::symmetric(10, 7))
                    .stroke(Stroke::new(1.0, p.border_subtle))
                    .corner_radius(CornerRadius::same(8));

                let mut submit_now = false;
                let mut cancel_now = false;
                let text_width = (ui.available_width() - 88.0).max(120.0);

                input_box.show(ui, |ui| {
                    let resp = ui.add_sized(
                        Vec2::new(text_width, 18.0),
                        TextEdit::singleline(&mut self.input)
                            .frame(Frame::NONE)
                            .hint_text("Ask FRIDAY anything or type a command…")
                            .text_color(p.text_primary),
                    );
                    if self.focus_input {
                        resp.request_focus();
                        self.focus_input = false;
                    }
                    if resp.lost_focus() && ui.ctx().input(|i| i.key_pressed(Key::Enter)) {
                        submit_now = true;
                    }
                    if resp.has_focus() && ui.ctx().input(|i| i.key_pressed(Key::Escape)) {
                        cancel_now = true;
                    }
                });

                if busy {
                    if ui
                        .add(
                            Button::new(RichText::new("Stop").strong().color(p.accent_amber))
                                .stroke(Stroke::new(1.0, p.accent_amber))
                                .min_size(Vec2::new(66.0, 32.0)),
                        )
                        .clicked()
                    {
                        cancel_now = true;
                    }
                } else {
                    let can_send = !self.input.trim().is_empty();
                    let btn = Button::new(RichText::new("Send").strong().color(if can_send {
                        Color32::from_rgb(8, 16, 24)
                    } else {
                        p.text_muted
                    }))
                    .fill(if can_send {
                        p.accent_cyan
                    } else {
                        Color32::from_rgba_unmultiplied(30, 44, 66, 180)
                    })
                    .min_size(Vec2::new(66.0, 32.0));
                    if ui.add_enabled(can_send, btn).clicked() {
                        submit_now = true;
                    }
                }

                if cancel_now {
                    self.send_command(UiCommand::Cancel);
                } else if submit_now {
                    self.submit_input();
                }
            });
        });
    }

    fn render_central(&mut self, ui: &mut egui::Ui) {
        let p = self.palette;
        CentralPanel::no_frame().show(ui, |ui| {
            Frame::NONE
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    // Dismissible notices.
                    let mut dismiss: Option<usize> = None;
                    for (idx, notice) in self.notices.iter().enumerate() {
                        let accent = match notice.level {
                            NoticeLevel::Info => p.accent_cyan,
                            NoticeLevel::Warning => p.accent_amber,
                            NoticeLevel::Error => p.accent_red,
                        };
                        Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(
                                accent.r(),
                                accent.g(),
                                accent.b(),
                                24,
                            ))
                            .stroke(Stroke::new(
                                1.0,
                                Color32::from_rgba_unmultiplied(
                                    accent.r(),
                                    accent.g(),
                                    accent.b(),
                                    130,
                                ),
                            ))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::symmetric(10, 6))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(&notice.text)
                                            .size(11.5)
                                            .color(p.text_primary),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if ui
                                            .add(
                                                Button::new(
                                                    RichText::new("×")
                                                        .size(12.0)
                                                        .color(accent),
                                                )
                                                .frame(false),
                                            )
                                            .clicked()
                                        {
                                            dismiss = Some(idx);
                                        }
                                    });
                                });
                            });
                        ui.add_space(4.0);
                    }
                    if let Some(idx) = dismiss {
                        self.notices.remove(idx);
                    }

                    // Inline confirmation card for state-changing or gated actions.
                    if let Some(pending) = self.pending_action.clone() {
                        let mut decision: Option<bool> = None;
                        Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(46, 36, 16, 225))
                            .stroke(Stroke::new(1.2, p.accent_amber))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::same(12))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("CONFIRMATION REQUIRED")
                                            .strong()
                                            .size(11.0)
                                            .color(p.accent_amber),
                                    );
                                    ui.label(
                                        RichText::new(pending.action.name())
                                            .monospace()
                                            .size(10.5)
                                            .color(p.text_muted),
                                    );
                                });
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(&pending.description)
                                        .size(13.0)
                                        .color(p.text_primary),
                                );
                                ui.add_space(8.0);
                                ui.horizontal(|ui| {
                                    if ui
                                        .add(
                                            Button::new(
                                                RichText::new("Approve")
                                                    .strong()
                                                    .color(Color32::from_rgb(8, 22, 16)),
                                            )
                                            .fill(p.accent_mint)
                                            .min_size(Vec2::new(82.0, 28.0)),
                                        )
                                        .clicked()
                                    {
                                        decision = Some(true);
                                    }
                                    if ui
                                        .add(
                                            Button::new(
                                                RichText::new("Deny").color(p.accent_red),
                                            )
                                            .stroke(Stroke::new(1.0, p.accent_red))
                                            .min_size(Vec2::new(70.0, 28.0)),
                                        )
                                        .clicked()
                                    {
                                        decision = Some(false);
                                    }
                                });
                            });
                        ui.add_space(8.0);
                        if let Some(approved) = decision {
                            self.send_command(UiCommand::ResolveAction {
                                id: pending.id,
                                approved,
                            });
                        }
                    }

                    match self.active_tab {
                        FeedTab::Chat => self.render_chat_feed(ui),
                        FeedTab::AuditLog => self.render_audit_log(ui),
                    }
                });
        });
    }

    fn render_chat_feed(&self, ui: &mut egui::Ui) {
        let p = self.palette;
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                if self.chat.is_empty() && self.streaming.is_none() {
                    Frame::NONE
                        .fill(p.bg_card)
                        .stroke(Stroke::new(1.0, p.border_subtle))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::same(16))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("OPEN FRIDAY ready.")
                                    .strong()
                                    .size(15.0)
                                    .color(p.accent_cyan),
                            );
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(
                                    "Type a message, click PTT to speak, or switch AI engines on the right (Built-in local AI runs with no Ollama/OpenAI required).",
                                )
                                .size(12.5)
                                .color(p.text_muted),
                            );
                            ui.add_space(6.0);
                            for example in [
                                "system stats",
                                "open notepad",
                                "summarize clipboard",
                                "note buy coffee",
                                "list notes",
                            ] {
                                ui.label(
                                    RichText::new(format!("• {example}"))
                                        .monospace()
                                        .size(11.5)
                                        .color(p.text_primary),
                                );
                            }
                        });
                    return;
                }

                for entry in &self.chat {
                    render_chat_card(ui, &p, entry);
                    ui.add_space(6.0);
                }

                if let Some(buf) = &self.streaming {
                    let body = if buf.is_empty() { "…" } else { buf.as_str() };
                    Frame::NONE
                        .fill(p.bg_card)
                        .stroke(Stroke::new(1.0, p.border_glow))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(12, 9))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("FRIDAY · streaming")
                                    .strong()
                                    .size(10.5)
                                    .color(p.accent_cyan),
                            );
                            ui.add_space(3.0);
                            ui.label(RichText::new(body).size(12.5).color(p.text_primary));
                        });
                }
            });
    }

    fn render_audit_log(&self, ui: &mut egui::Ui) {
        let p = self.palette;
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                if self.tool_log.is_empty() {
                    ui.label(
                        RichText::new("No tool executions recorded yet.")
                            .size(12.5)
                            .color(p.text_muted),
                    );
                    return;
                }

                for entry in self.tool_log.iter().rev() {
                    let (badge, color) = match entry.status {
                        ToolStatus::Executed => ("EXECUTED", p.accent_mint),
                        ToolStatus::Failed => ("FAILED", p.accent_red),
                        ToolStatus::Denied => ("DENIED", p.accent_amber),
                        ToolStatus::Rejected => ("REJECTED", p.accent_red),
                    };
                    let ts = entry.timestamp.with_timezone(&Local).format("%H:%M:%S");
                    Frame::NONE
                        .fill(p.bg_card)
                        .stroke(Stroke::new(1.0, p.border_subtle))
                        .corner_radius(CornerRadius::same(9))
                        .inner_margin(Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(badge)
                                        .strong()
                                        .size(10.0)
                                        .color(color),
                                );
                                ui.label(
                                    RichText::new(&entry.action)
                                        .monospace()
                                        .size(10.5)
                                        .color(p.accent_cyan),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(ts.to_string())
                                            .monospace()
                                            .size(10.0)
                                            .color(p.text_muted),
                                    );
                                });
                            });
                            ui.add_space(2.0);
                            ui.label(
                                RichText::new(&entry.description)
                                    .size(12.0)
                                    .color(p.text_primary),
                            );
                            if !entry.detail.is_empty() {
                                ui.label(
                                    RichText::new(&entry.detail)
                                        .size(11.0)
                                        .color(p.text_muted),
                                );
                            }
                        });
                    ui.add_space(5.0);
                }
            });
    }

    fn render_resize_grip(&self, ctx: &egui::Context) {
        let p = self.palette;
        egui::Area::new(egui::Id::unique("hud_resize_grip"))
            .anchor(Align2::RIGHT_BOTTOM, Vec2::new(-4.0, -4.0))
            .show(ctx, |ui| {
                let (rect, resp) = ui.allocate_exact_size(Vec2::splat(14.0), Sense::drag());
                if resp.drag_started() {
                    ctx.send_viewport_cmd(ViewportCommand::BeginResize(
                        ResizeDirection::SouthEast,
                    ));
                }
                let painter = ui.painter();
                let color = if resp.hovered() {
                    p.accent_cyan
                } else {
                    p.border_glow
                };
                for offset in [3.0, 7.0, 11.0] {
                    painter.line_segment(
                        [
                            Pos2::new(rect.right() - offset, rect.bottom() - 1.0),
                            Pos2::new(rect.right() - 1.0, rect.bottom() - offset),
                        ],
                        Stroke::new(1.1, color),
                    );
                }
            });
    }
}

impl eframe::App for HudApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_tray(ctx);
        self.drain_channels();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let p = self.palette;
        let shell = Frame::NONE
            .fill(p.bg_shell)
            .stroke(Stroke::new(1.0, p.border_glow))
            .corner_radius(CornerRadius::same(14));

        CentralPanel::no_frame().show(ui, |ui| {
            shell.show(ui, |ui| {
                self.render_header(ui);
                self.render_input_bar(ui);
                self.render_telemetry_panel(ui);
                self.render_central(ui);
            });
        });

        self.render_resize_grip(ui.ctx());
    }

    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 0.0]
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        let _ = self.shutdown_tx.send(true);
    }
}

fn status_pill(ui: &mut egui::Ui, p: &Palette, status: AssistantStatus) {
    let color = match status {
        AssistantStatus::Idle => p.accent_mint,
        AssistantStatus::Listening => p.accent_mint,
        AssistantStatus::Transcribing
        | AssistantStatus::Downloading
        | AssistantStatus::Thinking
        | AssistantStatus::Streaming => p.accent_cyan,
        AssistantStatus::Executing | AssistantStatus::AwaitingConfirmation => p.accent_amber,
    };
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(
            color.r(),
            color.g(),
            color.b(),
            28,
        ))
        .stroke(Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 120),
        ))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(status.label()).strong().size(9.5).color(color));
        });
}

fn tab_button(ui: &mut egui::Ui, p: &Palette, label: &str, active: bool) -> bool {
    let text = RichText::new(label)
        .size(11.0)
        .color(if active { p.accent_cyan } else { p.text_muted });
    let btn = Button::new(text)
        .fill(if active {
            Color32::from_rgba_unmultiplied(24, 52, 74, 220)
        } else {
            Color32::TRANSPARENT
        })
        .stroke(Stroke::new(
            1.0,
            if active {
                p.border_glow
            } else {
                Color32::TRANSPARENT
            },
        ))
        .min_size(Vec2::new(50.0, 24.0));
    ui.add(btn).clicked()
}

fn engine_pill(ui: &mut egui::Ui, p: &Palette, label: &str, active: bool, width: f32) -> bool {
    let text = RichText::new(label)
        .size(10.5)
        .color(if active { p.accent_cyan } else { p.text_muted });
    let btn = Button::new(text)
        .fill(if active {
            Color32::from_rgba_unmultiplied(22, 50, 74, 230)
        } else {
            Color32::from_rgba_unmultiplied(15, 22, 36, 180)
        })
        .stroke(Stroke::new(
            1.0,
            if active {
                p.accent_cyan
            } else {
                p.border_subtle
            },
        ))
        .min_size(Vec2::new(width, 24.0));
    ui.add(btn).clicked()
}

fn metric_card(ui: &mut egui::Ui, p: &Palette, add_contents: impl FnOnce(&mut egui::Ui)) {
    Frame::NONE
        .fill(p.bg_card)
        .stroke(Stroke::new(1.0, p.border_subtle))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::same(9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add_contents(ui);
        });
}

fn paint_sparkline(ui: &mut egui::Ui, p: &Palette, values: &VecDeque<f32>, height: f32) {
    let width = ui.available_width().max(60.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(
        rect,
        CornerRadius::same(5),
        Color32::from_rgba_unmultiplied(8, 13, 24, 200),
    );
    painter.rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(1.0, p.border_subtle),
        StrokeKind::Inside,
    );

    if values.len() < 2 {
        return;
    }
    let step = (rect.width() - 4.0) / (CPU_HISTORY_LEN.saturating_sub(1)) as f32;
    let start_idx = CPU_HISTORY_LEN.saturating_sub(values.len());
    let mut points = Vec::with_capacity(values.len());
    for (i, &v) in values.iter().enumerate() {
        let x = rect.left() + 2.0 + (start_idx + i) as f32 * step;
        let frac = (v / 100.0).clamp(0.0, 1.0);
        let y = rect.bottom() - 3.0 - frac * (rect.height() - 6.0);
        let pt = Pos2::new(x, y);
        painter.line_segment(
            [pt, Pos2::new(x, rect.bottom() - 2.0)],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(56, 226, 255, 28)),
        );
        points.push(pt);
    }
    painter.line(points, Stroke::new(1.6, p.accent_cyan));
}

fn paint_progress_bar(ui: &mut egui::Ui, fraction: f32, color: Color32) {
    let width = ui.available_width().max(40.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 6.0), Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(
        rect,
        CornerRadius::same(3),
        Color32::from_rgba_unmultiplied(28, 40, 62, 200),
    );
    let fill_w = (rect.width() * fraction.clamp(0.0, 1.0)).max(2.0);
    if fraction > 0.0 {
        let fill_rect = Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
        painter.rect_filled(fill_rect, CornerRadius::same(3), color);
    }
}

fn render_chat_card(ui: &mut egui::Ui, p: &Palette, entry: &ChatEntry) {
    let (label, fill, accent) = match entry.role {
        Role::User => ("YOU", p.bg_card_user, p.accent_cyan),
        Role::Assistant => ("FRIDAY", p.bg_card, p.accent_mint),
        Role::Tool => ("TOOL", p.bg_card_tool, p.accent_mint),
        Role::System => (
            "SYSTEM",
            Color32::from_rgba_unmultiplied(32, 28, 22, 185),
            p.accent_amber,
        ),
    };
    let ts = entry.timestamp.with_timezone(&Local).format("%H:%M");
    Frame::NONE
        .fill(fill)
        .stroke(Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 52),
        ))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new(label).strong().size(10.0).color(accent));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(ts.to_string())
                            .monospace()
                            .size(9.5)
                            .color(p.text_muted),
                    );
                });
            });
            ui.add_space(2.0);
            ui.label(RichText::new(&entry.content).size(12.5).color(p.text_primary));
        });
}

fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}
