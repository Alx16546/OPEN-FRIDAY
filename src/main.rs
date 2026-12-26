//! OPEN FRIDAY — native, low-footprint Windows desktop AI assistant (Phase 1).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod config;
mod core;
mod storage;
mod tools;
mod ui;

use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use eframe::egui::{Vec2, ViewportBuilder};
use tokio::sync::{mpsc, watch};
use tracing_subscriber::EnvFilter;

use crate::core::client::LlmClient;
use crate::core::executor::{Executor, ToolWhitelist};
use crate::core::messages::{Notice, NoticeLevel, UiCommand, WorkerEvent};
use crate::core::worker::{self, WorkerDeps};
use crate::tools::clipboard::SystemClipboard;
use crate::tools::launcher::SystemLauncher;
use crate::tools::notes::NotesStore;
use crate::tools::telemetry::{self, Repaint, TelemetrySnapshot};
use crate::ui::app::HudApp;
use crate::ui::theme;

const CMD_CHANNEL_CAP: usize = 64;
const EVENT_CHANNEL_CAP: usize = 256;
const TELEMETRY_CHANNEL_CAP: usize = 4;

fn main() -> ExitCode {
    install_panic_hook();
    init_tracing();

    // Ensure ring is registered as the rustls CryptoProvider before any HTTPS client starts.
    // `ring` is intentionally used instead of `aws-lc-rs` to avoid cmake/NASM on Windows.
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();

    if let Err(err) = run() {
        tracing::error!("fatal startup error: {err:#}");
        eprintln!("OPEN FRIDAY failed to start: {err:#}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "unknown location".to_owned());
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_owned()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "non-string panic payload".to_owned()
        };
        tracing::error!("panic at {location}: {payload}");
        eprintln!("OPEN FRIDAY panic at {location}: {payload}");
    }));
}

fn init_tracing() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("open_friday=info,warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}

fn run() -> anyhow::Result<()> {
    let loaded = config::load().context("failed to load configuration")?;
    let cfg = loaded.config;
    let data_dir = loaded.data_dir;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("open-friday-worker")
        .build()
        .context("failed to start tokio runtime")?;

    let (cmd_tx, cmd_rx) = mpsc::channel::<UiCommand>(CMD_CHANNEL_CAP);
    let (event_tx, event_rx) = mpsc::channel::<WorkerEvent>(EVENT_CHANNEL_CAP);
    let (telemetry_tx, telemetry_rx) = mpsc::channel::<TelemetrySnapshot>(TELEMETRY_CHANNEL_CAP);
    let (latest_tel_tx, latest_tel_rx) = watch::channel::<Option<Arc<TelemetrySnapshot>>>(None);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let whitelist = Arc::new(ToolWhitelist::from_config(&cfg.tools));
    let app_names = whitelist.app_names();
    let notes = Arc::new(NotesStore::new(&data_dir));
    let executor = Arc::new(Executor::new(
        whitelist,
        Arc::new(SystemLauncher),
        Arc::new(SystemClipboard),
        notes,
        latest_tel_rx,
        cfg.tools.clipboard_max_chars,
    ));

    let (client, client_warning) =
        LlmClient::from_config(&cfg.llm, app_names.clone()).context("failed to build LLM client")?;
    let provider_label = client.label().to_owned();
    let client = Arc::new(client);

    let mut initial_notices = Vec::new();
    match &loaded.source {
        Some(path) => initial_notices.push(Notice::new(
            NoticeLevel::Info,
            format!("Loaded config from {}", path.display()),
        )),
        None => initial_notices.push(Notice::new(
            NoticeLevel::Info,
            "No config.json found; using safe offline defaults.",
        )),
    }
    if let Some(warning) = client_warning {
        initial_notices.push(Notice::new(NoticeLevel::Warning, warning));
    }

    let mut viewport = ViewportBuilder::default()
        .with_title("OPEN FRIDAY")
        .with_inner_size(Vec2::new(cfg.ui.width, cfg.ui.height))
        .with_min_inner_size(Vec2::new(680.0, 440.0))
        .with_decorations(false)
        .with_transparent(true);
    if cfg.ui.always_on_top {
        viewport = viewport.with_always_on_top();
    }

    let native_options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Glow,
        persist_window: false,
        ..eframe::NativeOptions::default()
    };

    let rt_handle = runtime.handle().clone();
    let telemetry_interval = Duration::from_millis(cfg.telemetry.interval_ms);
    let opacity = cfg.ui.opacity;
    let always_on_top = cfg.ui.always_on_top;
    let context_messages = cfg.llm.context_messages;
    let max_history = cfg.data.max_history;
    let max_tool_log = cfg.data.max_tool_log;
    let shutdown_tx_for_app = shutdown_tx.clone();
    let shutdown_rx_tel = shutdown_rx.clone();

    let gui_res = eframe::run_native(
        "OPEN FRIDAY",
        native_options,
        Box::new(move |cc| {
            theme::apply_theme(&cc.egui_ctx, opacity);
            let ctx_for_repaint = cc.egui_ctx.clone();
            let repaint: Repaint = Arc::new(move || ctx_for_repaint.request_repaint());

            let _guard = rt_handle.enter();
            let _tel_handle = telemetry::spawn_telemetry(
                telemetry_interval,
                telemetry_tx,
                latest_tel_tx,
                Arc::clone(&repaint),
                shutdown_rx_tel,
            );
            let _worker_handle = worker::spawn_worker(
                WorkerDeps {
                    client,
                    executor,
                    data_dir,
                    context_messages,
                    max_history,
                    max_tool_log,
                    initial_notices,
                },
                cmd_rx,
                event_tx,
                repaint,
                shutdown_rx,
            );

            Ok(Box::new(HudApp::new(
                cmd_tx,
                event_rx,
                telemetry_rx,
                shutdown_tx_for_app,
                provider_label,
                opacity,
                always_on_top,
                app_names,
            )))
        }),
    );

    let _ = shutdown_tx.send(true);
    runtime.shutdown_timeout(Duration::from_secs(3));

    gui_res.map_err(|e| anyhow::anyhow!("GUI error: {e}"))?;
    Ok(())
}
