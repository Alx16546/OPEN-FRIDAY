//! Windows system tray icon and global hotkey listener (`tray-icon` + `global-hotkey`).
//!
//! `HotkeySpec` and the procedural tray icon generator are compiled and unit-tested on all
//! platforms. On non-Windows hosts `TrayController::init` validates the configured hotkey and
//! returns cleanly without requiring GTK/AppIndicator system libraries.

use std::fmt;

use thiserror::Error;
use tokio::sync::mpsc;

use crate::config::TrayConfig;
use crate::core::messages::{Notice, NoticeLevel};
use crate::tools::telemetry::Repaint;

/// Menu/hotkey events forwarded to the UI loop via a bounded channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(windows), allow(dead_code))]
pub enum TrayEvent {
    ToggleHud,
    ShowHud,
    HideHud,
    ToggleAlwaysOnTop,
    Quit,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum TrayError {
    #[error("invalid hotkey '{0}': {1}")]
    InvalidHotkey(String, String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyKey {
    Space,
    Letter(char),
    Digit(char),
    Fn(u8),
}

impl fmt::Display for HotkeyKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HotkeyKey::Space => f.write_str("Space"),
            HotkeyKey::Letter(c) | HotkeyKey::Digit(c) => write!(f, "{c}"),
            HotkeyKey::Fn(n) => write!(f, "F{n}"),
        }
    }
}

/// Platform-independent parsed global shortcut (e.g. `Alt+Space`, `Ctrl+Shift+F`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotkeySpec {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub super_key: bool,
    pub key: HotkeyKey,
}

impl HotkeySpec {
    /// Parse a `+`-separated shortcut string. Requires at least one modifier and exactly one key.
    pub fn parse(raw: &str) -> Result<Self, TrayError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(TrayError::InvalidHotkey(
                raw.to_owned(),
                "must not be empty".to_owned(),
            ));
        }
        let mut ctrl = false;
        let mut alt = false;
        let mut shift = false;
        let mut super_key = false;
        let mut key: Option<HotkeyKey> = None;

        for token in trimmed.split('+') {
            let t = token.trim();
            if t.is_empty() {
                return Err(TrayError::InvalidHotkey(
                    raw.to_owned(),
                    "empty segment around '+'".to_owned(),
                ));
            }
            match t.to_ascii_lowercase().as_str() {
                "ctrl" | "control" => ctrl = true,
                "alt" | "option" => alt = true,
                "shift" => shift = true,
                "super" | "win" | "meta" | "cmd" => super_key = true,
                other => {
                    if key.is_some() {
                        return Err(TrayError::InvalidHotkey(
                            raw.to_owned(),
                            format!("multiple keys specified (extra '{t}')"),
                        ));
                    }
                    let parsed = parse_key(other).ok_or_else(|| {
                        TrayError::InvalidHotkey(
                            raw.to_owned(),
                            format!("unknown key '{t}' (use Space, A-Z, 0-9, or F1-F12)"),
                        )
                    })?;
                    key = Some(parsed);
                }
            }
        }

        if !(ctrl || alt || shift || super_key) {
            return Err(TrayError::InvalidHotkey(
                raw.to_owned(),
                "at least one modifier (Ctrl, Alt, Shift, Super) is required".to_owned(),
            ));
        }
        let key = key.ok_or_else(|| {
            TrayError::InvalidHotkey(raw.to_owned(), "missing main key".to_owned())
        })?;
        Ok(Self {
            ctrl,
            alt,
            shift,
            super_key,
            key,
        })
    }
}

impl fmt::Display for HotkeySpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut parts: Vec<String> = Vec::with_capacity(5);
        if self.ctrl {
            parts.push("Ctrl".to_owned());
        }
        if self.alt {
            parts.push("Alt".to_owned());
        }
        if self.shift {
            parts.push("Shift".to_owned());
        }
        if self.super_key {
            parts.push("Super".to_owned());
        }
        parts.push(self.key.to_string());
        f.write_str(&parts.join("+"))
    }
}

fn parse_key(lower: &str) -> Option<HotkeyKey> {
    if lower == "space" {
        return Some(HotkeyKey::Space);
    }
    if lower.len() == 1 {
        let ch = lower.chars().next()?;
        if ch.is_ascii_lowercase() {
            return Some(HotkeyKey::Letter(ch.to_ascii_uppercase()));
        }
        if ch.is_ascii_digit() {
            return Some(HotkeyKey::Digit(ch));
        }
    }
    if let Some(num) = lower.strip_prefix('f') {
        if let Ok(n) = num.parse::<u8>() {
            if (1..=12).contains(&n) {
                return Some(HotkeyKey::Fn(n));
            }
        }
    }
    None
}

/// Procedurally generates a crisp 32x32 RGBA glowing cyan HUD ring icon on a dark glass disc.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub fn generate_tray_icon_rgba() -> (Vec<u8>, u32, u32) {
    const SIZE: u32 = 32;
    let mut rgba = vec![0u8; (SIZE * SIZE * 4) as usize];
    let center = (SIZE as f32 - 1.0) * 0.5;

    for y in 0..SIZE {
        for x in 0..SIZE {
            let dx = x as f32 - center;
            let dy = y as f32 - center;
            let dist = (dx * dx + dy * dy).sqrt();
            let idx = ((y * SIZE + x) * 4) as usize;

            let (r, g, b, a) = if dist <= 4.2 {
                // Bright inner core dot.
                let edge = ((4.2 - dist) / 1.2).clamp(0.0, 1.0);
                (170.0 + 85.0 * edge, 244.0, 255.0, (255.0 * edge.max(0.85)) as u8)
            } else if (8.2..=11.4).contains(&dist) {
                // Glowing cyan ring.
                let ring_mid = (dist - 9.8).abs();
                let strength = (1.0 - ring_mid / 1.8).clamp(0.0, 1.0);
                (56.0, 226.0, 255.0, (255.0 * strength.powf(0.75)) as u8)
            } else if dist <= 14.5 {
                // Dark circular glass backdrop with soft edge.
                let alpha = if dist > 13.0 {
                    ((14.5 - dist) / 1.5).clamp(0.0, 1.0) * 230.0
                } else {
                    230.0
                };
                // Subtle inner glow near core and ring.
                let halo = (1.0 - ((dist - 9.8).abs() / 4.2).clamp(0.0, 1.0)) * 0.25;
                (
                    10.0 + 46.0 * halo,
                    16.0 + 180.0 * halo,
                    28.0 + 200.0 * halo,
                    alpha as u8,
                )
            } else {
                (0.0, 0.0, 0.0, 0)
            };

            rgba[idx] = r.clamp(0.0, 255.0) as u8;
            rgba[idx + 1] = g.clamp(0.0, 255.0) as u8;
            rgba[idx + 2] = b.clamp(0.0, 255.0) as u8;
            rgba[idx + 3] = a;
        }
    }

    (rgba, SIZE, SIZE)
}

#[cfg(windows)]
pub struct TrayController {
    _tray: tray_icon::TrayIcon,
    hotkey_mgr: Option<global_hotkey::GlobalHotKeyManager>,
    hotkey: Option<global_hotkey::hotkey::HotKey>,
}

#[cfg(windows)]
impl Drop for TrayController {
    fn drop(&mut self) {
        if let (Some(mgr), Some(hk)) = (self.hotkey_mgr.as_ref(), self.hotkey) {
            let _ = mgr.unregister(hk);
        }
    }
}

#[cfg(windows)]
impl TrayController {
    /// Create the Windows system tray icon and register the configured global hotkey.
    /// Must be called on the main UI thread (inside `eframe`'s `AppCreator`).
    pub fn init(
        cfg: &TrayConfig,
        repaint: Repaint,
    ) -> (Option<Self>, mpsc::Receiver<TrayEvent>, Vec<Notice>) {
        use std::sync::Arc;
        use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
        use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
        use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};

        let (tx, rx) = mpsc::channel::<TrayEvent>(32);
        let mut notices = Vec::new();
        if !cfg.enabled {
            return (None, rx, notices);
        }

        let spec = match HotkeySpec::parse(&cfg.hotkey) {
            Ok(s) => Some(s),
            Err(err) => {
                notices.push(Notice::new(NoticeLevel::Warning, err.to_string()));
                None
            }
        };

        let menu = Menu::new();
        let show_item = MenuItem::with_id("show", "Show OPEN FRIDAY", true, None);
        let hide_item = MenuItem::with_id("hide", "Hide to Tray", true, None);
        let top_item = MenuItem::with_id("top", "Toggle Always on Top", true, None);
        let quit_item = MenuItem::with_id("quit", "Quit OPEN FRIDAY", true, None);
        let sep = PredefinedMenuItem::separator();
        if let Err(err) = menu.append_items(&[&show_item, &hide_item, &top_item, &sep, &quit_item]) {
            notices.push(Notice::new(
                NoticeLevel::Warning,
                format!("Failed to build tray menu: {err}"),
            ));
            return (None, rx, notices);
        }

        let (rgba, w, h) = generate_tray_icon_rgba();
        let icon = match Icon::from_rgba(rgba, w, h) {
            Ok(i) => i,
            Err(err) => {
                notices.push(Notice::new(
                    NoticeLevel::Warning,
                    format!("Failed to create tray icon: {err}"),
                ));
                return (None, rx, notices);
            }
        };

        let tx_icon = tx.clone();
        let repaint_icon = Arc::clone(&repaint);
        TrayIconEvent::set_event_handler(Some(move |event: TrayIconEvent| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let _ = tx_icon.try_send(TrayEvent::ToggleHud);
                repaint_icon();
            }
        }));

        let tx_menu = tx.clone();
        let repaint_menu = Arc::clone(&repaint);
        MenuEvent::set_event_handler(Some(Arc::new(move |event: MenuEvent| {
            let mapped = match event.id().as_ref() {
                "show" => Some(TrayEvent::ShowHud),
                "hide" => Some(TrayEvent::HideHud),
                "top" => Some(TrayEvent::ToggleAlwaysOnTop),
                "quit" => Some(TrayEvent::Quit),
                _ => None,
            };
            if let Some(ev) = mapped {
                let _ = tx_menu.try_send(ev);
                repaint_menu();
            }
        })));

        let tooltip = match spec {
            Some(s) => format!("OPEN FRIDAY ({s})"),
            None => "OPEN FRIDAY".to_owned(),
        };
        let tray = match TrayIconBuilder::new()
            .with_tooltip(tooltip)
            .with_menu(Box::new(menu))
            .with_menu_on_left_click(false)
            .with_icon(icon)
            .build()
        {
            Ok(t) => t,
            Err(err) => {
                notices.push(Notice::new(
                    NoticeLevel::Warning,
                    format!("System tray unavailable: {err}"),
                ));
                return (None, rx, notices);
            }
        };

        let mut hotkey_mgr = None;
        let mut hotkey = None;
        if let Some(s) = spec {
            let hk = to_global_hotkey(s);
            let hk_id = hk.id();
            let tx_hk = tx;
            let repaint_hk = repaint;
            GlobalHotKeyEvent::set_event_handler(Some(move |event: GlobalHotKeyEvent| {
                if event.id() == hk_id && event.state() == HotKeyState::Pressed {
                    let _ = tx_hk.try_send(TrayEvent::ToggleHud);
                    repaint_hk();
                }
            }));

            match GlobalHotKeyManager::new() {
                Ok(mgr) => {
                    if let Err(err) = mgr.register(hk) {
                        notices.push(Notice::new(
                            NoticeLevel::Warning,
                            format!("Could not register global hotkey '{s}': {err}"),
                        ));
                    } else {
                        hotkey = Some(hk);
                        notices.push(Notice::new(
                            NoticeLevel::Info,
                            format!("Tray active · Global hotkey: {s}"),
                        ));
                    }
                    hotkey_mgr = Some(mgr);
                }
                Err(err) => {
                    notices.push(Notice::new(
                        NoticeLevel::Warning,
                        format!("Global hotkey manager unavailable: {err}"),
                    ));
                }
            }
        }

        (
            Some(Self {
                _tray: tray,
                hotkey_mgr,
                hotkey,
            }),
            rx,
            notices,
        )
    }
}

#[cfg(windows)]
fn to_global_hotkey(spec: HotkeySpec) -> global_hotkey::hotkey::HotKey {
    use global_hotkey::hotkey::{Code, HotKey, Modifiers};

    let mut mods = Modifiers::empty();
    if spec.ctrl {
        mods |= Modifiers::CONTROL;
    }
    if spec.alt {
        mods |= Modifiers::ALT;
    }
    if spec.shift {
        mods |= Modifiers::SHIFT;
    }
    if spec.super_key {
        mods |= Modifiers::SUPER;
    }
    let code = match spec.key {
        HotkeyKey::Space => Code::Space,
        HotkeyKey::Letter('A') => Code::KeyA,
        HotkeyKey::Letter('B') => Code::KeyB,
        HotkeyKey::Letter('C') => Code::KeyC,
        HotkeyKey::Letter('D') => Code::KeyD,
        HotkeyKey::Letter('E') => Code::KeyE,
        HotkeyKey::Letter('F') => Code::KeyF,
        HotkeyKey::Letter('G') => Code::KeyG,
        HotkeyKey::Letter('H') => Code::KeyH,
        HotkeyKey::Letter('I') => Code::KeyI,
        HotkeyKey::Letter('J') => Code::KeyJ,
        HotkeyKey::Letter('K') => Code::KeyK,
        HotkeyKey::Letter('L') => Code::KeyL,
        HotkeyKey::Letter('M') => Code::KeyM,
        HotkeyKey::Letter('N') => Code::KeyN,
        HotkeyKey::Letter('O') => Code::KeyO,
        HotkeyKey::Letter('P') => Code::KeyP,
        HotkeyKey::Letter('Q') => Code::KeyQ,
        HotkeyKey::Letter('R') => Code::KeyR,
        HotkeyKey::Letter('S') => Code::KeyS,
        HotkeyKey::Letter('T') => Code::KeyT,
        HotkeyKey::Letter('U') => Code::KeyU,
        HotkeyKey::Letter('V') => Code::KeyV,
        HotkeyKey::Letter('W') => Code::KeyW,
        HotkeyKey::Letter('X') => Code::KeyX,
        HotkeyKey::Letter('Y') => Code::KeyY,
        HotkeyKey::Letter('Z') => Code::KeyZ,
        HotkeyKey::Digit('0') => Code::Digit0,
        HotkeyKey::Digit('1') => Code::Digit1,
        HotkeyKey::Digit('2') => Code::Digit2,
        HotkeyKey::Digit('3') => Code::Digit3,
        HotkeyKey::Digit('4') => Code::Digit4,
        HotkeyKey::Digit('5') => Code::Digit5,
        HotkeyKey::Digit('6') => Code::Digit6,
        HotkeyKey::Digit('7') => Code::Digit7,
        HotkeyKey::Digit('8') => Code::Digit8,
        HotkeyKey::Digit('9') => Code::Digit9,
        HotkeyKey::Fn(1) => Code::F1,
        HotkeyKey::Fn(2) => Code::F2,
        HotkeyKey::Fn(3) => Code::F3,
        HotkeyKey::Fn(4) => Code::F4,
        HotkeyKey::Fn(5) => Code::F5,
        HotkeyKey::Fn(6) => Code::F6,
        HotkeyKey::Fn(7) => Code::F7,
        HotkeyKey::Fn(8) => Code::F8,
        HotkeyKey::Fn(9) => Code::F9,
        HotkeyKey::Fn(10) => Code::F10,
        HotkeyKey::Fn(11) => Code::F11,
        HotkeyKey::Fn(12) => Code::F12,
        _ => Code::Space,
    };
    HotKey::new(Some(mods), code)
}

#[cfg(not(windows))]
pub struct TrayController;

#[cfg(not(windows))]
impl TrayController {
    pub fn init(
        cfg: &TrayConfig,
        _repaint: Repaint,
    ) -> (Option<Self>, mpsc::Receiver<TrayEvent>, Vec<Notice>) {
        let (_tx, rx) = mpsc::channel::<TrayEvent>(1);
        let mut notices = Vec::new();
        if cfg.enabled {
            if let Err(err) = HotkeySpec::parse(&cfg.hotkey) {
                notices.push(Notice::new(NoticeLevel::Warning, err.to_string()));
            } else {
                tracing::debug!(
                    "system tray & global hotkey ('{}') are enabled on Windows builds",
                    cfg.hotkey
                );
            }
        }
        (None, rx, notices)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_hotkeys() {
        let s = HotkeySpec::parse("Alt+Space").unwrap();
        assert!(s.alt && !s.ctrl && !s.shift && !s.super_key);
        assert_eq!(s.key, HotkeyKey::Space);
        assert_eq!(s.to_string(), "Alt+Space");

        let s = HotkeySpec::parse("Ctrl+Space").unwrap();
        assert!(s.ctrl && s.key == HotkeyKey::Space);

        let s = HotkeySpec::parse("ctrl+shift+f12").unwrap();
        assert!(s.ctrl && s.shift && s.key == HotkeyKey::Fn(12));
        assert_eq!(s.to_string(), "Ctrl+Shift+F12");

        let s = HotkeySpec::parse("Super + a").unwrap();
        assert!(s.super_key && s.key == HotkeyKey::Letter('A'));

        let s = HotkeySpec::parse("Alt+9").unwrap();
        assert!(s.alt && s.key == HotkeyKey::Digit('9'));
    }

    #[test]
    fn rejects_invalid_hotkeys() {
        for bad in [
            "",
            "   ",
            "Space",
            "Ctrl+",
            "Ctrl+Alt",
            "Ctrl+A+B",
            "Ctrl+F13",
            "Ctrl+Bogus",
            "Alt++Space",
        ] {
            assert!(HotkeySpec::parse(bad).is_err(), "{bad:?} should fail");
        }
    }

    #[test]
    fn icon_rgba_has_expected_dimensions_and_alpha() {
        let (rgba, w, h) = generate_tray_icon_rgba();
        assert_eq!((w, h), (32, 32));
        assert_eq!(rgba.len(), 32 * 32 * 4);
        // Center pixel is bright core (opaque).
        let center_alpha = rgba[((16 * 32 + 16) * 4) + 3];
        assert!(center_alpha > 200, "center alpha was {center_alpha}");
        // Outer corner pixel is transparent.
        assert_eq!(rgba[3], 0);
        assert_eq!(rgba[((31 * 32 + 31) * 4) + 3], 0);
    }
}
