//! Dark glassmorphism HUD palette and `egui` style setup.

use eframe::egui::{self, Color32, CornerRadius, Shadow, Stroke, Visuals};

#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub bg_shell: Color32,
    pub bg_panel: Color32,
    pub bg_card: Color32,
    pub bg_card_user: Color32,
    pub bg_card_tool: Color32,
    pub bg_input: Color32,
    pub accent_cyan: Color32,
    pub accent_mint: Color32,
    pub accent_amber: Color32,
    pub accent_red: Color32,
    pub text_primary: Color32,
    pub text_muted: Color32,
    pub border_subtle: Color32,
    pub border_glow: Color32,
}

impl Palette {
    pub fn from_opacity(opacity: f32) -> Self {
        let op = opacity.clamp(0.3, 1.0);
        let shell_a = (op * 255.0).round() as u8;
        let panel_a = (op * 235.0).round() as u8;
        Self {
            bg_shell: Color32::from_rgba_unmultiplied(9, 13, 22, shell_a),
            bg_panel: Color32::from_rgba_unmultiplied(14, 20, 34, panel_a),
            bg_card: Color32::from_rgba_unmultiplied(19, 27, 44, 210),
            bg_card_user: Color32::from_rgba_unmultiplied(18, 42, 60, 215),
            bg_card_tool: Color32::from_rgba_unmultiplied(15, 34, 34, 215),
            bg_input: Color32::from_rgba_unmultiplied(12, 18, 30, 235),
            accent_cyan: Color32::from_rgb(56, 226, 255),
            accent_mint: Color32::from_rgb(72, 245, 192),
            accent_amber: Color32::from_rgb(255, 188, 66),
            accent_red: Color32::from_rgb(255, 92, 114),
            text_primary: Color32::from_rgb(232, 241, 250),
            text_muted: Color32::from_rgb(134, 152, 178),
            border_subtle: Color32::from_rgba_unmultiplied(80, 205, 240, 42),
            border_glow: Color32::from_rgba_unmultiplied(56, 226, 255, 130),
        }
    }
}

/// Apply the OPEN FRIDAY dark HUD visuals and spacing to the `egui::Context`.
pub fn apply_theme(ctx: &egui::Context, opacity: f32) {
    let p = Palette::from_opacity(opacity);
    ctx.set_theme(egui::ThemePreference::Dark);

    let mut visuals = Visuals::dark();
    visuals.window_fill = p.bg_shell;
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.faint_bg_color = Color32::from_rgba_unmultiplied(24, 34, 54, 140);
    visuals.extreme_bg_color = p.bg_input;
    visuals.text_edit_bg_color = Some(p.bg_input);
    visuals.override_text_color = Some(p.text_primary);
    visuals.hyperlink_color = p.accent_cyan;
    visuals.warn_fg_color = p.accent_amber;
    visuals.error_fg_color = p.accent_red;
    visuals.window_corner_radius = CornerRadius::same(12);
    visuals.window_stroke = Stroke::new(1.0, p.border_glow);
    visuals.window_shadow = Shadow {
        offset: [0, 4],
        blur: 18,
        spread: 0,
        color: Color32::from_rgba_unmultiplied(0, 0, 0, 140),
    };

    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(56, 226, 255, 65);
    visuals.selection.stroke = Stroke::new(1.0, p.accent_cyan);

    visuals.widgets.noninteractive.bg_fill = p.bg_panel;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.border_subtle);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(8);

    visuals.widgets.inactive.bg_fill = Color32::from_rgba_unmultiplied(22, 33, 54, 195);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgba_unmultiplied(22, 33, 54, 140);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, p.border_subtle);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(7);

    visuals.widgets.hovered.bg_fill = Color32::from_rgba_unmultiplied(28, 48, 74, 225);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgba_unmultiplied(28, 48, 74, 190);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, p.border_glow);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, p.accent_cyan);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(7);

    visuals.widgets.active.bg_fill = Color32::from_rgba_unmultiplied(34, 72, 98, 240);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgba_unmultiplied(34, 72, 98, 220);
    visuals.widgets.active.bg_stroke = Stroke::new(1.2, p.accent_cyan);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(7);

    ctx.set_visuals(visuals);
    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.scroll.bar_width = 5.0;
    });
}
