//! Custom animated HUD status orb painted directly with `egui::Painter`.

use std::f32::consts::TAU;
use std::time::Duration;

use eframe::egui::{self, Color32, Pos2, Sense, Stroke, Vec2};

use crate::core::messages::AssistantStatus;
use crate::ui::theme::Palette;

/// Draw an animated listening/thinking/executing indicator sized `diameter x diameter`.
pub fn paint_status_orb(
    ui: &mut egui::Ui,
    palette: &Palette,
    status: AssistantStatus,
    diameter: f32,
) {
    let (rect, _response) = ui.allocate_exact_size(Vec2::splat(diameter), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }

    let painter = ui.painter();
    let center = rect.center();
    let r = diameter * 0.44;
    let t = ui.ctx().input(|i| i.time) as f32;

    let (primary, secondary, speed, repaint_ms) = match status {
        AssistantStatus::Idle => (palette.accent_cyan, palette.accent_mint, 0.45, 120),
        AssistantStatus::Thinking => (palette.accent_cyan, palette.accent_mint, 2.6, 33),
        AssistantStatus::Streaming => (palette.accent_mint, palette.accent_cyan, 3.4, 33),
        AssistantStatus::Executing => (palette.accent_amber, palette.accent_cyan, 3.8, 33),
        AssistantStatus::AwaitingConfirmation => {
            (palette.accent_amber, palette.accent_red, 1.5, 45)
        }
    };

    let pulse = (t * speed * 1.4).sin() * 0.5 + 0.5;

    // Soft outer halo rings.
    painter.circle_filled(
        center,
        r * (1.02 + pulse * 0.12),
        with_alpha(primary, (18.0 + pulse * 26.0) as u8),
    );
    painter.circle_stroke(
        center,
        r * 0.96,
        Stroke::new(1.0, with_alpha(primary, 65)),
    );

    // Rotating segmented arcs tuned to the active state.
    let outer_angle = t * speed;
    let inner_angle = -t * speed * 1.35;
    match status {
        AssistantStatus::Idle => {
            draw_arc(
                painter,
                center,
                r * 0.80,
                outer_angle,
                TAU * 0.35,
                Stroke::new(1.5, with_alpha(primary, 150)),
            );
        }
        AssistantStatus::Thinking => {
            for offset in [0.0, TAU * 0.5] {
                draw_arc(
                    painter,
                    center,
                    r * 0.82,
                    outer_angle + offset,
                    TAU * 0.28,
                    Stroke::new(2.0, primary),
                );
            }
            draw_arc(
                painter,
                center,
                r * 0.56,
                inner_angle,
                TAU * 0.42,
                Stroke::new(1.5, with_alpha(secondary, 190)),
            );
        }
        AssistantStatus::Streaming => {
            for i in 0..3 {
                let offset = i as f32 * (TAU / 3.0);
                draw_arc(
                    painter,
                    center,
                    r * 0.84,
                    outer_angle + offset,
                    TAU * 0.19,
                    Stroke::new(2.0, primary),
                );
            }
            draw_arc(
                painter,
                center,
                r * 0.58,
                inner_angle,
                TAU * 0.5,
                Stroke::new(1.4, with_alpha(secondary, 210)),
            );
        }
        AssistantStatus::Executing => {
            draw_arc(
                painter,
                center,
                r * 0.82,
                outer_angle,
                TAU * 0.62,
                Stroke::new(2.2, primary),
            );
            draw_arc(
                painter,
                center,
                r * 0.55,
                inner_angle,
                TAU * 0.35,
                Stroke::new(1.6, secondary),
            );
        }
        AssistantStatus::AwaitingConfirmation => {
            let beacon_alpha = (90.0 + pulse * 165.0) as u8;
            painter.circle_stroke(
                center,
                r * (0.68 + pulse * 0.22),
                Stroke::new(1.8, with_alpha(primary, beacon_alpha)),
            );
        }
    }

    // Breathing inner core.
    painter.circle_filled(
        center,
        r * (0.24 + pulse * 0.08),
        with_alpha(primary, (180.0 + pulse * 75.0) as u8),
    );
    painter.circle_filled(center, r * 0.12, Color32::WHITE);

    ui.ctx()
        .request_repaint_after(Duration::from_millis(repaint_ms));
}

fn draw_arc(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    start: f32,
    sweep: f32,
    stroke: Stroke,
) {
    const SEGMENTS: usize = 20;
    let mut points = Vec::with_capacity(SEGMENTS + 1);
    for i in 0..=SEGMENTS {
        let frac = i as f32 / SEGMENTS as f32;
        let angle = start + sweep * frac;
        points.push(Pos2::new(
            center.x + radius * angle.cos(),
            center.y + radius * angle.sin(),
        ));
    }
    painter.line(points, stroke);
}

fn with_alpha(color: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha)
}
