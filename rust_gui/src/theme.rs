use std::fs;
use std::path::Path;

use egui::epaint::{Mesh, Shadow, Vertex};
use egui::{Color32, FontData, FontDefinitions, FontFamily, Pos2, Rect, Rounding, Stroke, Vec2};

// Glacier Cobalt & Emerald Workstation Surfaces
pub const BG_APP: Color32 = Color32::from_rgb(0xF6, 0xF9, 0xFC);
pub const BG_CARD: Color32 = Color32::from_rgb(0xFF, 0xFF, 0xFF);
pub const BG_SECONDARY: Color32 = Color32::from_rgb(0xEF, 0xF4, 0xF9);
pub const BG_SIDEBAR: Color32 = Color32::from_rgb(0xFF, 0xFF, 0xFF);
pub const BG_SIDEBAR_HOVER: Color32 = Color32::from_rgb(0xEF, 0xF6, 0xFF);
pub const BG_INPUT: Color32 = Color32::from_rgb(0xF8, 0xFA, 0xFC);

// Signature Cobalt-to-Emerald Accent Rule & Ribbon Gradient Stops
pub const HEADER_GRAD_START: Color32 = Color32::from_rgb(0x1D, 0x4E, 0xD8);
pub const HEADER_GRAD_MID: Color32 = Color32::from_rgb(0x03, 0x69, 0xA1);
pub const HEADER_GRAD_END: Color32 = Color32::from_rgb(0x04, 0x78, 0x57);

// Accessible Active/CTA Gradient Stops (>= 5.48:1 white text contrast across entire span)
pub const CTA_GRAD_START: Color32 = Color32::from_rgb(0x1D, 0x4E, 0xD8);
pub const CTA_GRAD_MID: Color32 = Color32::from_rgb(0x03, 0x69, 0xA1);
pub const CTA_GRAD_END: Color32 = Color32::from_rgb(0x04, 0x78, 0x57);
pub const CTA_GRAD_HOVER_START: Color32 = Color32::from_rgb(0x1E, 0x40, 0xAF);
pub const CTA_GRAD_HOVER_END: Color32 = Color32::from_rgb(0x06, 0x5F, 0x46);

// Brand & Scientific Accent Colors
pub const ELECTRIC_BLUE: Color32 = Color32::from_rgb(0x1D, 0x4E, 0xD8);
pub const SKY_COBALT: Color32 = Color32::from_rgb(0x03, 0x69, 0xA1);
#[allow(dead_code)]
pub const SKY_BLUE: Color32 = Color32::from_rgb(0x02, 0x84, 0xC7);
#[allow(dead_code)]
pub const TURQUOISE: Color32 = Color32::from_rgb(0x05, 0x96, 0x69);
pub const DEEP_TEAL: Color32 = Color32::from_rgb(0x04, 0x78, 0x57);
pub const SCI_PURPLE: Color32 = Color32::from_rgb(0x6D, 0x28, 0xD9);
pub const SIGNAL_ORANGE: Color32 = Color32::from_rgb(0xB4, 0x53, 0x09);
pub const SCI_PINK: Color32 = Color32::from_rgb(0xBE, 0x18, 0x5D);

// Text Hierarchy (WCAG AA >= 4.5:1 verified)
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0x0F, 0x17, 0x2A);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(0x33, 0x41, 0x55);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x52, 0x62, 0x77);
#[allow(dead_code)]
pub const TEXT_DISABLED: Color32 = Color32::from_rgb(0x94, 0xA3, 0xB8);
pub const TEXT_ON_ACCENT: Color32 = Color32::WHITE;

// Borders & Dividers
pub const BORDER_PANEL: Color32 = Color32::from_rgb(0xCB, 0xD5, 0xE1);
pub const DIVIDER_SUBTLE: Color32 = Color32::from_rgb(0xE2, 0xE8, 0xF0);
pub const BORDER_INPUT: Color32 = Color32::from_rgb(0x64, 0x74, 0x8B);

// Semantic Status Pairs (accessible dark foreground on soft pastel fill)
pub const STATUS_OK_FG: Color32 = Color32::from_rgb(0x06, 0x5F, 0x46);
pub const STATUS_OK_BG: Color32 = Color32::from_rgb(0xEC, 0xFD, 0xF5);
pub const STATUS_OK_DOT: Color32 = Color32::from_rgb(0x05, 0x96, 0x69);

pub const STATUS_WARN_FG: Color32 = Color32::from_rgb(0x92, 0x40, 0x0E);
pub const STATUS_WARN_BG: Color32 = Color32::from_rgb(0xFF, 0xFB, 0xEB);
pub const STATUS_WARN_DOT: Color32 = Color32::from_rgb(0xD9, 0x77, 0x06);

pub const STATUS_ERR_FG: Color32 = Color32::from_rgb(0x99, 0x1B, 0x1B);
pub const STATUS_ERR_BG: Color32 = Color32::from_rgb(0xFE, 0xF2, 0xF2);
pub const STATUS_ERR_DOT: Color32 = Color32::from_rgb(0xDC, 0x26, 0x26);

pub const STATUS_INFO_FG: Color32 = Color32::from_rgb(0x1E, 0x40, 0xAF);
pub const STATUS_INFO_BG: Color32 = Color32::from_rgb(0xEF, 0xF6, 0xFF);

// Pastel Summary Card Surfaces
pub const PASTEL_BLUE_BG: Color32 = Color32::from_rgb(0xEF, 0xF6, 0xFF);
pub const PASTEL_BLUE_BORDER: Color32 = Color32::from_rgb(0xBF, 0xDB, 0xFE);
pub const PASTEL_MINT_BG: Color32 = Color32::from_rgb(0xEC, 0xFD, 0xF5);
pub const PASTEL_MINT_BORDER: Color32 = Color32::from_rgb(0xA7, 0xF3, 0xD0);
pub const PASTEL_LAVENDER_BG: Color32 = Color32::from_rgb(0xF5, 0xF3, 0xFF);
pub const PASTEL_LAVENDER_BORDER: Color32 = Color32::from_rgb(0xDD, 0xD6, 0xFE);
pub const PASTEL_AMBER_BG: Color32 = Color32::from_rgb(0xFF, 0xFB, 0xEB);
pub const PASTEL_AMBER_BORDER: Color32 = Color32::from_rgb(0xFD, 0xE6, 0x8A);
pub const PASTEL_CORAL_BG: Color32 = Color32::from_rgb(0xFF, 0xF7, 0xED);
pub const PASTEL_CORAL_BORDER: Color32 = Color32::from_rgb(0xFE, 0xD7, 0xAA);
pub const PASTEL_PINK_BG: Color32 = Color32::from_rgb(0xFD, 0xF2, 0xF8);
pub const PASTEL_PINK_BORDER: Color32 = Color32::from_rgb(0xFB, 0xCF, 0xE8);

// Scientific Graph Color System (Explicit 4-Stage Traces)
pub const TRACE_RAW: Color32 = Color32::from_rgb(0x94, 0xA3, 0xB8);
pub const TRACE_CLEANED: Color32 = Color32::from_rgb(0x02, 0x84, 0xC7);
pub const TRACE_FILTERED: Color32 = Color32::from_rgb(0x04, 0x78, 0x57);
pub const TRACE_CLEAN_DELTA: Color32 = Color32::from_rgb(0xD9, 0x77, 0x06);
pub const TRACE_RESIDUAL: Color32 = Color32::from_rgb(0xEA, 0x58, 0x0C);
pub const TRACE_SPECTRUM: Color32 = Color32::from_rgb(0x1D, 0x4E, 0xD8);
pub const TRACE_FREQ_RESP: Color32 = Color32::from_rgb(0x6D, 0x28, 0xD9);
pub const TRACE_REFERENCE: Color32 = Color32::from_rgb(0xBE, 0x18, 0x5D);
pub const TRACE_OUTLIER: Color32 = Color32::from_rgb(0xDC, 0x26, 0x26);
pub const TRACE_SECONDARY: Color32 = Color32::from_rgb(0x02, 0x84, 0xC7);
#[allow(dead_code)]
pub const TRACE_COMPARISON: Color32 = Color32::from_rgb(0x7C, 0x3A, 0xED);

pub const SERIES_PALETTE: [Color32; 10] = [
    TRACE_SPECTRUM,
    TRACE_FILTERED,
    TRACE_RESIDUAL,
    TRACE_FREQ_RESP,
    TRACE_REFERENCE,
    TRACE_SECONDARY,
    Color32::from_rgb(0x10, 0xB9, 0x81),
    TRACE_COMPARISON,
    TRACE_OUTLIER,
    Color32::from_rgb(0x33, 0x41, 0x55),
];

pub fn series_color(idx: usize) -> Color32 {
    SERIES_PALETTE[idx % SERIES_PALETTE.len()]
}

// Dataset-specific pastel accents (PART 21)
pub fn dataset_card_palette(dataset_id: &str) -> (Color32, Color32, Color32) {
    match dataset_id {
        "beef" => (
            PASTEL_CORAL_BG,
            PASTEL_CORAL_BORDER,
            Color32::from_rgb(0xC2, 0x41, 0x0C),
        ),
        "pork" => (PASTEL_PINK_BG, PASTEL_PINK_BORDER, SCI_PINK),
        "nh3_h2" => (
            PASTEL_BLUE_BG,
            PASTEL_BLUE_BORDER,
            Color32::from_rgb(0x03, 0x69, 0xA1),
        ),
        "explosives" => (STATUS_WARN_BG, PASTEL_CORAL_BORDER, STATUS_WARN_FG),
        "polymer" => (PASTEL_MINT_BG, PASTEL_MINT_BORDER, DEEP_TEAL),
        "staircase" => (PASTEL_LAVENDER_BG, PASTEL_LAVENDER_BORDER, SCI_PURPLE),
        "calibration" => (PASTEL_BLUE_BG, PASTEL_BLUE_BORDER, ELECTRIC_BLUE),
        "fruit" => (
            STATUS_OK_BG,
            Color32::from_rgb(0xA7, 0xF3, 0xD0),
            STATUS_OK_FG,
        ),
        _ => (BG_SECONDARY, BORDER_PANEL, ELECTRIC_BLUE),
    }
}

// Typography & Spacing Tokens (PART 10 & PART 11)
pub const FONT_APP_TITLE: f32 = 19.5;
pub const FONT_PAGE_TITLE: f32 = 22.0;
pub const FONT_PAGE_DESC: f32 = 13.0;
pub const FONT_CARD_TITLE: f32 = 14.5;
pub const FONT_NAV: f32 = 13.5;
pub const FONT_LABEL: f32 = 12.5;
pub const FONT_METRIC: f32 = 19.0;
pub const FONT_STATUS: f32 = 11.5;

pub const RAD_CARD: f32 = 10.0;
pub const RAD_BTN: f32 = 8.0;
pub const RAD_NAV: f32 = 8.0;
pub const RAD_INPUT: f32 = 6.0;

pub const NAV_ITEM_HEIGHT: f32 = 31.0;
pub const PRIMARY_BTN_HEIGHT: f32 = 38.0;

pub fn card_shadow() -> Shadow {
    Shadow {
        offset: Vec2::new(0.0, 2.0),
        blur: 8.0,
        spread: 0.0,
        color: Color32::from_rgba_unmultiplied(16, 31, 60, 12),
    }
}

/// Load crisp Windows Segoe UI proportional font once at startup, with safe fallback to built-in egui fonts.
pub fn install_workstation_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let win_font = Path::new(r"C:\Windows\Fonts\segoeui.ttf");
    if let Ok(bytes) = fs::read(win_font) {
        fonts
            .font_data
            .insert("segoe_ui".to_owned(), FontData::from_owned(bytes));
        if let Some(fam) = fonts.families.get_mut(&FontFamily::Proportional) {
            fam.insert(0, "segoe_ui".to_owned());
        }
        ctx.set_fonts(fonts);
    }
}

/// Apply Modern Light Scientific Workstation visuals globally to egui.
pub fn apply_light_workstation_visuals(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::light();
    visuals.panel_fill = BG_APP;
    visuals.window_fill = BG_CARD;
    visuals.extreme_bg_color = BG_CARD;
    visuals.faint_bg_color = BG_SECONDARY;
    visuals.window_rounding = Rounding::same(RAD_CARD);
    visuals.window_shadow = card_shadow();
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER_PANEL);

    let input_round = Rounding::same(RAD_INPUT);
    let btn_round = Rounding::same(RAD_BTN);

    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.weak_bg_fill = BG_SECONDARY;
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_PANEL);
    visuals.widgets.noninteractive.rounding = input_round;

    visuals.widgets.inactive.bg_fill = BG_INPUT;
    visuals.widgets.inactive.weak_bg_fill = BG_CARD;
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.1_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_INPUT);
    visuals.widgets.inactive.rounding = btn_round;

    visuals.widgets.hovered.bg_fill = BG_SIDEBAR_HOVER;
    visuals.widgets.hovered.weak_bg_fill = BG_SIDEBAR_HOVER;
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.3_f32, ELECTRIC_BLUE);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.5_f32, ELECTRIC_BLUE);
    visuals.widgets.hovered.rounding = btn_round;

    visuals.widgets.active.bg_fill = PASTEL_BLUE_BG;
    visuals.widgets.active.weak_bg_fill = PASTEL_BLUE_BG;
    visuals.widgets.active.fg_stroke = Stroke::new(1.5_f32, TEXT_PRIMARY);
    visuals.widgets.active.bg_stroke = Stroke::new(2.0_f32, ELECTRIC_BLUE);
    visuals.widgets.active.rounding = btn_round;

    visuals.widgets.open.bg_fill = BG_SIDEBAR;
    visuals.widgets.open.fg_stroke = Stroke::new(1.3_f32, ELECTRIC_BLUE);
    visuals.widgets.open.bg_stroke = Stroke::new(1.5_f32, ELECTRIC_BLUE);
    visuals.widgets.open.rounding = btn_round;

    visuals.selection.bg_fill = PASTEL_BLUE_BG;
    visuals.selection.stroke = Stroke::new(2.0_f32, ELECTRIC_BLUE);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(10.0, 6.0);
    style.visuals = visuals;
    ctx.set_style(style);
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    (a as f32 + (b as f32 - a as f32) * t.clamp(0.0, 1.0)).round() as u8
}

pub fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(
        lerp_u8(a.r(), b.r(), t),
        lerp_u8(a.g(), b.g(), t),
        lerp_u8(a.b(), b.b(), t),
        lerp_u8(a.a(), b.a(), t),
    )
}

/// Hardware-accelerated 3-stop horizontal gradient rectangle using egui::Mesh.
/// Supports rounded corners cleanly via clipped sub-columns or painter clip rect.
pub fn paint_horizontal_gradient(
    painter: &egui::Painter,
    rect: Rect,
    rounding: f32,
    c_start: Color32,
    c_mid: Color32,
    c_end: Color32,
) {
    if rect.width() <= 1.0 || rect.height() <= 1.0 {
        return;
    }
    if rounding <= 0.5 {
        let mut mesh = Mesh::default();
        let x0 = rect.left();
        let xm = rect.center().x;
        let x1 = rect.right();
        let y0 = rect.top();
        let y1 = rect.bottom();

        let v0 = mesh.vertices.len() as u32;
        mesh.vertices.extend([
            Vertex {
                pos: Pos2::new(x0, y0),
                uv: Pos2::ZERO,
                color: c_start,
            },
            Vertex {
                pos: Pos2::new(xm, y0),
                uv: Pos2::ZERO,
                color: c_mid,
            },
            Vertex {
                pos: Pos2::new(x1, y0),
                uv: Pos2::ZERO,
                color: c_end,
            },
            Vertex {
                pos: Pos2::new(x0, y1),
                uv: Pos2::ZERO,
                color: c_start,
            },
            Vertex {
                pos: Pos2::new(xm, y1),
                uv: Pos2::ZERO,
                color: c_mid,
            },
            Vertex {
                pos: Pos2::new(x1, y1),
                uv: Pos2::ZERO,
                color: c_end,
            },
        ]);
        mesh.indices
            .extend([v0, v0 + 1, v0 + 4, v0, v0 + 4, v0 + 3]);
        mesh.indices
            .extend([v0 + 1, v0 + 2, v0 + 5, v0 + 1, v0 + 5, v0 + 4]);
        painter.add(egui::Shape::mesh(mesh));
    } else {
        // Discretize into smooth vertical slices respecting corner radius at both ends
        let r = rounding.min(rect.height() * 0.5).min(rect.width() * 0.5);
        let steps = 24usize;
        let mut mesh = Mesh::default();
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let x = rect.left() + t * rect.width();
            let dx_left = x - rect.left();
            let dx_right = rect.right() - x;
            let inset = if dx_left < r {
                r - (r * r - (r - dx_left).powi(2)).max(0.0).sqrt()
            } else if dx_right < r {
                r - (r * r - (r - dx_right).powi(2)).max(0.0).sqrt()
            } else {
                0.0
            };
            let col = if t <= 0.5 {
                lerp_color(c_start, c_mid, t * 2.0)
            } else {
                lerp_color(c_mid, c_end, (t - 0.5) * 2.0)
            };
            mesh.vertices.push(Vertex {
                pos: Pos2::new(x, rect.top() + inset),
                uv: Pos2::ZERO,
                color: col,
            });
            mesh.vertices.push(Vertex {
                pos: Pos2::new(x, rect.bottom() - inset),
                uv: Pos2::ZERO,
                color: col,
            });
            if i > 0 {
                let b = (i as u32) * 2;
                mesh.indices.extend([b - 2, b, b + 1, b - 2, b + 1, b - 1]);
            }
        }
        painter.add(egui::Shape::mesh(mesh));
    }
}

/// Subtle non-interactive decorative wave in the bottom margin of the navigation sidebar (retained for backwards compatibility).
#[allow(dead_code)]
pub fn paint_sidebar_wave(painter: &egui::Painter, rect: Rect) {
    if rect.height() < 16.0 || rect.width() < 24.0 {
        return;
    }
    let steps = 28usize;
    for (amp, freq, phase, col) in [
        (
            6.0_f32,
            1.6_f32,
            0.0_f32,
            Color32::from_rgba_unmultiplied(9, 100, 235, 22),
        ),
        (
            4.5_f32,
            2.1_f32,
            1.2_f32,
            Color32::from_rgba_unmultiplied(0, 201, 181, 26),
        ),
    ] {
        let mut mesh = Mesh::default();
        let base_y = rect.bottom() - rect.height() * 0.45;
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let x = rect.left() + t * rect.width();
            let y = base_y + amp * (t * std::f32::consts::TAU * freq + phase).sin();
            mesh.vertices.push(Vertex {
                pos: Pos2::new(x, y),
                uv: Pos2::ZERO,
                color: col,
            });
            mesh.vertices.push(Vertex {
                pos: Pos2::new(x, rect.bottom()),
                uv: Pos2::ZERO,
                color: col,
            });
            if i > 0 {
                let b = (i as u32) * 2;
                mesh.indices.extend([b - 2, b, b + 1, b - 2, b + 1, b - 1]);
            }
        }
        painter.add(egui::Shape::mesh(mesh));
    }
}
