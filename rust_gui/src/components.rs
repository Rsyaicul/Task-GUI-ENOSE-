use egui::{Align, Color32, Frame, Layout, Margin, RichText, Rounding, Sense, Stroke, Vec2};

use crate::icons::{draw_icon, icon_widget, SciIcon};
use crate::theme::{
    card_shadow, paint_horizontal_gradient, BG_CARD, BG_SECONDARY, BORDER_PANEL, CTA_GRAD_END,
    CTA_GRAD_HOVER_END, CTA_GRAD_HOVER_START, CTA_GRAD_MID, CTA_GRAD_START, DEEP_TEAL,
    DIVIDER_SUBTLE, ELECTRIC_BLUE, FONT_CARD_TITLE, FONT_LABEL, FONT_METRIC, FONT_PAGE_DESC,
    FONT_PAGE_TITLE, PASTEL_BLUE_BG, PASTEL_BLUE_BORDER, PRIMARY_BTN_HEIGHT, RAD_BTN, RAD_CARD,
    SKY_COBALT, STATUS_ERR_BG, STATUS_ERR_DOT, STATUS_ERR_FG, STATUS_INFO_BG, STATUS_INFO_FG,
    STATUS_OK_BG, STATUS_OK_FG, STATUS_WARN_BG, STATUS_WARN_DOT, STATUS_WARN_FG, TEXT_MUTED,
    TEXT_ON_ACCENT, TEXT_PRIMARY, TEXT_SECONDARY,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterViewStage {
    FullPipeline,
    RawToCleaned,
    CleanedToFiltered,
}

/// Interactive 4-stage DSP pipeline bar visualizing Raw -> Cleaned -> Filtered -> Process.
/// Returns `Some(true)` if user requested jumping directly to Stage 4 (Frequency Analysis).
pub fn pipeline_stepper_bar(
    ui: &mut egui::Ui,
    active_stage: &mut FilterViewStage,
    n_invalid: usize,
    n_spikes: usize,
    filter_method: &str,
    can_frequency: bool,
) -> bool {
    let mut jump_to_process = false;
    Frame::none()
        .fill(BG_CARD)
        .rounding(Rounding::same(RAD_CARD))
        .inner_margin(Margin::symmetric(12.0, 9.0))
        .stroke(Stroke::new(1.0_f32, BORDER_PANEL))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("DSP PIPELINE STAGE:")
                        .size(11.0)
                        .strong()
                        .color(TEXT_MUTED),
                );
                let steps = [
                    (
                        FilterViewStage::FullPipeline,
                        "All 3 Layers (Raw -> Cleaned -> Filtered)",
                        ELECTRIC_BLUE,
                    ),
                    (
                        FilterViewStage::RawToCleaned,
                        &format!("1->2. Raw -> Cleaned ({} fixed)", n_invalid + n_spikes),
                        SKY_COBALT,
                    ),
                    (
                        FilterViewStage::CleanedToFiltered,
                        &format!("2->3. Cleaned -> Filtered ({})", filter_method),
                        DEEP_TEAL,
                    ),
                ];

                for (stage, label, accent) in steps {
                    let is_on = *active_stage == stage;
                    let (fill, stroke_col, txt_col) = if is_on {
                        (accent, accent, TEXT_ON_ACCENT)
                    } else {
                        (BG_SECONDARY, BORDER_PANEL, TEXT_PRIMARY)
                    };
                    let btn =
                        egui::Button::new(RichText::new(label).size(12.0).strong().color(txt_col))
                            .fill(fill)
                            .stroke(Stroke::new(1.0_f32, stroke_col))
                            .rounding(Rounding::same(RAD_BTN));
                    if ui
                        .add(btn)
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .clicked()
                    {
                        *active_stage = stage;
                    }
                    ui.label(RichText::new(">").color(TEXT_MUTED).strong());
                }

                let proc_lbl = if can_frequency {
                    "4. Process (FFT & Features)"
                } else {
                    "4. Features (FFT N/A)"
                };
                let p_btn = egui::Button::new(
                    RichText::new(proc_lbl)
                        .size(12.0)
                        .strong()
                        .color(STATUS_INFO_FG),
                )
                .fill(PASTEL_BLUE_BG)
                .stroke(Stroke::new(1.0_f32, PASTEL_BLUE_BORDER))
                .rounding(Rounding::same(RAD_BTN));
                if ui
                    .add(p_btn)
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .on_hover_text(
                        "Open Stage 4 spectral / feature analysis on cleaned & filtered signals",
                    )
                    .clicked()
                {
                    jump_to_process = true;
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let total_fixed = n_invalid + n_spikes;
                    if total_fixed > 0 {
                        pill_badge(
                            ui,
                            &format!("Cleaning Active: {} pts repaired", total_fixed),
                            STATUS_OK_FG,
                            STATUS_OK_BG,
                            DEEP_TEAL,
                        );
                    } else {
                        pill_badge(
                            ui,
                            "Cleaning: Validated Pass",
                            STATUS_INFO_FG,
                            STATUS_INFO_BG,
                            PASTEL_BLUE_BORDER,
                        );
                    }
                });
            });
        });
    jump_to_process
}

/// Interactive Stage 1 -> Stage 2 (Raw to Cleaned) configuration state shared across V1 & V2.
#[derive(Debug, Clone)]
pub struct CleaningConfig {
    pub invalid_policy: String,
    pub despike_method: String,
    pub despike_window: i32,
    pub despike_k: f64,
    pub despike_min_frac: f64,
    pub linear_detrend: bool,
    pub baseline_method: String,
    pub view_stage: FilterViewStage,
    pub show_raw_layer: bool,
    pub show_cleaned_layer: bool,
    pub show_filtered_layer: bool,
    pub show_anomaly_markers: bool,
    pub show_cleaning_delta_plot: bool,
}

impl Default for CleaningConfig {
    fn default() -> Self {
        Self {
            invalid_policy: "interpolate_short".into(),
            despike_method: "mad_spike".into(),
            despike_window: 7,
            despike_k: 5.0,
            despike_min_frac: 0.01,
            linear_detrend: false,
            baseline_method: "none".into(),
            view_stage: FilterViewStage::FullPipeline,
            show_raw_layer: true,
            show_cleaned_layer: true,
            show_filtered_layer: true,
            show_anomaly_markers: true,
            show_cleaning_delta_plot: false,
        }
    }
}

/// Reusable STEP 1: Signal Cleaning (Raw -> Cleaned) Inspector Card (R-26 / DRY helper).
/// Returns true if user clicked a preset or altered cleaning controls requiring backend refresh.
pub fn cleaning_inspector_card(
    ui: &mut egui::Ui,
    salt_prefix: &str,
    cfg: &mut CleaningConfig,
    baseline_choices: &[&str],
) -> bool {
    let mut changed = false;
    inspector_card(
        ui,
        SciIcon::DataShield,
        "STEP 1: CLEANING (RAW -> CLEANED)",
        |ui| {
            ui.label(
                RichText::new("Quick Pipeline Presets")
                    .size(11.5)
                    .color(TEXT_MUTED),
            );
            ui.horizontal_wrapped(|ui| {
                if ui
                    .small_button("MAD Despike")
                    .on_hover_text("Repair -5000/NaN + remove isolated ADC impulse spikes")
                    .clicked()
                {
                    cfg.invalid_policy = "interpolate_short".into();
                    cfg.despike_method = "mad_spike".into();
                    cfg.despike_window = 7;
                    cfg.despike_k = 5.0;
                    cfg.despike_min_frac = 0.01;
                    cfg.linear_detrend = false;
                    cfg.baseline_method = "none".into();
                    changed = true;
                }
                if ui
                    .small_button("Hampel Clean")
                    .on_hover_text("Rolling median + 1.4826*MAD outlier suppression")
                    .clicked()
                {
                    cfg.invalid_policy = "interpolate_short".into();
                    cfg.despike_method = "hampel".into();
                    cfg.despike_window = 9;
                    cfg.despike_k = 4.0;
                    cfg.baseline_method = "none".into();
                    changed = true;
                }
                if ui
                    .small_button("Bypass Clean")
                    .on_hover_text("Invalid interpolation only without despiking")
                    .clicked()
                {
                    cfg.invalid_policy = "interpolate_short".into();
                    cfg.despike_method = "none".into();
                    cfg.linear_detrend = false;
                    cfg.baseline_method = "none".into();
                    changed = true;
                }
            });
            ui.add_space(4.0);

            ui.label(
                RichText::new("Invalid / -5000 Policy")
                    .size(12.0)
                    .color(TEXT_SECONDARY),
            );
            egui::ComboBox::from_id_salt((salt_prefix, "inv_pol"))
                .width(ui.available_width())
                .selected_text(&cfg.invalid_policy)
                .show_ui(ui, |ui| {
                    for (val, lbl) in [
                        ("interpolate_short", "interpolate_short (Gap <= 10)"),
                        ("ffill_bfill", "ffill_bfill (Fill All Invalid)"),
                        ("none", "none (Preserve -5000 in Raw)"),
                    ] {
                        if ui
                            .selectable_value(&mut cfg.invalid_policy, val.into(), lbl)
                            .changed()
                        {
                            changed = true;
                        }
                    }
                });

            ui.add_space(3.0);
            ui.label(
                RichText::new("Spike / Outlier Cleaning")
                    .size(12.0)
                    .color(TEXT_SECONDARY),
            );
            egui::ComboBox::from_id_salt((salt_prefix, "dsp_m"))
                .width(ui.available_width())
                .selected_text(&cfg.despike_method)
                .show_ui(ui, |ui| {
                    for (val, lbl) in [
                        ("mad_spike", "MAD Diff Spike (MOX Calibrated)"),
                        ("hampel", "Hampel MAD Outlier Clipping"),
                        ("median", "Gentle Local Median Pre-Clean"),
                        ("none", "None (Skip Despiking)"),
                    ] {
                        if ui
                            .selectable_value(&mut cfg.despike_method, val.into(), lbl)
                            .changed()
                        {
                            changed = true;
                        }
                    }
                });

            if cfg.despike_method != "none" {
                ui.label(
                    RichText::new("Cleaning Window (odd)")
                        .size(11.5)
                        .color(TEXT_SECONDARY),
                );
                if ui
                    .add(egui::Slider::new(&mut cfg.despike_window, 3..=25))
                    .changed()
                {
                    if cfg.despike_window % 2 == 0 {
                        cfg.despike_window = (cfg.despike_window + 1).min(25);
                    }
                    changed = true;
                }
            }
            if cfg.despike_method == "mad_spike" || cfg.despike_method == "hampel" {
                ui.label(
                    RichText::new("Sensitivity Threshold k")
                        .size(11.5)
                        .color(TEXT_SECONDARY),
                );
                if ui
                    .add(egui::Slider::new(&mut cfg.despike_k, 2.5..=12.0))
                    .changed()
                {
                    changed = true;
                }
            }
            if cfg.despike_method == "mad_spike" {
                ui.label(
                    RichText::new("Min Span Fraction")
                        .size(11.5)
                        .color(TEXT_SECONDARY),
                );
                if ui
                    .add(egui::Slider::new(&mut cfg.despike_min_frac, 0.0..=0.20))
                    .changed()
                {
                    changed = true;
                }
            }

            ui.add_space(3.0);
            if ui
                .checkbox(&mut cfg.linear_detrend, "Linear Drift Detrend (SciPy)")
                .changed()
            {
                changed = true;
            }
            ui.label(
                RichText::new("Baseline Normalization")
                    .size(12.0)
                    .color(TEXT_SECONDARY),
            );
            egui::ComboBox::from_id_salt((salt_prefix, "bm"))
                .width(ui.available_width())
                .selected_text(&cfg.baseline_method)
                .show_ui(ui, |ui| {
                    for &bm in baseline_choices {
                        if ui
                            .selectable_value(&mut cfg.baseline_method, bm.into(), bm)
                            .changed()
                        {
                            changed = true;
                        }
                    }
                });
        },
    );
    changed
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricTone {
    Neutral,
    Good,
    Tradeoff,
    Invalid,
}

/// Top of Central Workspace page identity header (PART 16).
pub fn page_header(
    ui: &mut egui::Ui,
    icon: SciIcon,
    title: &str,
    subtitle: &str,
    context_tag: Option<&str>,
) {
    ui.horizontal(|ui| {
        let (badge_rect, _) = ui.allocate_exact_size(Vec2::splat(36.0), Sense::hover());
        ui.painter().rect_filled(
            badge_rect,
            Rounding::same(9.0),
            Color32::from_rgb(0xE8, 0xF3, 0xFC),
        );
        ui.painter().rect_stroke(
            badge_rect,
            Rounding::same(9.0),
            Stroke::new(1.0_f32, Color32::from_rgb(0xBF, 0xDB, 0xFE)),
        );
        draw_icon(ui.painter(), badge_rect.shrink(6.0), icon, ELECTRIC_BLUE);

        ui.vertical(|ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(title)
                        .size(FONT_PAGE_TITLE)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                if let Some(tag) = context_tag {
                    pill_badge(ui, tag, STATUS_INFO_FG, STATUS_INFO_BG, BORDER_PANEL);
                }
            });
            ui.label(
                RichText::new(subtitle)
                    .size(FONT_PAGE_DESC)
                    .color(TEXT_SECONDARY),
            );
        });
    });
    ui.add_space(8.0);
}

/// Pastel summary card with tinted icon badge, metric value, and provenance subtitle (PART 17 & PART 23).
#[allow(clippy::too_many_arguments)]
pub fn pastel_summary_card(
    ui: &mut egui::Ui,
    icon: SciIcon,
    accent: Color32,
    bg_fill: Color32,
    border_col: Color32,
    label: &str,
    value: &str,
    sublabel: &str,
) {
    Frame::none()
        .fill(bg_fill)
        .rounding(Rounding::same(RAD_CARD))
        .inner_margin(Margin::symmetric(14.0, 11.0))
        .stroke(Stroke::new(1.0_f32, border_col))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                let (ir, _) = ui.allocate_exact_size(Vec2::splat(32.0), Sense::hover());
                ui.painter()
                    .rect_filled(ir, Rounding::same(8.0), Color32::WHITE);
                ui.painter()
                    .rect_stroke(ir, Rounding::same(8.0), Stroke::new(1.0_f32, border_col));
                draw_icon(ui.painter(), ir.shrink(5.5), icon, accent);

                ui.vertical(|ui| {
                    ui.label(
                        RichText::new(label)
                            .size(11.5)
                            .strong()
                            .color(TEXT_SECONDARY),
                    );
                    ui.label(
                        RichText::new(value)
                            .size(FONT_METRIC)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    if !sublabel.is_empty() {
                        ui.label(RichText::new(sublabel).size(11.0).color(TEXT_MUTED));
                    }
                });
            });
        });
}

/// Elevated white scientific card with icon header and optional right-aligned toolbar (PART 11 & PART 20).
pub fn white_card(
    ui: &mut egui::Ui,
    icon: SciIcon,
    icon_color: Color32,
    title: &str,
    subtitle: Option<&str>,
    right_toolbar: impl FnOnce(&mut egui::Ui),
    body: impl FnOnce(&mut egui::Ui),
) {
    Frame::none()
        .fill(BG_CARD)
        .rounding(Rounding::same(RAD_CARD))
        .shadow(card_shadow())
        .inner_margin(Margin::same(14.0))
        .stroke(Stroke::new(1.0_f32, BORDER_PANEL))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                icon_widget(ui, icon, 17.0, icon_color);
                ui.label(
                    RichText::new(title)
                        .size(FONT_CARD_TITLE)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), right_toolbar);
            });
            if let Some(sub) = subtitle {
                if !sub.is_empty() {
                    ui.label(RichText::new(sub).size(11.5).color(TEXT_MUTED));
                }
            }
            ui.add_space(5.0);
            let div_rect = ui.available_rect_before_wrap();
            ui.painter().line_segment(
                [
                    egui::pos2(div_rect.left(), div_rect.top()),
                    egui::pos2(div_rect.right(), div_rect.top()),
                ],
                Stroke::new(1.0_f32, DIVIDER_SUBTLE),
            );
            ui.add_space(8.0);
            body(ui);
        });
}

/// Compact section block inside the Right Parameter Inspector (PART 18 & PART 19).
pub fn inspector_card(
    ui: &mut egui::Ui,
    icon: SciIcon,
    title: &str,
    body: impl FnOnce(&mut egui::Ui),
) {
    Frame::none()
        .fill(BG_CARD)
        .rounding(Rounding::same(10.0))
        .inner_margin(Margin::same(12.0))
        .stroke(Stroke::new(1.0_f32, BORDER_PANEL))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                icon_widget(ui, icon, 15.5, ELECTRIC_BLUE);
                ui.label(RichText::new(title).size(12.5).strong().color(TEXT_PRIMARY));
            });
            ui.add_space(4.0);
            let r = ui.available_rect_before_wrap();
            ui.painter().line_segment(
                [
                    egui::pos2(r.left(), r.top()),
                    egui::pos2(r.right(), r.top()),
                ],
                Stroke::new(1.0_f32, DIVIDER_SUBTLE),
            );
            ui.add_space(6.0);
            body(ui);
        });
}

/// Primary gradient execute button with vector icon (PART 18).
pub fn primary_gradient_button(
    ui: &mut egui::Ui,
    icon: SciIcon,
    label: &str,
    full_width: bool,
) -> egui::Response {
    let desired_w = if full_width {
        ui.available_width().max(100.0)
    } else {
        (label.len() as f32 * 7.6 + 44.0).clamp(120.0, ui.available_width().max(120.0))
    };
    let (rect, resp) =
        ui.allocate_exact_size(Vec2::new(desired_w, PRIMARY_BTN_HEIGHT), Sense::click());
    if ui.is_rect_visible(rect) {
        let (c0, cm, c1) = if resp.hovered() || resp.has_focus() {
            (CTA_GRAD_HOVER_START, CTA_GRAD_MID, CTA_GRAD_HOVER_END)
        } else {
            (CTA_GRAD_START, CTA_GRAD_MID, CTA_GRAD_END)
        };
        paint_horizontal_gradient(ui.painter(), rect, RAD_BTN, c0, cm, c1);
        if resp.has_focus() {
            ui.painter().rect_stroke(
                rect.expand(1.5),
                Rounding::same(RAD_BTN + 1.5),
                Stroke::new(2.0_f32, ELECTRIC_BLUE),
            );
        }
        let clipped = ui.painter().with_clip_rect(rect.shrink(4.0));
        let content_w = 16.0 + 7.0 + label.len() as f32 * 7.0;
        let start_x = (rect.center().x - content_w * 0.5).max(rect.left() + 10.0);
        let icon_rect = egui::Rect::from_min_size(
            egui::pos2(start_x, rect.center().y - 7.5),
            Vec2::splat(15.0),
        );
        draw_icon(&clipped, icon_rect, icon, TEXT_ON_ACCENT);
        clipped.text(
            egui::pos2(icon_rect.right() + 7.0, rect.center().y),
            egui::Align2::LEFT_CENTER,
            label,
            egui::FontId::proportional(13.2),
            TEXT_ON_ACCENT,
        );
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Secondary action button: white surface, Electric Blue border and icon (PART 18).
pub fn secondary_outline_button(
    ui: &mut egui::Ui,
    icon: SciIcon,
    label: &str,
    full_width: bool,
) -> egui::Response {
    let desired_w = if full_width {
        ui.available_width().max(100.0)
    } else {
        (label.len() as f32 * 7.4 + 42.0).clamp(115.0, ui.available_width().max(115.0))
    };
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(desired_w, 34.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let fill = if resp.hovered() {
            Color32::from_rgb(0xEB, 0xF5, 0xFF)
        } else {
            BG_CARD
        };
        ui.painter()
            .rect_filled(rect, Rounding::same(RAD_BTN), fill);
        ui.painter().rect_stroke(
            rect,
            Rounding::same(RAD_BTN),
            Stroke::new(
                if resp.hovered() || resp.has_focus() {
                    1.6_f32
                } else {
                    1.2_f32
                },
                ELECTRIC_BLUE,
            ),
        );
        let clipped = ui.painter().with_clip_rect(rect.shrink(4.0));
        let content_w = 15.0 + 6.0 + label.len() as f32 * 6.8;
        let start_x = (rect.center().x - content_w * 0.5).max(rect.left() + 10.0);
        let icon_rect = egui::Rect::from_min_size(
            egui::pos2(start_x, rect.center().y - 7.0),
            Vec2::splat(14.0),
        );
        draw_icon(&clipped, icon_rect, icon, ELECTRIC_BLUE);
        clipped.text(
            egui::pos2(icon_rect.right() + 6.0, rect.center().y),
            egui::Align2::LEFT_CENTER,
            label,
            egui::FontId::proportional(12.6),
            ELECTRIC_BLUE,
        );
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

pub fn pill_badge(ui: &mut egui::Ui, text: &str, fg: Color32, bg: Color32, border: Color32) {
    Frame::none()
        .fill(bg)
        .rounding(Rounding::same(6.0))
        .inner_margin(Margin::symmetric(8.0, 2.5))
        .stroke(Stroke::new(1.0_f32, border))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(11.5).strong().color(fg));
        });
}

/// Aligned numerical metric row with unit and mathematical tooltip (PART 19).
pub fn metric_row(
    ui: &mut egui::Ui,
    label: &str,
    value: &str,
    unit: &str,
    tooltip: &str,
    tone: MetricTone,
) {
    let val_col = match tone {
        MetricTone::Neutral => TEXT_PRIMARY,
        MetricTone::Good => STATUS_OK_FG,
        MetricTone::Tradeoff => STATUS_WARN_FG,
        MetricTone::Invalid => STATUS_ERR_FG,
    };
    let resp = ui
        .horizontal(|ui| {
            ui.label(RichText::new(label).size(FONT_LABEL).color(TEXT_SECONDARY));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if !unit.is_empty() {
                    ui.label(RichText::new(unit).size(11.0).color(TEXT_MUTED));
                }
                ui.label(
                    RichText::new(value)
                        .size(12.8)
                        .monospace()
                        .strong()
                        .color(val_col),
                );
            });
        })
        .response;
    if !tooltip.is_empty() {
        resp.on_hover_text(tooltip);
    }
}

/// Collapsible SPS Academic Explanation Panel (PART 37).
pub fn education_note(
    ui: &mut egui::Ui,
    id_salt: &str,
    title: &str,
    equation: &str,
    purpose: &str,
    limitation: &str,
) {
    egui::CollapsingHeader::new(
        RichText::new(format!("SPS Academic Note: {}", title))
            .size(12.2)
            .strong()
            .color(STATUS_INFO_FG),
    )
    .id_salt(id_salt)
    .default_open(false)
    .show(ui, |ui| {
        Frame::none()
            .fill(BG_SECONDARY)
            .rounding(Rounding::same(8.0))
            .inner_margin(Margin::same(10.0))
            .stroke(Stroke::new(1.0_f32, BORDER_PANEL))
            .show(ui, |ui| {
                if !equation.is_empty() {
                    ui.label(
                        RichText::new(format!("Equation: {}", equation))
                            .monospace()
                            .size(12.0)
                            .strong()
                            .color(ELECTRIC_BLUE),
                    );
                    ui.add_space(3.0);
                }
                ui.label(RichText::new(purpose).size(12.0).color(TEXT_PRIMARY));
                if !limitation.is_empty() {
                    ui.add_space(3.0);
                    ui.label(
                        RichText::new(format!("Limitation: {}", limitation))
                            .size(11.5)
                            .color(STATUS_WARN_FG),
                    );
                }
            });
    });
}

/// Reusable Unsupported / Capability Guard State (PART 36).
pub fn unsupported_state_card(ui: &mut egui::Ui, feature: &str, reason: &str) {
    Frame::none()
        .fill(STATUS_WARN_BG)
        .rounding(Rounding::same(RAD_CARD))
        .inner_margin(Margin::same(14.0))
        .stroke(Stroke::new(1.0_f32, STATUS_WARN_DOT))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                icon_widget(ui, SciIcon::Warning, 18.0, STATUS_WARN_FG);
                ui.label(
                    RichText::new(format!("{} Unavailable (Scientific Guardrail)", feature))
                        .size(13.5)
                        .strong()
                        .color(STATUS_WARN_FG),
                );
            });
            if !reason.is_empty() {
                ui.add_space(4.0);
                ui.label(RichText::new(reason).size(12.5).color(TEXT_PRIMARY));
            }
        });
}

/// Reusable Error State with expandable technical details & Retry button (PART 36).
pub fn error_banner(ui: &mut egui::Ui, summary: &str, details: &str) -> bool {
    let mut retry = false;
    Frame::none()
        .fill(STATUS_ERR_BG)
        .rounding(Rounding::same(10.0))
        .inner_margin(Margin::same(12.0))
        .stroke(Stroke::new(1.0_f32, STATUS_ERR_DOT))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                icon_widget(ui, SciIcon::Warning, 17.0, STATUS_ERR_FG);
                ui.label(
                    RichText::new(summary)
                        .size(13.0)
                        .strong()
                        .color(STATUS_ERR_FG),
                );
                if ui.button("Retry / Reconnect").clicked() {
                    retry = true;
                }
            });
            if !details.is_empty() {
                egui::CollapsingHeader::new(
                    RichText::new("Technical Details")
                        .size(11.5)
                        .color(STATUS_ERR_FG),
                )
                .show(ui, |ui| {
                    ui.monospace(details);
                });
            }
        });
    retry
}

/// Display-only min-max envelope decimation for dense waveforms (PART 20).
/// Preserves exact extrema spikes visually while keeping egui_plot 60 FPS; never alters Python inputs.
pub fn xy_points_decimated(xs: &[f64], ys: &[f64], max_points: usize) -> Vec<[f64; 2]> {
    let raw: Vec<[f64; 2]> = xs
        .iter()
        .zip(ys.iter())
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(&x, &y)| [x, y])
        .collect();
    if raw.len() <= max_points || max_points < 64 {
        return raw;
    }
    let buckets = max_points / 2;
    let step = raw.len() as f64 / buckets as f64;
    let mut out = Vec::with_capacity(max_points + 2);
    for b in 0..buckets {
        let s = (b as f64 * step) as usize;
        let e = (((b + 1) as f64 * step) as usize).min(raw.len());
        if s >= e {
            continue;
        }
        let slice = &raw[s..e];
        let mut min_i = 0usize;
        let mut max_i = 0usize;
        for (i, pt) in slice.iter().enumerate() {
            if pt[1] < slice[min_i][1] {
                min_i = i;
            }
            if pt[1] > slice[max_i][1] {
                max_i = i;
            }
        }
        if min_i <= max_i {
            out.push(slice[min_i]);
            if max_i != min_i {
                out.push(slice[max_i]);
            }
        } else {
            out.push(slice[max_i]);
            out.push(slice[min_i]);
        }
    }
    out
}
