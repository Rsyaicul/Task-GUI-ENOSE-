use egui::RichText;
use egui_plot::{Bar, BarChart, Legend, Plot};
use serde_json::{json, Value};

use crate::backend_bridge::BackendBridge;
use crate::components::{
    inspector_card, metric_row, page_header, pastel_summary_card, pill_badge,
    primary_gradient_button, secondary_outline_button, white_card, CleaningConfig, MetricTone,
};
use crate::icons::SciIcon;
use crate::models::dataset_catalog_number;
use crate::theme::{
    DEEP_TEAL, ELECTRIC_BLUE, PASTEL_BLUE_BG, PASTEL_BLUE_BORDER, PASTEL_LAVENDER_BG,
    PASTEL_LAVENDER_BORDER, PASTEL_MINT_BG, PASTEL_MINT_BORDER, SCI_PURPLE, STATUS_OK_BG,
    STATUS_OK_FG, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, TRACE_SPECTRUM,
};
use crate::views::{empty_state_panel, ActiveDatasetContext};

pub struct ClassificationState {
    pub model: String,
    pub k: i32,
    pub compensation_method: String,
    pub data: Value,
}

impl Default for ClassificationState {
    fn default() -> Self {
        Self {
            model: "lda".into(),
            k: 5,
            compensation_method: "ratio".into(),
            data: Value::Null,
        }
    }
}

pub fn draw_classification(
    ui: &mut egui::Ui,
    st: &mut ClassificationState,
    bridge: &mut BackendBridge,
) {
    page_header(
        ui,
        SciIcon::Network,
        "Cross-Batch Classification & Confusion Matrix",
        "Held-out Batch 2 chemical recognition comparing uncompensated vs low/high-silhouette calibration",
        Some("07 Calibration Chemicals"),
    );

    if let Some(exps) = st.data["experiments"].as_array() {
        let sc = &st.data["split_counts"];
        let best_acc = exps
            .iter()
            .filter_map(|e| e["accuracy"].as_f64())
            .fold(0.0_f64, f64::max)
            * 100.0;

        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::Network,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "CLASSIFIER & PROTOCOL",
                &st.data["model"].as_str().unwrap_or("").to_uppercase(),
                &format!(
                    "B1={} | Cal B2={} | Eval B2={}",
                    sc["source_b1"].as_u64().unwrap_or(0),
                    sc["target_cal_b2"].as_u64().unwrap_or(0),
                    sc["target_eval_b2"].as_u64().unwrap_or(0)
                ),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::ShieldCheck,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "REFERENCE CANDIDATES",
                &format!(
                    "Low: {} | High: {}",
                    st.data["low_silhouette_ref"]["chemical"]
                        .as_str()
                        .unwrap_or(""),
                    st.data["high_silhouette_ref"]["chemical"]
                        .as_str()
                        .unwrap_or("")
                ),
                &format!("Alignment: {}", st.compensation_method),
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::BarChart,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "BEST PROTOCOL ACCURACY",
                &format!("{:.1}%", best_acc),
                "Evaluated strictly on held-out observations",
            );
        });
        ui.add_space(10.0);

        let bars_acc: Vec<Bar> = exps
            .iter()
            .enumerate()
            .map(|(i, e)| {
                Bar::new(
                    (i + 1) as f64,
                    e["accuracy"].as_f64().unwrap_or(0.0) * 100.0,
                )
            })
            .collect();

        white_card(
            ui,
            SciIcon::BarChart,
            ELECTRIC_BLUE,
            "Protocol Accuracy Comparison (%)",
            None,
            |_| {},
            |ui| {
                Plot::new("clf_bar")
                    .height(190.0)
                    .y_axis_min_width(56.0)
                    .legend(Legend::default())
                    .y_axis_label("Accuracy (%)")
                    .show(ui, |plot_ui| {
                        plot_ui.bar_chart(
                            BarChart::new(bars_acc)
                                .name("Accuracy (%)")
                                .color(TRACE_SPECTRUM)
                                .width(0.6),
                        );
                    });
            },
        );
        ui.add_space(10.0);

        white_card(
            ui,
            SciIcon::Database,
            DEEP_TEAL,
            "Classification Experiment Metrics",
            None,
            |_| {},
            |ui| {
                egui::Grid::new("clf_tbl")
                    .striped(true)
                    .spacing([14.0, 4.0])
                    .show(ui, |ui| {
                        for h in [
                            "Experiment",
                            "N Eval",
                            "Accuracy",
                            "Balanced Acc",
                            "Macro F1",
                            "Non-Ref Acc",
                        ] {
                            ui.strong(h);
                        }
                        ui.end_row();
                        for e in exps {
                            ui.label(e["experiment"].as_str().unwrap_or(""));
                            ui.monospace(format!("{}", e["n_eval"].as_u64().unwrap_or(0)));
                            ui.monospace(format!(
                                "{:.1}%",
                                e["accuracy"].as_f64().unwrap_or(0.0) * 100.0
                            ));
                            ui.monospace(format!(
                                "{:.1}%",
                                e["balanced_accuracy"].as_f64().unwrap_or(0.0) * 100.0
                            ));
                            ui.monospace(format!(
                                "{:.1}%",
                                e["f1_macro"].as_f64().unwrap_or(0.0) * 100.0
                            ));
                            if let Some(nr) = e["non_reference"]["accuracy"].as_f64() {
                                ui.monospace(format!("{:.1}%", nr * 100.0));
                            } else {
                                ui.label("-");
                            }
                            ui.end_row();
                        }
                    });
            },
        );

        if let Some(cm_exp) = exps
            .iter()
            .find(|e| e["experiment"].as_str().unwrap_or("").contains("low_sil"))
        {
            if let Some(cm) = cm_exp["confusion_matrix"].as_array() {
                ui.add_space(10.0);
                white_card(
                    ui,
                    SciIcon::Network,
                    SCI_PURPLE,
                    &format!(
                        "Confusion Matrix: {}",
                        cm_exp["experiment"].as_str().unwrap_or("")
                    ),
                    None,
                    |_| {},
                    |ui| {
                        egui::Grid::new("cm_grid")
                            .spacing([6.0, 3.0])
                            .show(ui, |ui| {
                                for row in cm {
                                    if let Some(cols) = row.as_array() {
                                        for cell in cols {
                                            let v = cell.as_u64().unwrap_or(0);
                                            let c = if v > 0 { DEEP_TEAL } else { TEXT_MUTED };
                                            ui.label(
                                                RichText::new(format!("{:>2}", v))
                                                    .monospace()
                                                    .strong()
                                                    .color(c),
                                            );
                                        }
                                        ui.end_row();
                                    }
                                }
                            });
                    },
                );
            }
        }
    } else if empty_state_panel(
        ui,
        "Run Cross-Batch Classification Suite",
        "Configure LDA or k-NN and drift alignment mode in the Right Inspector.",
        "Run Classification Suite",
    ) {
        bridge.send(
            "run_classification",
            json!({
                "model": st.model,
                "k": st.k,
                "compensation_method": st.compensation_method,
            }),
        );
    }
}

pub fn draw_cal_classification_inspector(
    ui: &mut egui::Ui,
    st: &mut ClassificationState,
    bridge: &mut BackendBridge,
) {
    inspector_card(ui, SciIcon::Gear, "CLASSIFICATION PROTOCOL", |ui| {
        ui.label(RichText::new("Classifier").size(12.0).color(TEXT_SECONDARY));
        egui::ComboBox::from_id_salt("insp_clf_m")
            .width(ui.available_width())
            .selected_text(&st.model)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut st.model, "lda".into(), "LDA");
                ui.selectable_value(&mut st.model, "knn".into(), "k-NN");
            });
        if st.model == "knn" {
            ui.add(egui::Slider::new(&mut st.k, 1..=15).text("k"));
        }
        ui.label(
            RichText::new("Compensation Method")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_clf_c")
            .width(ui.available_width())
            .selected_text(&st.compensation_method)
            .show_ui(ui, |ui| {
                for m in ["ratio", "additive", "affine"] {
                    ui.selectable_value(&mut st.compensation_method, m.into(), m);
                }
            });
        ui.add_space(8.0);
        if primary_gradient_button(ui, SciIcon::Play, "Run Classification Suite", true).clicked() {
            bridge.send(
                "run_classification",
                json!({
                    "model": st.model,
                    "k": st.k,
                    "compensation_method": st.compensation_method,
                }),
            );
        }
    });
}

/// Unified Publication-Grade Export Center across all 8 datasets (PART 33).
pub fn draw_export_center(
    ui: &mut egui::Ui,
    ctx: &ActiveDatasetContext,
    clean_cfg: &CleaningConfig,
    filter_method: &str,
    last_export_path: &str,
    bridge: &mut BackendBridge,
) {
    let badge = format!(
        "{} {}",
        dataset_catalog_number(&ctx.dataset_id),
        ctx.short_name
    );
    page_header(
        ui,
        SciIcon::Download,
        "Scientific Export & Publication Center",
        "Export white-background 300 DPI figures, SVG vectors, raw/processed/residual CSVs, and JSON summaries",
        Some(&badge),
    );

    let (spec_ok, _) = ctx.cap("fft_hz");
    let (idx_ok, _) = ctx.cap("fft_index_domain");
    let (v_ok, _) = ctx.cap("fft_voltage_domain");
    let any_spec = spec_ok || idx_ok || v_ok;

    ui.columns(3, |cols| {
        pastel_summary_card(
            &mut cols[0],
            SciIcon::Database,
            ELECTRIC_BLUE,
            PASTEL_BLUE_BG,
            PASTEL_BLUE_BORDER,
            "SELECTED SOURCE",
            &ctx.short_name,
            &format!(
                "Rec: {} | Ch: {}",
                ctx.active_recording_id, ctx.selected_channel
            ),
        );
        pastel_summary_card(
            &mut cols[1],
            SciIcon::FilterFunnel,
            DEEP_TEAL,
            PASTEL_MINT_BG,
            PASTEL_MINT_BORDER,
            "CLEAN + FILTER PIPELINE",
            &format!("{} -> {}", clean_cfg.despike_method, filter_method),
            &format!("Axis: {} ({})", ctx.axis_type, ctx.axis_unit),
        );
        pastel_summary_card(
            &mut cols[2],
            SciIcon::Download,
            SCI_PURPLE,
            PASTEL_LAVENDER_BG,
            PASTEL_LAVENDER_BORDER,
            "FIGURE STANDARD",
            "300 DPI White-Bg",
            "Publication PNG + Vector SVG + Verified File Check",
        );
    });
    ui.add_space(10.0);

    ui.columns(2, |cols| {
        white_card(
            &mut cols[0],
            SciIcon::Spectrum,
            ELECTRIC_BLUE,
            "Publication Figures",
            Some("White-background 300 DPI PNG & Vector SVG"),
            |_| {},
            |ui| {
                ui.add_enabled_ui(!ctx.is_blocked(), |ui| {
                    if primary_gradient_button(
                        ui,
                        SciIcon::Download,
                        "Filtered Plot PNG (300 DPI)",
                        true,
                    )
                    .clicked()
                    {
                        ctx.send(
                            bridge,
                            "export_results_v2",
                            json!({
                                "dataset_id": ctx.dataset_id,
                                "recording_id": ctx.active_recording_id,
                                "channel": ctx.selected_channel,
                                "invalid_policy": clean_cfg.invalid_policy,
                                "despike_method": clean_cfg.despike_method,
                                "despike_window": clean_cfg.despike_window,
                                "despike_k": clean_cfg.despike_k,
                                "despike_min_frac": clean_cfg.despike_min_frac,
                                "linear_detrend": clean_cfg.linear_detrend,
                                "baseline_method": clean_cfg.baseline_method,
                                "kind": "figure_filtered",
                                "method": filter_method,
                                "format": "png"
                            }),
                        );
                    }
                    ui.add_space(6.0);
                    if secondary_outline_button(
                        ui,
                        SciIcon::Download,
                        "Filtered Plot Vector SVG",
                        true,
                    )
                    .clicked()
                    {
                        ctx.send(
                            bridge,
                            "export_results_v2",
                            json!({
                                "dataset_id": ctx.dataset_id,
                                "recording_id": ctx.active_recording_id,
                                "channel": ctx.selected_channel,
                                "invalid_policy": clean_cfg.invalid_policy,
                                "despike_method": clean_cfg.despike_method,
                                "despike_window": clean_cfg.despike_window,
                                "despike_k": clean_cfg.despike_k,
                                "despike_min_frac": clean_cfg.despike_min_frac,
                                "linear_detrend": clean_cfg.linear_detrend,
                                "baseline_method": clean_cfg.baseline_method,
                                "kind": "figure_filtered",
                                "method": filter_method,
                                "format": "svg"
                            }),
                        );
                    }
                    ui.add_space(6.0);
                    ui.add_enabled_ui(any_spec, |ui| {
                        if secondary_outline_button(
                            ui,
                            SciIcon::Spectrum,
                            "Spectrum Plot PNG (300 DPI)",
                            true,
                        )
                        .clicked()
                        {
                            ctx.send(
                                bridge,
                                "export_results_v2",
                                json!({
                                    "dataset_id": ctx.dataset_id,
                                    "recording_id": ctx.active_recording_id,
                                    "channel": ctx.selected_channel,
                                    "kind": "figure_spectrum",
                                    "format": "png"
                                }),
                            );
                        }
                    });
                });
            },
        );

        white_card(
            &mut cols[1],
            SciIcon::Database,
            DEEP_TEAL,
            "Data Tables & JSON Reports",
            Some("Verified on disk before reporting status"),
            |_| {},
            |ui| {
                ui.add_enabled_ui(!ctx.is_blocked(), |ui| {
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Raw CSV").clicked() {
                            ctx.send(
                                bridge,
                                "export_results_v2",
                                json!({
                                    "dataset_id": ctx.dataset_id,
                                    "recording_id": ctx.active_recording_id,
                                    "channel": ctx.selected_channel,
                                    "kind": "raw_csv"
                                }),
                            );
                        }
                        if ui.button("Processed CSV").clicked() {
                            ctx.send(
                                bridge,
                                "export_results_v2",
                                json!({
                                    "dataset_id": ctx.dataset_id,
                                    "recording_id": ctx.active_recording_id,
                                    "channel": ctx.selected_channel,
                                    "invalid_policy": clean_cfg.invalid_policy,
                                    "despike_method": clean_cfg.despike_method,
                                    "despike_window": clean_cfg.despike_window,
                                    "despike_k": clean_cfg.despike_k,
                                    "despike_min_frac": clean_cfg.despike_min_frac,
                                    "linear_detrend": clean_cfg.linear_detrend,
                                    "baseline_method": clean_cfg.baseline_method,
                                    "method": filter_method,
                                    "kind": "filtered_csv"
                                }),
                            );
                        }
                        if ui.button("Residual CSV").clicked() {
                            ctx.send(
                                bridge,
                                "export_results_v2",
                                json!({
                                    "dataset_id": ctx.dataset_id,
                                    "recording_id": ctx.active_recording_id,
                                    "channel": ctx.selected_channel,
                                    "invalid_policy": clean_cfg.invalid_policy,
                                    "despike_method": clean_cfg.despike_method,
                                    "despike_window": clean_cfg.despike_window,
                                    "despike_k": clean_cfg.despike_k,
                                    "despike_min_frac": clean_cfg.despike_min_frac,
                                    "linear_detrend": clean_cfg.linear_detrend,
                                    "baseline_method": clean_cfg.baseline_method,
                                    "method": filter_method,
                                    "kind": "residual_csv"
                                }),
                            );
                        }
                        if ui.button("Feature Matrix CSV").clicked() {
                            ctx.send(
                                bridge,
                                "export_results_v2",
                                json!({
                                    "dataset_id": ctx.dataset_id,
                                    "channel": ctx.selected_channel,
                                    "kind": "features_csv"
                                }),
                            );
                        }
                        if ui.button("Numerical Metrics JSON").clicked() {
                            ctx.send(
                                bridge,
                                "export_results_v2",
                                json!({
                                    "dataset_id": ctx.dataset_id,
                                    "recording_id": ctx.active_recording_id,
                                    "channel": ctx.selected_channel,
                                    "method": filter_method,
                                    "kind": "numerical_json"
                                }),
                            );
                        }
                        if ui.button("Analysis Summary JSON").clicked() {
                            ctx.send(
                                bridge,
                                "export_results_v2",
                                json!({
                                    "dataset_id": ctx.dataset_id,
                                    "kind": "summary"
                                }),
                            );
                        }
                    });
                    ui.add_space(8.0);
                    if secondary_outline_button(
                        ui,
                        SciIcon::Folder,
                        "Open Results Directory in Explorer",
                        true,
                    )
                    .clicked()
                    {
                        let res_dir = bridge.project_root.join("results");
                        let _ = std::process::Command::new("explorer").arg(res_dir).spawn();
                    }
                });
            },
        );
    });

    if !last_export_path.is_empty() {
        ui.add_space(10.0);
        white_card(
            ui,
            SciIcon::ShieldCheck,
            STATUS_OK_FG,
            "Verified Export Status",
            None,
            |_| {},
            |ui| {
                ui.horizontal_wrapped(|ui| {
                    pill_badge(
                        ui,
                        "CREATED ON DISK",
                        STATUS_OK_FG,
                        STATUS_OK_BG,
                        STATUS_OK_FG,
                    );
                    ui.monospace(last_export_path);
                });
            },
        );
    }

    ui.add_space(10.0);
    white_card(
        ui,
        SciIcon::Info,
        ELECTRIC_BLUE,
        "Academic & Workstation Metadata",
        None,
        |_| {},
        |ui| {
            ui.label(
                RichText::new("E-NOSE SIGNAL LAB V2.1 (Glacier Cobalt & Emerald Edition)")
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.label("Sistem Pengolahan Sinyal (SPS), Departemen Teknik Instrumentasi, Fakultas Vokasi, Institut Teknologi Sepuluh Nopember (ITS).");
            ui.label("Lecturer: Ahmad Radhy, S.Si., M.Si.");
            ui.label("Architecture: 100% Python Computational DSP Engine + Native Rust eframe/egui/egui_plot Desktop Interface.");
        },
    );
}

pub fn draw_export_inspector(
    ui: &mut egui::Ui,
    ctx: &ActiveDatasetContext,
    last_export_path: &str,
    bridge: &mut BackendBridge,
) {
    inspector_card(ui, SciIcon::Download, "EXPORT CONFIGURATION", |ui| {
        metric_row(
            ui,
            "Dataset",
            &ctx.short_name,
            "",
            "Active dataset family",
            MetricTone::Neutral,
        );
        metric_row(
            ui,
            "Recording",
            &ctx.active_recording_id,
            "",
            "Active recording ID",
            MetricTone::Neutral,
        );
        metric_row(
            ui,
            "Channel",
            &ctx.selected_channel,
            "",
            "Active channel",
            MetricTone::Neutral,
        );
        metric_row(
            ui,
            "DPI",
            "300",
            "PNG",
            "Publication-grade white background export",
            MetricTone::Good,
        );
        if !last_export_path.is_empty() {
            ui.add_space(4.0);
            ui.label(
                RichText::new("Last file written:")
                    .size(11.0)
                    .color(TEXT_MUTED),
            );
            ui.label(
                RichText::new(last_export_path)
                    .size(11.0)
                    .color(STATUS_OK_FG),
            );
        }
        ui.add_space(8.0);
        if secondary_outline_button(ui, SciIcon::Folder, "Open Results Folder", true).clicked() {
            let res_dir = bridge.project_root.join("results");
            let _ = std::process::Command::new("explorer").arg(res_dir).spawn();
        }
    });
}
