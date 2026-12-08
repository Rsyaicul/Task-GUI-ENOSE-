use egui::RichText;
use egui_plot::{Bar, BarChart, Legend, MarkerShape, Plot, PlotPoints, Points};
use serde_json::{json, Value};

use crate::backend_bridge::BackendBridge;
use crate::components::{
    education_note, inspector_card, page_header, pastel_summary_card, pill_badge,
    primary_gradient_button, white_card,
};
use crate::icons::SciIcon;
use crate::theme::{
    series_color, DEEP_TEAL, ELECTRIC_BLUE, PASTEL_BLUE_BG, PASTEL_BLUE_BORDER, PASTEL_LAVENDER_BG,
    PASTEL_LAVENDER_BORDER, PASTEL_MINT_BG, PASTEL_MINT_BORDER, SCI_PURPLE, STATUS_OK_BG,
    STATUS_OK_FG, STATUS_WARN_BG, STATUS_WARN_FG, TEXT_SECONDARY, TRACE_FILTERED, TRACE_FREQ_RESP,
};
use crate::views::empty_state_panel;

pub struct PcaState {
    pub mode: String,
    pub feature_set: String,
    pub conc_filter: i32,
    pub reference_chemical: String,
    pub show_legend: bool,
    pub data: Value,
}

impl Default for PcaState {
    fn default() -> Self {
        Self {
            mode: "filtered".into(),
            feature_set: "core".into(),
            conc_filter: 0,
            reference_chemical: "yichun".into(),
            show_legend: false,
            data: Value::Null,
        }
    }
}

pub fn send_cal_pca(st: &PcaState, bridge: &mut BackendBridge) {
    let concs = if st.conc_filter == 0 {
        Value::Null
    } else {
        json!([st.conc_filter])
    };
    bridge.send(
        "run_pca",
        json!({
            "mode": st.mode,
            "feature_set": st.feature_set,
            "concentrations": concs,
            "reference_chemical": st.reference_chemical,
        }),
    );
}

pub fn draw_pca_scatter(plot_ui: &mut egui_plot::PlotUi, points: &[Value]) {
    let mut chems: Vec<String> = points
        .iter()
        .filter_map(|p| p["chemical"].as_str().map(String::from))
        .collect();
    chems.sort();
    chems.dedup();

    for (ci, chem) in chems.iter().enumerate() {
        let col = series_color(ci);
        for (b, shape) in [(1, MarkerShape::Circle), (2, MarkerShape::Up)] {
            let pts: Vec<[f64; 2]> = points
                .iter()
                .filter(|p| {
                    p["chemical"].as_str() == Some(chem.as_str()) && p["batch"].as_i64() == Some(b)
                })
                .filter_map(|p| Some([p["pc1"].as_f64()?, p["pc2"].as_f64()?]))
                .collect();
            if !pts.is_empty() {
                let name = if b == 1 {
                    format!("{} (B1)", chem)
                } else {
                    format!("{} (B2)", chem)
                };
                plot_ui.points(
                    Points::new(PlotPoints::from(pts))
                        .name(name)
                        .color(col)
                        .shape(shape)
                        .radius(4.8_f32),
                );
            }
        }
    }
}

pub fn draw_pca(ui: &mut egui::Ui, st: &mut PcaState, bridge: &mut BackendBridge) {
    page_header(
        ui,
        SciIcon::Scatter,
        "Principal Component Analysis (PCA)",
        "Multivariate chemical & cross-batch scatter workspace (Batch 1 = Circles, Batch 2 = Triangles)",
        Some("07 Calibration Chemicals"),
    );

    if st.data.is_object() {
        let evr = st.data["explained_variance_ratio"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let pc1_pct = evr.first().and_then(|v| v.as_f64()).unwrap_or(0.0) * 100.0;
        let pc2_pct = evr.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) * 100.0;

        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::Database,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "SAMPLES & DIMENSIONS",
                &format!("{} samples", st.data["n_samples"].as_u64().unwrap_or(0)),
                &format!(
                    "{} features | Mode: {}",
                    st.data["n_features"].as_u64().unwrap_or(0),
                    st.mode
                ),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::Scatter,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "PC1 EXPLAINED VARIANCE",
                &format!("{:.1}%", pc1_pct),
                "Dominant orthogonal sensor axis",
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::Trend,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "PC1 + PC2 TOTAL",
                &format!("{:.1}%", pc1_pct + pc2_pct),
                &format!("PC2: {:.1}%", pc2_pct),
            );
        });
        ui.add_space(10.0);

        if let Some(pts) = st.data["points"].as_array() {
            let show_leg = st.show_legend;
            white_card(
                ui,
                SciIcon::Scatter,
                ELECTRIC_BLUE,
                "PCA Score Space (PC1 vs PC2)",
                Some("Circles = Batch 1 (Source), Triangles = Batch 2 (Target). Hover points for exact labels."),
                |ui| {
                    ui.checkbox(&mut st.show_legend, "Show Legend");
                },
                |ui| {
                    let mut p = Plot::new("pca_scatter_plot")
                        .height(300.0)
                        .y_axis_min_width(54.0)
                        .x_axis_label(format!("PC1 ({:.1}%)", pc1_pct))
                        .y_axis_label(format!("PC2 ({:.1}%)", pc2_pct));
                    if show_leg {
                        p = p.legend(Legend::default());
                    }
                    p.show(ui, |plot_ui| draw_pca_scatter(plot_ui, pts));
                },
            );
        }
        ui.add_space(10.0);

        let bars: Vec<Bar> = evr
            .iter()
            .enumerate()
            .map(|(i, v)| Bar::new((i + 1) as f64, v.as_f64().unwrap_or(0.0) * 100.0))
            .collect();
        ui.columns(2, |cols| {
            white_card(
                &mut cols[0],
                SciIcon::BarChart,
                SCI_PURPLE,
                "Scree Variance Profile (%)",
                None,
                |_| {},
                |ui| {
                    Plot::new("pca_scree")
                        .height(175.0)
                        .y_axis_min_width(50.0)
                        .x_axis_label("Principal Component")
                        .y_axis_label("Variance (%)")
                        .show(ui, |plot_ui| {
                            plot_ui.bar_chart(
                                BarChart::new(bars)
                                    .color(TRACE_FREQ_RESP)
                                    .width(0.55)
                                    .name("Variance (%)"),
                            );
                        });
                },
            );

            white_card(
                &mut cols[1],
                SciIcon::Layers,
                DEEP_TEAL,
                "Top Feature Loadings (PC1)",
                None,
                |_| {},
                |ui| {
                    let loads_opt = st.data["top_loadings"]["PC1"]
                        .as_array()
                        .or_else(|| st.data["top_loadings"].as_array());
                    if let Some(loads) = loads_opt {
                        egui::ScrollArea::vertical().max_height(175.0).show(ui, |ui| {
                            egui::Grid::new("pca_load_tbl")
                                .striped(true)
                                .spacing([12.0, 3.0])
                                .show(ui, |ui| {
                                    ui.strong("Feature");
                                    ui.strong("PC1 Loading");
                                    ui.end_row();
                                    for l in loads.iter().take(10) {
                                        ui.label(l["feature"].as_str().unwrap_or(""));
                                        ui.monospace(format!(
                                            "{:+.4}",
                                            l["loading"]
                                                .as_f64()
                                                .or_else(|| l["pc1_loading"].as_f64())
                                                .unwrap_or(0.0)
                                        ));
                                        ui.end_row();
                                    }
                                });
                        });
                    } else {
                        ui.label("Loadings available after Python SVD run.");
                    }
                },
            );
        });
    } else if empty_state_panel(
        ui,
        "Compute Multivariate PCA Projection",
        "Choose preprocessing mode (raw / filtered / compensated) and concentration filter in the Right Inspector.",
        "Compute PCA",
    ) {
        send_cal_pca(st, bridge);
    }
}

pub fn draw_cal_pca_inspector(ui: &mut egui::Ui, st: &mut PcaState, bridge: &mut BackendBridge) {
    let mut trigger = false;
    inspector_card(ui, SciIcon::Gear, "PCA SETTINGS", |ui| {
        ui.label(
            RichText::new("Preprocessing Mode")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_pca_m")
            .width(ui.available_width())
            .selected_text(st.mode.to_uppercase())
            .show_ui(ui, |ui| {
                for m in ["raw", "filtered", "compensated"] {
                    if ui
                        .selectable_value(&mut st.mode, m.into(), m.to_uppercase())
                        .changed()
                    {
                        trigger = true;
                    }
                }
            });
        ui.label(
            RichText::new("Concentration Filter")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_pca_c")
            .width(ui.available_width())
            .selected_text(if st.conc_filter == 0 {
                "All Concentrations".into()
            } else {
                format!("{} ppm", st.conc_filter)
            })
            .show_ui(ui, |ui| {
                if ui
                    .selectable_value(&mut st.conc_filter, 0, "All Concentrations")
                    .changed()
                {
                    trigger = true;
                }
                for c in [30, 50, 100] {
                    if ui
                        .selectable_value(&mut st.conc_filter, c, format!("{} ppm", c))
                        .changed()
                    {
                        trigger = true;
                    }
                }
            });
        ui.add_space(8.0);
        if primary_gradient_button(ui, SciIcon::Play, "Compute PCA", true).clicked() || trigger {
            send_cal_pca(st, bridge);
        }
    });
}

pub struct SilhouetteState {
    pub mode: String,
    pub use_pca2d: bool,
    pub data: Value,
}

impl Default for SilhouetteState {
    fn default() -> Self {
        Self {
            mode: "filtered".into(),
            use_pca2d: false,
            data: Value::Null,
        }
    }
}

pub struct DriftState {
    pub active_subtab: String,
    pub reference_chemical: String,
    pub method: String,
    pub data: Value,
}

impl Default for DriftState {
    fn default() -> Self {
        Self {
            active_subtab: "drift".into(),
            reference_chemical: "yichun".into(),
            method: "ratio".into(),
            data: Value::Null,
        }
    }
}

/// Unified Drift Compensation & Silhouette Calibration Workstation (PART 30).
pub fn draw_drift_and_silhouette(
    ui: &mut egui::Ui,
    drift: &mut DriftState,
    sil: &mut SilhouetteState,
    bridge: &mut BackendBridge,
) {
    page_header(
        ui,
        SciIcon::Trend,
        "Cross-Batch Drift Compensation & Silhouette Selection",
        "Reference chemical ranking via Batch 1 vs Batch 2 Silhouette and held-out calibration alignment",
        Some("07 Calibration Chemicals"),
    );

    ui.horizontal(|ui| {
        if ui
            .selectable_label(
                drift.active_subtab == "drift",
                RichText::new("Drift Compensation Alignment").strong(),
            )
            .clicked()
        {
            drift.active_subtab = "drift".into();
        }
        if ui
            .selectable_label(
                drift.active_subtab == "silhouette",
                RichText::new("Cross-Batch Silhouette Ranking").strong(),
            )
            .clicked()
        {
            drift.active_subtab = "silhouette".into();
            if sil.data.is_null() {
                bridge.send(
                    "run_silhouette",
                    json!({ "mode": sil.mode, "use_pca2d": sil.use_pca2d }),
                );
            }
        }
    });
    ui.add_space(8.0);

    if drift.active_subtab == "silhouette" {
        draw_silhouette(ui, sil, bridge);
    } else {
        draw_drift(ui, drift, bridge);
    }
}

pub fn draw_silhouette(ui: &mut egui::Ui, st: &mut SilhouetteState, bridge: &mut BackendBridge) {
    ui.label(
        RichText::new(
            "Scientific Interpretation: Higher cross-batch silhouette (B1 vs B2) indicates stronger sensor drift between sessions, NOT better chemical separability.",
        )
        .size(12.2)
        .color(STATUS_WARN_FG),
    );
    ui.add_space(6.0);

    if st.data.is_object() {
        let mean_s = st.data["mean_silhouette"].as_f64().unwrap_or(0.0);
        let low = &st.data["lowest_drift_candidate"];
        let high = &st.data["highest_drift_candidate"];

        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::Trend,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "MEAN BATCH SILHOUETTE",
                &format!("{:.4}", mean_s),
                st.data["space"].as_str().unwrap_or(""),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::ShieldCheck,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "LOWEST DRIFT CANDIDATE",
                low["chemical"].as_str().unwrap_or("N/A"),
                &format!(
                    "s = {:.4} (stable reference)",
                    low["silhouette"].as_f64().unwrap_or(0.0)
                ),
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::Warning,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "HIGHEST DRIFT CANDIDATE",
                high["chemical"].as_str().unwrap_or("N/A"),
                &format!(
                    "s = {:.4} (severe shift)",
                    high["silhouette"].as_f64().unwrap_or(0.0)
                ),
            );
        });
        ui.add_space(10.0);

        if let Some(rows) = st.data["per_chemical"].as_array() {
            let bars: Vec<Bar> = rows
                .iter()
                .enumerate()
                .filter_map(|(i, r)| Some(Bar::new((i + 1) as f64, r["silhouette"].as_f64()?)))
                .collect();
            white_card(
                ui,
                SciIcon::BarChart,
                ELECTRIC_BLUE,
                "Per-Chemical Cross-Batch Silhouette (Batch 1 vs Batch 2)",
                None,
                |_| {},
                |ui| {
                    Plot::new("sil_bar")
                        .height(200.0)
                        .y_axis_label("Silhouette (B1 vs B2)")
                        .show(ui, |plot_ui| {
                            plot_ui.bar_chart(
                                BarChart::new(bars)
                                    .color(TRACE_FILTERED)
                                    .width(0.65)
                                    .name("Batch Silhouette"),
                            );
                        });
                },
            );
            ui.add_space(10.0);

            white_card(
                ui,
                SciIcon::Database,
                DEEP_TEAL,
                "Per-Chemical Silhouette Ranking Table",
                None,
                |_| {},
                |ui| {
                    egui::Grid::new("sil_tbl")
                        .striped(true)
                        .spacing([16.0, 4.0])
                        .show(ui, |ui| {
                            for h in [
                                "Chemical",
                                "Key",
                                "Batch 1 N",
                                "Batch 2 N",
                                "Silhouette",
                                "Status",
                            ] {
                                ui.strong(h);
                            }
                            ui.end_row();
                            for r in rows {
                                ui.label(r["chemical"].as_str().unwrap_or(""));
                                ui.label(r["chemical_key"].as_str().unwrap_or(""));
                                ui.monospace(format!("{}", r["n_batch1"].as_u64().unwrap_or(0)));
                                ui.monospace(format!("{}", r["n_batch2"].as_u64().unwrap_or(0)));
                                if let Some(s) = r["silhouette"].as_f64() {
                                    ui.monospace(format!("{:.4}", s));
                                } else {
                                    ui.label("N/A");
                                }
                                ui.label(r["status"].as_str().unwrap_or(""));
                                ui.end_row();
                            }
                        });
                },
            );
        }
    } else if empty_state_panel(
        ui,
        "Compute Cross-Batch Silhouette Ranking",
        "Evaluates Batch 1 vs Batch 2 separation for each chemical in Python.",
        "Compute Silhouette",
    ) {
        bridge.send(
            "run_silhouette",
            json!({ "mode": st.mode, "use_pca2d": st.use_pca2d }),
        );
    }
}

pub fn draw_drift(ui: &mut egui::Ui, st: &mut DriftState, bridge: &mut BackendBridge) {
    if st.data.is_object() {
        let cal = &st.data["calibration_selection"];
        let s_bef = st.data["mean_silhouette_before"].as_f64().unwrap_or(0.0);
        let s_aft = st.data["mean_silhouette_after"].as_f64().unwrap_or(0.0);
        let c_bef = st.data["centroid_distance_before"].as_f64().unwrap_or(0.0);
        let c_aft = st.data["centroid_distance_after"].as_f64().unwrap_or(0.0);

        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::ShieldCheck,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "HELD-OUT PROTOCOL SPLIT",
                &format!(
                    "B1={} | Cal={} | Eval={}",
                    cal["n_source"].as_u64().unwrap_or(0),
                    cal["n_target_cal"].as_u64().unwrap_or(0),
                    cal["n_target_eval"].as_u64().unwrap_or(0)
                ),
                &format!("Ref: {} ({})", st.reference_chemical, st.method),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::Trend,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "BATCH SILHOUETTE SHIFT",
                &format!("{:.4} -> {:.4}", s_bef, s_aft),
                "Lower post-alignment batch silhouette indicates reduced drift",
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::Scatter,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "CENTROID DISTANCE",
                &format!("{:.2} -> {:.2}", c_bef, c_aft),
                "Euclidean shift between Batch 1 and held-out Batch 2",
            );
        });
        ui.add_space(10.0);

        ui.columns(2, |cols| {
            if let Some(pts) = st.data["pca_before_points"].as_array() {
                white_card(
                    &mut cols[0],
                    SciIcon::Scatter,
                    ELECTRIC_BLUE,
                    "Before Drift Compensation",
                    Some("Circles = B1, Triangles = B2 (hover points for analyte)"),
                    |_| {},
                    |ui| {
                        Plot::new("dc_pca_before")
                            .height(245.0)
                            .y_axis_min_width(48.0)
                            .x_axis_label("PC1")
                            .y_axis_label("PC2")
                            .show(ui, |plot_ui| draw_pca_scatter(plot_ui, pts));
                    },
                );
            }
            if let Some(pts) = st.data["pca_after_points"].as_array() {
                white_card(
                    &mut cols[1],
                    SciIcon::Scatter,
                    DEEP_TEAL,
                    "After Drift Compensation",
                    Some("Aligned on reference calibration subset (hover points)"),
                    |_| {},
                    |ui| {
                        Plot::new("dc_pca_after")
                            .height(245.0)
                            .y_axis_min_width(48.0)
                            .x_axis_label("PC1")
                            .y_axis_label("PC2")
                            .show(ui, |plot_ui| draw_pca_scatter(plot_ui, pts));
                    },
                );
            }
        });

        if let Some(frows) = st.data["feature_status"].as_array() {
            ui.add_space(10.0);
            white_card(
                ui,
                SciIcon::Layers,
                SCI_PURPLE,
                "Per-Feature Alignment Coefficients (First 20 Features)",
                None,
                |_| {},
                |ui| {
                    egui::Grid::new("dc_ftbl")
                        .striped(true)
                        .spacing([16.0, 4.0])
                        .show(ui, |ui| {
                            for h in ["Feature", "Status", "Scale Factor", "Additive Offset"] {
                                ui.strong(h);
                            }
                            ui.end_row();
                            for r in frows.iter().take(20) {
                                let status = r["status"].as_str().unwrap_or("");
                                ui.label(r["feature"].as_str().unwrap_or(""));
                                if status == "applied" {
                                    pill_badge(
                                        ui,
                                        "APPLIED",
                                        STATUS_OK_FG,
                                        STATUS_OK_BG,
                                        STATUS_OK_FG,
                                    );
                                } else {
                                    pill_badge(
                                        ui,
                                        status,
                                        STATUS_WARN_FG,
                                        STATUS_WARN_BG,
                                        STATUS_WARN_FG,
                                    );
                                }
                                ui.monospace(format!("{:.4}", r["scale"].as_f64().unwrap_or(1.0)));
                                ui.monospace(format!("{:.4}", r["offset"].as_f64().unwrap_or(0.0)));
                                ui.end_row();
                            }
                        });
                },
            );
        }
    } else if empty_state_panel(
        ui,
        "Run Cross-Batch Drift Compensation",
        "Choose a reference calibration chemical and correction model (ratio / additive / affine) in the Right Inspector.",
        "Run Drift Compensation",
    ) {
        bridge.send(
            "run_drift_compensation",
            json!({ "reference_chemical": st.reference_chemical, "method": st.method }),
        );
    }

    ui.add_space(8.0);
    education_note(
        ui,
        "edu_drift",
        "Reference-Chemical Transfer Calibration",
        "x_comp = (x_target - mu_cal_target) * (sigma_source / sigma_target) + mu_cal_source",
        "Fits channel scaling/offset strictly on the Batch 2 calibration subset of a single reference gas, leaving all evaluation observations strictly held out.",
        "Compensation is specific to multi-batch reference protocols (Dataset 07 Calibration Chemicals).",
    );
}

pub fn draw_drift_inspector(
    ui: &mut egui::Ui,
    drift: &mut DriftState,
    sil: &mut SilhouetteState,
    bridge: &mut BackendBridge,
) {
    inspector_card(ui, SciIcon::Gear, "DRIFT & SILHOUETTE SETTINGS", |ui| {
        ui.label(
            RichText::new("Analysis View")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_dc_tab")
            .width(ui.available_width())
            .selected_text(&drift.active_subtab)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut drift.active_subtab, "drift".into(), "Drift Alignment");
                ui.selectable_value(
                    &mut drift.active_subtab,
                    "silhouette".into(),
                    "Silhouette Ranking",
                );
            });
        ui.add_space(6.0);

        if drift.active_subtab == "silhouette" {
            ui.label(
                RichText::new("Feature Space Mode")
                    .size(12.0)
                    .color(TEXT_SECONDARY),
            );
            egui::ComboBox::from_id_salt("insp_sil_m")
                .width(ui.available_width())
                .selected_text(&sil.mode)
                .show_ui(ui, |ui| {
                    for m in ["raw", "filtered", "compensated"] {
                        ui.selectable_value(&mut sil.mode, m.into(), m);
                    }
                });
            ui.checkbox(&mut sil.use_pca2d, "Evaluate in 2D PCA subspace");
            ui.add_space(8.0);
            if primary_gradient_button(ui, SciIcon::Play, "Compute Silhouette", true).clicked() {
                bridge.send(
                    "run_silhouette",
                    json!({ "mode": sil.mode, "use_pca2d": sil.use_pca2d }),
                );
            }
        } else {
            ui.label(
                RichText::new("Reference Chemical")
                    .size(12.0)
                    .color(TEXT_SECONDARY),
            );
            egui::ComboBox::from_id_salt("insp_dc_ref")
                .width(ui.available_width())
                .selected_text(&drift.reference_chemical)
                .show_ui(ui, |ui| {
                    for (k, name) in [
                        ("yichun", "Ethanol (yichun) - Low Sil"),
                        ("siqingfunan", "Tetrahydrofuran (siqingfunan)"),
                        ("silvyixi", "Tetrachloroethylene - High Sil"),
                        ("bingtong", "Acetone (bingtong)"),
                        ("anqi", "Ammonia (anqi)"),
                        ("jiaquan", "Formaldehyde (jiaquan)"),
                    ] {
                        ui.selectable_value(&mut drift.reference_chemical, k.into(), name);
                    }
                });
            ui.label(
                RichText::new("Alignment Method")
                    .size(12.0)
                    .color(TEXT_SECONDARY),
            );
            egui::ComboBox::from_id_salt("insp_dc_m")
                .width(ui.available_width())
                .selected_text(&drift.method)
                .show_ui(ui, |ui| {
                    for m in ["ratio", "additive", "affine", "none"] {
                        ui.selectable_value(&mut drift.method, m.into(), m);
                    }
                });
            ui.add_space(8.0);
            if primary_gradient_button(ui, SciIcon::Play, "Run Drift Compensation", true).clicked()
            {
                bridge.send(
                    "run_drift_compensation",
                    json!({
                        "reference_chemical": drift.reference_chemical,
                        "method": drift.method
                    }),
                );
            }
        }
    });
}
