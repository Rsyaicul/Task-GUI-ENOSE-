use egui::RichText;
use egui_plot::{Legend, Line, Plot, PlotPoints, VLine};
use serde_json::{json, Value};

use crate::backend_bridge::{BackendBridge, ConnectionState};
use crate::components::{
    inspector_card, metric_row, page_header, pastel_summary_card, primary_gradient_button,
    white_card, MetricTone,
};
use crate::icons::SciIcon;
use crate::models::{DatasetSummary, Page, RecordingInfo};
use crate::theme::{
    series_color, DEEP_TEAL, ELECTRIC_BLUE, PASTEL_BLUE_BG, PASTEL_BLUE_BORDER, PASTEL_LAVENDER_BG,
    PASTEL_LAVENDER_BORDER, PASTEL_MINT_BG, PASTEL_MINT_BORDER, SCI_PURPLE, SIGNAL_ORANGE,
    STATUS_WARN_FG, TEXT_MUTED, TEXT_SECONDARY,
};
use crate::views::{empty_state_panel, f64_vec, xy_points};

pub fn draw_overview(
    ui: &mut egui::Ui,
    summary: &Option<DatasetSummary>,
    audit_extra: &Value,
    bridge: &mut BackendBridge,
    _nav_target: &mut Option<Page>,
) {
    let st_txt = match &bridge.state {
        ConnectionState::Connecting => "Starting Python worker and loading audit...",
        _ => "Fetching Calibration dataset audit from Python...",
    };
    white_card(
        ui,
        SciIcon::Database,
        ELECTRIC_BLUE,
        "Calibration Reference Dataset (V1) Detailed Audit",
        Some("419 TXT recordings across Batch 1 & Batch 2"),
        |ui| {
            if ui.small_button("Refresh Audit").clicked() {
                bridge.send("get_dataset_summary", json!({ "force_refresh": false }));
            }
        },
        |ui| {
            if let Some(s) = summary {
                egui::Grid::new("cal_telemetry_grid")
                    .striped(true)
                    .spacing([18.0, 5.0])
                    .show(ui, |ui| {
                        ui.strong("Recordings (Total / Valid / Excluded)");
                        ui.monospace(format!(
                            "{} / {} / {}",
                            s.total_files, s.valid_for_modeling, s.excluded_from_modeling
                        ));
                        ui.strong("Batches & Chemicals");
                        ui.label(format!(
                            "{} batches, {} chemicals",
                            s.n_batches, s.n_chemicals
                        ));
                        ui.end_row();

                        ui.strong("Sensor Channels");
                        ui.label(format!(
                            "{} total ({} gas + {} env)",
                            s.n_numeric_columns, s.n_gas_channels, s.n_env_channels
                        ));
                        ui.strong("Verified Sampling");
                        ui.label(format!(
                            "{:.1} Hz (dt = {:.1} s)",
                            s.nominal_fs_hz, s.sampling_dt_median_s
                        ));
                        ui.end_row();

                        ui.strong("Length Range");
                        ui.label(format!(
                            "{}..{} samples (median {:.0}, total {})",
                            s.length_min, s.length_max, s.length_median, s.total_samples
                        ));
                        ui.strong("Duplicate SHA-256 Groups");
                        ui.label(format!("{} groups", s.n_duplicate_groups));
                        ui.end_row();
                    });

                if let Some(arr) = audit_extra
                    .get("invalid_recordings")
                    .and_then(|v| v.as_array())
                {
                    if !arr.is_empty() {
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(format!(
                                "Flagged / Saturation Recordings ({}):",
                                arr.len()
                            ))
                            .color(STATUS_WARN_FG)
                            .strong(),
                        );
                        for item in arr.iter().take(5) {
                            ui.label(
                                RichText::new(format!(
                                    "  - {} [{}]: {}",
                                    item["recording_id"].as_str().unwrap_or(""),
                                    item["action"].as_str().unwrap_or(""),
                                    item["reason"].as_str().unwrap_or("")
                                ))
                                .size(11.5),
                            );
                        }
                    }
                }
            } else {
                ui.label(RichText::new(st_txt).color(TEXT_MUTED));
            }
        },
    );
}

pub struct ExplorerState {
    pub rec_search: String,
    pub batch_filter: i32,
    pub chem_filter: String,
    pub conc_filter: i32,
    pub selected_rec: String,
    pub selected_channels: Vec<String>,
    pub baseline_method: String,
    pub stacked_plots: bool,
    pub show_raw_table: bool,
    pub raw_data: Value,
    pub prep_data: Value,
}

impl Default for ExplorerState {
    fn default() -> Self {
        Self {
            rec_search: String::new(),
            batch_filter: 0,
            chem_filter: "All".into(),
            conc_filter: 0,
            selected_rec: "20211210-anqi-100ppm-1".into(),
            selected_channels: vec!["G01".into(), "G06".into(), "G21".into()],
            baseline_method: "none".into(),
            stacked_plots: false,
            show_raw_table: false,
            raw_data: Value::Null,
            prep_data: Value::Null,
        }
    }
}

pub fn send_cal_explorer_load(st: &ExplorerState, bridge: &mut BackendBridge) {
    bridge.send(
        "get_raw_signal",
        json!({ "recording_id": st.selected_rec, "channels": st.selected_channels }),
    );
    if let Some(ch0) = st.selected_channels.first() {
        bridge.send(
            "get_preprocessed_signal",
            json!({
                "recording_id": st.selected_rec,
                "channel": ch0,
                "baseline_method": st.baseline_method
            }),
        );
    }
}

pub fn draw_explorer(
    ui: &mut egui::Ui,
    st: &mut ExplorerState,
    recordings: &[RecordingInfo],
    bridge: &mut BackendBridge,
) {
    page_header(
        ui,
        SciIcon::Database,
        "Scientific Dataset Explorer",
        "Searchable multi-batch E-Nose browser with phase markers, multichannel overlay, and raw table",
        Some("07 Calibration Chemicals"),
    );

    if let Some(rec) = recordings
        .iter()
        .find(|r| r.recording_id == st.selected_rec)
    {
        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::Database,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "RECORDING & BATCH",
                &format!("Batch {} | {} ppm", rec.batch, rec.concentration),
                &format!("{} ({})", rec.chemical, rec.chemical_key),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::Layers,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "OVERLAY CHANNELS",
                &st.selected_channels.join(", "),
                &format!("{} samples (1.0 Hz)", rec.n_samples),
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::DataShield,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "QUALITY AUDIT",
                if rec.valid_for_modeling {
                    "Valid Recording"
                } else {
                    "Excluded / Flagged"
                },
                &format!(
                    "Spikes: {} | Sat rows: {}",
                    rec.n_spikes_total, rec.n_sat_rows
                ),
            );
        });
        ui.add_space(10.0);
    }

    if st.raw_data.is_object() {
        let time_s = f64_vec(&st.raw_data["time_s"]);
        let stacked = st.stacked_plots;
        let show_tbl = st.show_raw_table;
        white_card(
            ui,
            SciIcon::Activity,
            ELECTRIC_BLUE,
            &format!("Multichannel Sensor Response: {}", st.selected_rec),
            Some("Vertical lines mark Baseline, Exposure, and Recovery transitions"),
            |ui| {
                ui.checkbox(&mut st.show_raw_table, "Raw Table");
                ui.checkbox(&mut st.stacked_plots, "Stacked");
            },
            |ui| {
                if let Some(series) = st.raw_data["series"].as_object() {
                    if stacked && series.len() > 1 {
                        let link_id = egui::Id::new("cal_exp_stk");
                        for (i, (ch, vals)) in series.iter().enumerate() {
                            let ys = f64_vec(vals);
                            Plot::new(("cal_stk", ch))
                                .height(125.0)
                                .y_axis_min_width(56.0)
                                .link_axis(link_id, true, false)
                                .legend(Legend::default())
                                .x_axis_label("Time (s)")
                                .y_axis_label(ch)
                                .show(ui, |plot_ui| {
                                    plot_ui.line(
                                        Line::new(PlotPoints::from(xy_points(&time_s, &ys)))
                                            .name(ch)
                                            .color(series_color(i))
                                            .width(1.7_f32),
                                    );
                                });
                        }
                    } else {
                        Plot::new("explorer_plot")
                            .height(340.0)
                            .y_axis_min_width(56.0)
                            .legend(Legend::default())
                            .x_axis_label("Time (s)")
                            .y_axis_label("Sensor Output (raw units)")
                            .show(ui, |plot_ui| {
                                if let Some(base) = st.raw_data["segments"]["baseline"].as_array() {
                                    if let (Some(b0), Some(b1)) = (
                                        base.first().and_then(|x| x.as_f64()),
                                        base.get(1).and_then(|x| x.as_f64()),
                                    ) {
                                        plot_ui.vline(
                                            VLine::new(b0)
                                                .color(TEXT_MUTED)
                                                .name("Baseline Start"),
                                        );
                                        plot_ui.vline(
                                            VLine::new(b1)
                                                .color(DEEP_TEAL)
                                                .name("Exposure Start"),
                                        );
                                    }
                                }
                                if let Some(exp) = st.raw_data["segments"]["exposure"].as_array() {
                                    if let Some(e1) = exp.get(1).and_then(|x| x.as_f64()) {
                                        plot_ui.vline(
                                            VLine::new(e1)
                                                .color(SIGNAL_ORANGE)
                                                .name("Recovery Start"),
                                        );
                                    }
                                }
                                for (i, (ch, vals)) in series.iter().enumerate() {
                                    let ys = f64_vec(vals);
                                    plot_ui.line(
                                        Line::new(PlotPoints::from(xy_points(&time_s, &ys)))
                                            .name(ch)
                                            .color(series_color(i))
                                            .width(1.7_f32),
                                    );
                                }
                            });
                    }

                    if show_tbl {
                        ui.add_space(10.0);
                        let ch_keys: Vec<String> = series.keys().cloned().collect();
                        let ch_vecs: Vec<Vec<f64>> =
                            ch_keys.iter().map(|k| f64_vec(&series[k])).collect();
                        egui::ScrollArea::vertical().max_height(190.0).show(ui, |ui| {
                            egui::Grid::new("cal_raw_tbl")
                                .striped(true)
                                .spacing([14.0, 3.0])
                                .show(ui, |ui| {
                                    ui.strong("Idx");
                                    ui.strong("Time (s)");
                                    for k in &ch_keys {
                                        ui.strong(k);
                                    }
                                    ui.end_row();
                                    for (r, &t_val) in time_s.iter().enumerate().take(40) {
                                        ui.monospace(format!("{}", r));
                                        ui.monospace(format!("{:.1}", t_val));
                                        for cv in &ch_vecs {
                                            ui.monospace(format!(
                                                "{:.4}",
                                                cv.get(r).copied().unwrap_or(0.0)
                                            ));
                                        }
                                        ui.end_row();
                                    }
                                });
                        });
                    }
                }
            },
        );
    } else if empty_state_panel(
        ui,
        "Select Recording and Channels to Inspect",
        "Use the Right Inspector to filter by batch/chemical/concentration and load multichannel waveforms.",
        "Load Waveform",
    ) {
        send_cal_explorer_load(st, bridge);
    }
}

pub fn draw_cal_explorer_inspector(
    ui: &mut egui::Ui,
    st: &mut ExplorerState,
    recordings: &[RecordingInfo],
    bridge: &mut BackendBridge,
) {
    let mut chems: Vec<String> = recordings.iter().map(|r| r.chemical.clone()).collect();
    chems.sort();
    chems.dedup();

    let mut trigger = false;
    inspector_card(ui, SciIcon::Database, "EXPLORER FILTERS", |ui| {
        ui.label(
            RichText::new("Search Recording ID")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        ui.text_edit_singleline(&mut st.rec_search);

        ui.add_space(4.0);
        ui.label(RichText::new("Batch").size(12.0).color(TEXT_SECONDARY));
        egui::ComboBox::from_id_salt("insp_exp_b")
            .width(ui.available_width())
            .selected_text(if st.batch_filter == 0 {
                "All Batches".into()
            } else {
                format!("Batch {}", st.batch_filter)
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut st.batch_filter, 0, "All Batches");
                ui.selectable_value(&mut st.batch_filter, 1, "Batch 1 (Dec 2021)");
                ui.selectable_value(&mut st.batch_filter, 2, "Batch 2 (Apr 2022)");
            });

        ui.label(RichText::new("Chemical").size(12.0).color(TEXT_SECONDARY));
        egui::ComboBox::from_id_salt("insp_exp_c")
            .width(ui.available_width())
            .selected_text(&st.chem_filter)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut st.chem_filter, "All".into(), "All");
                for c in &chems {
                    ui.selectable_value(&mut st.chem_filter, c.clone(), c);
                }
            });

        ui.label(
            RichText::new("Concentration")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_exp_conc")
            .width(ui.available_width())
            .selected_text(if st.conc_filter == 0 {
                "All".into()
            } else {
                format!("{} ppm", st.conc_filter)
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut st.conc_filter, 0, "All");
                for c in [30, 50, 100] {
                    ui.selectable_value(&mut st.conc_filter, c, format!("{} ppm", c));
                }
            });

        let q = st.rec_search.to_lowercase();
        let filtered: Vec<&RecordingInfo> = recordings
            .iter()
            .filter(|r| {
                (st.batch_filter == 0 || r.batch == st.batch_filter)
                    && (st.chem_filter == "All" || r.chemical == st.chem_filter)
                    && (st.conc_filter == 0 || r.concentration == st.conc_filter)
                    && (q.is_empty() || r.recording_id.to_lowercase().contains(&q))
            })
            .collect();

        ui.add_space(4.0);
        ui.label(
            RichText::new(format!("Recording ({} matches)", filtered.len()))
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        let prev = st.selected_rec.clone();
        egui::ComboBox::from_id_salt("insp_exp_rec")
            .width(ui.available_width())
            .selected_text(&st.selected_rec)
            .show_ui(ui, |ui| {
                for r in filtered.iter().take(150) {
                    ui.selectable_value(
                        &mut st.selected_rec,
                        r.recording_id.clone(),
                        &r.recording_id,
                    );
                }
            });
        if st.selected_rec != prev {
            trigger = true;
        }

        ui.add_space(6.0);
        ui.label(
            RichText::new("Overlay Channels")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        ui.horizontal_wrapped(|ui| {
            for g in ["G01", "G02", "G06", "G12", "G21", "G31", "E01", "E04"] {
                let mut active = st.selected_channels.iter().any(|x| x == g);
                if ui.checkbox(&mut active, g).changed() {
                    if active && !st.selected_channels.iter().any(|x| x == g) {
                        st.selected_channels.push(g.into());
                    } else if !active && st.selected_channels.len() > 1 {
                        st.selected_channels.retain(|x| x != g);
                    }
                    trigger = true;
                }
            }
        });

        ui.add_space(8.0);
        if primary_gradient_button(ui, SciIcon::Play, "Load Signal", true).clicked() || trigger {
            send_cal_explorer_load(st, bridge);
        }
    });

    if let Some(rec) = recordings
        .iter()
        .find(|r| r.recording_id == st.selected_rec)
    {
        ui.add_space(10.0);
        inspector_card(ui, SciIcon::Info, "RECORDING METADATA", |ui| {
            metric_row(
                ui,
                "Batch",
                &format!("Batch {}", rec.batch),
                "",
                "Acquisition session batch",
                MetricTone::Neutral,
            );
            metric_row(
                ui,
                "Chemical",
                &rec.chemical,
                "",
                "Target gas analyte",
                MetricTone::Neutral,
            );
            metric_row(
                ui,
                "Concentration",
                &format!("{}", rec.concentration),
                "ppm",
                "Documented concentration",
                MetricTone::Neutral,
            );
            metric_row(
                ui,
                "Samples",
                &format!("{}", rec.n_samples),
                "pts",
                "Total rows at 1.0 Hz",
                MetricTone::Neutral,
            );
            metric_row(
                ui,
                "Modeling Status",
                if rec.valid_for_modeling {
                    "VALID"
                } else {
                    "EXCLUDED"
                },
                "",
                &rec.exclusion_reason,
                if rec.valid_for_modeling {
                    MetricTone::Good
                } else {
                    MetricTone::Invalid
                },
            );
        });
    }
}
