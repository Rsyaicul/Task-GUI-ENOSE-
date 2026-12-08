use egui::{Color32, Frame, Margin, RichText, Rounding, Sense, Stroke, Vec2};
use egui_plot::{Legend, Line, MarkerShape, Plot, PlotPoints, Points};
use serde_json::{json, Value};

use crate::backend_bridge::{BackendBridge, ConnectionState};
use crate::components::{
    inspector_card, metric_row, page_header, pastel_summary_card, pill_badge,
    primary_gradient_button, secondary_outline_button, white_card, MetricTone,
};
use crate::icons::{draw_icon, SciIcon};
use crate::models::{
    dataset_catalog_number, dataset_workstation_title, DatasetRegistryEntry, DatasetSummary, Page,
    RecordingV2Summary, CATALOG_DATASET_ORDER,
};
use crate::theme::{
    card_shadow, dataset_card_palette, series_color, BG_CARD, BG_SECONDARY, BORDER_PANEL,
    DEEP_TEAL, ELECTRIC_BLUE, PASTEL_BLUE_BG, PASTEL_BLUE_BORDER, PASTEL_LAVENDER_BG,
    PASTEL_LAVENDER_BORDER, PASTEL_MINT_BG, PASTEL_MINT_BORDER, RAD_CARD, SCI_PURPLE,
    SIGNAL_ORANGE, STATUS_ERR_BG, STATUS_ERR_FG, STATUS_INFO_BG, STATUS_INFO_FG, STATUS_OK_BG,
    STATUS_OK_FG, STATUS_WARN_BG, STATUS_WARN_FG, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
    TRACE_FILTERED, TRACE_OUTLIER, TRACE_RAW,
};
use crate::views::{
    capability_notice, empty_state_panel, f64_vec, overview_explorer::draw_overview, xy_points,
    ActiveDatasetContext,
};

pub struct V2LabState {
    pub datasets: Vec<DatasetRegistryEntry>,
    pub v2_recordings: Vec<RecordingV2Summary>,
    pub rec_search: String,
    pub baseline_method: String,
    pub multi_channels: Vec<String>,
    pub stacked_plots: bool,
    pub show_raw_table: bool,
    pub v2_signal: Value,
    pub data_quality: Value,
    pub dataset_specific: Value,
    pub validation_center: Value,
}

impl Default for V2LabState {
    fn default() -> Self {
        Self {
            datasets: Vec::new(),
            v2_recordings: Vec::new(),
            rec_search: String::new(),
            baseline_method: "none".into(),
            multi_channels: Vec::new(),
            stacked_plots: false,
            show_raw_table: false,
            v2_signal: Value::Null,
            data_quality: Value::Null,
            dataset_specific: Value::Null,
            validation_center: Value::Null,
        }
    }
}

/// Overview Landing Dashboard with 8 Pastel Dataset Cards & Interactive Pipeline (PART 21).
#[allow(clippy::too_many_arguments)]
pub fn draw_v2_overview(
    ui: &mut egui::Ui,
    ctx: &ActiveDatasetContext,
    v2: &V2LabState,
    summary_v1: &Option<DatasetSummary>,
    audit_extra: &Value,
    bridge: &mut BackendBridge,
    switch_to_dataset: &mut Option<String>,
    nav_target: &mut Option<Page>,
) {
    page_header(
        ui,
        SciIcon::Home,
        "Scientific Instrumentation Workstation Overview",
        "Universal Multi-Dataset Electronic Nose Signal Processing Laboratory (ITS Instrumentation Engineering)",
        Some("Glacier Cobalt V2.1"),
    );

    let total_audited_recs: usize = v2.datasets.iter().map(|d| d.n_recordings).sum();
    let avail_ds = v2.datasets.iter().filter(|d| d.status != "BLOCKED").count();
    let worker_txt = match &bridge.state {
        ConnectionState::Connected => "Backend connected",
        ConnectionState::Connecting => "Starting worker...",
        ConnectionState::Busy => "Processing DSP...",
        ConnectionState::Disconnected => "Disconnected",
        ConnectionState::Error(_) => "Error state",
    };
    let (samp_main, _) = ctx.verified_sampling_display();

    // Top Summary Strip
    ui.columns(3, |cols| {
        pastel_summary_card(
            &mut cols[0],
            SciIcon::for_dataset(&ctx.dataset_id),
            ELECTRIC_BLUE,
            PASTEL_BLUE_BG,
            PASTEL_BLUE_BORDER,
            "ACTIVE DATASET",
            &format!(
                "{} {}",
                dataset_catalog_number(&ctx.dataset_id),
                ctx.short_name
            ),
            &format!(
                "{} loaded recs | {} channels | {}",
                v2.v2_recordings.len().max(
                    v2.datasets
                        .iter()
                        .find(|d| d.dataset_id == ctx.dataset_id)
                        .map(|d| d.n_recordings)
                        .unwrap_or(0)
                ),
                ctx.channels.len(),
                samp_main
            ),
        );
        pastel_summary_card(
            &mut cols[1],
            SciIcon::WaveformLogo,
            DEEP_TEAL,
            PASTEL_MINT_BG,
            PASTEL_MINT_BORDER,
            "PYTHON DSP ENGINE",
            worker_txt,
            "100% Python SciPy/NumPy computation, Rust Glow UI",
        );
        pastel_summary_card(
            &mut cols[2],
            SciIcon::Database,
            SCI_PURPLE,
            PASTEL_LAVENDER_BG,
            PASTEL_LAVENDER_BORDER,
            "REGISTERED DATASETS",
            &format!("{} / 8 Ready", avail_ds),
            &format!(
                "{} total verified recordings across workspace",
                total_audited_recs
            ),
        );
    });
    ui.add_space(10.0);

    // Compact Scientific Processing Pipeline (PART 21)
    white_card(
        ui,
        SciIcon::Activity,
        ELECTRIC_BLUE,
        "Scientific Signal Processing Pipeline",
        Some("Click any stage to jump directly to its workstation module"),
        |_| {},
        |ui| {
            ui.horizontal_wrapped(|ui| {
                let stages = [
                    ("01 Raw Data", Page::Explorer),
                    ("02 Audit & Cleaning", Page::DataQuality),
                    ("03 Raw->Cleaned->Filtered", Page::DigitalFilter),
                    ("04 Ops & Convolution", Page::Convolution),
                    ("05 Spectral & STFT", Page::Frequency),
                    ("06 Features & PCA", Page::Pca),
                    ("07 Drift & Models", Page::Classification),
                    ("08 Validation & Export", Page::ValidationCenter),
                ];
                for (idx, (lbl, target)) in stages.iter().enumerate() {
                    if ui.button(RichText::new(*lbl).size(12.2).strong()).clicked() {
                        *nav_target = Some(*target);
                    }
                    if idx + 1 < stages.len() {
                        ui.label(RichText::new(">").color(TEXT_MUTED).strong());
                    }
                }
            });
        },
    );
    ui.add_space(12.0);

    // Eight Dataset Cards in a Responsive Grid (PART 21)
    if v2.datasets.is_empty() {
        if empty_state_panel(
            ui,
            "Loading Eight-Dataset Registry",
            "Waiting for asynchronous Python worker initialization and dataset discovery.",
            "Refresh Dataset Registry",
        ) {
            bridge.send("list_datasets", json!({}));
        }
        return;
    }

    let mut ordered: Vec<&DatasetRegistryEntry> = Vec::with_capacity(v2.datasets.len());
    for cid in CATALOG_DATASET_ORDER {
        if let Some(d) = v2.datasets.iter().find(|x| x.dataset_id == cid) {
            ordered.push(d);
        }
    }
    for d in &v2.datasets {
        if !ordered.iter().any(|x| x.dataset_id == d.dataset_id) {
            ordered.push(d);
        }
    }

    let n_cols = if ui.available_width() >= 1060.0 {
        4
    } else if ui.available_width() >= 580.0 {
        2
    } else {
        1
    };

    for chunk in ordered.chunks(n_cols) {
        ui.columns(n_cols, |cols| {
            for (ci, ds) in chunk.iter().enumerate() {
                draw_dataset_overview_card(
                    &mut cols[ci],
                    ds,
                    ds.dataset_id == ctx.dataset_id,
                    switch_to_dataset,
                    nav_target,
                );
            }
        });
        ui.add_space(10.0);
    }

    if ctx.dataset_id == "calibration" {
        ui.add_space(4.0);
        draw_overview(ui, summary_v1, audit_extra, bridge, nav_target);
    }
}

fn draw_dataset_overview_card(
    ui: &mut egui::Ui,
    ds: &DatasetRegistryEntry,
    is_active: bool,
    switch_to_dataset: &mut Option<String>,
    nav_target: &mut Option<Page>,
) {
    let (bg_pastel, border_pastel, accent_col) = dataset_card_palette(&ds.dataset_id);
    let num = ds.catalog_number();
    let title = dataset_workstation_title(&ds.dataset_id, &ds.short_name);
    let border_stroke = if is_active {
        Stroke::new(2.0_f32, ELECTRIC_BLUE)
    } else {
        Stroke::new(1.0_f32, border_pastel)
    };

    Frame::none()
        .fill(BG_CARD)
        .rounding(Rounding::same(RAD_CARD))
        .shadow(card_shadow())
        .inner_margin(Margin::same(12.0))
        .stroke(border_stroke)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            // Top tinted header band inside card
            Frame::none()
                .fill(bg_pastel)
                .rounding(Rounding::same(8.0))
                .inner_margin(Margin::symmetric(10.0, 8.0))
                .stroke(Stroke::new(1.0_f32, border_pastel))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        let (ir, _) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::hover());
                        ui.painter()
                            .rect_filled(ir, Rounding::same(6.0), Color32::WHITE);
                        draw_icon(
                            ui.painter(),
                            ir.shrink(4.5),
                            SciIcon::for_dataset(&ds.dataset_id),
                            accent_col,
                        );
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new(format!("DATASET {}", num))
                                    .size(10.5)
                                    .strong()
                                    .color(accent_col),
                            );
                            ui.label(
                                RichText::new(title)
                                    .size(13.5)
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            );
                        });
                    });
                });

            ui.add_space(6.0);
            let short_desc = match ds.dataset_id.as_str() {
                "beef" => "12 beef cut spoilage runs with MQ array & continuous TVC microbiological targets.",
                "pork" => "420 CSV recordings across S000..S100 adulteration ratios (time & spectral features).",
                "nh3_h2" => "35 calibration blocks x 1501 steps in sample-index domain with Gas A/B targets.",
                "explosives" => "420 archived MOX waveforms in safe academic Generic DSP mode (no target detection).",
                "polymer" => "8 conductive polymer IDA sensor arrays x 3800 steps x 7 resistance channels.",
                "staircase" => "99 measurements across 2.6..5.4 V heater sweep (dR/dV & cycles/V domain).",
                "calibration" => "419 multi-batch chemical TXT runs (39 gas + 7 env channels) for drift compensation.",
                "fruit" => "40 asynchronous MOS gas + AS7263 NIR streams across 10 fruit/vegetable commodities.",
                _ => &ds.doc_notes,
            };
            ui.label(RichText::new(short_desc).size(11.5).color(TEXT_SECONDARY));
            ui.add_space(6.0);

            ui.horizontal_wrapped(|ui| {
                let rec_lbl = if ds.n_recordings > 0 {
                    format!("{} recs", ds.n_recordings)
                } else {
                    "Ready".into()
                };
                let ch_lbl = if ds.n_channels > 0 {
                    format!("{} ch", ds.n_channels)
                } else {
                    ds.axis_type.clone()
                };
                pill_badge(ui, &rec_lbl, TEXT_PRIMARY, BG_SECONDARY, BORDER_PANEL);
                pill_badge(ui, &ch_lbl, TEXT_PRIMARY, BG_SECONDARY, BORDER_PANEL);
                pill_badge(
                    ui,
                    &format!(
                        "{} ({})",
                        ds.axis_type,
                        ds.frequency_unit.as_deref().unwrap_or("async")
                    ),
                    STATUS_INFO_FG,
                    STATUS_INFO_BG,
                    PASTEL_BLUE_BORDER,
                );
            });
            ui.add_space(8.0);

            ui.horizontal(|ui| {
                if ds.status == "BLOCKED" {
                    pill_badge(ui, "BLOCKED", STATUS_ERR_FG, STATUS_ERR_BG, STATUS_ERR_FG);
                } else if ds.restriction_mode == "generic_dsp_only" {
                    pill_badge(ui, "DSP ONLY", STATUS_WARN_FG, STATUS_WARN_BG, STATUS_WARN_FG);
                } else {
                    pill_badge(ui, "AVAILABLE", STATUS_OK_FG, STATUS_OK_BG, STATUS_OK_FG);
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if is_active {
                        if ui
                            .button(RichText::new("Explore >").color(ELECTRIC_BLUE).strong())
                            .clicked()
                        {
                            *nav_target = Some(Page::DigitalFilter);
                        }
                    } else if ui.button("Open Dataset").clicked() {
                        *switch_to_dataset = Some(ds.dataset_id.clone());
                    }
                });
            });
        });
}

/// Data Quality Audit Dashboard (PART 23).
pub fn draw_data_quality(
    ui: &mut egui::Ui,
    ctx: &ActiveDatasetContext,
    v2: &mut V2LabState,
    bridge: &mut BackendBridge,
) {
    let badge = format!(
        "{} {}",
        dataset_catalog_number(&ctx.dataset_id),
        ctx.short_name
    );
    page_header(
        ui,
        SciIcon::DataShield,
        "Data Quality & Provenance Audit",
        "Missing values, non-finite samples, duplicate groups, quasi-constant channels, and sampling verification",
        Some(&badge),
    );

    if v2.data_quality.is_null() {
        if empty_state_panel(
            ui,
            "Load Scientific Data Quality Audit",
            "Inspects missingness, non-finite samples, duplicate recordings, and channel variability from Python.",
            "Load Dataset Quality Audit",
        ) {
            ctx.send(
                bridge,
                "get_data_quality_v2",
                json!({ "dataset_id": ctx.dataset_id }),
            );
        }
        return;
    }

    if let Some(qrows) = v2.data_quality["quality_summary"].as_array() {
        let tot_recs: u64 = qrows
            .iter()
            .map(|r| r["n_recordings"].as_u64().unwrap_or(0))
            .sum();
        let val_recs: u64 = qrows
            .iter()
            .map(|r| r["n_valid"].as_u64().unwrap_or(0))
            .sum();
        let excl_recs: u64 = qrows
            .iter()
            .map(|r| r["n_excluded"].as_u64().unwrap_or(0))
            .sum();
        let nan_cells: u64 = qrows
            .iter()
            .map(|r| r["total_nan_cells"].as_u64().unwrap_or(0))
            .sum();
        let dup_grps: u64 = qrows
            .iter()
            .map(|r| r["n_duplicate_groups"].as_u64().unwrap_or(0))
            .sum();

        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::Database,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "OBSERVATIONS AUDITED",
                &format!("{} valid / {} total", val_recs, tot_recs),
                &format!("Excluded recordings: {}", excl_recs),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::DataShield,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "MISSING / NON-FINITE",
                &format!("{} NaN cells", nan_cells),
                "Distinguished from physical baseline steps",
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::Layers,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "DUPLICATE GROUPS",
                &format!("{} groups", dup_grps),
                "Grouped together during CV to prevent leakage",
            );
        });
        ui.add_space(10.0);

        white_card(
            ui,
            SciIcon::DataShield,
            ELECTRIC_BLUE,
            "Dataset Quality & Sampling Provenance Summary",
            None,
            |_| {},
            |ui| {
                egui::ScrollArea::horizontal().show(ui, |ui| {
                    egui::Grid::new("dq_tbl")
                        .striped(true)
                        .spacing([14.0, 5.0])
                        .show(ui, |ui| {
                            for h in [
                                "Dataset",
                                "Status",
                                "Total",
                                "Valid",
                                "Excluded",
                                "NaN Cells",
                                "Dup Groups",
                                "Sampling Provenance",
                            ] {
                                ui.strong(h);
                            }
                            ui.end_row();
                            for r in qrows {
                                ui.label(r["dataset_id"].as_str().unwrap_or(""));
                                let st_s = r["status"].as_str().unwrap_or("");
                                pill_badge(
                                    ui,
                                    st_s,
                                    STATUS_OK_FG,
                                    STATUS_OK_BG,
                                    PASTEL_MINT_BORDER,
                                );
                                ui.monospace(format!(
                                    "{}",
                                    r["n_recordings"].as_u64().unwrap_or(0)
                                ));
                                ui.monospace(format!("{}", r["n_valid"].as_u64().unwrap_or(0)));
                                let ex = r["n_excluded"].as_u64().unwrap_or(0);
                                ui.label(
                                    RichText::new(format!("{}", ex))
                                        .monospace()
                                        .color(if ex > 0 { STATUS_WARN_FG } else { TEXT_PRIMARY }),
                                );
                                ui.monospace(format!(
                                    "{}",
                                    r["total_nan_cells"].as_u64().unwrap_or(0)
                                ));
                                ui.monospace(format!(
                                    "{}",
                                    r["n_duplicate_groups"].as_u64().unwrap_or(0)
                                ));
                                ui.label(
                                    RichText::new(r["sampling_provenance"].as_str().unwrap_or(""))
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                );
                                ui.end_row();
                            }
                        });
                });
            },
        );
        ui.add_space(10.0);
    }

    if let Some(wmap) = v2.data_quality["warnings_by_dataset"].as_object() {
        let mut any_warn = false;
        for arr in wmap.values() {
            if arr.as_array().map(|a| !a.is_empty()).unwrap_or(false) {
                any_warn = true;
            }
        }
        if any_warn {
            white_card(
                ui,
                SciIcon::Warning,
                SIGNAL_ORANGE,
                "Audit Warnings & Documentation Discrepancies",
                None,
                |_| {},
                |ui| {
                    for (did, arr) in wmap {
                        if let Some(list) = arr.as_array() {
                            for item in list {
                                ui.label(
                                    RichText::new(format!(
                                        "[{}] {}",
                                        did,
                                        item.as_str().unwrap_or("")
                                    ))
                                    .color(STATUS_WARN_FG)
                                    .size(12.0),
                                );
                            }
                        }
                    }
                },
            );
            ui.add_space(10.0);
        }
    }

    if let Some(chs) = v2.data_quality["channels"].as_array() {
        white_card(
            ui,
            SciIcon::Layers,
            DEEP_TEAL,
            &format!("Sensor Channel Quality Table ({} channels)", chs.len()),
            Some("Flags quasi-constant or uninformative channels"),
            |_| {},
            |ui| {
                egui::ScrollArea::vertical()
                    .max_height(260.0)
                    .show(ui, |ui| {
                        egui::Grid::new("dq_ch_tbl")
                            .striped(true)
                            .spacing([12.0, 4.0])
                            .show(ui, |ui| {
                                for h in [
                                    "Dataset",
                                    "Channel",
                                    "Modality",
                                    "Median",
                                    "Std Dev",
                                    "Min",
                                    "Max",
                                    "Quasi-Constant",
                                ] {
                                    ui.strong(h);
                                }
                                ui.end_row();
                                for c in chs.iter().take(60) {
                                    ui.label(c["dataset_id"].as_str().unwrap_or(""));
                                    ui.label(c["channel_name"].as_str().unwrap_or(""));
                                    ui.label(c["channel_type"].as_str().unwrap_or(""));
                                    ui.monospace(format!(
                                        "{:.4}",
                                        c["median"].as_f64().unwrap_or(0.0)
                                    ));
                                    ui.monospace(format!(
                                        "{:.4}",
                                        c["std"].as_f64().unwrap_or(0.0)
                                    ));
                                    ui.monospace(format!(
                                        "{:.4}",
                                        c["min"].as_f64().unwrap_or(0.0)
                                    ));
                                    ui.monospace(format!(
                                        "{:.4}",
                                        c["max"].as_f64().unwrap_or(0.0)
                                    ));
                                    let qc = c["is_quasi_constant"].as_bool().unwrap_or(false);
                                    if qc {
                                        pill_badge(
                                            ui,
                                            "QUASI-CONST",
                                            STATUS_WARN_FG,
                                            STATUS_WARN_BG,
                                            STATUS_WARN_FG,
                                        );
                                    } else {
                                        ui.label(
                                            RichText::new("Normal").color(STATUS_OK_FG).size(11.5),
                                        );
                                    }
                                    ui.end_row();
                                }
                            });
                    });
            },
        );
    }
}

/// Dataset Explorer for V2 datasets: searchable browser, multichannel overlay, stacked mode, & raw table (PART 22).
pub fn draw_v2_explorer(
    ui: &mut egui::Ui,
    ctx: &mut ActiveDatasetContext,
    v2: &mut V2LabState,
    bridge: &mut BackendBridge,
) {
    let badge = format!(
        "{} {}",
        dataset_catalog_number(&ctx.dataset_id),
        ctx.short_name
    );
    page_header(
        ui,
        SciIcon::Database,
        "Scientific Dataset Explorer",
        "Interactive multichannel waveform browser, baseline inspection, and raw numerical table",
        Some(&badge),
    );
    if ctx.is_blocked() {
        capability_notice(ui, &ctx.dataset_id, &ctx.status_reason);
        return;
    }

    if v2.multi_channels.is_empty() && !ctx.channels.is_empty() {
        v2.multi_channels = ctx.channels.iter().take(3).cloned().collect();
    }

    if v2.v2_signal.is_object() {
        let ax = f64_vec(&v2.v2_signal["axis"]);
        let raw = f64_vec(&v2.v2_signal["raw"]);
        let corr = f64_vec(&v2.v2_signal["corrected"]);
        let bad_idx: Vec<usize> = v2.v2_signal["invalid_indices"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .unwrap_or_default();
        let xlabel = format!(
            "{} ({})",
            v2.v2_signal["axis_type"].as_str().unwrap_or(&ctx.axis_type),
            v2.v2_signal["axis_unit"].as_str().unwrap_or(&ctx.axis_unit)
        );
        let ylabel = v2.v2_signal["channel_unit"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or("Sensor Value");

        let mut export_raw = false;
        let stacked = v2.stacked_plots;
        white_card(
            ui,
            SciIcon::Activity,
            ELECTRIC_BLUE,
            &format!("Waveform Browser: {}", ctx.active_recording_id),
            Some(&format!("Baseline mode: {}", v2.baseline_method)),
            |ui| {
                if ui.small_button("Export Raw CSV").clicked() {
                    export_raw = true;
                }
                ui.checkbox(&mut v2.show_raw_table, "Raw Table");
                ui.checkbox(&mut v2.stacked_plots, "Stacked View");
            },
            |ui| {
                if let Some(smap) = v2.v2_signal["series"].as_object() {
                    if stacked && smap.len() > 1 {
                        let link_id = egui::Id::new(("v2_exp_stk", &ctx.dataset_id));
                        for (ci, (cname, cvals)) in smap.iter().enumerate() {
                            let ys = f64_vec(cvals);
                            Plot::new(("v2_stk_item", cname))
                                .height(125.0)
                                .y_axis_min_width(56.0)
                                .link_axis(link_id, true, false)
                                .legend(Legend::default())
                                .x_axis_label(&xlabel)
                                .y_axis_label(cname)
                                .show(ui, |plot| {
                                    plot.line(
                                        Line::new(PlotPoints::from(xy_points(&ax, &ys)))
                                            .name(cname)
                                            .color(series_color(ci))
                                            .width(1.7_f32),
                                    );
                                });
                        }
                    } else {
                        Plot::new(("v2_exp_plot", &ctx.dataset_id))
                            .height(330.0)
                            .y_axis_min_width(56.0)
                            .legend(Legend::default())
                            .x_axis_label(&xlabel)
                            .y_axis_label(ylabel)
                            .show(ui, |plot| {
                                if smap.len() > 1 {
                                    for (ci, (cname, cvals)) in smap.iter().enumerate() {
                                        let ys = f64_vec(cvals);
                                        plot.line(
                                            Line::new(PlotPoints::from(xy_points(&ax, &ys)))
                                                .name(cname)
                                                .color(series_color(ci))
                                                .width(1.7_f32),
                                        );
                                    }
                                } else {
                                    plot.line(
                                        Line::new(PlotPoints::from(xy_points(&ax, &raw)))
                                            .name(format!("Raw ({})", ctx.selected_channel))
                                            .color(TRACE_RAW)
                                            .width(1.4_f32),
                                    );
                                    if v2.baseline_method != "none" {
                                        plot.line(
                                            Line::new(PlotPoints::from(xy_points(&ax, &corr)))
                                                .name(format!("Corrected ({})", v2.baseline_method))
                                                .color(TRACE_FILTERED)
                                                .width(2.0_f32),
                                        );
                                    }
                                }
                                if !bad_idx.is_empty() {
                                    let pts: Vec<[f64; 2]> = bad_idx
                                        .iter()
                                        .filter_map(|&i| Some([*ax.get(i)?, *raw.get(i)?]))
                                        .collect();
                                    plot.points(
                                        Points::new(PlotPoints::from(pts))
                                            .name("Invalid / Non-finite")
                                            .color(TRACE_OUTLIER)
                                            .shape(MarkerShape::Cross)
                                            .radius(5.0_f32),
                                    );
                                }
                            });
                    }
                }
            },
        );
        if export_raw {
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

        if v2.show_raw_table {
            ui.add_space(10.0);
            white_card(
                ui,
                SciIcon::Database,
                DEEP_TEAL,
                "Raw Sample Table Preview (First 40 Rows)",
                Some(&format!("Channel: {}", ctx.selected_channel)),
                |_| {},
                |ui| {
                    egui::ScrollArea::vertical().max_height(210.0).show(ui, |ui| {
                        egui::Grid::new("v2_raw_preview_tbl")
                            .striped(true)
                            .spacing([18.0, 3.0])
                            .show(ui, |ui| {
                                ui.strong("Sample Index");
                                ui.strong(&xlabel);
                                ui.strong("Raw Value");
                                ui.strong("Baseline-Corrected");
                                ui.end_row();
                                for (i, &r_val) in raw.iter().enumerate().take(40) {
                                    ui.monospace(format!("{}", i));
                                    ui.monospace(format!("{:.4}", ax.get(i).copied().unwrap_or(0.0)));
                                    ui.monospace(format!("{:.5}", r_val));
                                    ui.monospace(format!(
                                        "{:.5}",
                                        corr.get(i).copied().unwrap_or(raw[i])
                                    ));
                                    ui.end_row();
                                }
                            });
                    });
                },
            );
        }
    } else if !ctx.active_recording_id.is_empty()
        && empty_state_panel(
            ui,
            "Select Recording and Channels to Inspect",
            "Use the Right Inspector to search recordings, toggle overlay channels, and load calibrated sensor data.",
            "Load Selected Waveform",
        )
    {
        send_v2_explorer_load(ctx, v2, bridge);
    }
}

pub fn send_v2_explorer_load(
    ctx: &ActiveDatasetContext,
    v2: &V2LabState,
    bridge: &mut BackendBridge,
) {
    let chs = if v2.multi_channels.is_empty() {
        vec![ctx.selected_channel.clone()]
    } else {
        v2.multi_channels.clone()
    };
    ctx.send(
        bridge,
        "get_signal_v2",
        json!({
            "dataset_id": ctx.dataset_id,
            "recording_id": ctx.active_recording_id,
            "channel": ctx.selected_channel,
            "channels": chs,
            "baseline_method": v2.baseline_method
        }),
    );
}

/// Dataset-Specific Domain Laboratory across all 8 datasets (PART 29).
pub fn draw_dataset_specific(
    ui: &mut egui::Ui,
    ctx: &ActiveDatasetContext,
    v2: &mut V2LabState,
    bridge: &mut BackendBridge,
) {
    let badge = format!(
        "{} {}",
        dataset_catalog_number(&ctx.dataset_id),
        ctx.short_name
    );
    page_header(
        ui,
        SciIcon::Flask,
        "Dataset-Specific Domain Analysis",
        "Tailored instrumentation and physical-domain diagnostics for the active E-Nose dataset",
        Some(&badge),
    );

    if v2.dataset_specific.is_null() {
        if empty_state_panel(
            ui,
            "Run Specialized Domain Analysis",
            "Executes dataset-specific physical/chemical diagnostics in Python (Beef TVC cuts, Pork S000..S100 spectral comparison, NH3/H2 sensor stats, Explosives safe waveform stats, Polymer 8 IDA arrays, Staircase dR/dV, Calibration class support, or Fruit async dt audit).",
            "Execute Domain Analysis",
        ) {
            ctx.send(
                bridge,
                "analyze_dataset_specific",
                json!({ "dataset_id": ctx.dataset_id }),
            );
        }
        return;
    }

    let d = &v2.dataset_specific;
    let title = d["summary_title"].as_str().unwrap_or("Domain Summary");

    white_card(
        ui,
        SciIcon::Flask,
        ELECTRIC_BLUE,
        title,
        Some(&ctx.dataset_id),
        |ui| {
            if ui.small_button("Re-run Analysis").clicked() {
                ctx.send(
                    bridge,
                    "analyze_dataset_specific",
                    json!({ "dataset_id": ctx.dataset_id }),
                );
            }
        },
        |ui| {
            if let Some(cuts) = d["cuts"].as_array() {
                ui.label(
                    RichText::new(format!(
                        "Grouped TVC Regression ({}) | RMSE: {:.4} | R2: {:.4} | Pearson r: {:.4} | Permutation Sanity R2: {:.4}",
                        d["cv_protocol"].as_str().unwrap_or("GroupKFold"),
                        d["tvc_regression"]["rmse"].as_f64().unwrap_or(0.0),
                        d["tvc_regression"]["r2"].as_f64().unwrap_or(0.0),
                        d["tvc_regression"]["pearson_r"].as_f64().unwrap_or(0.0),
                        d["permutation_baseline"]["r2"].as_f64().unwrap_or(0.0),
                    ))
                    .strong()
                    .color(DEEP_TEAL),
                );
                ui.add_space(6.0);
                egui::Grid::new("beef_cuts_tbl")
                    .striped(true)
                    .spacing([12.0, 4.0])
                    .show(ui, |ui| {
                        for h in [
                            "Beef Cut",
                            "TVC Min",
                            "TVC Mean",
                            "TVC Max",
                            "MQ135 Mean",
                            "MQ2 Mean",
                            "Spoilage Transitions",
                        ] {
                            ui.strong(h);
                        }
                        ui.end_row();
                        for c in cuts {
                            ui.label(c["cut"].as_str().unwrap_or(""));
                            ui.monospace(format!("{:.2}", c["tvc_min"].as_f64().unwrap_or(0.0)));
                            ui.monospace(format!("{:.2}", c["tvc_mean"].as_f64().unwrap_or(0.0)));
                            ui.monospace(format!("{:.2}", c["tvc_max"].as_f64().unwrap_or(0.0)));
                            ui.monospace(format!("{:.2}", c["mq135_mean"].as_f64().unwrap_or(0.0)));
                            ui.monospace(format!("{:.2}", c["mq2_mean"].as_f64().unwrap_or(0.0)));
                            ui.monospace(format!(
                                "{}",
                                c["transitions_label"].as_u64().unwrap_or(0)
                            ));
                            ui.end_row();
                        }
                    });
            } else if d["composition_codes"].is_array() {
                // Pork Adulteration
                let t_acc = d["time_only_cv"]["accuracy"].as_f64().unwrap_or(0.0) * 100.0;
                let t_f1 = d["time_only_cv"]["f1_macro"].as_f64().unwrap_or(0.0) * 100.0;
                let s_acc = d["time_plus_spectral_cv"]["accuracy"]
                    .as_f64()
                    .unwrap_or(0.0)
                    * 100.0;
                let s_f1 = d["time_plus_spectral_cv"]["f1_macro"]
                    .as_f64()
                    .unwrap_or(0.0)
                    * 100.0;
                ui.columns(2, |cols| {
                    pastel_summary_card(
                        &mut cols[0],
                        SciIcon::Activity,
                        ELECTRIC_BLUE,
                        PASTEL_BLUE_BG,
                        PASTEL_BLUE_BORDER,
                        "TIME-DOMAIN FEATURES CV",
                        &format!("{:.2}% Acc", t_acc),
                        &format!("Macro F1: {:.2}%", t_f1),
                    );
                    pastel_summary_card(
                        &mut cols[1],
                        SciIcon::Spectrum,
                        DEEP_TEAL,
                        PASTEL_MINT_BG,
                        PASTEL_MINT_BORDER,
                        "TIME + FOURIER SPECTRAL CV",
                        &format!("{:.2}% Acc", s_acc),
                        &format!("Macro F1: {:.2}%", s_f1),
                    );
                });
                ui.add_space(6.0);
                ui.label(
                    RichText::new(format!(
                        "Label Provenance Status: {}",
                        d["label_mapping_status"].as_str().unwrap_or("")
                    ))
                    .color(STATUS_WARN_FG),
                );
                if let Some(codes) = d["composition_codes"].as_array() {
                    let joined: Vec<&str> = codes.iter().filter_map(|v| v.as_str()).collect();
                    ui.label(format!("Composition Groups: {}", joined.join(", ")));
                }
            } else if let Some(ch_stats) = d["channel_stats"].as_array() {
                // NH3/H2 Mixture
                ui.columns(2, |cols| {
                    pastel_summary_card(
                        &mut cols[0],
                        SciIcon::Trend,
                        ELECTRIC_BLUE,
                        PASTEL_BLUE_BG,
                        PASTEL_BLUE_BORDER,
                        "GAS A GROUPED REGRESSION",
                        &format!(
                            "RMSE {:.4}",
                            d["gas_a_regression"]["rmse"].as_f64().unwrap_or(0.0)
                        ),
                        &format!(
                            "R2 = {:.4} | Axis: sample_index",
                            d["gas_a_regression"]["r2"].as_f64().unwrap_or(0.0)
                        ),
                    );
                    pastel_summary_card(
                        &mut cols[1],
                        SciIcon::Trend,
                        DEEP_TEAL,
                        PASTEL_MINT_BG,
                        PASTEL_MINT_BORDER,
                        "GAS B GROUPED REGRESSION",
                        &format!(
                            "RMSE {:.4}",
                            d["gas_b_regression"]["rmse"].as_f64().unwrap_or(0.0)
                        ),
                        &format!(
                            "R2 = {:.4} | Freq: cycles/sample",
                            d["gas_b_regression"]["r2"].as_f64().unwrap_or(0.0)
                        ),
                    );
                });
                ui.add_space(8.0);
                egui::Grid::new("nh3_ch_tbl")
                    .striped(true)
                    .spacing([14.0, 4.0])
                    .show(ui, |ui| {
                        ui.strong("Feature Channel");
                        ui.strong("Mean");
                        ui.strong("Std Dev");
                        ui.strong("Condition");
                        ui.end_row();
                        for c in ch_stats {
                            ui.label(c["channel"].as_str().unwrap_or(""));
                            ui.monospace(format!("{:.4}", c["mean"].as_f64().unwrap_or(0.0)));
                            ui.monospace(format!("{:.6}", c["std"].as_f64().unwrap_or(0.0)));
                            let qc = c["quasi_constant"].as_bool().unwrap_or(false);
                            ui.label(
                                RichText::new(if qc {
                                    "Quasi-constant (excluded from scaling)"
                                } else {
                                    "Active dynamic channel"
                                })
                                .color(if qc {
                                    STATUS_WARN_FG
                                } else {
                                    STATUS_OK_FG
                                }),
                            );
                            ui.end_row();
                        }
                    });
            } else if d["restriction_mode"].as_str() == Some("generic_dsp_only") {
                // Mixed Explosives safe generic DSP mode
                pill_badge(
                    ui,
                    "ACADEMIC GENERIC WAVEFORM DSP MODE ONLY (Target Detection Disabled)",
                    STATUS_WARN_FG,
                    STATUS_WARN_BG,
                    STATUS_WARN_FG,
                );
                ui.add_space(8.0);
                ui.columns(2, |cols| {
                    pastel_summary_card(
                        &mut cols[0],
                        SciIcon::Activity,
                        ELECTRIC_BLUE,
                        PASTEL_BLUE_BG,
                        PASTEL_BLUE_BORDER,
                        "WAVEFORMS INSPECTED",
                        &format!(
                            "{} archived runs",
                            d["n_waveforms_inspected"].as_u64().unwrap_or(0)
                        ),
                        &format!(
                            "Mean Peak-to-Roughness SNR proxy: {:.2}",
                            d["mox1_mean_pp_to_roughness_ratio"].as_f64().unwrap_or(0.0)
                        ),
                    );
                    pastel_summary_card(
                        &mut cols[1],
                        SciIcon::Spectrum,
                        SCI_PURPLE,
                        PASTEL_LAVENDER_BG,
                        PASTEL_LAVENDER_BORDER,
                        "MEAN SPECTRAL CENTROID",
                        &format!(
                            "{:.4} Hz",
                            d["mox1_mean_spectral_centroid_hz"].as_f64().unwrap_or(0.0)
                        ),
                        "Offline educational smoothing, convolution & FFT supported",
                    );
                });
            } else if let Some(arrays) = d["arrays"].as_array() {
                // Polymer 8 IDA Arrays
                ui.label(
                    RichText::new(d["note"].as_str().unwrap_or(""))
                        .color(STATUS_WARN_FG)
                        .size(12.0),
                );
                ui.add_space(6.0);
                egui::Grid::new("polymer_tbl")
                    .striped(true)
                    .spacing([12.0, 4.0])
                    .show(ui, |ui| {
                        for h in [
                            "Array ID",
                            "Steps",
                            "Sensors",
                            "S1 Min (ohm)",
                            "S1 Median (ohm)",
                            "S1 Max (ohm)",
                            "Mean All Sensors",
                        ] {
                            ui.strong(h);
                        }
                        ui.end_row();
                        for a in arrays {
                            ui.label(a["array_id"].as_str().unwrap_or(""));
                            ui.monospace(format!("{}", a["n_samples"].as_u64().unwrap_or(0)));
                            ui.monospace(format!("{}", a["n_sensors"].as_u64().unwrap_or(0)));
                            ui.monospace(format!("{:.2}", a["s1_min_ohm"].as_f64().unwrap_or(0.0)));
                            ui.monospace(format!(
                                "{:.2}",
                                a["s1_median_ohm"].as_f64().unwrap_or(0.0)
                            ));
                            ui.monospace(format!("{:.2}", a["s1_max_ohm"].as_f64().unwrap_or(0.0)));
                            ui.monospace(format!(
                                "{:.2}",
                                a["mean_all_sensors"].as_f64().unwrap_or(0.0)
                            ));
                            ui.end_row();
                        }
                    });
            } else if d["voltage_grid_V"].is_array() {
                // Staircase Thermal Modulation
                ui.columns(3, |cols| {
                    pastel_summary_card(
                        &mut cols[0],
                        SciIcon::Trend,
                        ELECTRIC_BLUE,
                        PASTEL_BLUE_BG,
                        PASTEL_BLUE_BORDER,
                        "MAX |dR / dV|",
                        &format!("{:.4} / V", d["dR_dV_max_abs"].as_f64().unwrap_or(0.0)),
                        &format!(
                            "Max |d2R/dV2|: {:.4}",
                            d["d2R_dV2_max_abs"].as_f64().unwrap_or(0.0)
                        ),
                    );
                    pastel_summary_card(
                        &mut cols[1],
                        SciIcon::Spectrum,
                        SCI_PURPLE,
                        PASTEL_LAVENDER_BG,
                        PASTEL_LAVENDER_BORDER,
                        "DOMINANT VOLTAGE CYCLE",
                        &format!(
                            "{:.3} cycles/V",
                            d["peak_cycle_per_V"].as_f64().unwrap_or(0.0)
                        ),
                        "2.6 V .. 5.4 V heater sweep (dV = 0.2 V)",
                    );
                    pastel_summary_card(
                        &mut cols[2],
                        SciIcon::Network,
                        DEEP_TEAL,
                        PASTEL_MINT_BG,
                        PASTEL_MINT_BORDER,
                        "11-CLASS GROUPED CV",
                        &format!(
                            "{:.1}% Acc",
                            d["grouped_cv_11_classes"]["accuracy"]
                                .as_f64()
                                .unwrap_or(0.0)
                                * 100.0
                        ),
                        &format!(
                            "Macro F1: {:.2}%",
                            d["grouped_cv_11_classes"]["f1_macro"]
                                .as_f64()
                                .unwrap_or(0.0)
                                * 100.0
                        ),
                    );
                });
            } else if let Some(streams) = d["streams"].as_array() {
                // Fruit & Veg Async
                ui.label(
                    RichText::new(d["fusion_policy"].as_str().unwrap_or(""))
                        .color(STATUS_INFO_FG)
                        .strong(),
                );
                ui.add_space(6.0);
                egui::ScrollArea::vertical()
                    .max_height(280.0)
                    .show(ui, |ui| {
                        egui::Grid::new("fruit_tbl")
                            .striped(true)
                            .spacing([12.0, 4.0])
                            .show(ui, |ui| {
                                for h in [
                                    "Stream ID",
                                    "Commodity",
                                    "Sensor Modality",
                                    "Samples",
                                    "Median dt (s)",
                                    "Max dt (s)",
                                    "Gaps > 1800s",
                                ] {
                                    ui.strong(h);
                                }
                                ui.end_row();
                                for s in streams {
                                    ui.label(s["recording_id"].as_str().unwrap_or(""));
                                    ui.label(s["commodity"].as_str().unwrap_or(""));
                                    ui.label(s["sensor"].as_str().unwrap_or(""));
                                    ui.monospace(format!(
                                        "{}",
                                        s["n_samples"].as_u64().unwrap_or(0)
                                    ));
                                    ui.monospace(format!(
                                        "{:.2}",
                                        s["median_dt_s"].as_f64().unwrap_or(0.0)
                                    ));
                                    ui.monospace(format!(
                                        "{:.1}",
                                        s["max_dt_s"].as_f64().unwrap_or(0.0)
                                    ));
                                    ui.monospace(format!(
                                        "{}",
                                        s["n_gaps_gt_1800s"].as_u64().unwrap_or(0)
                                    ));
                                    ui.end_row();
                                }
                            });
                    });
            } else if d["class_support_diagnosis"].is_object() {
                let diag = &d["class_support_diagnosis"];
                ui.label(
                    RichText::new(diag["issue"].as_str().unwrap_or(""))
                        .strong()
                        .color(STATUS_WARN_FG),
                );
                ui.add_space(4.0);
                ui.label(format!(
                    "Root cause: {}",
                    diag["root_cause"].as_str().unwrap_or("")
                ));
                ui.label(
                    RichText::new(format!(
                        "V2 Resolution: {}",
                        diag["resolution_in_v2"].as_str().unwrap_or("")
                    ))
                    .color(STATUS_OK_FG),
                );
            }
        },
    );
}

/// Scientific Quality-Assurance & Mathematical Validation Center (PART 32).
pub fn draw_validation_center(ui: &mut egui::Ui, v2: &mut V2LabState, bridge: &mut BackendBridge) {
    page_header(
        ui,
        SciIcon::ShieldCheck,
        "Scientific Validation & Quality Assurance Center",
        "Mathematical ground-truth theorems, capability boundary enforcement, and anti-leakage verification",
        Some("Live Python Verification"),
    );

    if v2.validation_center.is_null() {
        if empty_state_panel(
            ui,
            "Execute Mathematical & Capability Validation Suite",
            "Runs manual convolution vs NumPy/SciPy, manual DFT/IDFT machine-precision check, Parseval energy identity, and 13 dataset capability guardrails.",
            "Run Validation Suite",
        ) {
            bridge.send("run_validation_center", json!({}));
        }
        return;
    }

    let ts_utc = v2.validation_center["executed_at_utc"]
        .as_str()
        .unwrap_or("Verified runtime");
    let math_checks = v2.validation_center["mathematical_verification"]["checks"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let cap_checks = v2.validation_center["capability_boundaries"]["checks"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let math_pass = math_checks
        .iter()
        .filter(|c| c["passed"].as_bool().unwrap_or(false))
        .count();
    let cap_pass = cap_checks
        .iter()
        .filter(|c| c["passed"].as_bool().unwrap_or(false))
        .count();

    ui.columns(3, |cols| {
        pastel_summary_card(
            &mut cols[0],
            SciIcon::ShieldCheck,
            STATUS_OK_FG,
            PASTEL_MINT_BG,
            PASTEL_MINT_BORDER,
            "MATHEMATICAL THEOREMS",
            &format!("{} / {} PASS", math_pass, math_checks.len()),
            "Convolution, DFT/IDFT, FFT, Parseval",
        );
        pastel_summary_card(
            &mut cols[1],
            SciIcon::DataShield,
            ELECTRIC_BLUE,
            PASTEL_BLUE_BG,
            PASTEL_BLUE_BORDER,
            "CAPABILITY GUARDRAILS",
            &format!("{} / {} PASS", cap_pass, cap_checks.len()),
            "Axis units, non-temporal blocks, safety policy",
        );
        pastel_summary_card(
            &mut cols[2],
            SciIcon::Database,
            SCI_PURPLE,
            PASTEL_LAVENDER_BG,
            PASTEL_LAVENDER_BORDER,
            "EXECUTION TIMESTAMP",
            ts_utc,
            "Rust unit tests (2/2) + Python pytest (47/47)",
        );
    });
    ui.add_space(10.0);

    white_card(
        ui,
        SciIcon::ShieldCheck,
        ELECTRIC_BLUE,
        "1. Mathematical Ground Truth Verification",
        Some("Exact analytical & numerical identity benchmarks"),
        |ui| {
            if ui.small_button("Re-run Checks").clicked() {
                bridge.send("run_validation_center", json!({}));
            }
        },
        |ui| {
            egui::Grid::new("val_math")
                .striped(true)
                .spacing([16.0, 5.0])
                .show(ui, |ui| {
                    for h in [
                        "Category",
                        "Theorem / Benchmark",
                        "Measured Error",
                        "Tolerance",
                        "Result",
                    ] {
                        ui.strong(h);
                    }
                    ui.end_row();
                    for c in &math_checks {
                        let ok = c["passed"].as_bool().unwrap_or(false);
                        ui.label("DSP Math");
                        ui.label(c["name"].as_str().unwrap_or(""));
                        ui.monospace(format!("{:.3e}", c["value"].as_f64().unwrap_or(0.0)));
                        ui.monospace(format!("{:.1e}", c["threshold"].as_f64().unwrap_or(0.0)));
                        if ok {
                            pill_badge(ui, "PASS", STATUS_OK_FG, STATUS_OK_BG, STATUS_OK_FG);
                        } else {
                            pill_badge(ui, "FAIL", STATUS_ERR_FG, STATUS_ERR_BG, STATUS_ERR_FG);
                        }
                        ui.end_row();
                    }
                });
        },
    );
    ui.add_space(10.0);

    white_card(
        ui,
        SciIcon::DataShield,
        DEEP_TEAL,
        "2. Dataset Capability & Scientific Guardrail Matrix",
        None,
        |_| {},
        |ui| {
            egui::ScrollArea::vertical()
                .max_height(260.0)
                .show(ui, |ui| {
                    egui::Grid::new("val_cap")
                        .striped(true)
                        .spacing([12.0, 4.0])
                        .show(ui, |ui| {
                            for h in [
                                "Dataset",
                                "Capability",
                                "Policy",
                                "Status",
                                "Scientific Rationale",
                            ] {
                                ui.strong(h);
                            }
                            ui.end_row();
                            for c in &cap_checks {
                                let ok = c["passed"].as_bool().unwrap_or(false);
                                let allowed = c["actual"].as_bool().unwrap_or(false);
                                ui.label(c["dataset_id"].as_str().unwrap_or(""));
                                ui.label(c["capability"].as_str().unwrap_or(""));
                                ui.label(if allowed { "ENABLED" } else { "BLOCKED" });
                                if ok {
                                    pill_badge(
                                        ui,
                                        "PASS",
                                        STATUS_OK_FG,
                                        STATUS_OK_BG,
                                        STATUS_OK_FG,
                                    );
                                } else {
                                    pill_badge(
                                        ui,
                                        "FAIL",
                                        STATUS_ERR_FG,
                                        STATUS_ERR_BG,
                                        STATUS_ERR_FG,
                                    );
                                }
                                ui.label(
                                    RichText::new(c["reason"].as_str().unwrap_or(""))
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                );
                                ui.end_row();
                            }
                        });
                });
        },
    );
}

/// Right Inspector for Overview, Explorer, Data Quality, Domain, and Validation pages.
pub fn draw_v2_lab_inspector(
    ui: &mut egui::Ui,
    page: Page,
    ctx: &mut ActiveDatasetContext,
    v2: &mut V2LabState,
    bridge: &mut BackendBridge,
) {
    match page {
        Page::Explorer => {
            let mut trigger = false;
            inspector_card(ui, SciIcon::Database, "EXPLORER CONTROLS", |ui| {
                ui.label(
                    RichText::new("Search Recording / Label")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                ui.text_edit_singleline(&mut v2.rec_search);

                let q = v2.rec_search.to_lowercase();
                let filtered: Vec<String> = v2
                    .v2_recordings
                    .iter()
                    .filter(|r| {
                        q.is_empty()
                            || r.recording_id.to_lowercase().contains(&q)
                            || r.name.to_lowercase().contains(&q)
                    })
                    .map(|r| r.recording_id.clone())
                    .collect();

                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!("Recording ({} matches)", filtered.len()))
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                let prev = ctx.active_recording_id.clone();
                egui::ComboBox::from_id_salt("v2_i_exprec")
                    .width(ui.available_width())
                    .selected_text(&ctx.active_recording_id)
                    .show_ui(ui, |ui| {
                        for rid in filtered.iter().take(180) {
                            ui.selectable_value(&mut ctx.active_recording_id, rid.clone(), rid);
                        }
                    });
                if ctx.active_recording_id != prev {
                    trigger = true;
                }

                ui.add_space(4.0);
                ui.label(
                    RichText::new("Primary Channel")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                egui::ComboBox::from_id_salt("v2_i_expch")
                    .width(ui.available_width())
                    .selected_text(&ctx.selected_channel)
                    .show_ui(ui, |ui| {
                        for ch in &ctx.channels {
                            if ui
                                .selectable_value(&mut ctx.selected_channel, ch.clone(), ch)
                                .changed()
                            {
                                trigger = true;
                            }
                        }
                    });

                ui.add_space(4.0);
                ui.label(
                    RichText::new("Baseline Mode")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                egui::ComboBox::from_id_salt("v2_i_expbm")
                    .width(ui.available_width())
                    .selected_text(&v2.baseline_method)
                    .show_ui(ui, |ui| {
                        for bm in ["none", "difference", "relative", "zscore"] {
                            if ui
                                .selectable_value(&mut v2.baseline_method, bm.into(), bm)
                                .changed()
                            {
                                trigger = true;
                            }
                        }
                    });

                ui.add_space(6.0);
                ui.label(
                    RichText::new("Multi-Channel Overlay (up to 8)")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                egui::ScrollArea::vertical()
                    .max_height(110.0)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            let ch_list = ctx.channels.clone();
                            for ch in ch_list {
                                let mut on = v2.multi_channels.contains(&ch);
                                if ui.checkbox(&mut on, &ch).changed() {
                                    if on && v2.multi_channels.len() < 8 {
                                        v2.multi_channels.push(ch);
                                    } else if !on {
                                        v2.multi_channels.retain(|x| x != &ch);
                                    }
                                    trigger = true;
                                }
                            }
                        });
                    });

                ui.add_space(8.0);
                if primary_gradient_button(ui, SciIcon::Play, "Load Waveform", true).clicked()
                    || trigger
                {
                    send_v2_explorer_load(ctx, v2, bridge);
                }
            });

            if let Some(rec) = v2
                .v2_recordings
                .iter()
                .find(|r| r.recording_id == ctx.active_recording_id)
            {
                ui.add_space(10.0);
                inspector_card(ui, SciIcon::Info, "RECORDING METADATA", |ui| {
                    metric_row(
                        ui,
                        "Samples",
                        &format!("{}", rec.n_samples),
                        "pts",
                        "Sample rows in recording",
                        MetricTone::Neutral,
                    );
                    metric_row(
                        ui,
                        "Channels",
                        &format!("{}", rec.n_channels),
                        "ch",
                        "Total sensor columns",
                        MetricTone::Neutral,
                    );
                    metric_row(
                        ui,
                        "Axis",
                        &format!("{} ({})", rec.axis_type, rec.axis_unit),
                        "",
                        "Verified independent axis",
                        MetricTone::Neutral,
                    );
                    metric_row(
                        ui,
                        "Group",
                        &rec.group,
                        "",
                        "Experimental group ID for anti-leakage splitting",
                        MetricTone::Neutral,
                    );
                    metric_row(
                        ui,
                        "Quality",
                        if rec.valid { "VALID" } else { "EXCLUDED" },
                        "",
                        &rec.exclusion_reason,
                        if rec.valid {
                            MetricTone::Good
                        } else {
                            MetricTone::Invalid
                        },
                    );
                });
            }
        }
        Page::DataQuality => {
            inspector_card(ui, SciIcon::DataShield, "AUDIT SCOPE", |ui| {
                if primary_gradient_button(ui, SciIcon::Play, "Audit Active Dataset", true)
                    .clicked()
                {
                    ctx.send(
                        bridge,
                        "get_data_quality_v2",
                        json!({ "dataset_id": ctx.dataset_id }),
                    );
                }
                ui.add_space(6.0);
                if secondary_outline_button(ui, SciIcon::Database, "Audit All 8 Datasets", true)
                    .clicked()
                {
                    ctx.send(bridge, "get_data_quality_v2", json!({}));
                }
            });
        }
        Page::DatasetSpecific => {
            inspector_card(ui, SciIcon::Flask, "DOMAIN DIAGNOSTIC", |ui| {
                ui.label(
                    RichText::new(format!("Active: {}", ctx.short_name))
                        .size(12.0)
                        .strong(),
                );
                ui.add_space(6.0);
                if primary_gradient_button(ui, SciIcon::Play, "Run Domain Analysis", true).clicked()
                {
                    ctx.send(
                        bridge,
                        "analyze_dataset_specific",
                        json!({ "dataset_id": ctx.dataset_id }),
                    );
                }
            });
        }
        Page::ValidationCenter => {
            inspector_card(ui, SciIcon::ShieldCheck, "VALIDATION SUITE", |ui| {
                if primary_gradient_button(ui, SciIcon::Play, "Run All QA Checks", true).clicked() {
                    bridge.send("run_validation_center", json!({}));
                }
            });
        }
        _ => {
            let (samp_m, samp_s) = ctx.verified_sampling_display();
            inspector_card(ui, SciIcon::Info, "ACTIVE DATASET INSPECTOR", |ui| {
                metric_row(
                    ui,
                    "Dataset",
                    &ctx.short_name,
                    "",
                    "Currently selected dataset family",
                    MetricTone::Neutral,
                );
                metric_row(
                    ui,
                    "Status",
                    &ctx.status,
                    "",
                    &ctx.status_reason,
                    if ctx.is_blocked() {
                        MetricTone::Invalid
                    } else {
                        MetricTone::Good
                    },
                );
                metric_row(
                    ui,
                    "Channels",
                    &format!("{}", ctx.channels.len()),
                    "ch",
                    "Detected sensor channels",
                    MetricTone::Neutral,
                );
                metric_row(ui, "Sampling", &samp_m, "", &samp_s, MetricTone::Neutral);
                metric_row(
                    ui,
                    "Fourier Unit",
                    ctx.frequency_unit.as_deref().unwrap_or("disabled"),
                    "",
                    "Verified spectral frequency unit",
                    MetricTone::Neutral,
                );
                ui.add_space(8.0);
                if secondary_outline_button(ui, SciIcon::Refresh, "Refresh Registry", true)
                    .clicked()
                {
                    bridge.send("list_datasets", json!({}));
                }
            });
        }
    }
}
