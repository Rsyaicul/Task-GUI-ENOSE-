use egui::{Color32, Id, RichText};
use egui_plot::{Bar, BarChart, Legend, Line, MarkerShape, Plot, PlotPoints, Points, Polygon};
use serde_json::{json, Value};

use crate::backend_bridge::{BackendBridge, ConnectionState};
use crate::components::{
    cleaning_inspector_card, education_note, inspector_card, metric_row, page_header,
    pastel_summary_card, pill_badge, primary_gradient_button, secondary_outline_button,
    unsupported_state_card, white_card, CleaningConfig, MetricTone,
};
use crate::icons::SciIcon;
use crate::models::{dataset_catalog_number, Page};
use crate::theme::{
    series_color, DEEP_TEAL, ELECTRIC_BLUE, PASTEL_BLUE_BG, PASTEL_BLUE_BORDER, PASTEL_LAVENDER_BG,
    PASTEL_LAVENDER_BORDER, PASTEL_MINT_BG, PASTEL_MINT_BORDER, SCI_PURPLE, STATUS_INFO_BG,
    STATUS_INFO_FG, STATUS_OK_BG, STATUS_OK_FG, STATUS_WARN_FG, TEXT_MUTED, TEXT_SECONDARY,
    TRACE_FILTERED, TRACE_FREQ_RESP, TRACE_SECONDARY, TRACE_SPECTRUM,
};
use crate::views::signal_conv_filter::{
    boundary_combo, draw_three_stage_filter_workspace, filter_theory_text, odd_window_control,
};
use crate::views::{
    capability_notice, empty_state_panel, f64_vec, xy_points, ActiveDatasetContext,
};

pub struct V2DspState {
    pub ch_a: String,
    pub ch_b: String,
    pub op: String,
    pub weight_a: f64,
    pub weight_b: f64,
    pub standardize: bool,
    pub sig_op_data: Value,

    pub conv_kernel: String,
    pub conv_len: i32,
    pub conv_sigma: f64,
    pub conv_poly: i32,
    pub conv_mode: String,
    pub conv_boundary: String,
    pub conv_data: Value,

    pub cleaning: CleaningConfig,
    pub filter_method: String,
    pub filter_window: i32,
    pub filter_poly: i32,
    pub filter_sigma: f64,
    pub filter_n_sigma: f64,
    pub filter_trim: f64,
    pub filter_numtaps: i32,
    pub filter_cutoff: f64,
    pub filter_lowcut: f64,
    pub filter_highcut: f64,
    pub filter_order: i32,
    pub filter_boundary: String,
    pub filter_zero_phase: bool,
    pub filter_causal: bool,
    pub link_x_axes: bool,
    pub filter_data: Value,
    pub rec_data: Value,

    pub spec_window: String,
    pub spec_detrend: String,
    pub spec_nfft_pow2: bool,
    pub stft_nperseg: i32,
    pub stft_overlap: f64,
    pub spec_log: bool,
    pub spec_data: Value,
    pub stft_data: Value,

    pub feat_max_recs: i32,
    pub feat_data: Value,
    pub pca_n_comp: i32,
    pub pca_data: Value,

    pub ml_model: String,
    pub ml_k: i32,
    pub ml_use_spectral: bool,
    pub reg_target: String,
    pub reg_model: String,
    pub reg_alpha: f64,
    pub cls_data: Value,
    pub reg_data: Value,
}

impl Default for V2DspState {
    fn default() -> Self {
        Self {
            ch_a: "0".into(),
            ch_b: "1".into(),
            op: "addition".into(),
            weight_a: 0.5,
            weight_b: 0.5,
            standardize: true,
            sig_op_data: Value::Null,
            conv_kernel: "moving_average".into(),
            conv_len: 11,
            conv_sigma: 2.0,
            conv_poly: 2,
            conv_mode: "same".into(),
            conv_boundary: "reflect".into(),
            conv_data: Value::Null,
            cleaning: CleaningConfig::default(),
            filter_method: "savgol".into(),
            filter_window: 11,
            filter_poly: 2,
            filter_sigma: 2.0,
            filter_n_sigma: 3.0,
            filter_trim: 0.2,
            filter_numtaps: 31,
            filter_cutoff: 0.05,
            filter_lowcut: 0.01,
            filter_highcut: 0.15,
            filter_order: 4,
            filter_boundary: "reflect".into(),
            filter_zero_phase: true,
            filter_causal: false,
            link_x_axes: true,
            filter_data: Value::Null,
            rec_data: Value::Null,
            spec_window: "hann".into(),
            spec_detrend: "constant".into(),
            spec_nfft_pow2: false,
            stft_nperseg: 64,
            stft_overlap: 0.75,
            spec_log: false,
            spec_data: Value::Null,
            stft_data: Value::Null,
            feat_max_recs: 120,
            feat_data: Value::Null,
            pca_n_comp: 3,
            pca_data: Value::Null,
            ml_model: "lda".into(),
            ml_k: 5,
            ml_use_spectral: false,
            reg_target: "TVC".into(),
            reg_model: "ridge".into(),
            reg_alpha: 1.0,
            cls_data: Value::Null,
            reg_data: Value::Null,
        }
    }
}

impl V2DspState {
    pub fn init_defaults_for(&mut self, ctx: &ActiveDatasetContext) {
        self.ch_a = ctx.channels.first().cloned().unwrap_or_else(|| "0".into());
        self.ch_b = ctx
            .channels
            .get(1)
            .cloned()
            .unwrap_or_else(|| self.ch_a.clone());
        if ctx.dataset_id == "staircase" {
            self.filter_window = 5;
            self.conv_len = 5;
            self.cleaning.despike_window = 5;
        } else {
            self.filter_window = 11;
            self.conv_len = 11;
            self.cleaning.despike_window = 7;
        }
        let fs = ctx.sampling_hz.unwrap_or(1.0);
        let nyq = (0.5 * fs).max(1e-5);
        self.filter_cutoff = (0.20 * nyq).clamp(1e-5, 0.90 * nyq);
        self.filter_lowcut = (0.05 * nyq).clamp(1e-5, 0.40 * nyq);
        self.filter_highcut = (0.50 * nyq).clamp(2e-5, 0.90 * nyq);
        self.reg_target = if ctx.dataset_id == "beef" {
            "TVC".into()
        } else {
            "Gas A".into()
        };
    }
}

fn ds_badge(ctx: &ActiveDatasetContext) -> String {
    format!(
        "{} {}",
        dataset_catalog_number(&ctx.dataset_id),
        ctx.short_name
    )
}

pub fn send_v2_filter(ctx: &ActiveDatasetContext, st: &mut V2DspState, bridge: &mut BackendBridge) {
    if st.filter_window % 2 == 0 {
        st.filter_window += 1;
    }
    if st.filter_numtaps % 2 == 0 {
        st.filter_numtaps += 1;
    }
    if st.filter_poly >= st.filter_window {
        st.filter_poly = (st.filter_window - 1).max(1);
    }
    if st.filter_lowcut >= st.filter_highcut {
        st.filter_lowcut = (st.filter_highcut * 0.5).max(1e-5);
    }
    ctx.send(
        bridge,
        "apply_filter_v2",
        json!({
            "dataset_id": ctx.dataset_id,
            "recording_id": ctx.active_recording_id,
            "channel": st.ch_a,
            "invalid_policy": st.cleaning.invalid_policy,
            "despike_method": st.cleaning.despike_method,
            "despike_window": st.cleaning.despike_window,
            "despike_k": st.cleaning.despike_k,
            "despike_min_frac": st.cleaning.despike_min_frac,
            "linear_detrend": st.cleaning.linear_detrend,
            "baseline_method": st.cleaning.baseline_method,
            "method": st.filter_method,
            "window": st.filter_window,
            "polyorder": st.filter_poly,
            "sigma": st.filter_sigma,
            "n_sigma": st.filter_n_sigma,
            "trim": st.filter_trim,
            "numtaps": st.filter_numtaps,
            "cutoff_hz": st.filter_cutoff,
            "lowcut_hz": st.filter_lowcut,
            "highcut_hz": st.filter_highcut,
            "order": st.filter_order,
            "boundary": st.filter_boundary,
            "zero_phase": st.filter_zero_phase,
            "causal": st.filter_causal,
        }),
    );
}

pub fn draw_v2_signal_ops(
    ui: &mut egui::Ui,
    ctx: &ActiveDatasetContext,
    st: &mut V2DspState,
    bridge: &mut BackendBridge,
) {
    let badge = ds_badge(ctx);
    page_header(
        ui,
        SciIcon::Activity,
        "Signal Operations Laboratory",
        "Multichannel algebraic combination, scaling, and difference operations",
        Some(&badge),
    );
    if ctx.is_blocked() {
        capability_notice(ui, &ctx.dataset_id, &ctx.status_reason);
        return;
    }

    if st.sig_op_data.is_object() {
        let eq = st.sig_op_data["equation"].as_str().unwrap_or("");
        let corr = st.sig_op_data["correlation"].as_f64();
        let ax = f64_vec(&st.sig_op_data["axis"]);
        let x = f64_vec(&st.sig_op_data["x"]);
        let z = f64_vec(&st.sig_op_data["z"]);
        let y = f64_vec(&st.sig_op_data["y"]);
        let ax_lbl = format!("{} ({})", ctx.axis_type, ctx.axis_unit);

        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::Activity,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "OPERATION EQUATION",
                if eq.is_empty() { "y[n]" } else { eq },
                &format!("Recording: {}", ctx.active_recording_id),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::Layers,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "CHANNELS",
                &format!("{} & {}", st.ch_a, st.ch_b),
                if st.standardize {
                    "Standardized (z-score)"
                } else {
                    "Native sensor units"
                },
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::Trend,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "CORRELATION",
                &corr
                    .map(|r| format!("r = {:.4}", r))
                    .unwrap_or_else(|| "N/A".into()),
                &format!("{} samples", x.len()),
            );
        });
        ui.add_space(10.0);

        let link_id = Id::new(("v2_so_sync", &ctx.dataset_id));
        white_card(
            ui,
            SciIcon::Layers,
            ELECTRIC_BLUE,
            "Input Sensor Channels",
            Some("Synchronized independent axis"),
            |_| {},
            |ui| {
                Plot::new(("v2_so_in", &ctx.dataset_id))
                    .height(205.0)
                    .y_axis_min_width(56.0)
                    .link_axis(link_id, true, false)
                    .legend(Legend::default())
                    .x_axis_label(&ax_lbl)
                    .show(ui, |plot| {
                        plot.line(
                            Line::new(PlotPoints::from(xy_points(&ax, &x)))
                                .name(&st.ch_a)
                                .color(TRACE_SPECTRUM)
                                .width(1.5_f32),
                        );
                        if !z.is_empty() {
                            plot.line(
                                Line::new(PlotPoints::from(xy_points(&ax, &z)))
                                    .name(&st.ch_b)
                                    .color(TRACE_SECONDARY)
                                    .width(1.5_f32),
                            );
                        }
                    });
            },
        );
        ui.add_space(10.0);
        white_card(
            ui,
            SciIcon::Activity,
            DEEP_TEAL,
            "Combined Output Signal y[n]",
            Some(eq),
            |_| {},
            |ui| {
                Plot::new(("v2_so_out", &ctx.dataset_id))
                    .height(220.0)
                    .y_axis_min_width(56.0)
                    .link_axis(link_id, true, false)
                    .legend(Legend::default())
                    .x_axis_label(&ax_lbl)
                    .show(ui, |plot| {
                        plot.line(
                            Line::new(PlotPoints::from(xy_points(&ax, &y)))
                                .name("Result y[n]")
                                .color(TRACE_FILTERED)
                                .width(2.0_f32),
                        );
                    });
            },
        );
    } else if empty_state_panel(
        ui,
        "Compute Multichannel Signal Operation",
        "Configure Channel A, Channel B, and algebraic operator in the Right Inspector.",
        "Compute Signal Operation",
    ) {
        ctx.send(
            bridge,
            "run_signal_operation_v2",
            json!({
                "dataset_id": ctx.dataset_id,
                "recording_id": ctx.active_recording_id,
                "channel_a": st.ch_a,
                "channel_b": st.ch_b,
                "operation": st.op,
                "a": st.weight_a,
                "b": st.weight_b,
                "standardize": st.standardize,
            }),
        );
    }
}

pub fn draw_v2_convolution(
    ui: &mut egui::Ui,
    ctx: &ActiveDatasetContext,
    st: &mut V2DspState,
    bridge: &mut BackendBridge,
) {
    let badge = ds_badge(ctx);
    page_header(
        ui,
        SciIcon::Layers,
        "Discrete Convolution Laboratory",
        "Shift-multiply-accumulate impulse response modeling across verified dataset axes",
        Some(&badge),
    );
    if ctx.is_blocked() {
        capability_notice(ui, &ctx.dataset_id, &ctx.status_reason);
        return;
    }

    if st.conv_data.is_object() {
        let tin = f64_vec(&st.conv_data["time_in"]);
        let x = f64_vec(&st.conv_data["x"]);
        let tout = f64_vec(&st.conv_data["time_out"]);
        let y = f64_vec(&st.conv_data["y"]);
        let k = f64_vec(&st.conv_data["kernel"]);
        let kidx: Vec<f64> = (0..k.len()).map(|i| i as f64).collect();
        let delay = st.conv_data["delay_samples"].as_f64().unwrap_or(0.0);

        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::Layers,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "KERNEL TAPS M",
                &format!("{} samples", k.len()),
                &format!("Family: {}", st.conv_kernel),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::Activity,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "SEQUENCE LENGTH",
                &format!("{} -> {}", x.len(), y.len()),
                &format!("Mode: {} | Pad: {}", st.conv_mode, st.conv_boundary),
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::Trend,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "NOMINAL DELAY",
                &format!("{:.1} samples", delay),
                &format!("Axis: {} ({})", ctx.axis_type, ctx.axis_unit),
            );
        });
        ui.add_space(10.0);

        white_card(
            ui,
            SciIcon::Activity,
            ELECTRIC_BLUE,
            "Input Signal vs Convolved Output",
            Some("Blue = Input x[n], Turquoise = Output y[n]"),
            |_| {},
            |ui| {
                Plot::new(("v2_conv_plot", &ctx.dataset_id))
                    .height(250.0)
                    .y_axis_min_width(56.0)
                    .legend(Legend::default())
                    .x_axis_label(format!("{} ({})", ctx.axis_type, ctx.axis_unit))
                    .show(ui, |plot| {
                        plot.line(
                            Line::new(PlotPoints::from(xy_points(&tin, &x)))
                                .name("Input x[n]")
                                .color(TRACE_SPECTRUM)
                                .width(1.3_f32),
                        );
                        plot.line(
                            Line::new(PlotPoints::from(xy_points(&tout, &y)))
                                .name("Convolved y[n]")
                                .color(TRACE_FILTERED)
                                .width(2.1_f32),
                        );
                    });
            },
        );
        ui.add_space(10.0);

        ui.columns(2, |cols| {
            white_card(
                &mut cols[0],
                SciIcon::Layers,
                SCI_PURPLE,
                "Kernel Impulse Response h[k]",
                None,
                |_| {},
                |ui| {
                    Plot::new(("v2_conv_k", &ctx.dataset_id))
                        .height(185.0)
                        .y_axis_min_width(56.0)
                        .x_axis_label("Tap Index k")
                        .y_axis_label("h[k]")
                        .show(ui, |plot| {
                            plot.line(
                                Line::new(PlotPoints::from(xy_points(&kidx, &k)))
                                    .name("h[k]")
                                    .color(TRACE_FREQ_RESP)
                                    .width(1.9_f32),
                            );
                        });
                },
            );
            if st.conv_data["freq_response"].is_object() {
                let f = f64_vec(&st.conv_data["freq_response"]["freq_hz"]);
                let db = f64_vec(&st.conv_data["freq_response"]["magnitude_db"]);
                let funit = ctx.frequency_unit.as_deref().unwrap_or("cycles/sample");
                white_card(
                    &mut cols[1],
                    SciIcon::Spectrum,
                    ELECTRIC_BLUE,
                    "Kernel Frequency Response |H(f)|",
                    Some(funit),
                    |_| {},
                    |ui| {
                        Plot::new(("v2_conv_fr", &ctx.dataset_id))
                            .height(185.0)
                            .y_axis_min_width(56.0)
                            .x_axis_label(format!("Frequency ({})", funit))
                            .y_axis_label("Magnitude (dB)")
                            .show(ui, |plot| {
                                plot.line(
                                    Line::new(PlotPoints::from(xy_points(&f, &db)))
                                        .name("|H(f)| dB")
                                        .color(TRACE_SPECTRUM)
                                        .width(1.8_f32),
                                );
                            });
                    },
                );
            } else {
                unsupported_state_card(
                    &mut cols[1],
                    "Kernel Frequency Response",
                    "Regular sampling interval is not defined on this irregular timestamp stream.",
                );
            }
        });
    } else if empty_state_panel(
        ui,
        "Run Discrete Convolution",
        "Configure kernel family, length M, mode, and boundary in the Right Inspector.",
        "Run Convolution",
    ) {
        ctx.send(
            bridge,
            "run_convolution_v2",
            json!({
                "dataset_id": ctx.dataset_id,
                "recording_id": ctx.active_recording_id,
                "channel": st.ch_a,
                "kernel_type": st.conv_kernel,
                "kernel_length": st.conv_len,
                "sigma": st.conv_sigma,
                "polyorder": st.conv_poly,
                "mode": st.conv_mode,
                "boundary": st.conv_boundary,
            }),
        );
    }
}

/// Primary Design Target for V2 Multi-Dataset: Cleaning & Digital Filter Laboratory.
pub fn draw_v2_filter_lab(
    ui: &mut egui::Ui,
    ctx: &ActiveDatasetContext,
    st: &mut V2DspState,
    bridge: &mut BackendBridge,
    nav_target: &mut Option<Page>,
) {
    let badge = ds_badge(ctx);
    page_header(
        ui,
        SciIcon::FilterFunnel,
        "Cleaning & Digital Filter Laboratory",
        "Explicit 4-stage pipeline: Raw -> Cleaned -> Filtered -> Process & Spectral Diagnostics",
        Some(&badge),
    );
    if ctx.is_blocked() {
        capability_notice(ui, &ctx.dataset_id, &ctx.status_reason);
        return;
    }

    let ch_unit = st.filter_data["channel_unit"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("sensor units");
    let ax_lbl = format!(
        "{} ({})",
        st.filter_data["axis_type"]
            .as_str()
            .unwrap_or(&ctx.axis_type),
        st.filter_data["axis_unit"]
            .as_str()
            .unwrap_or(&ctx.axis_unit)
    );
    let funit_opt = st.filter_data["frequency_unit"]
        .as_str()
        .or(ctx.frequency_unit.as_deref());
    let (samp_main, samp_sub) = ctx.verified_sampling_display();
    let can_freq = funit_opt.is_some();

    let act = draw_three_stage_filter_workspace(
        ui,
        &ctx.dataset_id,
        &mut st.cleaning,
        &st.filter_data,
        &st.filter_method,
        &ctx.active_recording_id,
        &st.ch_a,
        "axis",
        &ax_lbl,
        ch_unit,
        funit_opt,
        &samp_main,
        &samp_sub,
        &mut st.link_x_axes,
        can_freq,
    );

    if act.jump_to_process {
        *nav_target = Some(if can_freq {
            Page::Frequency
        } else {
            Page::Features
        });
    }
    if let Some(fmt) = act.export_format {
        ctx.send(
            bridge,
            "export_results_v2",
            json!({
                "dataset_id": ctx.dataset_id,
                "recording_id": ctx.active_recording_id,
                "channel": st.ch_a,
                "invalid_policy": st.cleaning.invalid_policy,
                "despike_method": st.cleaning.despike_method,
                "despike_window": st.cleaning.despike_window,
                "despike_k": st.cleaning.despike_k,
                "despike_min_frac": st.cleaning.despike_min_frac,
                "linear_detrend": st.cleaning.linear_detrend,
                "baseline_method": st.cleaning.baseline_method,
                "kind": "figure_filtered",
                "method": st.filter_method,
                "format": fmt
            }),
        );
    }

    if !st.filter_data.is_object()
        && empty_state_panel(
            ui,
            "Configure Cleaning & Digital Filter Pipeline",
            "Use STEP 1 (Raw -> Cleaned) and STEP 2 (Filter) in the Right Inspector to run Python DSP.",
            "Run Cleaning + Filter",
        )
    {
        send_v2_filter(ctx, st, bridge);
    }

    if st.rec_data.is_object() {
        ui.add_space(10.0);
        let rec_reason = st.rec_data["reason"].as_str().unwrap_or("").to_string();
        let mut apply_cand: Option<String> = None;
        white_card(
            ui,
            SciIcon::Compare,
            ELECTRIC_BLUE,
            "Adaptive Filter Comparison & Recommendation Matrix",
            Some(&rec_reason),
            |_| {},
            |ui| {
                if let Some(cands) = st.rec_data["candidates"].as_array() {
                    egui::Grid::new("v2_rec_tbl")
                        .striped(true)
                        .spacing([14.0, 5.0])
                        .show(ui, |ui| {
                            for h in [
                                "Method",
                                "Noise Red. (%)",
                                "Peak Pres.",
                                "AUC Pres.",
                                "Residual RMSE",
                                "Score",
                                "Action",
                            ] {
                                ui.strong(h);
                            }
                            ui.end_row();
                            for c in cands {
                                let mname = c["method"].as_str().unwrap_or("");
                                ui.label(mname);
                                ui.monospace(format!(
                                    "{:.1}%",
                                    c["noise_reduction_pct"].as_f64().unwrap_or(0.0)
                                ));
                                ui.monospace(format!(
                                    "{:.3}",
                                    c["peak_preservation"].as_f64().unwrap_or(0.0)
                                ));
                                ui.monospace(format!(
                                    "{:.3}",
                                    c["auc_preservation"].as_f64().unwrap_or(0.0)
                                ));
                                ui.monospace(format!(
                                    "{:.4}",
                                    c["residual_rmse"].as_f64().unwrap_or(0.0)
                                ));
                                ui.monospace(format!("{:.3}", c["score"].as_f64().unwrap_or(0.0)));
                                if mname != "raw" && ui.small_button("Apply").clicked() {
                                    apply_cand = Some(mname.into());
                                } else {
                                    ui.label("-");
                                }
                                ui.end_row();
                            }
                        });
                }
            },
        );
        if let Some(m) = apply_cand {
            st.filter_method = m;
            send_v2_filter(ctx, st, bridge);
        }
    }

    ui.add_space(8.0);
    let (eq, desc, lim) = filter_theory_text(&st.filter_method);
    education_note(
        ui,
        "edu_v2_df",
        &st.filter_method.to_uppercase(),
        eq,
        desc,
        lim,
    );
}

fn viridis_color(norm: f32) -> Color32 {
    let t = norm.clamp(0.0, 1.0);
    let stops = [
        (68u8, 1u8, 84u8),
        (59, 82, 139),
        (33, 145, 140),
        (94, 201, 98),
        (253, 231, 37),
    ];
    let pos = t * 4.0;
    let idx = (pos.floor() as usize).min(3);
    let frac = pos - idx as f32;
    let (r0, g0, b0) = stops[idx];
    let (r1, g1, b1) = stops[idx + 1];
    Color32::from_rgb(
        (r0 as f32 + (r1 as f32 - r0 as f32) * frac) as u8,
        (g0 as f32 + (g1 as f32 - g0 as f32) * frac) as u8,
        (b0 as f32 + (b1 as f32 - b0 as f32) * frac) as u8,
    )
}

pub fn draw_v2_frequency(
    ui: &mut egui::Ui,
    ctx: &ActiveDatasetContext,
    st: &mut V2DspState,
    bridge: &mut BackendBridge,
) {
    let badge = ds_badge(ctx);
    page_header(
        ui,
        SciIcon::Spectrum,
        "Frequency & Time-Frequency Analysis",
        "One-sided Fourier amplitude spectrum, Parseval energy check, and Viridis STFT spectrogram",
        Some(&badge),
    );
    if ctx.is_blocked() {
        capability_notice(ui, &ctx.dataset_id, &ctx.status_reason);
        return;
    }

    let (fft_hz_ok, r1) = ctx.cap("fft_hz");
    let (fft_idx_ok, _) = ctx.cap("fft_index_domain");
    let (fft_v_ok, _) = ctx.cap("fft_voltage_domain");
    if !(fft_hz_ok || fft_idx_ok || fft_v_ok) {
        unsupported_state_card(ui, "Regular Fourier Transform", &r1);
        return;
    }

    let freq_unit = ctx.frequency_unit.as_deref().unwrap_or("cycles/sample");
    let (samp_main, samp_sub) = ctx.verified_sampling_display();

    if st.spec_data.is_object() {
        let sp = &st.spec_data["raw_spectrum"];
        let f = f64_vec(&sp["freq"]);
        let amp = f64_vec(&sp["amplitude"]);
        let unit = st.spec_data["frequency_unit"].as_str().unwrap_or(freq_unit);
        let nyq = sp["nyquist"].as_f64().unwrap_or(0.0);
        let nfft = sp["nfft"].as_u64().unwrap_or(f.len() as u64 * 2);
        let df_res = sp["df_resolution"].as_f64().unwrap_or(0.0);

        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::WaveformLogo,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "AXIS & SAMPLING",
                &samp_main,
                &samp_sub,
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::Spectrum,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "NYQUIST LIMIT",
                &format!("{:.4} {}", nyq, unit),
                &format!("NFFT = {} | Window: {}", nfft, st.spec_window),
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::ShieldCheck,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "RESOLUTION & PARSEVAL",
                &format!("df = {:.5} {}", df_res, unit),
                &format!(
                    "Parseval rel diff: {:.2e}",
                    sp["parseval_rel_diff"].as_f64().unwrap_or(0.0)
                ),
            );
        });
        ui.add_space(10.0);

        let y_vals: Vec<f64> = if st.spec_log {
            amp.iter().map(|v| v.max(1e-9).log10()).collect()
        } else {
            amp.clone()
        };
        white_card(
            ui,
            SciIcon::Spectrum,
            ELECTRIC_BLUE,
            "Single-Sided Amplitude Spectrum |X(f)|",
            Some(&format!("Frequency unit: {}", unit)),
            |_| {},
            |ui| {
                Plot::new(("v2_fft_plot", &ctx.dataset_id))
                    .height(260.0)
                    .y_axis_min_width(56.0)
                    .legend(Legend::default())
                    .x_axis_label(format!("Frequency ({})", unit))
                    .y_axis_label(if st.spec_log {
                        "log10(|X(f)|)"
                    } else {
                        "Amplitude |X(f)|"
                    })
                    .show(ui, |plot| {
                        plot.line(
                            Line::new(PlotPoints::from(xy_points(&f, &y_vals)))
                                .name("Raw Spectrum")
                                .color(TRACE_SPECTRUM)
                                .width(1.8_f32),
                        );
                        if st.spec_data["filtered_spectrum"].is_object() {
                            let ff = f64_vec(&st.spec_data["filtered_spectrum"]["freq"]);
                            let fa = f64_vec(&st.spec_data["filtered_spectrum"]["amplitude"]);
                            let fy: Vec<f64> = if st.spec_log {
                                fa.iter().map(|v| v.max(1e-9).log10()).collect()
                            } else {
                                fa
                            };
                            plot.line(
                                Line::new(PlotPoints::from(xy_points(&ff, &fy)))
                                    .name(format!("Filtered ({})", st.filter_method))
                                    .color(TRACE_FILTERED)
                                    .width(1.8_f32),
                            );
                        }
                    });
            },
        );
    } else if empty_state_panel(
        ui,
        "Compute Verified Spectrum",
        &format!(
            "Configure window, detrending, and NFFT in the Right Inspector to evaluate Fourier spectrum in {}.",
            freq_unit
        ),
        &format!("Compute Spectrum ({})", freq_unit),
    ) {
        send_v2_spectrum(ctx, st, bridge);
    }

    if st.stft_data.is_object() {
        ui.add_space(10.0);
        let ts = f64_vec(&st.stft_data["time_s"]);
        let freqs = f64_vec(&st.stft_data["freq_hz"]);
        if let Some(rows) = st.stft_data["magnitude"].as_array() {
            white_card(
                ui,
                SciIcon::Layers,
                SCI_PURPLE,
                "STFT Spectrogram (Perceptually Uniform Viridis Colormap)",
                Some(&format!(
                    "nperseg = {}, {} time frames x {} freq bins",
                    st.stft_data["nperseg"].as_u64().unwrap_or(0),
                    ts.len(),
                    freqs.len()
                )),
                |ui| {
                    ui.label(RichText::new("Low").size(11.0).color(TEXT_MUTED));
                    for k in 0..8 {
                        let (r, _) =
                            ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                        ui.painter()
                            .rect_filled(r, 1.0, viridis_color(k as f32 / 7.0));
                    }
                    ui.label(RichText::new("High |S(t,f)|").size(11.0).color(TEXT_MUTED));
                },
                |ui| {
                    let max_t_bins = 60usize.min(ts.len().max(1));
                    let max_f_bins = 36usize.min(freqs.len().max(1));
                    let t_step = (ts.len() / max_t_bins).max(1);
                    let f_step = (freqs.len() / max_f_bins).max(1);
                    let mut vmax = 1e-12_f64;
                    for row in rows.iter().step_by(t_step) {
                        for &v in f64_vec(row).iter().step_by(f_step) {
                            if v.is_finite() && v > vmax {
                                vmax = v;
                            }
                        }
                    }
                    let dt = if ts.len() > 1 {
                        (ts[ts.len() - 1] - ts[0]) / (ts.len() - 1) as f64 * t_step as f64
                    } else {
                        1.0
                    };
                    let df = if freqs.len() > 1 {
                        (freqs[freqs.len() - 1] - freqs[0]) / (freqs.len() - 1) as f64
                            * f_step as f64
                    } else {
                        0.05
                    };
                    Plot::new(("v2_stft_heat", &ctx.dataset_id))
                        .height(220.0)
                        .y_axis_min_width(56.0)
                        .x_axis_label("Time (s)")
                        .y_axis_label("Frequency (Hz)")
                        .show(ui, |plot_ui| {
                            for (ti, row) in rows.iter().enumerate().step_by(t_step) {
                                let t0 = *ts.get(ti).unwrap_or(&0.0);
                                let vals = f64_vec(row);
                                for (fi, &val) in vals.iter().enumerate().step_by(f_step) {
                                    let f0 = *freqs.get(fi).unwrap_or(&0.0);
                                    let norm = ((val.max(0.0) / vmax).sqrt()) as f32;
                                    let col = viridis_color(norm);
                                    let quad = vec![
                                        [t0, f0],
                                        [t0 + dt, f0],
                                        [t0 + dt, f0 + df],
                                        [t0, f0 + df],
                                    ];
                                    plot_ui.polygon(
                                        Polygon::new(PlotPoints::from(quad))
                                            .fill_color(col)
                                            .stroke(egui::Stroke::new(0.2_f32, col)),
                                    );
                                }
                            }
                        });
                },
            );
        }
    }

    ui.add_space(8.0);
    education_note(
        ui,
        "edu_v2_spec",
        "Discrete Fourier Transform & Physical Resolution",
        "X[k] = sum_{n=0}^{N-1} w[n] x[n] exp(-j 2 pi k n / N)",
        "Physical frequency resolution is strictly df = fs / N_data. Zero-padding to NFFT > N_data interpolates the DTFT grid without resolving closer spectral peaks.",
        "Non-temporal datasets (NH3/H2 sample index, Staircase heater voltage) express spectral density in cycles/sample or cycles/V rather than Hz.",
    );
}

pub fn send_v2_spectrum(ctx: &ActiveDatasetContext, st: &V2DspState, bridge: &mut BackendBridge) {
    ctx.send(
        bridge,
        "compute_spectrum_v2",
        json!({
            "dataset_id": ctx.dataset_id,
            "recording_id": ctx.active_recording_id,
            "channel": st.ch_a,
            "window": st.spec_window,
            "detrend": st.spec_detrend,
            "nfft": if st.spec_nfft_pow2 { json!(2048) } else { Value::Null },
            "filter_method": st.filter_method,
        }),
    );
}

pub fn draw_v2_features(
    ui: &mut egui::Ui,
    ctx: &ActiveDatasetContext,
    st: &mut V2DspState,
    bridge: &mut BackendBridge,
) {
    let badge = ds_badge(ctx);
    page_header(
        ui,
        SciIcon::Cube,
        "Feature Extraction & Distribution Analysis",
        "Domain-verified statistical, derivative, AUC, and spectral centroid features",
        Some(&badge),
    );
    if ctx.is_blocked() {
        capability_notice(ui, &ctx.dataset_id, &ctx.status_reason);
        return;
    }

    if let Some(rows) = st.feat_data["rows"].as_array() {
        let deltas: Vec<Bar> = rows
            .iter()
            .take(40)
            .enumerate()
            .map(|(i, r)| Bar::new((i + 1) as f64, r["delta"].as_f64().unwrap_or(0.0)))
            .collect();

        white_card(
            ui,
            SciIcon::BarChart,
            ELECTRIC_BLUE,
            &format!("Peak-to-Peak Delta Distribution ({})", st.ch_a),
            Some(&format!("First {} recordings", deltas.len())),
            |_| {},
            |ui| {
                Plot::new(("v2_feat_bars", &ctx.dataset_id))
                    .height(195.0)
                    .y_axis_min_width(56.0)
                    .x_axis_label("Recording Index")
                    .y_axis_label("Response Span (Max - Min)")
                    .show(ui, |plot| {
                        plot.bar_chart(
                            BarChart::new(deltas)
                                .name("Delta Span")
                                .color(TRACE_SPECTRUM)
                                .width(0.65),
                        );
                    });
            },
        );
        ui.add_space(10.0);

        white_card(
            ui,
            SciIcon::Cube,
            DEEP_TEAL,
            &format!("Extracted Feature Matrix ({} recordings)", rows.len()),
            Some(&format!("Axis domain: {}", ctx.axis_type)),
            |_| {},
            |ui| {
                egui::ScrollArea::horizontal().show(ui, |ui| {
                    egui::Grid::new("v2_feat_tbl")
                        .striped(true)
                        .spacing([12.0, 4.0])
                        .show(ui, |ui| {
                            for h in [
                                "Recording ID",
                                "Class / Group",
                                "Channel",
                                "Mean",
                                "Std",
                                "Delta",
                                "AUC",
                                "Spectral Centroid",
                            ] {
                                ui.strong(h);
                            }
                            ui.end_row();
                            for r in rows.iter().take(35) {
                                ui.label(r["recording_id"].as_str().unwrap_or(""));
                                let lbl = r["class_label"].as_str().unwrap_or("");
                                ui.label(if lbl.is_empty() {
                                    r["group"].as_str().unwrap_or("-")
                                } else {
                                    lbl
                                });
                                ui.label(r["channel"].as_str().unwrap_or(""));
                                ui.monospace(format!("{:.4}", r["mean"].as_f64().unwrap_or(0.0)));
                                ui.monospace(format!("{:.4}", r["std"].as_f64().unwrap_or(0.0)));
                                ui.monospace(format!("{:.4}", r["delta"].as_f64().unwrap_or(0.0)));
                                ui.monospace(format!("{:.4}", r["auc"].as_f64().unwrap_or(0.0)));
                                if let Some(sc) = r["spectral_centroid"].as_f64() {
                                    ui.monospace(format!("{:.4}", sc));
                                } else {
                                    ui.label("N/A");
                                }
                                ui.end_row();
                            }
                        });
                });
            },
        );
    } else if empty_state_panel(
        ui,
        "Extract Domain-Calibrated Features",
        "Select sensor channel and recording limit in the Right Inspector to build the feature table in Python.",
        "Extract Features",
    ) {
        ctx.send(
            bridge,
            "extract_features_v2",
            json!({
                "dataset_id": ctx.dataset_id,
                "channel": st.ch_a,
                "max_recordings": st.feat_max_recs
            }),
        );
    }
}

pub fn draw_v2_pca(
    ui: &mut egui::Ui,
    ctx: &ActiveDatasetContext,
    st: &mut V2DspState,
    bridge: &mut BackendBridge,
) {
    let badge = ds_badge(ctx);
    page_header(
        ui,
        SciIcon::Scatter,
        "Principal Component Analysis (PCA)",
        "Multivariate sensor array projection (PC1 vs PC2) and explained variance profile",
        Some(&badge),
    );
    if ctx.is_blocked() {
        capability_notice(ui, &ctx.dataset_id, &ctx.status_reason);
        return;
    }

    if let Some(pts) = st.pca_data["points"].as_array() {
        let ev = f64_vec(&st.pca_data["explained_variance_ratio"]);
        let cum = f64_vec(&st.pca_data["cumulative_variance_ratio"]);
        let pc1 = ev.first().copied().unwrap_or(0.0) * 100.0;
        let pc2 = ev.get(1).copied().unwrap_or(0.0) * 100.0;

        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::Database,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "PROJECTED OBSERVATIONS",
                &format!("{} samples", pts.len()),
                "StandardScaler + SVD in Python",
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::Scatter,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "PC1 + PC2 VARIANCE",
                &format!("{:.1}%", pc1 + pc2),
                &format!("PC1: {:.1}% | PC2: {:.1}%", pc1, pc2),
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::Trend,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "CUMULATIVE VARIANCE",
                &format!("{:.1}%", cum.last().copied().unwrap_or(0.0) * 100.0),
                &format!("{} principal components", ev.len()),
            );
        });
        ui.add_space(10.0);

        let mut labels: Vec<String> = pts
            .iter()
            .filter_map(|pt| pt["label"].as_str().map(String::from))
            .collect();
        labels.sort();
        labels.dedup();
        let shapes = [
            MarkerShape::Circle,
            MarkerShape::Diamond,
            MarkerShape::Square,
            MarkerShape::Up,
            MarkerShape::Cross,
        ];

        white_card(
            ui,
            SciIcon::Scatter,
            ELECTRIC_BLUE,
            "PCA Score Space (PC1 vs PC2)",
            Some("Distinct color + marker shape per class/group"),
            |_| {},
            |ui| {
                Plot::new(("v2_pca_plot", &ctx.dataset_id))
                    .height(320.0)
                    .y_axis_min_width(56.0)
                    .legend(Legend::default())
                    .x_axis_label(format!("PC1 ({:.1}%)", pc1))
                    .y_axis_label(format!("PC2 ({:.1}%)", pc2))
                    .show(ui, |plot_ui| {
                        for (li, lbl) in labels.iter().take(20).enumerate() {
                            let coords: Vec<[f64; 2]> = pts
                                .iter()
                                .filter(|pt| pt["label"].as_str() == Some(lbl.as_str()))
                                .filter_map(|pt| Some([pt["pc1"].as_f64()?, pt["pc2"].as_f64()?]))
                                .collect();
                            plot_ui.points(
                                Points::new(PlotPoints::from(coords))
                                    .name(lbl)
                                    .color(series_color(li))
                                    .shape(shapes[li % shapes.len()])
                                    .radius(5.0_f32),
                            );
                        }
                    });
            },
        );
        ui.add_space(10.0);

        let bars: Vec<Bar> = ev
            .iter()
            .enumerate()
            .map(|(i, &v)| Bar::new((i + 1) as f64, v * 100.0))
            .collect();
        white_card(
            ui,
            SciIcon::BarChart,
            SCI_PURPLE,
            "Explained Variance Ratio (%)",
            None,
            |_| {},
            |ui| {
                Plot::new(("v2_pca_scree", &ctx.dataset_id))
                    .height(155.0)
                    .y_axis_min_width(56.0)
                    .x_axis_label("Component Index")
                    .y_axis_label("Variance (%)")
                    .show(ui, |plot| {
                        plot.bar_chart(
                            BarChart::new(bars)
                                .color(TRACE_FREQ_RESP)
                                .width(0.55)
                                .name("Variance (%)"),
                        );
                    });
            },
        );
    } else if empty_state_panel(
        ui,
        "Compute Multivariate PCA Projection",
        "Projects standardized multi-sensor summaries into orthogonal principal components in Python.",
        "Compute PCA Scores",
    ) {
        ctx.send(
            bridge,
            "run_pca_v2",
            json!({ "dataset_id": ctx.dataset_id, "n_components": st.pca_n_comp }),
        );
    }
}

pub fn draw_v2_ml_regression(
    ui: &mut egui::Ui,
    ctx: &ActiveDatasetContext,
    st: &mut V2DspState,
    bridge: &mut BackendBridge,
) {
    let badge = ds_badge(ctx);
    page_header(
        ui,
        SciIcon::Network,
        "Classification & Quantitative Regression",
        "Leakage-protected GroupKFold evaluation for eligible datasets",
        Some(&badge),
    );
    if ctx.is_blocked() {
        capability_notice(ui, &ctx.dataset_id, &ctx.status_reason);
        return;
    }

    let (cls_ok, cls_reason) = ctx.cap("classification");
    let (reg_ok, reg_reason) = ctx.cap("regression");

    if !cls_ok && !reg_ok {
        unsupported_state_card(
            ui,
            "Supervised Classification & Regression",
            &format!("{} | {}", cls_reason, reg_reason),
        );
        return;
    }

    if st.cls_data.is_object() {
        let acc = st.cls_data["accuracy"].as_f64().unwrap_or(0.0) * 100.0;
        let bacc = st.cls_data["balanced_accuracy"].as_f64().unwrap_or(0.0) * 100.0;
        let f1 = st.cls_data["f1_macro"].as_f64().unwrap_or(0.0) * 100.0;

        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::ShieldCheck,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "GROUPED ACCURACY",
                &format!("{:.2}%", acc),
                st.cls_data["model"].as_str().unwrap_or(""),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::Network,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "BALANCED ACCURACY",
                &format!("{:.2}%", bacc),
                st.cls_data["experiment"].as_str().unwrap_or(""),
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::BarChart,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "MACRO F1 SCORE",
                &format!("{:.2}%", f1),
                st.cls_data["leakage_status"]
                    .as_str()
                    .unwrap_or("Zero group leakage"),
            );
        });
        ui.add_space(10.0);
    }

    if st.reg_data.is_object() {
        let m = &st.reg_data["metrics"];
        let perm = &st.reg_data["permutation_baseline"];
        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::Trend,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "RMSE & MAE",
                &format!("RMSE {:.4}", m["rmse"].as_f64().unwrap_or(0.0)),
                &format!(
                    "MAE: {:.4} | Target: {}",
                    m["mae"].as_f64().unwrap_or(0.0),
                    st.reg_target
                ),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::Activity,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "R2 & PEARSON r",
                &format!("R2 = {:.4}", m["r2"].as_f64().unwrap_or(0.0)),
                &format!("r = {:.4}", m["pearson_r"].as_f64().unwrap_or(0.0)),
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::ShieldCheck,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "PERMUTATION SANITY",
                &format!("Perm R2 = {:.4}", perm["r2"].as_f64().unwrap_or(0.0)),
                st.reg_data["cv_protocol"].as_str().unwrap_or("GroupKFold"),
            );
        });
        ui.add_space(10.0);

        if let Some(folds) = st.reg_data["folds"].as_array() {
            let bars: Vec<Bar> = folds
                .iter()
                .map(|f| {
                    Bar::new(
                        f["fold"].as_f64().unwrap_or(0.0),
                        f["rmse"].as_f64().unwrap_or(0.0),
                    )
                })
                .collect();
            white_card(
                ui,
                SciIcon::BarChart,
                ELECTRIC_BLUE,
                "Cross-Validation Fold RMSE Profile",
                Some("Grouped held-out folds"),
                |_| {},
                |ui| {
                    Plot::new(("v2_reg_folds", &ctx.dataset_id))
                        .height(210.0)
                        .y_axis_min_width(56.0)
                        .x_axis_label("Fold Index")
                        .y_axis_label("Held-out RMSE")
                        .show(ui, |plot| {
                            plot.bar_chart(
                                BarChart::new(bars)
                                    .color(TRACE_SPECTRUM)
                                    .width(0.55)
                                    .name("Fold RMSE"),
                            );
                        });
                },
            );
        }
    }

    if !st.cls_data.is_object() && !st.reg_data.is_object() {
        let cta = if cls_ok {
            "Run Grouped Classification"
        } else {
            "Run Grouped Regression"
        };
        if empty_state_panel(
            ui,
            "Execute Leakage-Free Supervised Validation",
            "Use the Right Inspector to run grouped classification or target concentration/TVC regression.",
            cta,
        ) {
            if cls_ok {
                ctx.send(
                    bridge,
                    "run_classification_v2",
                    json!({
                        "dataset_id": ctx.dataset_id,
                        "model": st.ml_model,
                        "k": st.ml_k,
                        "use_spectral": st.ml_use_spectral
                    }),
                );
            } else if reg_ok {
                ctx.send(
                    bridge,
                    "run_regression_v2",
                    json!({
                        "dataset_id": ctx.dataset_id,
                        "target": st.reg_target,
                        "model": st.reg_model,
                        "alpha": st.reg_alpha
                    }),
                );
            }
        }
    }
}

/// Unified Right Parameter & Metrics Inspector for V2 DSP pages (PART 18, 19, 26, 27, 28, 31).
pub fn draw_v2_dsp_inspector(
    ui: &mut egui::Ui,
    page: Page,
    ctx: &ActiveDatasetContext,
    st: &mut V2DspState,
    bridge: &mut BackendBridge,
) {
    let busy = matches!(
        bridge.state,
        ConnectionState::Busy | ConnectionState::Connecting
    );

    match page {
        Page::DigitalFilter => {
            let (temp_ok, temp_reason) = ctx.cap("temporal_filtering");
            if cleaning_inspector_card(
                ui,
                "v2_cln",
                &mut st.cleaning,
                &["none", "difference", "relative", "zscore"],
            ) && !busy
                && !ctx.is_blocked()
            {
                send_v2_filter(ctx, st, bridge);
            }
            ui.add_space(8.0);

            inspector_card(ui, SciIcon::Gear, "STEP 2: DIGITAL FILTER", |ui| {
                let rec_m_opt = st.rec_data["recommended_method"].as_str().map(String::from);
                if let Some(rec_m) = rec_m_opt {
                    ui.horizontal_wrapped(|ui| {
                        pill_badge(
                            ui,
                            &format!("Recommended: {}", rec_m),
                            STATUS_OK_FG,
                            STATUS_OK_BG,
                            PASTEL_MINT_BORDER,
                        );
                        if rec_m != "raw"
                            && st.filter_method != rec_m
                            && ui.small_button("Use").clicked()
                        {
                            st.filter_method = rec_m;
                            send_v2_filter(ctx, st, bridge);
                        }
                    });
                    ui.add_space(4.0);
                } else {
                    pill_badge(
                        ui,
                        &format!("Axis: {} ({})", ctx.axis_type, ctx.axis_unit),
                        STATUS_INFO_FG,
                        STATUS_INFO_BG,
                        PASTEL_BLUE_BORDER,
                    );
                    ui.add_space(4.0);
                }

                ui.label(
                    RichText::new("Sensor Channel")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                egui::ComboBox::from_id_salt("v2_insp_df_ch")
                    .width(ui.available_width())
                    .selected_text(&st.ch_a)
                    .show_ui(ui, |ui| {
                        for c in &ctx.channels {
                            ui.selectable_value(&mut st.ch_a, c.clone(), c);
                        }
                    });

                ui.add_space(4.0);
                ui.label(
                    RichText::new("Filter Method")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                egui::ComboBox::from_id_salt("v2_insp_df_m")
                    .width(ui.available_width())
                    .selected_text(&st.filter_method)
                    .show_ui(ui, |ui| {
                        for (m, lbl) in [
                            ("savgol", "Savitzky-Golay"),
                            ("moving_average", "Moving Average"),
                            ("gaussian", "Gaussian Kernel"),
                            ("median", "Median (Nonlinear)"),
                            ("hampel", "Hampel Outlier (Nonlinear)"),
                            ("trimmed_mean", "Trimmed Mean"),
                            ("detrend", "Linear Detrend"),
                        ] {
                            ui.selectable_value(&mut st.filter_method, m.into(), lbl);
                        }
                        if temp_ok {
                            for (m, lbl) in [
                                ("fir_lowpass", "FIR Lowpass (Hz)"),
                                ("fir_highpass", "FIR Highpass (Hz)"),
                                ("fir_bandpass", "FIR Bandpass (Hz)"),
                                ("butterworth", "Butterworth Lowpass (Hz)"),
                                ("butter_highpass", "Butterworth Highpass (Hz)"),
                                ("butter_bandpass", "Butterworth Bandpass (Hz)"),
                            ] {
                                ui.selectable_value(&mut st.filter_method, m.into(), lbl);
                            }
                        }
                    });

                if !temp_ok {
                    ui.add_space(3.0);
                    ui.label(
                        RichText::new(format!("Hz IIR/FIR disabled: {}", temp_reason))
                            .size(11.0)
                            .color(STATUS_WARN_FG),
                    );
                }

                ui.add_space(6.0);
                let nyq = (0.5 * ctx.sampling_hz.unwrap_or(1.0)).max(1e-5);
                match st.filter_method.as_str() {
                    "moving_average" => {
                        odd_window_control(ui, "Window Length (odd)", &mut st.filter_window, 3, 51);
                        boundary_combo(ui, "v2_ma_b", &mut st.filter_boundary);
                        ui.checkbox(&mut st.filter_causal, "Causal mode");
                    }
                    "gaussian" => {
                        ui.label(
                            RichText::new("Gaussian Sigma")
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                        ui.add(egui::Slider::new(&mut st.filter_sigma, 0.5..=10.0));
                        boundary_combo(ui, "v2_ga_b", &mut st.filter_boundary);
                        ui.checkbox(&mut st.filter_causal, "Causal kernel");
                    }
                    "savgol" => {
                        odd_window_control(ui, "Window Length (odd)", &mut st.filter_window, 5, 51);
                        let max_p = (st.filter_window - 1).clamp(1, 5);
                        if st.filter_poly > max_p {
                            st.filter_poly = max_p;
                        }
                        ui.label(
                            RichText::new("Polynomial Order")
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                        ui.add(egui::Slider::new(&mut st.filter_poly, 1..=max_p));
                    }
                    "median" => {
                        odd_window_control(ui, "Median Window (odd)", &mut st.filter_window, 3, 41);
                    }
                    "hampel" => {
                        odd_window_control(ui, "Hampel Window (odd)", &mut st.filter_window, 3, 35);
                        ui.label(
                            RichText::new("Threshold n_sigma")
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                        ui.add(egui::Slider::new(&mut st.filter_n_sigma, 1.5..=6.0));
                    }
                    "trimmed_mean" => {
                        odd_window_control(ui, "Window Length (odd)", &mut st.filter_window, 5, 41);
                        ui.label(
                            RichText::new("Trim Fraction")
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                        ui.add(egui::Slider::new(&mut st.filter_trim, 0.05..=0.40));
                    }
                    "fir_lowpass" | "fir_highpass" => {
                        odd_window_control(ui, "Number of Taps M", &mut st.filter_numtaps, 11, 101);
                        ui.label(
                            RichText::new("Cutoff fc (Hz)")
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                        ui.add(egui::Slider::new(
                            &mut st.filter_cutoff,
                            (0.02 * nyq)..=(0.92 * nyq),
                        ));
                        ui.checkbox(&mut st.filter_causal, "Causal FIR");
                    }
                    "fir_bandpass" => {
                        odd_window_control(ui, "Number of Taps M", &mut st.filter_numtaps, 15, 101);
                        ui.label(
                            RichText::new("Lowcut (Hz)")
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                        ui.add(egui::Slider::new(
                            &mut st.filter_lowcut,
                            (0.02 * nyq)..=(0.45 * nyq),
                        ));
                        ui.label(
                            RichText::new("Highcut (Hz)")
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                        ui.add(egui::Slider::new(
                            &mut st.filter_highcut,
                            (0.20 * nyq)..=(0.92 * nyq),
                        ));
                    }
                    "butterworth" | "butter_highpass" => {
                        ui.label(RichText::new("Order N").size(12.0).color(TEXT_SECONDARY));
                        ui.add(egui::Slider::new(&mut st.filter_order, 1..=8));
                        ui.label(
                            RichText::new("Cutoff fc (Hz)")
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                        ui.add(egui::Slider::new(
                            &mut st.filter_cutoff,
                            (0.02 * nyq)..=(0.92 * nyq),
                        ));
                        ui.checkbox(&mut st.filter_zero_phase, "Zero-phase offline");
                    }
                    "butter_bandpass" => {
                        ui.label(RichText::new("Order N").size(12.0).color(TEXT_SECONDARY));
                        ui.add(egui::Slider::new(&mut st.filter_order, 1..=6));
                        ui.label(
                            RichText::new("Lowcut (Hz)")
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                        ui.add(egui::Slider::new(
                            &mut st.filter_lowcut,
                            (0.02 * nyq)..=(0.45 * nyq),
                        ));
                        ui.label(
                            RichText::new("Highcut (Hz)")
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                        ui.add(egui::Slider::new(
                            &mut st.filter_highcut,
                            (0.20 * nyq)..=(0.92 * nyq),
                        ));
                        ui.checkbox(&mut st.filter_zero_phase, "Zero-phase offline");
                    }
                    _ => {}
                }

                ui.add_space(10.0);
                ui.add_enabled_ui(!busy && !ctx.is_blocked(), |ui| {
                    if primary_gradient_button(ui, SciIcon::Play, "Apply Cleaning + Filter", true)
                        .clicked()
                    {
                        send_v2_filter(ctx, st, bridge);
                    }
                    ui.add_space(5.0);
                    if secondary_outline_button(ui, SciIcon::Compare, "Compare Filters", true)
                        .clicked()
                    {
                        ctx.send(
                            bridge,
                            "get_recommended_filters",
                            json!({
                                "dataset_id": ctx.dataset_id,
                                "recording_id": ctx.active_recording_id,
                                "channel": st.ch_a,
                            }),
                        );
                    }
                });
                ui.add_space(5.0);
                ui.horizontal(|ui| {
                    if ui.button("Reset All").clicked() {
                        st.init_defaults_for(ctx);
                        st.cleaning = CleaningConfig::default();
                        send_v2_filter(ctx, st, bridge);
                    }
                    if ui.button("Export PNG").clicked() {
                        ctx.send(
                            bridge,
                            "export_results_v2",
                            json!({
                                "dataset_id": ctx.dataset_id,
                                "recording_id": ctx.active_recording_id,
                                "channel": st.ch_a,
                                "invalid_policy": st.cleaning.invalid_policy,
                                "despike_method": st.cleaning.despike_method,
                                "despike_window": st.cleaning.despike_window,
                                "despike_k": st.cleaning.despike_k,
                                "despike_min_frac": st.cleaning.despike_min_frac,
                                "linear_detrend": st.cleaning.linear_detrend,
                                "baseline_method": st.cleaning.baseline_method,
                                "kind": "figure_filtered",
                                "method": st.filter_method,
                                "format": "png"
                            }),
                        );
                    }
                });
            });

            ui.add_space(10.0);
            inspector_card(ui, SciIcon::BarChart, "CLEANING & SIGNAL METRICS", |ui| {
                if st.filter_data.is_object() {
                    let m = &st.filter_data["metrics"];
                    let rep = &st.filter_data["cleaning_report"];
                    let rms_raw = m["rms_raw_uncleaned"].as_f64().unwrap_or(0.0);
                    let rms_cln = m["rms_cleaned"].as_f64().unwrap_or(rms_raw);
                    let rms_f = m["rms_filtered"].as_f64().unwrap_or(0.0);
                    let rough = m["roughness_ratio"].as_f64().unwrap_or(1.0);
                    let res_rms = m["residual_rmse"].as_f64().unwrap_or(0.0);
                    let pk_shift = m["peak_shift_samples"].as_i64().unwrap_or(0);
                    let pk_chg = m["peak_amplitude_change_pct"].as_f64().unwrap_or(0.0);
                    let auc_chg = m["auc_change_pct"].as_f64().unwrap_or(0.0);
                    let t_ms = m["time_ms"].as_f64().unwrap_or(0.0);
                    let n_val = m["n_valid"].as_u64().unwrap_or(0);
                    let n_inv = rep["n_invalid_repaired"].as_u64().unwrap_or(0);
                    let n_spk = rep["n_spikes_removed"].as_u64().unwrap_or(0);

                    metric_row(
                        ui,
                        "Invalid Fixed",
                        &format!("{}", n_inv),
                        "pts",
                        "Non-finite or invalid samples repaired in Step 1 Cleaning",
                        if n_inv > 0 {
                            MetricTone::Tradeoff
                        } else {
                            MetricTone::Good
                        },
                    );
                    metric_row(
                        ui,
                        "Spikes Cleaned",
                        &format!("{}", n_spk),
                        "pts",
                        "Outlier spikes removed in Step 1 before filtering",
                        if n_spk > 0 {
                            MetricTone::Good
                        } else {
                            MetricTone::Neutral
                        },
                    );
                    metric_row(
                        ui,
                        "RMS (Raw->Cln->Flt)",
                        &format!("{:.1}->{:.1}->{:.1}", rms_raw, rms_cln, rms_f),
                        "",
                        "Root-mean-square across Raw, Cleaned, and Filtered stages",
                        MetricTone::Neutral,
                    );
                    metric_row(
                        ui,
                        "Roughness Ratio",
                        &format!("{:.4}", rough),
                        "",
                        "Second-difference roughness ratio (filtered vs cleaned)",
                        if rough < 0.85 {
                            MetricTone::Good
                        } else {
                            MetricTone::Neutral
                        },
                    );
                    metric_row(
                        ui,
                        "Filter Residual RMS",
                        &format!("{:.4}", res_rms),
                        "",
                        "RMS of x_cleaned[n] - y_filtered[n]",
                        MetricTone::Neutral,
                    );
                    metric_row(
                        ui,
                        "Peak Shift",
                        &format!("{:+}", pk_shift),
                        "pts",
                        "Sample index shift of maximum excursion",
                        if pk_shift.abs() > 2 {
                            MetricTone::Tradeoff
                        } else {
                            MetricTone::Good
                        },
                    );
                    metric_row(
                        ui,
                        "Peak Amp. Change",
                        &format!("{:+.2}%", pk_chg),
                        "",
                        "Relative change in excursion amplitude",
                        if pk_chg.abs() > 8.0 {
                            MetricTone::Tradeoff
                        } else {
                            MetricTone::Good
                        },
                    );
                    metric_row(
                        ui,
                        "AUC Change",
                        &format!("{:+.2}%", auc_chg),
                        "",
                        "Relative change in trapezoid area",
                        MetricTone::Neutral,
                    );
                    metric_row(
                        ui,
                        "Samples / Runtime",
                        &format!("{} / {:.1}ms", n_val, t_ms),
                        "",
                        "Finite points processed & Python DSP execution duration",
                        MetricTone::Good,
                    );
                } else {
                    ui.label(
                        RichText::new(
                            "Run 'Apply Cleaning + Filter' to view 3-stage audit metrics.",
                        )
                        .size(12.0)
                        .color(TEXT_MUTED),
                    );
                }
            });
        }
        Page::SignalOps => {
            inspector_card(ui, SciIcon::Gear, "SIGNAL OPERATION CONTROLS", |ui| {
                ui.label(RichText::new("Channel A").size(12.0).color(TEXT_SECONDARY));
                egui::ComboBox::from_id_salt("v2_i_soa")
                    .width(ui.available_width())
                    .selected_text(&st.ch_a)
                    .show_ui(ui, |ui| {
                        for c in &ctx.channels {
                            ui.selectable_value(&mut st.ch_a, c.clone(), c);
                        }
                    });
                ui.label(RichText::new("Channel B").size(12.0).color(TEXT_SECONDARY));
                egui::ComboBox::from_id_salt("v2_i_sob")
                    .width(ui.available_width())
                    .selected_text(&st.ch_b)
                    .show_ui(ui, |ui| {
                        for c in &ctx.channels {
                            ui.selectable_value(&mut st.ch_b, c.clone(), c);
                        }
                    });
                ui.label(RichText::new("Operation").size(12.0).color(TEXT_SECONDARY));
                egui::ComboBox::from_id_salt("v2_i_soop")
                    .width(ui.available_width())
                    .selected_text(&st.op)
                    .show_ui(ui, |ui| {
                        for op in [
                            "addition",
                            "subtraction",
                            "multiplication",
                            "weighted",
                            "temporal_difference",
                        ] {
                            ui.selectable_value(&mut st.op, op.into(), op);
                        }
                    });
                if st.op == "weighted" {
                    ui.add(egui::Slider::new(&mut st.weight_a, -5.0..=5.0).text("a"));
                    ui.add(egui::Slider::new(&mut st.weight_b, -5.0..=5.0).text("b"));
                }
                ui.checkbox(&mut st.standardize, "Standardize (z-score)");
                ui.add_space(8.0);
                if primary_gradient_button(ui, SciIcon::Play, "Compute Operation", true).clicked() {
                    ctx.send(
                        bridge,
                        "run_signal_operation_v2",
                        json!({
                            "dataset_id": ctx.dataset_id,
                            "recording_id": ctx.active_recording_id,
                            "channel_a": st.ch_a,
                            "channel_b": st.ch_b,
                            "operation": st.op,
                            "a": st.weight_a,
                            "b": st.weight_b,
                            "standardize": st.standardize,
                        }),
                    );
                }
            });
        }
        Page::Convolution => {
            let (temp_ok, _) = ctx.cap("temporal_filtering");
            inspector_card(ui, SciIcon::Gear, "CONVOLUTION INSPECTOR", |ui| {
                ui.label(RichText::new("Channel").size(12.0).color(TEXT_SECONDARY));
                egui::ComboBox::from_id_salt("v2_i_cvch")
                    .width(ui.available_width())
                    .selected_text(&st.ch_a)
                    .show_ui(ui, |ui| {
                        for c in &ctx.channels {
                            ui.selectable_value(&mut st.ch_a, c.clone(), c);
                        }
                    });
                ui.label(
                    RichText::new("Kernel Family")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                egui::ComboBox::from_id_salt("v2_i_cvk")
                    .width(ui.available_width())
                    .selected_text(&st.conv_kernel)
                    .show_ui(ui, |ui| {
                        for k in [
                            "moving_average",
                            "gaussian",
                            "savgol_smooth",
                            "first_derivative",
                            "savgol_deriv",
                        ] {
                            ui.selectable_value(&mut st.conv_kernel, k.into(), k);
                        }
                        if temp_ok {
                            ui.selectable_value(
                                &mut st.conv_kernel,
                                "fir_lowpass".into(),
                                "fir_lowpass (Hz)",
                            );
                        }
                    });
                odd_window_control(ui, "Kernel Length M", &mut st.conv_len, 3, 51);
                if st.conv_kernel == "gaussian" {
                    ui.add(egui::Slider::new(&mut st.conv_sigma, 0.5..=8.0).text("sigma"));
                }
                ui.label(RichText::new("Mode").size(12.0).color(TEXT_SECONDARY));
                egui::ComboBox::from_id_salt("v2_i_cvm")
                    .width(ui.available_width())
                    .selected_text(&st.conv_mode)
                    .show_ui(ui, |ui| {
                        for m in ["full", "same", "valid"] {
                            ui.selectable_value(&mut st.conv_mode, m.into(), m);
                        }
                    });
                boundary_combo(ui, "v2_i_cvb", &mut st.conv_boundary);
                ui.add_space(8.0);
                if primary_gradient_button(ui, SciIcon::Play, "Run Convolution", true).clicked() {
                    ctx.send(
                        bridge,
                        "run_convolution_v2",
                        json!({
                            "dataset_id": ctx.dataset_id,
                            "recording_id": ctx.active_recording_id,
                            "channel": st.ch_a,
                            "kernel_type": st.conv_kernel,
                            "kernel_length": st.conv_len,
                            "sigma": st.conv_sigma,
                            "polyorder": st.conv_poly,
                            "mode": st.conv_mode,
                            "boundary": st.conv_boundary,
                        }),
                    );
                }
            });
        }
        Page::Frequency => {
            let (stft_ok, stft_reason) = ctx.cap("stft");
            let funit = ctx.frequency_unit.as_deref().unwrap_or("disabled");
            inspector_card(ui, SciIcon::Gear, "SPECTRAL INSPECTOR", |ui| {
                ui.label(RichText::new("Channel").size(12.0).color(TEXT_SECONDARY));
                egui::ComboBox::from_id_salt("v2_i_fqch")
                    .width(ui.available_width())
                    .selected_text(&st.ch_a)
                    .show_ui(ui, |ui| {
                        for c in &ctx.channels {
                            ui.selectable_value(&mut st.ch_a, c.clone(), c);
                        }
                    });
                ui.label(
                    RichText::new("Window Function")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                egui::ComboBox::from_id_salt("v2_i_fqw")
                    .width(ui.available_width())
                    .selected_text(&st.spec_window)
                    .show_ui(ui, |ui| {
                        for w in ["hann", "hamming", "blackman", "rectangular"] {
                            ui.selectable_value(&mut st.spec_window, w.into(), w);
                        }
                    });
                ui.label(RichText::new("Detrending").size(12.0).color(TEXT_SECONDARY));
                egui::ComboBox::from_id_salt("v2_i_fqd")
                    .width(ui.available_width())
                    .selected_text(&st.spec_detrend)
                    .show_ui(ui, |ui| {
                        for d in ["constant", "linear", "none"] {
                            ui.selectable_value(&mut st.spec_detrend, d.into(), d);
                        }
                    });
                ui.checkbox(&mut st.spec_nfft_pow2, "Zero-pad to NFFT = 2048");
                ui.checkbox(&mut st.spec_log, "Log10 amplitude axis");
                ui.add_space(6.0);
                if primary_gradient_button(
                    ui,
                    SciIcon::Play,
                    &format!("Compute Spectrum ({})", funit),
                    true,
                )
                .clicked()
                {
                    send_v2_spectrum(ctx, st, bridge);
                }
                ui.add_space(6.0);
                if stft_ok {
                    ui.add(egui::Slider::new(&mut st.stft_nperseg, 16..=256).text("STFT win"));
                    if secondary_outline_button(ui, SciIcon::Layers, "Compute STFT", true).clicked()
                    {
                        ctx.send(
                            bridge,
                            "compute_stft_v2",
                            json!({
                                "dataset_id": ctx.dataset_id,
                                "recording_id": ctx.active_recording_id,
                                "channel": st.ch_a,
                                "window": st.spec_window,
                                "nperseg": st.stft_nperseg,
                                "overlap": st.stft_overlap,
                            }),
                        );
                    }
                } else {
                    ui.label(
                        RichText::new(format!("STFT unavailable: {}", stft_reason))
                            .size(11.0)
                            .color(STATUS_WARN_FG),
                    );
                }
            });
        }
        Page::Features => {
            inspector_card(ui, SciIcon::Gear, "FEATURE SETTINGS", |ui| {
                ui.label(
                    RichText::new("Sensor Channel")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                egui::ComboBox::from_id_salt("v2_i_fech")
                    .width(ui.available_width())
                    .selected_text(&st.ch_a)
                    .show_ui(ui, |ui| {
                        for c in &ctx.channels {
                            ui.selectable_value(&mut st.ch_a, c.clone(), c);
                        }
                    });
                ui.add(egui::Slider::new(&mut st.feat_max_recs, 10..=420).text("Max Recs"));
                ui.add_space(8.0);
                if primary_gradient_button(ui, SciIcon::Play, "Extract Features", true).clicked() {
                    ctx.send(
                        bridge,
                        "extract_features_v2",
                        json!({
                            "dataset_id": ctx.dataset_id,
                            "channel": st.ch_a,
                            "max_recordings": st.feat_max_recs
                        }),
                    );
                }
                ui.add_space(5.0);
                if secondary_outline_button(ui, SciIcon::Download, "Export Feature CSV", true)
                    .clicked()
                {
                    ctx.send(
                        bridge,
                        "export_results_v2",
                        json!({
                            "dataset_id": ctx.dataset_id,
                            "channel": st.ch_a,
                            "kind": "features_csv"
                        }),
                    );
                }
            });
        }
        Page::Pca => {
            inspector_card(ui, SciIcon::Gear, "PCA CONFIGURATION", |ui| {
                ui.add(egui::Slider::new(&mut st.pca_n_comp, 2..=6).text("Components"));
                ui.label(
                    RichText::new("Scaling: StandardScaler (zero mean, unit variance)")
                        .size(11.5)
                        .color(TEXT_MUTED),
                );
                ui.add_space(8.0);
                if primary_gradient_button(ui, SciIcon::Play, "Compute PCA", true).clicked() {
                    ctx.send(
                        bridge,
                        "run_pca_v2",
                        json!({
                            "dataset_id": ctx.dataset_id,
                            "n_components": st.pca_n_comp
                        }),
                    );
                }
            });
        }
        Page::Classification => {
            let (cls_ok, _) = ctx.cap("classification");
            let (reg_ok, _) = ctx.cap("regression");
            inspector_card(ui, SciIcon::Gear, "EVALUATION PROTOCOL", |ui| {
                if cls_ok {
                    ui.label(RichText::new("Classifier").size(12.0).color(TEXT_SECONDARY));
                    egui::ComboBox::from_id_salt("v2_i_clfm")
                        .width(ui.available_width())
                        .selected_text(&st.ml_model)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut st.ml_model, "lda".into(), "LDA");
                            ui.selectable_value(&mut st.ml_model, "knn".into(), "k-NN");
                        });
                    if st.ml_model == "knn" {
                        ui.add(egui::Slider::new(&mut st.ml_k, 1..=15).text("k"));
                    }
                    ui.checkbox(&mut st.ml_use_spectral, "Include spectral features");
                    ui.add_space(6.0);
                    if primary_gradient_button(ui, SciIcon::Play, "Run Classification", true)
                        .clicked()
                    {
                        ctx.send(
                            bridge,
                            "run_classification_v2",
                            json!({
                                "dataset_id": ctx.dataset_id,
                                "model": st.ml_model,
                                "k": st.ml_k,
                                "use_spectral": st.ml_use_spectral
                            }),
                        );
                    }
                    ui.add_space(8.0);
                }
                if reg_ok {
                    ui.label(
                        RichText::new("Regression Target")
                            .size(12.0)
                            .color(TEXT_SECONDARY),
                    );
                    egui::ComboBox::from_id_salt("v2_i_regt")
                        .width(ui.available_width())
                        .selected_text(&st.reg_target)
                        .show_ui(ui, |ui| {
                            if ctx.dataset_id == "beef" {
                                ui.selectable_value(&mut st.reg_target, "TVC".into(), "TVC");
                            } else {
                                ui.selectable_value(&mut st.reg_target, "Gas A".into(), "Gas A");
                                ui.selectable_value(&mut st.reg_target, "Gas B".into(), "Gas B");
                            }
                        });
                    ui.add(egui::Slider::new(&mut st.reg_alpha, 0.1..=10.0).text("Ridge alpha"));
                    ui.add_space(6.0);
                    if secondary_outline_button(ui, SciIcon::Trend, "Run Ridge Regression", true)
                        .clicked()
                    {
                        ctx.send(
                            bridge,
                            "run_regression_v2",
                            json!({
                                "dataset_id": ctx.dataset_id,
                                "target": st.reg_target,
                                "model": st.reg_model,
                                "alpha": st.reg_alpha
                            }),
                        );
                    }
                }
            });
        }
        _ => {}
    }
}
