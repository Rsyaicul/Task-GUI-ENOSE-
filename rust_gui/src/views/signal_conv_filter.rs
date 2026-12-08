use egui::{Id, RichText};
use egui_plot::{Legend, Line, MarkerShape, Plot, PlotPoints, Points};
use serde_json::{json, Value};

use crate::backend_bridge::{BackendBridge, ConnectionState};
use crate::components::{
    cleaning_inspector_card, education_note, inspector_card, metric_row, page_header,
    pastel_summary_card, pill_badge, pipeline_stepper_bar, primary_gradient_button,
    secondary_outline_button, white_card, CleaningConfig, FilterViewStage, MetricTone,
};
use crate::icons::SciIcon;
use crate::models::Page;
use crate::theme::{
    DEEP_TEAL, ELECTRIC_BLUE, PASTEL_AMBER_BG, PASTEL_AMBER_BORDER, PASTEL_BLUE_BG,
    PASTEL_BLUE_BORDER, PASTEL_LAVENDER_BG, PASTEL_LAVENDER_BORDER, PASTEL_MINT_BG,
    PASTEL_MINT_BORDER, SCI_PURPLE, SIGNAL_ORANGE, SKY_COBALT, STATUS_INFO_BG, STATUS_INFO_FG,
    STATUS_WARN_FG, TEXT_MUTED, TEXT_SECONDARY, TRACE_CLEANED, TRACE_CLEAN_DELTA, TRACE_FILTERED,
    TRACE_FREQ_RESP, TRACE_OUTLIER, TRACE_RAW, TRACE_RESIDUAL, TRACE_SECONDARY, TRACE_SPECTRUM,
};
use crate::views::{empty_state_panel, f64_vec, xy_points};

pub struct SignalOpsState {
    pub recording_id: String,
    pub channel_a: String,
    pub channel_b: String,
    pub operation: String,
    pub weight_a: f64,
    pub weight_b: f64,
    pub standardize: bool,
    pub data: Value,
}

impl Default for SignalOpsState {
    fn default() -> Self {
        Self {
            recording_id: "20211210-anqi-100ppm-1".into(),
            channel_a: "G01".into(),
            channel_b: "G06".into(),
            operation: "addition".into(),
            weight_a: 0.5,
            weight_b: 0.5,
            standardize: true,
            data: Value::Null,
        }
    }
}

pub fn draw_signal_ops(
    ui: &mut egui::Ui,
    st: &mut SignalOpsState,
    default_rec: &str,
    bridge: &mut BackendBridge,
) {
    if st.recording_id.is_empty() {
        st.recording_id = default_rec.to_string();
    }
    page_header(
        ui,
        SciIcon::Activity,
        "Signal Operations Laboratory",
        "Algebraic multichannel signal combination, scaling, and first-difference analysis",
        Some("07 Calibration Chemicals"),
    );

    if st.data.is_object() {
        let eq = st.data["equation"].as_str().unwrap_or("");
        let corr = st.data["correlation"].as_f64();
        let t = f64_vec(&st.data["time_s"]);
        let x = f64_vec(&st.data["x"]);
        let z = f64_vec(&st.data["z"]);
        let y = f64_vec(&st.data["y"]);

        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::Activity,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "ACTIVE EQUATION",
                if eq.is_empty() { "y[n]" } else { eq },
                &format!("Recording: {}", st.recording_id),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::Layers,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "INPUT CHANNELS",
                &format!("{} & {}", st.channel_a, st.channel_b),
                if st.standardize {
                    "Z-score normalized (dimensionless)"
                } else {
                    "Raw sensor units"
                },
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::Trend,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "PEARSON CORRELATION",
                &corr
                    .map(|r| format!("r = {:.4}", r))
                    .unwrap_or_else(|| "N/A (single input)".into()),
                &format!("N = {} samples (1.0 Hz)", x.len()),
            );
        });
        ui.add_space(10.0);

        let link_id = Id::new("cal_sig_ops_axis");
        white_card(
            ui,
            SciIcon::Layers,
            ELECTRIC_BLUE,
            "Input Sensor Signals (x[n] and z[n])",
            Some("Synchronized time axis"),
            |_| {},
            |ui| {
                Plot::new("so_in_plot")
                    .height(210.0)
                    .y_axis_min_width(56.0)
                    .link_axis(link_id, true, false)
                    .legend(Legend::default())
                    .x_axis_label("Time (s)")
                    .y_axis_label(if st.standardize { "z-score" } else { "Sensor Response" })
                    .show(ui, |plot_ui| {
                        plot_ui.line(
                            Line::new(PlotPoints::from(xy_points(&t, &x)))
                                .name(format!("Input A ({})", st.channel_a))
                                .color(TRACE_SPECTRUM)
                                .width(1.5_f32),
                        );
                        if !z.is_empty() {
                            plot_ui.line(
                                Line::new(PlotPoints::from(xy_points(&t, &z)))
                                    .name(format!("Input B ({})", st.channel_b))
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
            "Resulting Output Signal y[n]",
            Some(eq),
            |_| {},
            |ui| {
                Plot::new("so_out_plot")
                    .height(230.0)
                    .y_axis_min_width(56.0)
                    .link_axis(link_id, true, false)
                    .legend(Legend::default())
                    .x_axis_label("Time (s)")
                    .y_axis_label("Output Amplitude")
                    .show(ui, |plot_ui| {
                        plot_ui.line(
                            Line::new(PlotPoints::from(xy_points(&t, &y)))
                                .name("Result y[n]")
                                .color(TRACE_FILTERED)
                                .width(2.0_f32),
                        );
                    });
            },
        );
    } else if empty_state_panel(
        ui,
        "Select Channels and Compute Signal Operation",
        "Configure Channel A, Channel B, and operation mode in the Right Inspector to evaluate y[n] in Python.",
        "Compute Operation",
    ) {
        send_cal_signal_op(st, bridge);
    }

    ui.add_space(8.0);
    education_note(
        ui,
        "edu_cal_sigops",
        "Discrete-Time Signal Algebra",
        "y[n] = a * x[n] + b * z[n]  |  dy[n] = x[n] - x[n-1]",
        "Combines synchronous MOX gas channels to suppress common-mode humidity/temperature drift or emphasize transient adsorption slopes.",
        "Direct addition/subtraction across uncalibrated channels requires identical physical units or z-score standardization.",
    );
}

pub fn send_cal_signal_op(st: &SignalOpsState, bridge: &mut BackendBridge) {
    bridge.send(
        "run_signal_operation",
        json!({
            "recording_id": st.recording_id,
            "channel_a": st.channel_a,
            "channel_b": st.channel_b,
            "operation": st.operation,
            "a": st.weight_a,
            "b": st.weight_b,
            "standardize": st.standardize
        }),
    );
}

pub fn draw_signal_ops_inspector(
    ui: &mut egui::Ui,
    st: &mut SignalOpsState,
    bridge: &mut BackendBridge,
) {
    let mut trigger = false;
    inspector_card(ui, SciIcon::Gear, "OPERATION PARAMETERS", |ui| {
        ui.label(
            RichText::new("Input Channel A")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_so_cha")
            .width(ui.available_width())
            .selected_text(&st.channel_a)
            .show_ui(ui, |ui| {
                for i in 1..=39 {
                    let c = format!("G{:02}", i);
                    if ui
                        .selectable_value(&mut st.channel_a, c.clone(), &c)
                        .changed()
                    {
                        trigger = true;
                    }
                }
            });
        ui.add_space(4.0);
        ui.label(
            RichText::new("Input Channel B")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_so_chb")
            .width(ui.available_width())
            .selected_text(&st.channel_b)
            .show_ui(ui, |ui| {
                for i in 1..=39 {
                    let c = format!("G{:02}", i);
                    if ui
                        .selectable_value(&mut st.channel_b, c.clone(), &c)
                        .changed()
                    {
                        trigger = true;
                    }
                }
            });
        ui.add_space(4.0);
        ui.label(
            RichText::new("Algebraic Operation")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_so_op")
            .width(ui.available_width())
            .selected_text(&st.operation)
            .show_ui(ui, |ui| {
                for op in [
                    "addition",
                    "subtraction",
                    "multiplication",
                    "weighted",
                    "temporal_difference",
                ] {
                    if ui
                        .selectable_value(&mut st.operation, op.into(), op)
                        .changed()
                    {
                        trigger = true;
                    }
                }
            });
        if st.operation == "weighted" {
            ui.add_space(4.0);
            ui.label(RichText::new("Weight a").size(12.0).color(TEXT_SECONDARY));
            if ui
                .add(egui::Slider::new(&mut st.weight_a, -5.0..=5.0))
                .changed()
            {
                trigger = true;
            }
            ui.label(RichText::new("Weight b").size(12.0).color(TEXT_SECONDARY));
            if ui
                .add(egui::Slider::new(&mut st.weight_b, -5.0..=5.0))
                .changed()
            {
                trigger = true;
            }
        }
        ui.add_space(4.0);
        if ui
            .checkbox(&mut st.standardize, "Standardize inputs (z-score)")
            .changed()
        {
            trigger = true;
        }
        ui.add_space(8.0);
        if primary_gradient_button(ui, SciIcon::Play, "Compute Operation", true).clicked()
            || trigger
        {
            send_cal_signal_op(st, bridge);
        }
    });

    ui.add_space(10.0);
    inspector_card(ui, SciIcon::BarChart, "NUMERICAL SUMMARY", |ui| {
        if st.data.is_object() {
            let y = f64_vec(&st.data["y"]);
            let mean = if y.is_empty() {
                0.0
            } else {
                y.iter().sum::<f64>() / y.len() as f64
            };
            metric_row(
                ui,
                "Samples N",
                &format!("{}", y.len()),
                "pts",
                "Length of output sequence y[n]",
                MetricTone::Neutral,
            );
            metric_row(
                ui,
                "Output Mean",
                &format!("{:.4}", mean),
                "",
                "Arithmetic mean of y[n]",
                MetricTone::Neutral,
            );
            if let Some(r) = st.data["correlation"].as_f64() {
                metric_row(
                    ui,
                    "Pearson r",
                    &format!("{:.4}", r),
                    "",
                    "Linear correlation between x[n] and z[n]",
                    MetricTone::Neutral,
                );
            }
        } else {
            ui.label(
                RichText::new("No operation evaluated yet.")
                    .size(12.0)
                    .color(TEXT_MUTED),
            );
        }
    });
}

pub struct ConvolutionState {
    pub recording_id: String,
    pub channel: String,
    pub kernel_type: String,
    pub kernel_length: i32,
    pub sigma: f64,
    pub polyorder: i32,
    pub mode: String,
    pub boundary: String,
    pub use_synthetic: bool,
    pub data: Value,
}

impl Default for ConvolutionState {
    fn default() -> Self {
        Self {
            recording_id: "20211210-anqi-100ppm-1".into(),
            channel: "G01".into(),
            kernel_type: "moving_average".into(),
            kernel_length: 15,
            sigma: 3.0,
            polyorder: 2,
            mode: "same".into(),
            boundary: "reflect".into(),
            use_synthetic: false,
            data: Value::Null,
        }
    }
}

pub fn send_cal_convolution(st: &ConvolutionState, bridge: &mut BackendBridge) {
    let mut params = json!({
        "recording_id": st.recording_id,
        "channel": st.channel,
        "kernel_type": st.kernel_type,
        "kernel_length": st.kernel_length,
        "sigma": st.sigma,
        "polyorder": st.polyorder,
        "mode": st.mode,
        "boundary": st.boundary,
    });
    if st.use_synthetic {
        params["synthetic_x"] = json!([1.0, 2.0, 3.0, 2.0, 1.0]);
    }
    bridge.send("run_convolution", params);
}

pub fn draw_convolution(ui: &mut egui::Ui, st: &mut ConvolutionState, bridge: &mut BackendBridge) {
    page_header(
        ui,
        SciIcon::Layers,
        "Discrete Convolution Laboratory",
        "Direct shift-multiply-accumulate y[n] = sum_k x[k] h[n - k] with impulse & frequency inspection",
        Some("07 Calibration Chemicals"),
    );

    if st.data.is_object() {
        let delay = st.data["delay_samples"].as_f64().unwrap_or(0.0);
        let klen = st.data["kernel_length"].as_u64().unwrap_or(0);
        let tin = f64_vec(&st.data["time_in"]);
        let x = f64_vec(&st.data["x"]);
        let tout = f64_vec(&st.data["time_out"]);
        let y = f64_vec(&st.data["y"]);
        let k = f64_vec(&st.data["kernel"]);
        let kidx: Vec<f64> = (0..k.len()).map(|i| i as f64).collect();

        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::Layers,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "KERNEL LENGTH M",
                &format!("{} taps", klen),
                &format!("Kernel: {}", st.kernel_type),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::Activity,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "DIMENSIONS",
                &format!("N={} -> Y={}", x.len(), y.len()),
                &format!("Mode: {} | Boundary: {}", st.mode, st.boundary),
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::Trend,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "NOMINAL GROUP DELAY",
                &format!("{:.1} samples", delay),
                "Centered 'same' mode is offline non-causal",
            );
        });
        ui.add_space(10.0);

        white_card(
            ui,
            SciIcon::Activity,
            ELECTRIC_BLUE,
            "Input x[n] vs Convolution Output y[n]",
            Some("Blue = Input, Turquoise = Convolved Output"),
            |_| {},
            |ui| {
                Plot::new("conv_out_plot")
                    .height(250.0)
                    .y_axis_min_width(56.0)
                    .legend(Legend::default())
                    .x_axis_label("Time / Index")
                    .y_axis_label("Amplitude")
                    .show(ui, |plot_ui| {
                        plot_ui.line(
                            Line::new(PlotPoints::from(xy_points(&tin, &x)))
                                .name("Input x[n]")
                                .color(TRACE_SPECTRUM)
                                .width(1.3_f32),
                        );
                        plot_ui.line(
                            Line::new(PlotPoints::from(xy_points(&tout, &y)))
                                .name("Output y[n]")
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
                "Impulse Response Kernel h[k]",
                None,
                |_| {},
                |ui| {
                    Plot::new("conv_kernel_plot")
                        .height(185.0)
                        .y_axis_min_width(56.0)
                        .x_axis_label("Tap Index k")
                        .y_axis_label("h[k]")
                        .show(ui, |plot_ui| {
                            plot_ui.line(
                                Line::new(PlotPoints::from(xy_points(&kidx, &k)))
                                    .name("Kernel h[k]")
                                    .color(TRACE_FREQ_RESP)
                                    .width(1.9_f32),
                            );
                        });
                },
            );
            let f = f64_vec(&st.data["freq_response"]["freq_hz"]);
            let db = f64_vec(&st.data["freq_response"]["magnitude_db"]);
            white_card(
                &mut cols[1],
                SciIcon::Spectrum,
                ELECTRIC_BLUE,
                "Kernel Magnitude Response |H(f)|",
                Some("dB"),
                |_| {},
                |ui| {
                    Plot::new("conv_freq_plot")
                        .height(185.0)
                        .y_axis_min_width(56.0)
                        .x_axis_label("Frequency (Hz)")
                        .y_axis_label("Magnitude (dB)")
                        .show(ui, |plot_ui| {
                            plot_ui.line(
                                Line::new(PlotPoints::from(xy_points(&f, &db)))
                                    .name("|H(f)| dB")
                                    .color(TRACE_SPECTRUM)
                                    .width(1.8_f32),
                            );
                        });
                },
            );
        });
    } else if empty_state_panel(
        ui,
        "Run Discrete Convolution",
        "Select kernel family, tap length M, and boundary handling in the Right Inspector.",
        "Run Convolution",
    ) {
        send_cal_convolution(st, bridge);
    }

    ui.add_space(8.0);
    education_note(
        ui,
        "edu_cal_conv",
        "Discrete Linear Convolution",
        "y[n] = (x * h)[n] = sum_{k=0}^{M-1} h[k] x[n - k]",
        "Full mode produces N + M - 1 samples; 'same' extracts the central N samples; 'valid' retains N - M + 1 interior samples free of boundary padding.",
        "Zero-padding an uncentered baseline signal introduces step transients at the edges; reflect/edge padding mitigates boundary ringing.",
    );
}

pub fn draw_convolution_inspector(
    ui: &mut egui::Ui,
    st: &mut ConvolutionState,
    bridge: &mut BackendBridge,
) {
    let mut trigger = false;
    inspector_card(ui, SciIcon::Gear, "KERNEL INSPECTOR", |ui| {
        ui.label(
            RichText::new("Sensor Channel")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_cv_ch")
            .width(ui.available_width())
            .selected_text(&st.channel)
            .show_ui(ui, |ui| {
                for i in 1..=39 {
                    let c = format!("G{:02}", i);
                    if ui
                        .selectable_value(&mut st.channel, c.clone(), &c)
                        .changed()
                    {
                        trigger = true;
                    }
                }
            });
        ui.add_space(4.0);
        ui.label(
            RichText::new("Kernel Type")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_cv_k")
            .width(ui.available_width())
            .selected_text(&st.kernel_type)
            .show_ui(ui, |ui| {
                for k in [
                    "moving_average",
                    "gaussian",
                    "savgol_smooth",
                    "first_derivative",
                    "savgol_deriv",
                    "fir_lowpass",
                ] {
                    if ui
                        .selectable_value(&mut st.kernel_type, k.into(), k)
                        .changed()
                    {
                        trigger = true;
                    }
                }
            });
        ui.add_space(4.0);
        ui.label(
            RichText::new("Kernel Length M")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        if ui
            .add(egui::Slider::new(&mut st.kernel_length, 3..=61))
            .changed()
        {
            trigger = true;
        }
        if st.kernel_type == "gaussian" {
            ui.label(
                RichText::new("Gaussian Sigma")
                    .size(12.0)
                    .color(TEXT_SECONDARY),
            );
            if ui
                .add(egui::Slider::new(&mut st.sigma, 0.5..=10.0))
                .changed()
            {
                trigger = true;
            }
        }
        if st.kernel_type.starts_with("savgol") {
            ui.label(
                RichText::new("Polynomial Order")
                    .size(12.0)
                    .color(TEXT_SECONDARY),
            );
            if ui
                .add(egui::Slider::new(&mut st.polyorder, 1..=5))
                .changed()
            {
                trigger = true;
            }
        }
        ui.add_space(4.0);
        ui.label(
            RichText::new("Output Mode")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_cv_m")
            .width(ui.available_width())
            .selected_text(&st.mode)
            .show_ui(ui, |ui| {
                for m in ["full", "same", "valid"] {
                    if ui.selectable_value(&mut st.mode, m.into(), m).changed() {
                        trigger = true;
                    }
                }
            });
        ui.label(
            RichText::new("Boundary Handling")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_cv_b")
            .width(ui.available_width())
            .selected_text(&st.boundary)
            .show_ui(ui, |ui| {
                for b in ["reflect", "edge", "zero", "odd"] {
                    if ui.selectable_value(&mut st.boundary, b.into(), b).changed() {
                        trigger = true;
                    }
                }
            });
        if ui
            .checkbox(&mut st.use_synthetic, "Synthetic textbook test [1,2,3,2,1]")
            .changed()
        {
            trigger = true;
        }
        ui.add_space(8.0);
        if primary_gradient_button(ui, SciIcon::Play, "Run Convolution", true).clicked() || trigger
        {
            send_cal_convolution(st, bridge);
        }
    });
}

pub struct DigitalFilterState {
    pub recording_id: String,
    pub channel: String,
    pub cleaning: CleaningConfig,
    pub method: String,
    pub window: i32,
    pub polyorder: i32,
    pub sigma: f64,
    pub n_sigma: f64,
    pub trim: f64,
    pub numtaps: i32,
    pub cutoff_hz: f64,
    pub order: i32,
    pub boundary: String,
    pub zero_phase: bool,
    pub causal: bool,
    pub link_x_axes: bool,
    pub data: Value,
    pub compare_data: Value,
}

impl Default for DigitalFilterState {
    fn default() -> Self {
        Self {
            recording_id: "20211210-anqi-100ppm-1".into(),
            channel: "G01".into(),
            cleaning: CleaningConfig::default(),
            method: "savgol".into(),
            window: 21,
            polyorder: 2,
            sigma: 3.0,
            n_sigma: 3.0,
            trim: 0.2,
            numtaps: 61,
            cutoff_hz: 0.05,
            order: 4,
            boundary: "reflect".into(),
            zero_phase: true,
            causal: false,
            link_x_axes: true,
            data: Value::Null,
            compare_data: Value::Null,
        }
    }
}

pub fn send_cal_filter(st: &mut DigitalFilterState, bridge: &mut BackendBridge) {
    if st.window % 2 == 0 {
        st.window += 1;
    }
    if st.numtaps % 2 == 0 {
        st.numtaps += 1;
    }
    if st.polyorder >= st.window {
        st.polyorder = (st.window - 1).max(1);
    }
    let fc = st.cutoff_hz.clamp(0.005, 0.48);
    st.cutoff_hz = fc;
    bridge.send(
        "run_filter",
        json!({
            "recording_id": st.recording_id,
            "channel": st.channel,
            "invalid_policy": st.cleaning.invalid_policy,
            "despike_method": st.cleaning.despike_method,
            "despike_window": st.cleaning.despike_window,
            "despike_k": st.cleaning.despike_k,
            "despike_min_frac": st.cleaning.despike_min_frac,
            "linear_detrend": st.cleaning.linear_detrend,
            "baseline_method": st.cleaning.baseline_method,
            "method": st.method,
            "window": st.window,
            "polyorder": st.polyorder,
            "sigma": st.sigma,
            "n_sigma": st.n_sigma,
            "trim": st.trim,
            "numtaps": st.numtaps,
            "cutoff_hz": st.cutoff_hz,
            "order": st.order,
            "boundary": st.boundary,
            "zero_phase": st.zero_phase,
            "causal": st.causal,
        }),
    );
}

fn usize_vec(v: &Value) -> Vec<usize> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_u64().map(|u| u as usize))
                .collect()
        })
        .unwrap_or_default()
}

pub struct FilterWorkspaceActions {
    pub export_format: Option<&'static str>,
    pub jump_to_process: bool,
}

/// Shared interactive 3-stage Signal Cleaning (Raw -> Cleaned) + Digital Filtering (Cleaned -> Filtered)
/// workspace renderer used identically for both Calibration and all V2 datasets.
#[allow(clippy::too_many_arguments)]
pub fn draw_three_stage_filter_workspace(
    ui: &mut egui::Ui,
    plot_ns: &str,
    clean_cfg: &mut CleaningConfig,
    data: &Value,
    method: &str,
    recording_id: &str,
    channel: &str,
    axis_key: &str,
    axis_label: &str,
    y_unit_label: &str,
    freq_unit_opt: Option<&str>,
    sampling_main: &str,
    sampling_sub: &str,
    link_x_axes: &mut bool,
    can_frequency: bool,
) -> FilterWorkspaceActions {
    let mut actions = FilterWorkspaceActions {
        export_format: None,
        jump_to_process: false,
    };

    let raw = f64_vec(&data["raw"]);
    let cleaned_vec = f64_vec(&data["cleaned"]);
    let cleaned = if cleaned_vec.len() == raw.len() && !cleaned_vec.is_empty() {
        cleaned_vec
    } else {
        raw.clone()
    };
    let rep = &data["cleaning_report"];
    let n_invalid = rep["n_invalid_repaired"].as_u64().unwrap_or(0) as usize;
    let n_spikes = rep["n_spikes_removed"].as_u64().unwrap_or(0) as usize;
    let total_cleaned = n_invalid + n_spikes;
    let clean_delta_rms = rep["rms_cleaning_removed"].as_f64().unwrap_or(0.0);
    let m = &data["metrics"];
    let rough = m["roughness_ratio"].as_f64().unwrap_or(1.0);
    let pk_chg = m["peak_amplitude_change_pct"].as_f64().unwrap_or(0.0);
    let n_samples = data["n_samples"].as_u64().unwrap_or(raw.len() as u64) as usize;

    let sample_str = if data.is_object() {
        format!("{} samples", n_samples)
    } else {
        "Pending run".to_string()
    };

    // Row of 4 Summary Cards (explicitly highlighting Raw -> Cleaned beside Filter Output)
    if ui.available_width() >= 920.0 {
        ui.columns(4, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::Activity,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "STAGE 1: RAW INPUT",
                &sample_str,
                &format!("Rec: {}", recording_id),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::DataShield,
                if total_cleaned > 0 {
                    SIGNAL_ORANGE
                } else {
                    SKY_COBALT
                },
                if total_cleaned > 0 {
                    PASTEL_AMBER_BG
                } else {
                    PASTEL_BLUE_BG
                },
                if total_cleaned > 0 {
                    PASTEL_AMBER_BORDER
                } else {
                    PASTEL_BLUE_BORDER
                },
                "STAGE 2: RAW -> CLEANED",
                &format!("{} pts cleaned", total_cleaned),
                &format!(
                    "{} inv | {} spk | dRMS {:.3}",
                    n_invalid, n_spikes, clean_delta_rms
                ),
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::FilterFunnel,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "STAGE 3: FILTERED",
                &format!("{} ({})", channel, method),
                &format!("Roughness {:.3} | Peak {:+.2}%", rough, pk_chg),
            );
            pastel_summary_card(
                &mut cols[3],
                SciIcon::WaveformLogo,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "SAMPLING & NYQUIST",
                sampling_main,
                sampling_sub,
            );
        });
    } else {
        ui.columns(2, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::Activity,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "STAGE 1: RAW INPUT",
                &sample_str,
                &format!("Rec: {}", recording_id),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::DataShield,
                SKY_COBALT,
                PASTEL_AMBER_BG,
                PASTEL_AMBER_BORDER,
                "STAGE 2: RAW -> CLEANED",
                &format!("{} pts cleaned", total_cleaned),
                &format!("{} inv | {} spk", n_invalid, n_spikes),
            );
        });
        ui.add_space(6.0);
        ui.columns(2, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::FilterFunnel,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "STAGE 3: FILTERED",
                &format!("{} ({})", channel, method),
                &format!("Roughness {:.3}", rough),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::WaveformLogo,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "SAMPLING & NYQUIST",
                sampling_main,
                sampling_sub,
            );
        });
    }
    ui.add_space(8.0);

    // Interactive 4-Stage Pipeline Stepper
    if pipeline_stepper_bar(
        ui,
        &mut clean_cfg.view_stage,
        n_invalid,
        n_spikes,
        method,
        can_frequency,
    ) {
        actions.jump_to_process = true;
    }
    ui.add_space(10.0);

    if !data.is_object() {
        return actions;
    }

    let t = f64_vec(&data[axis_key]);
    let filt = f64_vec(&data["filtered"]);
    let res = f64_vec(&data["residual"]);
    let clean_delta_vec = f64_vec(&data["cleaning_residual"]);
    let clean_delta = if clean_delta_vec.len() == raw.len() {
        clean_delta_vec
    } else {
        raw.iter().zip(cleaned.iter()).map(|(a, b)| a - b).collect()
    };
    let inv_idx = usize_vec(&rep["invalid_indices"]);
    let spike_idx = usize_vec(&rep["spike_indices"]);
    let corr_idx = usize_vec(&data["indices_corrected"]);

    let shared_axis = Id::new(("shared_filter_x", plot_ns));
    let link_x = *link_x_axes;

    let (card_title, card_sub) = match clean_cfg.view_stage {
        FilterViewStage::FullPipeline => (
            "Signal Pipeline: Raw -> Cleaned -> Filtered",
            "Slate = Raw | Cobalt = Cleaned | Emerald = Filtered | Crimson = Repaired Points",
        ),
        FilterViewStage::RawToCleaned => (
            "Stage 1 -> 2: Raw to Cleaned Audit",
            "Repairs NaN / -5000 dropouts and removes impulse spikes BEFORE filtering",
        ),
        FilterViewStage::CleanedToFiltered => (
            "Stage 2 -> 3: Cleaned to Filtered",
            "Digital filter operates strictly on cleaned waveform without outlier smearing",
        ),
    };

    let draw_raw = match clean_cfg.view_stage {
        FilterViewStage::FullPipeline => clean_cfg.show_raw_layer,
        FilterViewStage::RawToCleaned => true,
        FilterViewStage::CleanedToFiltered => false,
    };
    let draw_clean = match clean_cfg.view_stage {
        FilterViewStage::FullPipeline => clean_cfg.show_cleaned_layer,
        FilterViewStage::RawToCleaned | FilterViewStage::CleanedToFiltered => true,
    };
    let draw_filt = match clean_cfg.view_stage {
        FilterViewStage::FullPipeline => clean_cfg.show_filtered_layer,
        FilterViewStage::RawToCleaned => false,
        FilterViewStage::CleanedToFiltered => true,
    };

    let show_markers = clean_cfg.show_anomaly_markers;
    let despike_lbl = clean_cfg.despike_method.clone();
    let stage_cur = clean_cfg.view_stage;

    white_card(
        ui,
        SciIcon::Activity,
        ELECTRIC_BLUE,
        card_title,
        Some(card_sub),
        |ui| {
            if ui.small_button("SVG").clicked() {
                actions.export_format = Some("svg");
            }
            if ui.small_button("PNG 300 DPI").clicked() {
                actions.export_format = Some("png");
            }
            ui.checkbox(link_x_axes, "Sync X");
        },
        |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Signal Layers:")
                        .size(11.5)
                        .strong()
                        .color(TEXT_SECONDARY),
                );
                if stage_cur == FilterViewStage::FullPipeline {
                    ui.checkbox(&mut clean_cfg.show_raw_layer, "")
                        .on_hover_text("Toggle Stage 1 Raw trace");
                    ui.colored_label(TRACE_RAW, "1. Raw");
                    ui.add_space(6.0);
                    ui.checkbox(&mut clean_cfg.show_cleaned_layer, "")
                        .on_hover_text("Toggle Stage 2 Cleaned trace");
                    ui.colored_label(TRACE_CLEANED, "2. Cleaned");
                    ui.add_space(6.0);
                    ui.checkbox(&mut clean_cfg.show_filtered_layer, "")
                        .on_hover_text("Toggle Stage 3 Filtered trace");
                    ui.colored_label(TRACE_FILTERED, "3. Filtered");
                    ui.add_space(6.0);
                }
                ui.checkbox(&mut clean_cfg.show_anomaly_markers, "")
                    .on_hover_text("Toggle repaired dropout and despiked sample markers");
                ui.colored_label(TRACE_OUTLIER, "Anomaly Markers");
            });
            ui.add_space(4.0);
            let mut plot = Plot::new(("main_3stage_plot", plot_ns))
                .height(258.0)
                .y_axis_min_width(58.0)
                .legend(Legend::default())
                .x_axis_label(axis_label)
                .y_axis_label(y_unit_label);
            if link_x {
                plot = plot.link_axis(shared_axis, true, false);
            }
            plot.show(ui, |plot_ui| {
                if draw_raw {
                    plot_ui.line(
                        Line::new(PlotPoints::from(xy_points(&t, &raw)))
                            .name("1. Raw Signal")
                            .color(TRACE_RAW)
                            .width(1.35_f32),
                    );
                }
                if draw_clean {
                    plot_ui.line(
                        Line::new(PlotPoints::from(xy_points(&t, &cleaned)))
                            .name(format!("2. Cleaned ({})", despike_lbl))
                            .color(TRACE_CLEANED)
                            .width(1.95_f32),
                    );
                }
                if draw_filt {
                    plot_ui.line(
                        Line::new(PlotPoints::from(xy_points(&t, &filt)))
                            .name(format!("3. Filtered ({})", method))
                            .color(TRACE_FILTERED)
                            .width(2.35_f32),
                    );
                }
                if show_markers {
                    if draw_raw && !inv_idx.is_empty() {
                        let pts: Vec<[f64; 2]> = inv_idx
                            .iter()
                            .filter_map(|&i| Some([*t.get(i)?, *raw.get(i)?]))
                            .collect();
                        plot_ui.points(
                            Points::new(PlotPoints::from(pts))
                                .name("Repaired Invalid/-5000")
                                .color(TRACE_OUTLIER)
                                .shape(MarkerShape::Cross)
                                .radius(5.0_f32),
                        );
                    }
                    if draw_raw && !spike_idx.is_empty() {
                        let pts: Vec<[f64; 2]> = spike_idx
                            .iter()
                            .filter_map(|&i| Some([*t.get(i)?, *raw.get(i)?]))
                            .collect();
                        plot_ui.points(
                            Points::new(PlotPoints::from(pts))
                                .name("Cleaned Spikes")
                                .color(TRACE_OUTLIER)
                                .shape(MarkerShape::Circle)
                                .radius(4.2_f32),
                        );
                    }
                    if !corr_idx.is_empty() && draw_filt {
                        let pts: Vec<[f64; 2]> = corr_idx
                            .iter()
                            .filter_map(|&i| Some([*t.get(i)?, *cleaned.get(i)?]))
                            .collect();
                        plot_ui.points(
                            Points::new(PlotPoints::from(pts))
                                .name("Filter Outliers")
                                .color(TRACE_CLEAN_DELTA)
                                .shape(MarkerShape::Diamond)
                                .radius(4.0_f32),
                        );
                    }
                }
            });
        },
    );

    ui.add_space(10.0);

    // Secondary 2-Column Diagnostics: Stage Cleaning Delta / Filter Residual (left) + |H(f)| (right)
    let show_clean_diff =
        clean_cfg.view_stage == FilterViewStage::RawToCleaned || clean_cfg.show_cleaning_delta_plot;
    ui.columns(2, |cols| {
        let (diag_title, diag_sub, trace_name, trace_col, diag_vals) = if show_clean_diff {
            (
                "Stage 1->2 Cleaning Delta",
                "Removed artifact d[n] = x_raw[n] - x_cleaned[n]",
                "Cleaning Delta",
                TRACE_CLEAN_DELTA,
                &clean_delta,
            )
        } else {
            (
                "Stage 2->3 Filter Residual",
                "Filtered noise r[n] = x_cleaned[n] - y_filtered[n]",
                "Filter Residual",
                TRACE_RESIDUAL,
                &res,
            )
        };
        white_card(
            &mut cols[0],
            SciIcon::Trend,
            SIGNAL_ORANGE,
            diag_title,
            Some(diag_sub),
            |ui| {
                if ui
                    .selectable_label(!show_clean_diff, "Filter Residual")
                    .clicked()
                {
                    clean_cfg.show_cleaning_delta_plot = false;
                }
                if ui
                    .selectable_label(show_clean_diff, "Cleaning Delta")
                    .clicked()
                {
                    clean_cfg.show_cleaning_delta_plot = true;
                }
            },
            |ui| {
                let mut rplot = Plot::new(("stage_delta_plot", plot_ns, show_clean_diff))
                    .height(190.0)
                    .y_axis_min_width(58.0)
                    .legend(Legend::default())
                    .x_axis_label(axis_label)
                    .y_axis_label("Delta");
                if link_x {
                    rplot = rplot.link_axis(shared_axis, true, false);
                }
                rplot.show(ui, |plot_ui| {
                    plot_ui.line(
                        Line::new(PlotPoints::from(xy_points(&t, diag_vals)))
                            .name(trace_name)
                            .color(trace_col)
                            .width(1.5_f32),
                    );
                });
            },
        );

        let is_linear = data["linear"].as_bool().unwrap_or(false);
        if is_linear && data["frequency_response"].is_object() && freq_unit_opt.is_some() {
            let funit = freq_unit_opt.unwrap_or("Hz");
            let f = f64_vec(&data["frequency_response"]["freq_hz"]);
            let db = f64_vec(&data["frequency_response"]["magnitude_db"]);
            white_card(
                &mut cols[1],
                SciIcon::Spectrum,
                SCI_PURPLE,
                "Filter Frequency Response",
                Some(&format!("LTI Magnitude |H(f)| in {}", funit)),
                |_| {},
                |ui| {
                    Plot::new(("stage_freq_resp", plot_ns))
                        .height(190.0)
                        .y_axis_min_width(58.0)
                        .legend(Legend::default())
                        .x_axis_label(format!("Frequency ({})", funit))
                        .y_axis_label("Magnitude (dB)")
                        .show(ui, |plot_ui| {
                            plot_ui.line(
                                Line::new(PlotPoints::from(xy_points(&f, &db)))
                                    .name("|H(f)| (dB)")
                                    .color(TRACE_FREQ_RESP)
                                    .width(1.85_f32),
                            );
                        });
                },
            );
        } else {
            let abs_dev: Vec<f64> = res.iter().map(|v| v.abs()).collect();
            let why = if !is_linear {
                format!(
                    "Nonlinear filter '{}' has no LTI |H(f)|. Showing local |x_cleaned - y_filtered| ({} modified).",
                    method,
                    corr_idx.len()
                )
            } else {
                "Irregular timestamp axis does not support LTI |H(f)|; showing |x_cleaned - y_filtered|."
                    .to_string()
            };
            white_card(
                &mut cols[1],
                SciIcon::DataShield,
                SCI_PURPLE,
                "Local Deviation Diagnostic",
                Some("Non-LTI / Irregular Axis Replacement"),
                |_| {},
                |ui| {
                    ui.label(RichText::new(why).size(11.5).color(STATUS_WARN_FG));
                    Plot::new(("stage_nonlin_dev", plot_ns))
                        .height(152.0)
                        .y_axis_min_width(58.0)
                        .x_axis_label(axis_label)
                        .y_axis_label("|x - y|")
                        .show(ui, |plot_ui| {
                            plot_ui.line(
                                Line::new(PlotPoints::from(xy_points(&t, &abs_dev)))
                                    .name("|x_clean - y|")
                                    .color(TRACE_FREQ_RESP)
                                    .width(1.5_f32),
                            );
                        });
                },
            );
        }
    });

    actions
}

/// Primary visual benchmark page: Digital Filter Laboratory (PART 17).
pub fn draw_digital_filter(
    ui: &mut egui::Ui,
    st: &mut DigitalFilterState,
    bridge: &mut BackendBridge,
    nav_target: &mut Option<Page>,
) {
    page_header(
        ui,
        SciIcon::FilterFunnel,
        "Cleaning & Digital Filter Laboratory",
        "Explicit 4-stage pipeline: Raw -> Cleaned -> Filtered -> Process & Spectral Diagnostics",
        Some("07 Calibration Chemicals"),
    );

    let act = draw_three_stage_filter_workspace(
        ui,
        "cal_df",
        &mut st.cleaning,
        &st.data,
        &st.method,
        &st.recording_id,
        &st.channel,
        "time",
        "Time (s)",
        "Sensor Response",
        Some("Hz"),
        "1.00 Hz (Ts = 1.0 s)",
        "Verified regular axis (Nyquist 0.50 Hz)",
        &mut st.link_x_axes,
        true,
    );

    if act.jump_to_process {
        *nav_target = Some(Page::Frequency);
    }
    if let Some(fmt) = act.export_format {
        bridge.send(
            "export_results",
            json!({
                "kind": "signal_plot",
                "recording_id": st.recording_id,
                "channel": st.channel,
                "method": st.method,
                "format": fmt
            }),
        );
    }

    if !st.data.is_object()
        && empty_state_panel(
            ui,
            "Configure Cleaning & Digital Filter Pipeline",
            "Use STEP 1 (Raw -> Cleaned) and STEP 2 (Filter) in the Right Inspector to run Python DSP.",
            "Run Cleaning + Filter",
        )
    {
        send_cal_filter(st, bridge);
    }

    if let Some(rows) = st.compare_data["metrics_table"].as_array() {
        ui.add_space(10.0);
        white_card(
            ui,
            SciIcon::Compare,
            ELECTRIC_BLUE,
            "Multi-Filter Quantitative Comparison",
            Some("Evaluated on active cleaned recording & channel in Python"),
            |_| {},
            |ui| {
                egui::Grid::new("cmp_tbl")
                    .striped(true)
                    .spacing([14.0, 5.0])
                    .show(ui, |ui| {
                        for h in [
                            "Filter Method",
                            "Roughness Ratio",
                            "Baseline Std",
                            "Peak Shift (s)",
                            "AUC Change (%)",
                            "Time (ms)",
                        ] {
                            ui.strong(h);
                        }
                        ui.end_row();
                        for r in rows {
                            ui.label(r["label"].as_str().unwrap_or(""));
                            ui.monospace(format!(
                                "{:.3}",
                                r["roughness_ratio"].as_f64().unwrap_or(0.0)
                            ));
                            ui.monospace(format!(
                                "{:.3}",
                                r["baseline_std_filtered"].as_f64().unwrap_or(0.0)
                            ));
                            ui.monospace(format!(
                                "{:.1}",
                                r["peak_time_shift_s"].as_f64().unwrap_or(0.0)
                            ));
                            ui.monospace(format!(
                                "{:+.2}%",
                                r["auc_change_pct"].as_f64().unwrap_or(0.0)
                            ));
                            ui.monospace(format!("{:.2}", r["time_ms"].as_f64().unwrap_or(0.0)));
                            ui.end_row();
                        }
                    });
            },
        );
    }

    ui.add_space(8.0);
    let (eq, desc, lim) = filter_theory_text(&st.method);
    education_note(ui, "edu_cal_df", &st.method.to_uppercase(), eq, desc, lim);
}

pub fn filter_theory_text(method: &str) -> (&'static str, &'static str, &'static str) {
    match method {
        "savgol" => (
            "y[n] = sum_{k=-M}^{M} c_k x[n + k]  (local polynomial least-squares)",
            "Preserves higher-order moments (peak height, width, and inflection slope) of E-Nose adsorption transients better than equal-weight moving averages.",
            "Stopband high-frequency attenuation is shallower than windowed-sinc FIR or Butterworth IIR.",
        ),
        "butterworth" | "butter_highpass" | "butter_bandpass" => (
            "|H(jw)|^2 = 1 / (1 + (w / w_c)^{2N})",
            "Maximally flat passband magnitude without ripple; zero-phase offline mode (sosfiltfilt) eliminates group delay.",
            "Causal single-pass sosfilt introduces frequency-dependent phase delay; requires verified uniform sampling rate fs.",
        ),
        "fir_lowpass" | "fir_highpass" | "fir_bandpass" => (
            "h[n] = h_ideal[n] * w[n],  M = numtaps",
            "Guaranteed BIBO stability and exact linear phase (constant group delay (M-1)/2 samples) across the passband.",
            "Requires longer tap length M than IIR filters for sharp transition bands; requires regular sampling fs.",
        ),
        "hampel" | "median" => (
            "y[n] = median(W_n)  |  MAD_n = 1.4826 * median(|x - median(W_n)|)",
            "Non-linear order-statistic filtering removes isolated ADC dropout/impulse spikes without smearing step edges.",
            "Non-LTI operator: superposition and transfer function H(e^jw) are mathematically undefined.",
        ),
        "gaussian" => (
            "h[k] = exp(-k^2 / (2 sigma^2)) / Z",
            "Smooths high-frequency thermal noise with zero overshoot on monotonic step responses and Gaussian time-frequency concentration.",
            "Wide sigma attenuates fast peak amplitude if transient rise time approaches sigma.",
        ),
        _ => (
            "y[n] = (1 / M) sum_{k} x[n - k]",
            "Suppresses additive white zero-mean noise by factor sqrt(M) in flat baseline regions.",
            "Sinc-shaped frequency response has -13 dB sidelobes and rounds sharp transient peaks.",
        ),
    }
}

/// Right-side Step 1 Cleaning, Step 2 Filter Settings & Metrics Inspector for Calibration dataset.
pub fn draw_digital_filter_inspector(
    ui: &mut egui::Ui,
    st: &mut DigitalFilterState,
    bridge: &mut BackendBridge,
) {
    let busy = matches!(
        bridge.state,
        ConnectionState::Busy | ConnectionState::Connecting
    );

    if cleaning_inspector_card(
        ui,
        "cal_cln",
        &mut st.cleaning,
        &["none", "difference", "relative", "zscore"],
    ) && !busy
    {
        send_cal_filter(st, bridge);
    }
    ui.add_space(8.0);

    inspector_card(ui, SciIcon::Gear, "STEP 2: DIGITAL FILTER", |ui| {
        ui.horizontal_wrapped(|ui| {
            pill_badge(
                ui,
                "Recommended: savgol",
                STATUS_INFO_FG,
                STATUS_INFO_BG,
                PASTEL_BLUE_BORDER,
            );
            if st.method != "savgol" && ui.small_button("Use").clicked() {
                st.method = "savgol".into();
                st.window = 21;
                st.polyorder = 2;
                send_cal_filter(st, bridge);
            }
        });
        ui.add_space(4.0);

        ui.label(
            RichText::new("Sensor Channel")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_df_ch")
            .width(ui.available_width())
            .selected_text(&st.channel)
            .show_ui(ui, |ui| {
                for i in 1..=39 {
                    let c = format!("G{:02}", i);
                    ui.selectable_value(&mut st.channel, c.clone(), &c);
                }
            });

        ui.add_space(4.0);
        ui.label(
            RichText::new("Filter Method")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_df_m")
            .width(ui.available_width())
            .selected_text(&st.method)
            .show_ui(ui, |ui| {
                for (m, lbl) in [
                    ("savgol", "Savitzky-Golay (Polynomial)"),
                    ("moving_average", "Moving Average"),
                    ("gaussian", "Gaussian Kernel"),
                    ("median", "Median Filter (Nonlinear)"),
                    ("hampel", "Hampel Identifier (Nonlinear)"),
                    ("trimmed_mean", "Trimmed Mean (Nonlinear)"),
                    ("fir_lowpass", "FIR Windowed Lowpass"),
                    ("butterworth", "Butterworth IIR Lowpass"),
                ] {
                    ui.selectable_value(&mut st.method, m.into(), lbl);
                }
            });

        ui.add_space(6.0);
        match st.method.as_str() {
            "moving_average" => {
                odd_window_control(ui, "Window Length (samples)", &mut st.window, 3, 51);
                boundary_combo(ui, "insp_ma_b", &mut st.boundary);
                ui.checkbox(&mut st.causal, "Causal (past samples only)");
            }
            "gaussian" => {
                ui.label(
                    RichText::new("Gaussian Sigma")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                ui.add(egui::Slider::new(&mut st.sigma, 0.5..=12.0));
                boundary_combo(ui, "insp_ga_b", &mut st.boundary);
                ui.checkbox(&mut st.causal, "Causal one-sided kernel");
            }
            "savgol" => {
                odd_window_control(ui, "Window Length (odd)", &mut st.window, 5, 51);
                let max_p = (st.window - 1).clamp(1, 5);
                if st.polyorder > max_p {
                    st.polyorder = max_p;
                }
                ui.label(
                    RichText::new("Polynomial Order")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                ui.add(egui::Slider::new(&mut st.polyorder, 1..=max_p));
            }
            "median" => {
                odd_window_control(ui, "Median Window (odd)", &mut st.window, 3, 45);
            }
            "hampel" => {
                odd_window_control(ui, "Hampel Window (odd)", &mut st.window, 3, 35);
                ui.label(
                    RichText::new("Outlier Threshold (n_sigma)")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                ui.add(egui::Slider::new(&mut st.n_sigma, 1.5..=6.0));
            }
            "trimmed_mean" => {
                odd_window_control(ui, "Window Length (odd)", &mut st.window, 5, 45);
                ui.label(
                    RichText::new("Trim Proportion")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                ui.add(egui::Slider::new(&mut st.trim, 0.05..=0.40));
            }
            "fir_lowpass" => {
                odd_window_control(ui, "FIR Tap Count M (odd)", &mut st.numtaps, 11, 121);
                ui.label(
                    RichText::new("Cutoff Frequency fc (Hz, < 0.50)")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                ui.add(egui::Slider::new(&mut st.cutoff_hz, 0.01..=0.45));
                ui.checkbox(&mut st.causal, "Causal FIR (delay (M-1)/2)");
            }
            "butterworth" => {
                ui.label(
                    RichText::new("Filter Order N")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                ui.add(egui::Slider::new(&mut st.order, 1..=8));
                ui.label(
                    RichText::new("Cutoff Frequency fc (Hz, < 0.50)")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                ui.add(egui::Slider::new(&mut st.cutoff_hz, 0.01..=0.45));
                ui.checkbox(&mut st.zero_phase, "Zero-phase offline (sosfiltfilt)");
            }
            _ => {}
        }

        ui.add_space(10.0);
        ui.add_enabled_ui(!busy, |ui| {
            if primary_gradient_button(ui, SciIcon::Play, "Apply Cleaning + Filter", true).clicked()
            {
                send_cal_filter(st, bridge);
            }
            ui.add_space(5.0);
            if secondary_outline_button(ui, SciIcon::Compare, "Compare Filters", true).clicked() {
                bridge.send(
                    "compare_filters",
                    json!({ "recording_id": st.recording_id, "channel": st.channel }),
                );
            }
        });
        ui.add_space(5.0);
        ui.horizontal(|ui| {
            if ui.button("Reset All").clicked() {
                let rec = st.recording_id.clone();
                *st = DigitalFilterState::default();
                st.recording_id = rec;
                send_cal_filter(st, bridge);
            }
            if ui.button("Export PNG").clicked() {
                bridge.send(
                    "export_results",
                    json!({
                        "kind": "signal_plot",
                        "recording_id": st.recording_id,
                        "channel": st.channel,
                        "method": st.method,
                        "format": "png"
                    }),
                );
            }
        });
    });

    ui.add_space(10.0);

    inspector_card(ui, SciIcon::BarChart, "CLEANING & SIGNAL METRICS", |ui| {
        if st.data.is_object() {
            let m = &st.data["metrics"];
            let rep = &st.data["cleaning_report"];
            let raw = f64_vec(&st.data["raw"]);
            let filt = f64_vec(&st.data["filtered"]);
            let res = f64_vec(&st.data["residual"]);

            let rms_raw = m["rms_raw"].as_f64().unwrap_or(0.0);
            let rms_cln = m["rms_cleaned"].as_f64().unwrap_or(rms_raw);
            let rms_f = if filt.is_empty() {
                0.0
            } else {
                (filt.iter().map(|v| v * v).sum::<f64>() / filt.len() as f64).sqrt()
            };
            let res_rms = if res.is_empty() {
                0.0
            } else {
                (res.iter().map(|v| v * v).sum::<f64>() / res.len() as f64).sqrt()
            };
            let n_inv = rep["n_invalid_repaired"].as_u64().unwrap_or(0);
            let n_spk = rep["n_spikes_removed"].as_u64().unwrap_or(0);
            let rough = m["roughness_ratio"].as_f64().unwrap_or(1.0);
            let pk_shift = m["peak_time_shift_s"].as_f64().unwrap_or(0.0);
            let pk_chg = m["peak_amplitude_change_pct"].as_f64().unwrap_or(0.0);
            let auc_chg = m["auc_change_pct"].as_f64().unwrap_or(0.0);
            let t_ms = m["time_ms"].as_f64().unwrap_or(0.0);

            metric_row(
                ui,
                "Invalid / -5000 Fixed",
                &format!("{}", n_inv),
                "pts",
                "Non-finite or -5000 saturation samples repaired in Step 1 Cleaning",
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
                "Impulsive ADC outliers replaced cleanly before filtering",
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
                "Root-mean-square trajectory across Stage 1 Raw, Stage 2 Cleaned, Stage 3 Filtered",
                MetricTone::Neutral,
            );
            metric_row(
                ui,
                "Roughness Ratio",
                &format!("{:.4}", rough),
                "",
                "Ratio std(diff^2(y_filtered)) / std(diff^2(x_cleaned))",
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
                "units",
                "RMS of x_cleaned[n] - y_filtered[n]",
                MetricTone::Neutral,
            );
            metric_row(
                ui,
                "Peak Shift",
                &format!("{:+.1}", pk_shift),
                "s",
                "Temporal shift of peak response vs cleaned input",
                if pk_shift.abs() > 2.0 {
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
                "Relative peak amplitude change after filtering",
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
                "Relative integrated area change vs cleaned curve",
                MetricTone::Neutral,
            );
            metric_row(
                ui,
                "Samples / Runtime",
                &format!("{} / {:.1}ms", raw.len(), t_ms),
                "",
                "Valid points processed & Python DSP execution time",
                MetricTone::Good,
            );
        } else {
            ui.label(
                RichText::new("Run 'Apply Cleaning + Filter' to view 3-stage audit metrics.")
                    .size(12.0)
                    .color(TEXT_MUTED),
            );
        }
    });
}

pub fn odd_window_control(ui: &mut egui::Ui, label: &str, val: &mut i32, min_v: i32, max_v: i32) {
    ui.label(RichText::new(label).size(12.0).color(TEXT_SECONDARY));
    if ui.add(egui::Slider::new(val, min_v..=max_v)).changed() && *val % 2 == 0 {
        *val = (*val + 1).min(max_v);
    }
}

pub fn boundary_combo(ui: &mut egui::Ui, salt: &str, boundary: &mut String) {
    ui.label(
        RichText::new("Boundary Handling")
            .size(12.0)
            .color(TEXT_SECONDARY),
    );
    egui::ComboBox::from_id_salt(salt)
        .width(ui.available_width())
        .selected_text(boundary.as_str())
        .show_ui(ui, |ui| {
            for b in ["reflect", "edge", "zero"] {
                ui.selectable_value(boundary, b.into(), b);
            }
        });
}
