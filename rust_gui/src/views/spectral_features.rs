use egui::RichText;
use egui_plot::{Bar, BarChart, Legend, Line, Plot, PlotPoints};
use serde_json::{json, Value};

use crate::backend_bridge::BackendBridge;
use crate::components::{
    education_note, inspector_card, page_header, pastel_summary_card, primary_gradient_button,
    secondary_outline_button, white_card,
};
use crate::icons::SciIcon;
use crate::theme::{
    DEEP_TEAL, ELECTRIC_BLUE, PASTEL_BLUE_BG, PASTEL_BLUE_BORDER, PASTEL_LAVENDER_BG,
    PASTEL_LAVENDER_BORDER, PASTEL_MINT_BG, PASTEL_MINT_BORDER, SCI_PURPLE, STATUS_WARN_FG,
    TEXT_SECONDARY, TRACE_FILTERED, TRACE_FREQ_RESP, TRACE_RAW, TRACE_SPECTRUM,
};
use crate::views::{empty_state_panel, f64_vec, xy_points};

pub struct FrequencyState {
    pub recording_id: String,
    pub channel: String,
    pub window: String,
    pub segment: String,
    pub nfft_pow2: bool,
    pub nperseg: i32,
    pub overlap: f64,
    pub log_scale: bool,
    pub filter_method: String,
    pub fft_data: Value,
    pub psd_data: Value,
}

impl Default for FrequencyState {
    fn default() -> Self {
        Self {
            recording_id: "20211210-anqi-100ppm-1".into(),
            channel: "G01".into(),
            window: "hann".into(),
            segment: "all".into(),
            nfft_pow2: false,
            nperseg: 256,
            overlap: 0.5,
            log_scale: true,
            filter_method: "savgol".into(),
            fft_data: Value::Null,
            psd_data: Value::Null,
        }
    }
}

pub fn send_cal_frequency(st: &FrequencyState, bridge: &mut BackendBridge) {
    let nfft = if st.nfft_pow2 {
        json!(2048)
    } else {
        Value::Null
    };
    bridge.send(
        "run_fft",
        json!({
            "recording_id": st.recording_id,
            "channel": st.channel,
            "window": st.window,
            "segment": st.segment,
            "nfft": nfft,
            "filter_method": st.filter_method,
        }),
    );
    bridge.send(
        "run_psd",
        json!({
            "recording_id": st.recording_id,
            "channel": st.channel,
            "window": st.window,
            "segment": st.segment,
            "nperseg": st.nperseg,
            "overlap": st.overlap,
            "filter_method": st.filter_method,
        }),
    );
}

pub fn draw_frequency(ui: &mut egui::Ui, st: &mut FrequencyState, bridge: &mut BackendBridge) {
    page_header(
        ui,
        SciIcon::Spectrum,
        "Frequency Domain Analysis (FFT & Welch PSD)",
        "Single-sided amplitude spectrum, Welch power spectral density, and sample-and-hold audit",
        Some("07 Calibration Chemicals"),
    );

    if st.fft_data.is_object() {
        let sp = &st.fft_data["raw_spectrum"];
        let hs = &st.fft_data["hold_stats"];

        ui.columns(3, |cols| {
            pastel_summary_card(
                &mut cols[0],
                SciIcon::WaveformLogo,
                ELECTRIC_BLUE,
                PASTEL_BLUE_BG,
                PASTEL_BLUE_BORDER,
                "SAMPLING & NYQUIST",
                "fs = 1.00 Hz | Nyq = 0.50 Hz",
                &format!(
                    "N_data = {} | NFFT = {}",
                    sp["n_data"].as_u64().unwrap_or(0),
                    sp["nfft"].as_u64().unwrap_or(0)
                ),
            );
            pastel_summary_card(
                &mut cols[1],
                SciIcon::Spectrum,
                DEEP_TEAL,
                PASTEL_MINT_BG,
                PASTEL_MINT_BORDER,
                "PHYSICAL RESOLUTION",
                &format!(
                    "df = {:.5} Hz",
                    sp["df_resolution_hz"].as_f64().unwrap_or(0.0)
                ),
                &format!(
                    "Grid spacing: {:.5} Hz",
                    sp["df_bin_spacing_hz"].as_f64().unwrap_or(0.0)
                ),
            );
            pastel_summary_card(
                &mut cols[2],
                SciIcon::DataShield,
                SCI_PURPLE,
                PASTEL_LAVENDER_BG,
                PASTEL_LAVENDER_BORDER,
                "SAMPLE-AND-HOLD AUDIT",
                &format!(
                    "{:.1}% repeats",
                    hs["repeat_fraction"].as_f64().unwrap_or(0.0) * 100.0
                ),
                &format!("Window: {} | Seg: {}", st.window, st.segment),
            );
        });
        ui.add_space(8.0);

        if sp["zero_padded"].as_bool().unwrap_or(false) {
            ui.label(
                RichText::new(
                    "Note: Zero-padding refines frequency bin interpolation (fs/NFFT) without improving physical resolution (fs/N).",
                )
                .size(12.0)
                .color(STATUS_WARN_FG),
            );
            ui.add_space(4.0);
        }

        let fr = f64_vec(&sp["freq_hz"]);
        let ar = f64_vec(&sp["amplitude"]);
        let ff = f64_vec(&st.fft_data["filtered_spectrum"]["freq_hz"]);
        let af = f64_vec(&st.fft_data["filtered_spectrum"]["amplitude"]);
        let map_y = |vals: &[f64]| -> Vec<f64> {
            if st.log_scale {
                vals.iter().map(|v| v.max(1e-8).log10()).collect()
            } else {
                vals.to_vec()
            }
        };
        let ylab = if st.log_scale {
            "log10(|X(f)|)"
        } else {
            "Amplitude |X(f)|"
        };

        ui.columns(2, |cols| {
            white_card(
                &mut cols[0],
                SciIcon::Spectrum,
                ELECTRIC_BLUE,
                "FFT Amplitude Spectrum",
                Some("Raw vs Filtered"),
                |_| {},
                |ui| {
                    Plot::new("fq_fft_plot")
                        .height(275.0)
                        .y_axis_min_width(56.0)
                        .legend(Legend::default())
                        .x_axis_label("Frequency (Hz)")
                        .y_axis_label(ylab)
                        .show(ui, |plot_ui| {
                            plot_ui.line(
                                Line::new(PlotPoints::from(xy_points(&fr, &map_y(&ar))))
                                    .name("Raw FFT")
                                    .color(TRACE_SPECTRUM)
                                    .width(1.6_f32),
                            );
                            if !af.is_empty() {
                                plot_ui.line(
                                    Line::new(PlotPoints::from(xy_points(&ff, &map_y(&af))))
                                        .name("Filtered FFT")
                                        .color(TRACE_FILTERED)
                                        .width(1.8_f32),
                                );
                            }
                        });
                },
            );

            let pfr = f64_vec(&st.psd_data["raw_psd"]["freq_hz"]);
            let pr = f64_vec(&st.psd_data["raw_psd"]["psd"]);
            let pff = f64_vec(&st.psd_data["filtered_psd"]["freq_hz"]);
            let pf = f64_vec(&st.psd_data["filtered_psd"]["psd"]);
            let ylab_p = if st.log_scale {
                "log10(PSD [units^2/Hz])"
            } else {
                "PSD [units^2/Hz]"
            };
            white_card(
                &mut cols[1],
                SciIcon::Layers,
                SCI_PURPLE,
                "Welch Power Spectral Density",
                Some(&format!("nperseg = {}", st.nperseg)),
                |_| {},
                |ui| {
                    Plot::new("fq_psd_plot")
                        .height(275.0)
                        .y_axis_min_width(56.0)
                        .legend(Legend::default())
                        .x_axis_label("Frequency (Hz)")
                        .y_axis_label(ylab_p)
                        .show(ui, |plot_ui| {
                            plot_ui.line(
                                Line::new(PlotPoints::from(xy_points(&pfr, &map_y(&pr))))
                                    .name("Raw Welch PSD")
                                    .color(TRACE_RAW)
                                    .width(1.5_f32),
                            );
                            if !pf.is_empty() {
                                plot_ui.line(
                                    Line::new(PlotPoints::from(xy_points(&pff, &map_y(&pf))))
                                        .name("Filtered Welch PSD")
                                        .color(TRACE_FREQ_RESP)
                                        .width(1.85_f32),
                                );
                            }
                        });
                },
            );
        });
    } else if empty_state_panel(
        ui,
        "Compute FFT & Welch Power Spectral Density",
        "Configure spectral window, segment, and Welch overlap in the Right Inspector.",
        "Compute FFT & Welch PSD",
    ) {
        send_cal_frequency(st, bridge);
    }

    ui.add_space(8.0);
    education_note(
        ui,
        "edu_cal_freq",
        "Welch Periodogram & Spectral Leakage",
        "P_xx(f) = (1 / K) sum_{m=1}^{K} |DFT{ w[n] x_m[n] }|^2 / (fs * U)",
        "Tapered windows (Hann, Hamming, Blackman) reduce spectral sidelobe leakage at the cost of a slightly wider main lobe; Welch averaging reduces variance across overlapping frames.",
        "Slow E-Nose adsorption curves concentrate energy near DC (< 0.05 Hz); high-frequency floor reflects quantization and ADC noise.",
    );
}

pub fn draw_cal_frequency_inspector(
    ui: &mut egui::Ui,
    st: &mut FrequencyState,
    bridge: &mut BackendBridge,
) {
    let mut trigger = false;
    inspector_card(ui, SciIcon::Gear, "SPECTRAL PARAMETERS", |ui| {
        ui.label(
            RichText::new("Sensor Channel")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_fq_ch")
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
        ui.label(
            RichText::new("Window Function")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_fq_w")
            .width(ui.available_width())
            .selected_text(&st.window)
            .show_ui(ui, |ui| {
                for w in ["hann", "hamming", "blackman", "rectangular"] {
                    if ui.selectable_value(&mut st.window, w.into(), w).changed() {
                        trigger = true;
                    }
                }
            });
        ui.label(
            RichText::new("Recording Segment")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_fq_seg")
            .width(ui.available_width())
            .selected_text(&st.segment)
            .show_ui(ui, |ui| {
                for s in ["all", "baseline", "exposure"] {
                    if ui.selectable_value(&mut st.segment, s.into(), s).changed() {
                        trigger = true;
                    }
                }
            });
        ui.label(
            RichText::new("Welch Segment nperseg")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        if ui
            .add(egui::Slider::new(&mut st.nperseg, 32..=512))
            .changed()
        {
            trigger = true;
        }
        if ui
            .checkbox(&mut st.nfft_pow2, "Zero-pad to NFFT = 2048")
            .changed()
        {
            trigger = true;
        }
        ui.checkbox(&mut st.log_scale, "Log10 vertical scale");
        ui.add_space(8.0);
        if primary_gradient_button(ui, SciIcon::Play, "Compute FFT & PSD", true).clicked()
            || trigger
        {
            send_cal_frequency(st, bridge);
        }
    });
}

pub struct FeaturesState {
    pub recording_id: String,
    pub channel: String,
    pub feature_set: String,
    pub mode: String,
    pub data: Value,
    pub prep_signal: Value,
}

impl Default for FeaturesState {
    fn default() -> Self {
        Self {
            recording_id: "20211210-anqi-100ppm-1".into(),
            channel: "G01".into(),
            feature_set: "combined".into(),
            mode: "filtered".into(),
            data: Value::Null,
            prep_signal: Value::Null,
        }
    }
}

pub fn send_cal_features(st: &FeaturesState, bridge: &mut BackendBridge) {
    bridge.send(
        "extract_features",
        json!({
            "recording_id": st.recording_id,
            "channel": st.channel,
            "feature_set": st.feature_set,
            "mode": st.mode,
        }),
    );
    bridge.send(
        "get_preprocessed_signal",
        json!({
            "recording_id": st.recording_id,
            "channel": st.channel,
            "baseline_method": "difference",
        }),
    );
}

pub fn draw_features(ui: &mut egui::Ui, st: &mut FeaturesState, bridge: &mut BackendBridge) {
    page_header(
        ui,
        SciIcon::Cube,
        "Feature Extraction & Analysis",
        "Time-domain transient landmarks and spectral energy features per gas sensor channel",
        Some("07 Calibration Chemicals"),
    );

    if st.prep_signal.is_object() {
        let t = f64_vec(&st.prep_signal["time_s"]);
        let y = f64_vec(&st.prep_signal["corrected"]);
        white_card(
            ui,
            SciIcon::Activity,
            ELECTRIC_BLUE,
            &format!("Baseline-Corrected Waveform ({})", st.channel),
            Some(&st.recording_id),
            |_| {},
            |ui| {
                Plot::new("fe_sig_plot")
                    .height(210.0)
                    .y_axis_min_width(56.0)
                    .legend(Legend::default())
                    .x_axis_label("Time (s)")
                    .y_axis_label("Delta Response")
                    .show(ui, |plot_ui| {
                        plot_ui.line(
                            Line::new(PlotPoints::from(xy_points(&t, &y)))
                                .name("Baseline-Corrected")
                                .color(TRACE_FILTERED)
                                .width(2.0_f32),
                        );
                    });
            },
        );
        ui.add_space(10.0);
    }

    if let Some(rows) = st.data["rows"].as_array() {
        if let Some(first) = rows.first().and_then(|r| r.as_object()) {
            let prefix = format!("{}__", st.channel);
            let mut keys: Vec<&String> = first.keys().filter(|k| k.starts_with(&prefix)).collect();
            keys.sort();

            let bars: Vec<Bar> = keys
                .iter()
                .enumerate()
                .map(|(i, k)| Bar::new((i + 1) as f64, first[*k].as_f64().unwrap_or(0.0)))
                .collect();

            ui.columns(2, |cols| {
                white_card(
                    &mut cols[0],
                    SciIcon::BarChart,
                    SCI_PURPLE,
                    "Channel Feature Magnitude Profile",
                    Some(&st.feature_set),
                    |_| {},
                    |ui| {
                        Plot::new("fe_bar_profile")
                            .height(230.0)
                            .y_axis_min_width(68.0)
                            .x_axis_label("Feature Index")
                            .y_axis_label("Value")
                            .show(ui, |plot_ui| {
                                plot_ui.bar_chart(
                                    BarChart::new(bars)
                                        .color(TRACE_SPECTRUM)
                                        .width(0.6)
                                        .name("Feature Value"),
                                );
                            });
                    },
                );

                white_card(
                    &mut cols[1],
                    SciIcon::Cube,
                    DEEP_TEAL,
                    &format!("Extracted Features ({})", st.channel),
                    Some(&format!("Mode: {}", st.mode)),
                    |_| {},
                    |ui| {
                        egui::ScrollArea::vertical()
                            .max_height(230.0)
                            .show(ui, |ui| {
                                egui::Grid::new("fe_tbl")
                                    .striped(true)
                                    .spacing([16.0, 4.0])
                                    .show(ui, |ui| {
                                        ui.strong("Idx");
                                        ui.strong("Feature Name");
                                        ui.strong("Numerical Value");
                                        ui.end_row();
                                        for (i, k) in keys.iter().enumerate() {
                                            ui.monospace(format!("{}", i + 1));
                                            ui.label(k.strip_prefix(&prefix).unwrap_or(k));
                                            if let Some(v) = first[*k].as_f64() {
                                                ui.monospace(format!("{:.4}", v));
                                            } else {
                                                ui.label("N/A");
                                            }
                                            ui.end_row();
                                        }
                                    });
                            });
                    },
                );
            });
        }
    } else if empty_state_panel(
        ui,
        "Extract Time & Frequency Sensor Features",
        "Select channel, feature family, and preprocessing mode in the Right Inspector.",
        "Extract Features",
    ) {
        send_cal_features(st, bridge);
    }
}

pub fn draw_cal_features_inspector(
    ui: &mut egui::Ui,
    st: &mut FeaturesState,
    bridge: &mut BackendBridge,
) {
    inspector_card(ui, SciIcon::Gear, "FEATURE EXTRACTION", |ui| {
        ui.label(
            RichText::new("Sensor Channel")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_fe_ch")
            .width(ui.available_width())
            .selected_text(&st.channel)
            .show_ui(ui, |ui| {
                for i in 1..=39 {
                    let c = format!("G{:02}", i);
                    ui.selectable_value(&mut st.channel, c.clone(), &c);
                }
            });
        ui.label(
            RichText::new("Feature Family")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_fe_fs")
            .width(ui.available_width())
            .selected_text(&st.feature_set)
            .show_ui(ui, |ui| {
                for fs in ["core", "time", "frequency", "combined"] {
                    ui.selectable_value(&mut st.feature_set, fs.into(), fs);
                }
            });
        ui.label(
            RichText::new("Signal Mode")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("insp_fe_m")
            .width(ui.available_width())
            .selected_text(&st.mode)
            .show_ui(ui, |ui| {
                for m in ["raw", "filtered"] {
                    ui.selectable_value(&mut st.mode, m.into(), m);
                }
            });
        ui.add_space(8.0);
        if primary_gradient_button(ui, SciIcon::Play, "Extract Features", true).clicked() {
            send_cal_features(st, bridge);
        }
        ui.add_space(5.0);
        if secondary_outline_button(ui, SciIcon::Download, "Export Feature Matrix CSV", true)
            .clicked()
        {
            bridge.send(
                "export_results",
                json!({ "kind": "features", "mode": st.mode, "feature_set": st.feature_set }),
            );
        }
    });
}
