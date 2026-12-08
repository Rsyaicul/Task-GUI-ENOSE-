use std::env;
use std::time::{Duration, Instant};

use egui::{Align, Frame, Layout, Margin, RichText, Rounding, Sense, Stroke, Vec2};
use serde_json::{json, Value};

use crate::backend_bridge::{gui_log, BackendBridge, ConnectionState};
use crate::components::{error_banner, unsupported_state_card};
use crate::icons::{draw_icon, icon_widget, SciIcon};
use crate::models::{
    dataset_catalog_number, dataset_workstation_title, BackendResponse, DatasetRegistryEntry,
    DatasetSummary, Page, RecordingInfo, RecordingV2Summary, CATALOG_DATASET_ORDER,
};
use crate::screenshot::save_color_image_png;
use crate::theme::{
    apply_light_workstation_visuals, install_workstation_fonts, paint_horizontal_gradient, BG_APP,
    BG_CARD, BG_SECONDARY, BG_SIDEBAR, BG_SIDEBAR_HOVER, BORDER_PANEL, CTA_GRAD_END, CTA_GRAD_MID,
    CTA_GRAD_START, DEEP_TEAL, ELECTRIC_BLUE, FONT_APP_TITLE, FONT_NAV, FONT_STATUS,
    HEADER_GRAD_END, HEADER_GRAD_MID, HEADER_GRAD_START, NAV_ITEM_HEIGHT, PASTEL_BLUE_BORDER,
    PASTEL_MINT_BORDER, RAD_NAV, STATUS_ERR_BG, STATUS_ERR_DOT, STATUS_ERR_FG, STATUS_INFO_BG,
    STATUS_INFO_FG, STATUS_OK_BG, STATUS_OK_DOT, STATUS_OK_FG, STATUS_WARN_BG, STATUS_WARN_DOT,
    STATUS_WARN_FG, TEXT_MUTED, TEXT_ON_ACCENT, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::views::{
    clf_export::{
        draw_cal_classification_inspector, draw_classification, draw_export_center,
        draw_export_inspector, ClassificationState,
    },
    overview_explorer::{draw_cal_explorer_inspector, draw_explorer, ExplorerState},
    pca_silhouette_drift::{
        draw_cal_pca_inspector, draw_drift_and_silhouette, draw_drift_inspector, draw_pca,
        DriftState, PcaState, SilhouetteState,
    },
    signal_conv_filter::{
        draw_convolution, draw_convolution_inspector, draw_digital_filter,
        draw_digital_filter_inspector, draw_signal_ops, draw_signal_ops_inspector,
        send_cal_convolution, send_cal_filter, send_cal_signal_op, ConvolutionState,
        DigitalFilterState, SignalOpsState,
    },
    spectral_features::{
        draw_cal_features_inspector, draw_cal_frequency_inspector, draw_features, draw_frequency,
        send_cal_features, send_cal_frequency, FeaturesState, FrequencyState,
    },
    v2_dsp::{
        draw_v2_convolution, draw_v2_dsp_inspector, draw_v2_features, draw_v2_filter_lab,
        draw_v2_frequency, draw_v2_ml_regression, draw_v2_pca, draw_v2_signal_ops, send_v2_filter,
        send_v2_spectrum, V2DspState,
    },
    v2_labs::{
        draw_data_quality, draw_dataset_specific, draw_v2_explorer, draw_v2_lab_inspector,
        draw_v2_overview, draw_validation_center, V2LabState,
    },
    ActiveDatasetContext,
};

struct TourCaptureState {
    enabled: bool,
    step_idx: usize,
    entered_step: bool,
    settle_frames: u32,
    waiting_event: bool,
    started_at: Instant,
}

const TOUR_PAGES: [(Page, &str); 14] = [
    (Page::Overview, "01_overview.png"),
    (Page::Explorer, "02_dataset_explorer.png"),
    (Page::DataQuality, "03_data_quality.png"),
    (Page::SignalOps, "04_signal_operations.png"),
    (Page::Convolution, "05_convolution_lab.png"),
    (Page::DigitalFilter, "06_digital_filter_lab.png"),
    (Page::Frequency, "07_frequency_analysis.png"),
    (Page::Features, "08_feature_analysis.png"),
    (Page::Pca, "09_pca_visualization.png"),
    (Page::DatasetSpecific, "10_dataset_specific_analysis.png"),
    (Page::Drift, "11_drift_compensation.png"),
    (Page::Classification, "12_classification_regression.png"),
    (Page::ValidationCenter, "13_validation_center.png"),
    (Page::ExportInfo, "14_export_results.png"),
];

pub struct EnoseApp {
    bridge: BackendBridge,
    active_page: Page,
    ctx: ActiveDatasetContext,

    // Five-region responsive shell state
    sidebar_expanded: bool,
    sidebar_user_toggled: bool,
    inspector_open: bool,
    inspector_user_toggled: bool,

    // Calibration V1 states
    summary: Option<DatasetSummary>,
    audit_extra: Value,
    recordings: Vec<RecordingInfo>,
    explorer: ExplorerState,
    signal_ops: SignalOpsState,
    convolution: ConvolutionState,
    digital_filter: DigitalFilterState,
    frequency: FrequencyState,
    features: FeaturesState,
    pca: PcaState,
    silhouette: SilhouetteState,
    drift: DriftState,
    classification: ClassificationState,
    last_export_path: String,

    // Multi-dataset V2 states
    v2_lab: V2LabState,
    v2_dsp: V2DspState,

    last_error: String,
    last_warnings: Vec<String>,
    frame_count: u64,
    initialized: bool,
    tour: TourCaptureState,
}

impl EnoseApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        install_workstation_fonts(&cc.egui_ctx);
        apply_light_workstation_visuals(&cc.egui_ctx);
        let bridge = BackendBridge::new_deferred();
        let capture_tour = env::var("ENOSE_CAPTURE_SCREENSHOTS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        gui_log(
            &bridge.project_root,
            &format!(
                "EnoseApp::new completed (Light Workstation ready first, tour={})",
                capture_tour
            ),
        );
        Self {
            bridge,
            active_page: Page::Overview,
            ctx: ActiveDatasetContext::default(),
            sidebar_expanded: true,
            sidebar_user_toggled: false,
            inspector_open: true,
            inspector_user_toggled: false,
            summary: None,
            audit_extra: Value::Null,
            recordings: Vec::new(),
            explorer: ExplorerState::default(),
            signal_ops: SignalOpsState::default(),
            convolution: ConvolutionState::default(),
            digital_filter: DigitalFilterState::default(),
            frequency: FrequencyState::default(),
            features: FeaturesState::default(),
            pca: PcaState::default(),
            silhouette: SilhouetteState::default(),
            drift: DriftState::default(),
            classification: ClassificationState::default(),
            last_export_path: String::new(),
            v2_lab: V2LabState::default(),
            v2_dsp: V2DspState::default(),
            last_error: String::new(),
            last_warnings: Vec::new(),
            frame_count: 0,
            initialized: false,
            tour: TourCaptureState {
                enabled: capture_tour,
                step_idx: 0,
                entered_step: false,
                settle_frames: 0,
                waiting_event: false,
                started_at: Instant::now(),
            },
        }
    }

    fn bootstrap(&mut self) {
        self.bridge.connect_async();
        self.bridge.send("ping", json!({}));
        self.bridge.send("list_datasets", json!({}));
        self.bridge.send("get_dataset_summary", json!({}));
        self.bridge.send("list_recordings", json!({}));
        self.ctx.send(
            &mut self.bridge,
            "list_recordings_v2",
            json!({ "dataset_id": self.ctx.dataset_id, "limit": 500 }),
        );
        self.initialized = true;
    }

    fn switch_dataset(&mut self, new_id: String) {
        if new_id == self.ctx.dataset_id {
            return;
        }
        self.ctx.dataset_generation += 1;
        if let Some(entry) = self
            .v2_lab
            .datasets
            .iter()
            .find(|d| d.dataset_id == new_id)
            .cloned()
        {
            self.ctx.apply_entry(&entry);
        } else {
            self.ctx.dataset_id = new_id.clone();
            self.ctx.short_name = dataset_workstation_title(&new_id, &new_id).to_string();
        }
        self.ctx.active_recording_id.clear();
        self.ctx.channels.clear();
        self.v2_lab.v2_recordings.clear();
        self.v2_lab.multi_channels.clear();
        self.v2_lab.v2_signal = Value::Null;
        self.v2_lab.dataset_specific = Value::Null;
        self.v2_lab.data_quality = Value::Null;
        self.v2_dsp = V2DspState::default();
        self.last_error.clear();
        self.last_warnings.clear();

        self.ctx.send(
            &mut self.bridge,
            "list_recordings_v2",
            json!({ "dataset_id": self.ctx.dataset_id, "limit": 500 }),
        );
        self.on_page_enter(self.active_page);
    }

    fn sync_active_recording(&mut self) {
        if self.ctx.dataset_id == "calibration" {
            let rec = self.explorer.selected_rec.clone();
            self.ctx.active_recording_id = rec.clone();
            self.ctx.selected_channel = self.digital_filter.channel.clone();
            self.signal_ops.recording_id = rec.clone();
            self.convolution.recording_id = rec.clone();
            self.digital_filter.recording_id = rec.clone();
            self.frequency.recording_id = rec.clone();
            self.features.recording_id = rec;
        }
    }

    fn on_page_enter(&mut self, page: Page) {
        if self.ctx.dataset_id != "calibration" {
            match page {
                Page::DataQuality if self.v2_lab.data_quality.is_null() => {
                    self.ctx.send(
                        &mut self.bridge,
                        "get_data_quality_v2",
                        json!({ "dataset_id": self.ctx.dataset_id }),
                    );
                }
                Page::Explorer
                    if self.v2_lab.v2_signal.is_null()
                        && !self.ctx.active_recording_id.is_empty() =>
                {
                    self.ctx.send(
                        &mut self.bridge,
                        "get_signal_v2",
                        json!({
                            "dataset_id": self.ctx.dataset_id,
                            "recording_id": self.ctx.active_recording_id,
                            "channel": self.ctx.selected_channel,
                            "baseline_method": self.v2_lab.baseline_method
                        }),
                    );
                }
                Page::SignalOps
                    if self.v2_dsp.sig_op_data.is_null()
                        && !self.ctx.active_recording_id.is_empty() =>
                {
                    self.ctx.send(
                        &mut self.bridge,
                        "run_signal_operation_v2",
                        json!({
                            "dataset_id": self.ctx.dataset_id,
                            "recording_id": self.ctx.active_recording_id,
                            "channel_a": self.v2_dsp.ch_a,
                            "channel_b": self.v2_dsp.ch_b,
                            "operation": self.v2_dsp.op,
                            "standardize": self.v2_dsp.standardize
                        }),
                    );
                }
                Page::Convolution
                    if self.v2_dsp.conv_data.is_null()
                        && !self.ctx.active_recording_id.is_empty() =>
                {
                    self.ctx.send(
                        &mut self.bridge,
                        "run_convolution_v2",
                        json!({
                            "dataset_id": self.ctx.dataset_id,
                            "recording_id": self.ctx.active_recording_id,
                            "channel": self.v2_dsp.ch_a,
                            "kernel_type": self.v2_dsp.conv_kernel,
                            "kernel_length": self.v2_dsp.conv_len,
                            "mode": self.v2_dsp.conv_mode,
                            "boundary": self.v2_dsp.conv_boundary
                        }),
                    );
                }
                Page::DigitalFilter
                    if self.v2_dsp.filter_data.is_null()
                        && !self.ctx.active_recording_id.is_empty() =>
                {
                    send_v2_filter(&self.ctx, &mut self.v2_dsp, &mut self.bridge);
                }
                Page::Frequency
                    if self.v2_dsp.spec_data.is_null()
                        && !self.ctx.active_recording_id.is_empty()
                        && self.ctx.frequency_unit.is_some() =>
                {
                    send_v2_spectrum(&self.ctx, &self.v2_dsp, &mut self.bridge);
                }
                Page::Features if self.v2_dsp.feat_data.is_null() && !self.ctx.is_blocked() => {
                    self.ctx.send(
                        &mut self.bridge,
                        "extract_features_v2",
                        json!({
                            "dataset_id": self.ctx.dataset_id,
                            "channel": self.v2_dsp.ch_a,
                            "max_recordings": self.v2_dsp.feat_max_recs
                        }),
                    );
                }
                Page::Pca if self.v2_dsp.pca_data.is_null() && !self.ctx.is_blocked() => {
                    self.ctx.send(
                        &mut self.bridge,
                        "run_pca_v2",
                        json!({ "dataset_id": self.ctx.dataset_id }),
                    );
                }
                Page::DatasetSpecific if self.v2_lab.dataset_specific.is_null() => {
                    self.ctx.send(
                        &mut self.bridge,
                        "analyze_dataset_specific",
                        json!({ "dataset_id": self.ctx.dataset_id }),
                    );
                }
                Page::ValidationCenter if self.v2_lab.validation_center.is_null() => {
                    self.bridge.send("run_validation_center", json!({}));
                }
                _ => {}
            }
            return;
        }

        self.sync_active_recording();
        match page {
            Page::DataQuality if self.v2_lab.data_quality.is_null() => {
                self.ctx.send(
                    &mut self.bridge,
                    "get_data_quality_v2",
                    json!({ "dataset_id": "calibration" }),
                );
            }
            Page::DatasetSpecific if self.v2_lab.dataset_specific.is_null() => {
                self.ctx.send(
                    &mut self.bridge,
                    "analyze_dataset_specific",
                    json!({ "dataset_id": "calibration" }),
                );
            }
            Page::ValidationCenter if self.v2_lab.validation_center.is_null() => {
                self.bridge.send("run_validation_center", json!({}));
            }
            Page::Explorer if self.explorer.raw_data.is_null() => {
                self.bridge.send(
                    "get_raw_signal",
                    json!({
                        "recording_id": self.explorer.selected_rec,
                        "channels": self.explorer.selected_channels
                    }),
                );
            }
            Page::SignalOps if self.signal_ops.data.is_null() => {
                send_cal_signal_op(&self.signal_ops, &mut self.bridge);
            }
            Page::Convolution if self.convolution.data.is_null() => {
                send_cal_convolution(&self.convolution, &mut self.bridge);
            }
            Page::DigitalFilter if self.digital_filter.data.is_null() => {
                send_cal_filter(&mut self.digital_filter, &mut self.bridge);
            }
            Page::Frequency if self.frequency.fft_data.is_null() => {
                send_cal_frequency(&self.frequency, &mut self.bridge);
            }
            Page::Features if self.features.data.is_null() => {
                send_cal_features(&self.features, &mut self.bridge);
            }
            Page::Pca if self.pca.data.is_null() => {
                self.bridge.send(
                    "run_pca",
                    json!({ "mode": self.pca.mode, "feature_set": self.pca.feature_set }),
                );
            }
            Page::Silhouette if self.silhouette.data.is_null() => {
                self.bridge
                    .send("run_silhouette", json!({ "mode": self.silhouette.mode }));
            }
            Page::Drift if self.drift.data.is_null() => {
                self.bridge.send(
                    "run_drift_compensation",
                    json!({
                        "reference_chemical": self.drift.reference_chemical,
                        "method": self.drift.method
                    }),
                );
            }
            Page::Classification if self.classification.data.is_null() => {
                self.bridge.send(
                    "run_classification",
                    json!({
                        "model": self.classification.model,
                        "k": self.classification.k,
                        "compensation_method": self.classification.compensation_method
                    }),
                );
            }
            _ => {}
        }
    }

    fn handle_response(&mut self, resp: BackendResponse) {
        if let Some(gen) = resp.dataset_generation {
            if gen != self.ctx.dataset_generation {
                return;
            }
        }
        let req_id = resp.request_id.clone().unwrap_or_default();
        if resp.status == "error" {
            let msg = resp
                .error
                .map(|e| format!("[{}] {}", e.code, e.message))
                .unwrap_or_else(|| "Unknown backend error".into());
            self.last_error = msg;
            return;
        }
        self.last_error.clear();
        if !resp.warnings.is_empty() {
            self.last_warnings = resp.warnings;
        } else {
            self.last_warnings.clear();
        }

        if req_id.starts_with("list_datasets-") {
            if let Ok(entries) =
                serde_json::from_value::<Vec<DatasetRegistryEntry>>(resp.data["datasets"].clone())
            {
                self.v2_lab.datasets = entries;
                if let Some(cur) = self
                    .v2_lab
                    .datasets
                    .iter()
                    .find(|d| d.dataset_id == self.ctx.dataset_id)
                {
                    self.ctx.apply_entry(cur);
                }
            }
        } else if req_id.starts_with("list_recordings_v2-") {
            if let Ok(recs) =
                serde_json::from_value::<Vec<RecordingV2Summary>>(resp.data["recordings"].clone())
            {
                if let Some(chs) = resp.data["channels"].as_array() {
                    self.ctx.channels = chs
                        .iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect();
                }
                if let Some(first) = recs.iter().find(|r| r.valid).or_else(|| recs.first()) {
                    self.ctx.active_recording_id = first.recording_id.clone();
                }
                if let Some(ch0) = self.ctx.channels.first() {
                    self.ctx.selected_channel = ch0.clone();
                }
                self.v2_dsp.init_defaults_for(&self.ctx);
                self.v2_lab.multi_channels = self.ctx.channels.iter().take(3).cloned().collect();
                self.v2_lab.v2_recordings = recs;
                if !self.ctx.active_recording_id.is_empty() && self.ctx.dataset_id != "calibration"
                {
                    self.on_page_enter(self.active_page);
                }
            }
        } else if req_id.starts_with("get_signal_v2-") {
            self.v2_lab.v2_signal = resp.data;
        } else if req_id.starts_with("get_data_quality_v2-") {
            self.v2_lab.data_quality = resp.data;
        } else if req_id.starts_with("analyze_dataset_specific-") {
            self.v2_lab.dataset_specific = resp.data;
        } else if req_id.starts_with("run_validation_center-") {
            self.v2_lab.validation_center = resp.data;
        } else if req_id.starts_with("run_signal_operation_v2-") {
            self.v2_dsp.sig_op_data = resp.data;
        } else if req_id.starts_with("run_convolution_v2-") {
            self.v2_dsp.conv_data = resp.data;
        } else if req_id.starts_with("get_recommended_filters-") {
            self.v2_dsp.rec_data = resp.data;
        } else if req_id.starts_with("apply_filter_v2-") {
            self.v2_dsp.filter_data = resp.data;
        } else if req_id.starts_with("compute_spectrum_v2-") {
            self.v2_dsp.spec_data = resp.data;
        } else if req_id.starts_with("compute_stft_v2-") {
            self.v2_dsp.stft_data = resp.data;
        } else if req_id.starts_with("extract_features_v2-") {
            self.v2_dsp.feat_data = resp.data;
        } else if req_id.starts_with("run_pca_v2-") {
            self.v2_dsp.pca_data = resp.data;
        } else if req_id.starts_with("run_classification_v2-") {
            self.v2_dsp.cls_data = resp.data;
        } else if req_id.starts_with("run_regression_v2-") {
            self.v2_dsp.reg_data = resp.data;
        } else if req_id.starts_with("export_results_v2-") {
            self.last_export_path = resp.data["exported_path"]
                .as_str()
                .unwrap_or("")
                .to_string();
        } else if req_id.starts_with("get_dataset_summary-") {
            if let Ok(s) = serde_json::from_value::<DatasetSummary>(resp.data["summary"].clone()) {
                self.summary = Some(s);
            }
            self.audit_extra = resp.data;
        } else if req_id.starts_with("list_recordings-") {
            if let Ok(recs) =
                serde_json::from_value::<Vec<RecordingInfo>>(resp.data["recordings"].clone())
            {
                self.recordings = recs;
            }
        } else if req_id.starts_with("get_raw_signal-") {
            self.explorer.raw_data = resp.data;
        } else if req_id.starts_with("get_preprocessed_signal-") {
            self.explorer.prep_data = resp.data.clone();
            self.features.prep_signal = resp.data;
        } else if req_id.starts_with("run_signal_operation-") {
            self.signal_ops.data = resp.data;
        } else if req_id.starts_with("run_convolution-") {
            self.convolution.data = resp.data;
        } else if req_id.starts_with("run_filter-") {
            self.digital_filter.data = resp.data;
        } else if req_id.starts_with("compare_filters-") {
            self.digital_filter.compare_data = resp.data;
        } else if req_id.starts_with("run_fft-") {
            self.frequency.fft_data = resp.data;
        } else if req_id.starts_with("run_psd-") {
            self.frequency.psd_data = resp.data;
        } else if req_id.starts_with("extract_features-") {
            self.features.data = resp.data;
        } else if req_id.starts_with("run_pca-") {
            self.pca.data = resp.data;
        } else if req_id.starts_with("run_silhouette-") {
            self.silhouette.data = resp.data;
        } else if req_id.starts_with("run_drift_compensation-") {
            self.drift.data = resp.data;
        } else if req_id.starts_with("run_classification-") {
            self.classification.data = resp.data;
        } else if req_id.starts_with("export_results-") {
            self.last_export_path = resp.data["exported_path"]
                .as_str()
                .unwrap_or("")
                .to_string();
        }
    }

    fn drive_screenshot_tour(&mut self, ctx: &egui::Context) {
        if !self.tour.enabled {
            return;
        }
        // Handle incoming screenshot event from previous frame
        let mut captured_img = None;
        ctx.input(|i| {
            for ev in &i.raw.events {
                if let egui::Event::Screenshot { image, .. } = ev {
                    captured_img = Some(image.clone());
                }
            }
        });
        if let Some(img) = captured_img {
            if self.tour.waiting_event && self.tour.step_idx < TOUR_PAGES.len() {
                let (_, fname) = TOUR_PAGES[self.tour.step_idx];
                let out_path = self
                    .bridge
                    .project_root
                    .join("docs")
                    .join("screenshots")
                    .join(fname);
                match save_color_image_png(&img, &out_path) {
                    Ok(()) => gui_log(
                        &self.bridge.project_root,
                        &format!("Saved live GUI screenshot: {}", out_path.display()),
                    ),
                    Err(e) => gui_log(
                        &self.bridge.project_root,
                        &format!("Failed saving {}: {}", fname, e),
                    ),
                }
                self.tour.waiting_event = false;
                self.tour.step_idx += 1;
                self.tour.entered_step = false;
                self.tour.settle_frames = 0;
            }
        }

        if self.tour.step_idx >= TOUR_PAGES.len()
            || self.tour.started_at.elapsed() > Duration::from_secs(110)
        {
            gui_log(
                &self.bridge.project_root,
                "Automated GUI screenshot tour completed; closing window.",
            );
            self.tour.enabled = false;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        ctx.request_repaint();
        if !self.initialized
            || !matches!(self.bridge.state, ConnectionState::Connected)
            || self.bridge.pending_count > 0
        {
            return;
        }

        let (target_pg, _) = TOUR_PAGES[self.tour.step_idx];
        if !self.tour.entered_step {
            self.active_page = target_pg;
            self.on_page_enter(target_pg);
            self.tour.entered_step = true;
            self.tour.settle_frames = 0;
            return;
        }

        if self.bridge.pending_count == 0 && !self.tour.waiting_event {
            self.tour.settle_frames += 1;
            if self.tour.settle_frames >= 5 {
                self.tour.waiting_event = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot);
            }
        }
    }

    fn draw_right_inspector(&mut self, ui: &mut egui::Ui) {
        let is_cal = self.ctx.dataset_id == "calibration";
        match self.active_page {
            Page::Overview | Page::DataQuality | Page::DatasetSpecific | Page::ValidationCenter => {
                draw_v2_lab_inspector(
                    ui,
                    self.active_page,
                    &mut self.ctx,
                    &mut self.v2_lab,
                    &mut self.bridge,
                );
            }
            Page::Explorer => {
                if is_cal {
                    draw_cal_explorer_inspector(
                        ui,
                        &mut self.explorer,
                        &self.recordings,
                        &mut self.bridge,
                    );
                    self.sync_active_recording();
                } else {
                    draw_v2_lab_inspector(
                        ui,
                        Page::Explorer,
                        &mut self.ctx,
                        &mut self.v2_lab,
                        &mut self.bridge,
                    );
                }
            }
            Page::SignalOps => {
                if is_cal {
                    draw_signal_ops_inspector(ui, &mut self.signal_ops, &mut self.bridge);
                } else {
                    draw_v2_dsp_inspector(
                        ui,
                        Page::SignalOps,
                        &self.ctx,
                        &mut self.v2_dsp,
                        &mut self.bridge,
                    );
                }
            }
            Page::Convolution => {
                if is_cal {
                    draw_convolution_inspector(ui, &mut self.convolution, &mut self.bridge);
                } else {
                    draw_v2_dsp_inspector(
                        ui,
                        Page::Convolution,
                        &self.ctx,
                        &mut self.v2_dsp,
                        &mut self.bridge,
                    );
                }
            }
            Page::DigitalFilter => {
                if is_cal {
                    draw_digital_filter_inspector(ui, &mut self.digital_filter, &mut self.bridge);
                    self.ctx.selected_channel = self.digital_filter.channel.clone();
                } else {
                    draw_v2_dsp_inspector(
                        ui,
                        Page::DigitalFilter,
                        &self.ctx,
                        &mut self.v2_dsp,
                        &mut self.bridge,
                    );
                    self.ctx.selected_channel = self.v2_dsp.ch_a.clone();
                }
            }
            Page::Frequency => {
                if is_cal {
                    draw_cal_frequency_inspector(ui, &mut self.frequency, &mut self.bridge);
                } else {
                    draw_v2_dsp_inspector(
                        ui,
                        Page::Frequency,
                        &self.ctx,
                        &mut self.v2_dsp,
                        &mut self.bridge,
                    );
                }
            }
            Page::Features => {
                if is_cal {
                    draw_cal_features_inspector(ui, &mut self.features, &mut self.bridge);
                } else {
                    draw_v2_dsp_inspector(
                        ui,
                        Page::Features,
                        &self.ctx,
                        &mut self.v2_dsp,
                        &mut self.bridge,
                    );
                }
            }
            Page::Pca => {
                if is_cal {
                    draw_cal_pca_inspector(ui, &mut self.pca, &mut self.bridge);
                } else {
                    draw_v2_dsp_inspector(
                        ui,
                        Page::Pca,
                        &self.ctx,
                        &mut self.v2_dsp,
                        &mut self.bridge,
                    );
                }
            }
            Page::Drift | Page::Silhouette => {
                if is_cal {
                    draw_drift_inspector(
                        ui,
                        &mut self.drift,
                        &mut self.silhouette,
                        &mut self.bridge,
                    );
                } else {
                    draw_v2_lab_inspector(
                        ui,
                        Page::Overview,
                        &mut self.ctx,
                        &mut self.v2_lab,
                        &mut self.bridge,
                    );
                }
            }
            Page::Classification => {
                if is_cal {
                    draw_cal_classification_inspector(
                        ui,
                        &mut self.classification,
                        &mut self.bridge,
                    );
                } else {
                    draw_v2_dsp_inspector(
                        ui,
                        Page::Classification,
                        &self.ctx,
                        &mut self.v2_dsp,
                        &mut self.bridge,
                    );
                }
            }
            Page::ExportInfo => {
                draw_export_inspector(ui, &self.ctx, &self.last_export_path, &mut self.bridge);
            }
        }
    }
}

impl eframe::App for EnoseApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.frame_count == 0 {
            gui_log(&self.bridge.project_root, "First GUI frame rendered!");
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
            ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        }
        self.frame_count += 1;
        if self.frame_count == 2 && !self.initialized {
            self.bootstrap();
        }
        for resp in self.bridge.poll() {
            self.handle_response(resp);
        }
        if matches!(
            self.bridge.state,
            ConnectionState::Busy | ConnectionState::Connecting
        ) || !self.initialized
        {
            ctx.request_repaint();
        }

        // Responsive collapse defaults on narrow viewports (PART 12 & PART 40)
        let win_w = ctx.screen_rect().width();
        if !self.sidebar_user_toggled {
            self.sidebar_expanded = win_w >= 1100.0;
        }
        if !self.inspector_user_toggled {
            self.inspector_open = win_w >= 1040.0;
        }

        let mut pending_dataset_switch: Option<String> = None;
        let mut trigger_reconnect = false;
        let mut quick_filter_jump = false;
        // REGION A: GLACIER WHITE INSTRUMENT COMMAND RIBBON (with 3px Cobalt-Emerald top rule)
        egui::TopBottomPanel::top("workstation_header")
            .exact_height(62.0)
            .show_separator_line(false)
            .frame(
                Frame::none()
                    .fill(BG_CARD)
                    .inner_margin(Margin::symmetric(14.0, 6.0)),
            )
            .show(ctx, |ui| {
                let top_stripe = egui::Rect::from_min_max(
                    egui::pos2(0.0, 0.0),
                    egui::pos2(ctx.screen_rect().right(), 3.5),
                );
                paint_horizontal_gradient(
                    ui.painter(),
                    top_stripe,
                    0.0,
                    HEADER_GRAD_START,
                    HEADER_GRAD_MID,
                    HEADER_GRAD_END,
                );
                let bot_y = 61.0;
                ui.painter().line_segment(
                    [
                        egui::pos2(0.0, bot_y),
                        egui::pos2(ctx.screen_rect().right(), bot_y),
                    ],
                    Stroke::new(1.0_f32, BORDER_PANEL),
                );

                ui.horizontal_centered(|ui| {
                    // Sidebar collapse/expand icon button
                    let (sb_rect, sb_resp) =
                        ui.allocate_exact_size(Vec2::splat(32.0), Sense::click());
                    let sb_fill = if sb_resp.hovered() {
                        BG_SIDEBAR_HOVER
                    } else {
                        BG_SECONDARY
                    };
                    ui.painter()
                        .rect_filled(sb_rect, Rounding::same(6.0), sb_fill);
                    ui.painter().rect_stroke(
                        sb_rect,
                        Rounding::same(6.0),
                        Stroke::new(
                            1.0_f32,
                            if sb_resp.hovered() {
                                ELECTRIC_BLUE
                            } else {
                                BORDER_PANEL
                            },
                        ),
                    );
                    draw_icon(
                        ui.painter(),
                        sb_rect.shrink(6.0),
                        SciIcon::SidebarToggle,
                        ELECTRIC_BLUE,
                    );
                    if sb_resp
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .on_hover_text("Collapse / Expand Navigation Rail")
                        .clicked()
                    {
                        self.sidebar_expanded = !self.sidebar_expanded;
                        self.sidebar_user_toggled = true;
                    }

                    // Cobalt Waveform Emblem + Crisp Dark Identity
                    let (logo_r, _) = ui.allocate_exact_size(Vec2::splat(34.0), Sense::hover());
                    paint_horizontal_gradient(
                        ui.painter(),
                        logo_r,
                        8.0,
                        CTA_GRAD_START,
                        CTA_GRAD_MID,
                        CTA_GRAD_END,
                    );
                    draw_icon(
                        ui.painter(),
                        logo_r.shrink(5.5),
                        SciIcon::WaveformLogo,
                        TEXT_ON_ACCENT,
                    );

                    ui.label(
                        RichText::new("E-NOSE SIGNAL LAB")
                            .size(FONT_APP_TITLE)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    Frame::none()
                        .fill(STATUS_OK_BG)
                        .rounding(Rounding::same(6.0))
                        .stroke(Stroke::new(1.0_f32, PASTEL_MINT_BORDER))
                        .inner_margin(Margin::symmetric(7.0, 2.0))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("V2.1")
                                    .size(11.5)
                                    .strong()
                                    .color(STATUS_OK_FG),
                            );
                        });

                    ui.add_space(10.0);

                    // CENTER: Light-inset Global Dataset & Recording Capsule
                    Frame::none()
                        .fill(BG_SECONDARY)
                        .rounding(Rounding::same(8.0))
                        .inner_margin(Margin::symmetric(10.0, 4.0))
                        .stroke(Stroke::new(1.0_f32, BORDER_PANEL))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                icon_widget(
                                    ui,
                                    SciIcon::for_dataset(&self.ctx.dataset_id),
                                    16.0,
                                    ELECTRIC_BLUE,
                                );
                                let mut chosen_ds = self.ctx.dataset_id.clone();
                                let cur_text = format!(
                                    "{}  {}",
                                    dataset_catalog_number(&self.ctx.dataset_id),
                                    self.ctx.short_name
                                );
                                egui::ComboBox::from_id_salt("hdr_global_ds")
                                    .width(235.0)
                                    .selected_text(
                                        RichText::new(cur_text)
                                            .size(13.0)
                                            .strong()
                                            .color(TEXT_PRIMARY),
                                    )
                                    .show_ui(ui, |ui| {
                                        for cid in CATALOG_DATASET_ORDER {
                                            if let Some(d) = self
                                                .v2_lab
                                                .datasets
                                                .iter()
                                                .find(|x| x.dataset_id == cid)
                                            {
                                                ui.selectable_value(
                                                    &mut chosen_ds,
                                                    d.dataset_id.clone(),
                                                    d.selector_label(),
                                                );
                                            } else {
                                                let lbl = format!(
                                                    "{} {}",
                                                    dataset_catalog_number(cid),
                                                    dataset_workstation_title(cid, cid)
                                                );
                                                ui.selectable_value(
                                                    &mut chosen_ds,
                                                    cid.to_string(),
                                                    lbl,
                                                );
                                            }
                                        }
                                    });
                                if chosen_ds != self.ctx.dataset_id {
                                    pending_dataset_switch = Some(chosen_ds);
                                }

                                // Optional compact recording selector when space permits
                                if win_w >= 1220.0 {
                                    ui.separator();
                                    ui.label(
                                        RichText::new("Rec:")
                                            .size(11.5)
                                            .color(TEXT_SECONDARY)
                                            .strong(),
                                    );
                                    if self.ctx.dataset_id == "calibration" {
                                        let prev = self.explorer.selected_rec.clone();
                                        egui::ComboBox::from_id_salt("hdr_cal_rec")
                                            .width(175.0)
                                            .selected_text(&self.explorer.selected_rec)
                                            .show_ui(ui, |ui| {
                                                for r in self.recordings.iter().take(120) {
                                                    ui.selectable_value(
                                                        &mut self.explorer.selected_rec,
                                                        r.recording_id.clone(),
                                                        &r.recording_id,
                                                    );
                                                }
                                            });
                                        if self.explorer.selected_rec != prev {
                                            self.sync_active_recording();
                                            self.digital_filter.data = Value::Null;
                                            self.explorer.raw_data = Value::Null;
                                            self.on_page_enter(self.active_page);
                                        }
                                    } else if !self.v2_lab.v2_recordings.is_empty() {
                                        let prev = self.ctx.active_recording_id.clone();
                                        egui::ComboBox::from_id_salt("hdr_v2_rec")
                                            .width(175.0)
                                            .selected_text(&self.ctx.active_recording_id)
                                            .show_ui(ui, |ui| {
                                                for r in self.v2_lab.v2_recordings.iter().take(120)
                                                {
                                                    ui.selectable_value(
                                                        &mut self.ctx.active_recording_id,
                                                        r.recording_id.clone(),
                                                        &r.recording_id,
                                                    );
                                                }
                                            });
                                        if self.ctx.active_recording_id != prev {
                                            self.v2_dsp.filter_data = Value::Null;
                                            self.v2_lab.v2_signal = Value::Null;
                                            self.on_page_enter(self.active_page);
                                        }
                                    }
                                }
                            });
                        });

                    // RIGHT: Inspector toggle + Live Backend Connection Pill + 4-Stage Filter shortcut
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let (in_rect, in_resp) =
                            ui.allocate_exact_size(Vec2::splat(32.0), Sense::click());
                        let in_bg = if self.inspector_open {
                            STATUS_INFO_BG
                        } else if in_resp.hovered() {
                            BG_SIDEBAR_HOVER
                        } else {
                            BG_SECONDARY
                        };
                        ui.painter()
                            .rect_filled(in_rect, Rounding::same(6.0), in_bg);
                        ui.painter().rect_stroke(
                            in_rect,
                            Rounding::same(6.0),
                            Stroke::new(
                                1.0_f32,
                                if self.inspector_open {
                                    ELECTRIC_BLUE
                                } else {
                                    BORDER_PANEL
                                },
                            ),
                        );
                        draw_icon(
                            ui.painter(),
                            in_rect.shrink(6.0),
                            SciIcon::InspectorToggle,
                            if self.inspector_open {
                                ELECTRIC_BLUE
                            } else {
                                TEXT_SECONDARY
                            },
                        );
                        if in_resp
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .on_hover_text("Show / Hide Right Parameter Inspector")
                            .clicked()
                        {
                            self.inspector_open = !self.inspector_open;
                            self.inspector_user_toggled = true;
                        }

                        if win_w >= 1180.0 && self.active_page != Page::DigitalFilter {
                            let flt_btn = egui::Button::new(
                                RichText::new("4-Stage Clean+Filter")
                                    .size(11.8)
                                    .strong()
                                    .color(TEXT_ON_ACCENT),
                            )
                            .fill(DEEP_TEAL)
                            .rounding(Rounding::same(7.0));
                            if ui
                                .add(flt_btn)
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text(
                                    "Jump directly to Raw -> Cleaned -> Filtered DSP Laboratory",
                                )
                                .clicked()
                            {
                                quick_filter_jump = true;
                            }
                        }

                        // Real backend connection indicator pill (PART 13)
                        let (bg_c, dot_c, fg_c, txt, show_spin, show_reconn) =
                            match &self.bridge.state {
                                ConnectionState::Connected => (
                                    STATUS_OK_BG,
                                    STATUS_OK_DOT,
                                    STATUS_OK_FG,
                                    "Backend connected",
                                    false,
                                    false,
                                ),
                                ConnectionState::Connecting => (
                                    STATUS_WARN_BG,
                                    STATUS_WARN_DOT,
                                    STATUS_WARN_FG,
                                    "Connecting...",
                                    true,
                                    false,
                                ),
                                ConnectionState::Busy => (
                                    STATUS_INFO_BG,
                                    ELECTRIC_BLUE,
                                    STATUS_INFO_FG,
                                    "Processing...",
                                    true,
                                    false,
                                ),
                                ConnectionState::Disconnected => (
                                    STATUS_ERR_BG,
                                    STATUS_ERR_DOT,
                                    STATUS_ERR_FG,
                                    "Backend disconnected",
                                    false,
                                    true,
                                ),
                                ConnectionState::Error(_) => (
                                    STATUS_ERR_BG,
                                    STATUS_ERR_DOT,
                                    STATUS_ERR_FG,
                                    "Backend error",
                                    false,
                                    true,
                                ),
                            };

                        if show_reconn && ui.button("Reconnect").clicked() {
                            trigger_reconnect = true;
                        }

                        Frame::none()
                            .fill(bg_c)
                            .rounding(Rounding::same(16.0))
                            .inner_margin(Margin::symmetric(11.0, 5.0))
                            .stroke(Stroke::new(1.0_f32, dot_c))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let (dr, _) =
                                        ui.allocate_exact_size(Vec2::splat(8.5), Sense::hover());
                                    ui.painter().circle_filled(dr.center(), 4.2, dot_c);
                                    if show_spin {
                                        ui.spinner();
                                    }
                                    ui.label(RichText::new(txt).size(12.0).strong().color(fg_c));
                                });
                            });
                    });
                });
            });
        // REGION E: BOTTOM STATUS BAR (PART 34)
        egui::TopBottomPanel::bottom("workstation_status_bar")
            .exact_height(29.0)
            .frame(
                Frame::none()
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0_f32, BORDER_PANEL))
                    .inner_margin(Margin::symmetric(14.0, 4.0)),
            )
            .show(ctx, |ui| {
                let state_word = match &self.bridge.state {
                    ConnectionState::Connected => "Ready",
                    ConnectionState::Connecting => "Starting Python...",
                    ConnectionState::Busy => "Computing DSP...",
                    ConnectionState::Disconnected => "Disconnected",
                    ConnectionState::Error(_) => "Error",
                };
                let full_tip = format!(
                    "Dataset: {} | Recording: {} | Channel: {} | Axis: {} ({}) | State: {}",
                    self.ctx.short_name,
                    self.ctx.active_recording_id,
                    self.ctx.selected_channel,
                    self.ctx.axis_type,
                    self.ctx.axis_unit,
                    state_word
                );

                ui.horizontal_centered(|ui| {
                    icon_widget(ui, SciIcon::WaveformLogo, 13.0, ELECTRIC_BLUE);
                    ui.label(
                        RichText::new("Python DSP Engine")
                            .size(FONT_STATUS)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.separator();
                    ui.label(
                        RichText::new("Rust Desktop Interface")
                            .size(FONT_STATUS)
                            .color(TEXT_SECONDARY),
                    );
                    ui.separator();
                    ui.label(
                        RichText::new(format!("Dataset: {}", self.ctx.short_name))
                            .size(FONT_STATUS)
                            .color(ELECTRIC_BLUE)
                            .strong(),
                    )
                    .on_hover_text(&full_tip);

                    if win_w >= 1140.0 {
                        ui.separator();
                        ui.label(
                            RichText::new(format!(
                                "Ch: {} | Axis: {} ({})",
                                self.ctx.selected_channel, self.ctx.axis_type, self.ctx.axis_unit
                            ))
                            .size(FONT_STATUS)
                            .color(TEXT_SECONDARY),
                        );
                    }
                    if win_w >= 1340.0 && !self.ctx.active_recording_id.is_empty() {
                        ui.separator();
                        ui.label(
                            RichText::new(format!("Rec: {}", self.ctx.active_recording_id))
                                .size(FONT_STATUS)
                                .color(TEXT_MUTED),
                        );
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new("Instrumentation Engineering - ITS")
                                .size(FONT_STATUS)
                                .strong()
                                .color(TEXT_SECONDARY),
                        );
                        ui.separator();
                        ui.label(RichText::new("V2.1").size(FONT_STATUS).color(TEXT_MUTED));
                        ui.separator();
                        ui.label(
                            RichText::new(format!("State: {}", state_word))
                                .size(FONT_STATUS)
                                .color(if self.last_error.is_empty() {
                                    STATUS_OK_FG
                                } else {
                                    STATUS_ERR_FG
                                }),
                        );
                    });
                });
            });
        // REGION B: GROUPED ARCHITECTURAL NAVIGATION RAIL
        let sb_width = if self.sidebar_expanded { 228.0 } else { 58.0 };
        egui::SidePanel::left("workstation_sidebar")
            .exact_width(sb_width)
            .resizable(false)
            .frame(
                Frame::none()
                    .fill(BG_SIDEBAR)
                    .stroke(Stroke::new(1.0_f32, BORDER_PANEL))
                    .inner_margin(Margin::symmetric(8.0, 6.0)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if self.sidebar_expanded {
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new("LABORATORY RAIL")
                                .size(10.8)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let toggle_lbl = if self.sidebar_expanded { "<" } else { ">" };
                        if ui
                            .small_button(toggle_lbl)
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .on_hover_text("Collapse / Expand Sidebar")
                            .clicked()
                        {
                            self.sidebar_expanded = !self.sidebar_expanded;
                            self.sidebar_user_toggled = true;
                        }
                    });
                });
                ui.add_space(2.0);

                let reserve_telemetry_h = if self.sidebar_expanded {
                    52.0_f32
                } else {
                    8.0_f32
                };
                let scroll_h = (ui.available_height() - reserve_telemetry_h).max(160.0);
                let mut next_page = None;

                egui::ScrollArea::vertical()
                    .max_height(scroll_h)
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 2.5;
                        for &pg in &Page::SIDEBAR_ITEMS {
                            if self.sidebar_expanded {
                                let group_lbl = match pg {
                                    Page::Overview => Some("MONITOR"),
                                    Page::SignalOps => Some("4-STAGE DSP PIPELINE"),
                                    Page::Features => Some("FEATURES & MODELS"),
                                    Page::ValidationCenter => Some("QUALITY & EXPORT"),
                                    _ => None,
                                };
                                if let Some(glbl) = group_lbl {
                                    if pg != Page::Overview {
                                        ui.add_space(4.0);
                                    }
                                    ui.label(
                                        RichText::new(glbl).size(9.8).strong().color(TEXT_MUTED),
                                    );
                                }
                            }
                            let selected = self.active_page == pg
                                || (pg == Page::Drift && self.active_page == Page::Silhouette);
                            let item_w = ui.available_width();
                            let (rect, resp) = ui.allocate_exact_size(
                                Vec2::new(item_w, NAV_ITEM_HEIGHT),
                                Sense::click(),
                            );
                            if ui.is_rect_visible(rect) {
                                if selected {
                                    paint_horizontal_gradient(
                                        ui.painter(),
                                        rect,
                                        RAD_NAV,
                                        CTA_GRAD_START,
                                        CTA_GRAD_MID,
                                        CTA_GRAD_END,
                                    );
                                } else if resp.hovered() {
                                    ui.painter().rect_filled(
                                        rect,
                                        Rounding::same(RAD_NAV),
                                        BG_SIDEBAR_HOVER,
                                    );
                                    ui.painter().rect_stroke(
                                        rect,
                                        Rounding::same(RAD_NAV),
                                        Stroke::new(1.0_f32, PASTEL_BLUE_BORDER),
                                    );
                                }
                                let icon_col = if selected {
                                    TEXT_ON_ACCENT
                                } else if resp.hovered() {
                                    ELECTRIC_BLUE
                                } else {
                                    TEXT_SECONDARY
                                };
                                let text_col = if selected {
                                    TEXT_ON_ACCENT
                                } else if resp.hovered() {
                                    ELECTRIC_BLUE
                                } else {
                                    TEXT_PRIMARY
                                };

                                if self.sidebar_expanded {
                                    let ir = egui::Rect::from_min_size(
                                        egui::pos2(rect.left() + 10.0, rect.center().y - 8.5),
                                        Vec2::splat(17.0),
                                    );
                                    draw_icon(ui.painter(), ir, SciIcon::for_page(pg), icon_col);
                                    ui.painter().text(
                                        egui::pos2(ir.right() + 9.0, rect.center().y),
                                        egui::Align2::LEFT_CENTER,
                                        pg.nav_label(),
                                        egui::FontId::proportional(FONT_NAV),
                                        text_col,
                                    );
                                } else {
                                    let ir = egui::Rect::from_center_size(
                                        rect.center(),
                                        Vec2::splat(18.0),
                                    );
                                    draw_icon(ui.painter(), ir, SciIcon::for_page(pg), icon_col);
                                }
                            }
                            let resp = resp
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text(pg.nav_label());
                            if resp.clicked() {
                                next_page = Some(pg);
                            }
                        }
                    });

                // Clean hardware telemetry footer replacing decorative gradient wave
                if self.sidebar_expanded && ui.available_height() >= 40.0 {
                    let (samp_main, _) = self.ctx.verified_sampling_display();
                    ui.with_layout(Layout::bottom_up(Align::LEFT), |ui| {
                        Frame::none()
                            .fill(BG_SECONDARY)
                            .rounding(Rounding::same(8.0))
                            .inner_margin(Margin::symmetric(10.0, 5.0))
                            .stroke(Stroke::new(1.0_f32, BORDER_PANEL))
                            .show(ui, |ui| {
                                ui.set_min_width(ui.available_width());
                                ui.label(
                                    RichText::new("ACQUISITION TELEMETRY")
                                        .size(9.8)
                                        .strong()
                                        .color(TEXT_MUTED),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "{} | {}",
                                        self.ctx.dataset_id, samp_main
                                    ))
                                    .size(11.2)
                                    .strong()
                                    .color(ELECTRIC_BLUE),
                                );
                            });
                    });
                }

                if let Some(pg) = next_page {
                    self.active_page = pg;
                    self.on_page_enter(pg);
                }
            });
        // REGION D: RIGHT PARAMETER & METRICS INSPECTOR (PART 18 & PART 19)
        if self.inspector_open {
            egui::SidePanel::right("workstation_inspector")
                .default_width(292.0)
                .width_range(250.0..=360.0)
                .resizable(true)
                .frame(
                    Frame::none()
                        .fill(BG_SECONDARY)
                        .stroke(Stroke::new(1.0_f32, BORDER_PANEL))
                        .inner_margin(Margin::same(10.0)),
                )
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        self.draw_right_inspector(ui);
                    });
                });
        }
        // REGION C: CENTRAL SCIENTIFIC WORKSPACE (PART 16)
        let mut nav_target: Option<Page> = None;
        let is_cal = self.ctx.dataset_id == "calibration";

        egui::CentralPanel::default()
            .frame(Frame::none().fill(BG_APP).inner_margin(Margin::same(14.0)))
            .show(ctx, |ui| {
                if matches!(self.bridge.state, ConnectionState::Connecting) {
                    Frame::none()
                        .fill(STATUS_INFO_BG)
                        .rounding(Rounding::same(10.0))
                        .inner_margin(Margin::symmetric(12.0, 8.0))
                        .stroke(Stroke::new(1.0_f32, ELECTRIC_BLUE))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                ui.label(
                                    RichText::new(
                                        "Starting Python DSP Engine and verifying eight E-Nose datasets...",
                                    )
                                    .color(STATUS_INFO_FG)
                                    .strong(),
                                );
                            });
                        });
                    ui.add_space(8.0);
                }

                let err_to_show = match &self.bridge.state {
                    ConnectionState::Error(e) => Some(e.clone()),
                    _ if !self.last_error.is_empty() => Some(self.last_error.clone()),
                    _ => None,
                };
                if let Some(emsg) = err_to_show {
                    if error_banner(ui, "Python Backend Processing Notice / Error", &emsg) {
                        trigger_reconnect = true;
                    }
                    ui.add_space(8.0);
                }

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| match self.active_page {
                        Page::Overview => draw_v2_overview(
                            ui,
                            &self.ctx,
                            &self.v2_lab,
                            &self.summary,
                            &self.audit_extra,
                            &mut self.bridge,
                            &mut pending_dataset_switch,
                            &mut nav_target,
                        ),
                        Page::DataQuality => {
                            draw_data_quality(ui, &self.ctx, &mut self.v2_lab, &mut self.bridge)
                        }
                        Page::Explorer => {
                            if is_cal {
                                draw_explorer(
                                    ui,
                                    &mut self.explorer,
                                    &self.recordings,
                                    &mut self.bridge,
                                )
                            } else {
                                draw_v2_explorer(
                                    ui,
                                    &mut self.ctx,
                                    &mut self.v2_lab,
                                    &mut self.bridge,
                                )
                            }
                        }
                        Page::SignalOps => {
                            if is_cal {
                                let rec = self.explorer.selected_rec.clone();
                                draw_signal_ops(ui, &mut self.signal_ops, &rec, &mut self.bridge);
                            } else {
                                draw_v2_signal_ops(
                                    ui,
                                    &self.ctx,
                                    &mut self.v2_dsp,
                                    &mut self.bridge,
                                );
                            }
                        }
                        Page::Convolution => {
                            if is_cal {
                                draw_convolution(ui, &mut self.convolution, &mut self.bridge)
                            } else {
                                draw_v2_convolution(
                                    ui,
                                    &self.ctx,
                                    &mut self.v2_dsp,
                                    &mut self.bridge,
                                );
                            }
                        }
                        Page::DigitalFilter => {
                            if is_cal {
                                draw_digital_filter(
                                    ui,
                                    &mut self.digital_filter,
                                    &mut self.bridge,
                                    &mut nav_target,
                                )
                            } else {
                                draw_v2_filter_lab(
                                    ui,
                                    &self.ctx,
                                    &mut self.v2_dsp,
                                    &mut self.bridge,
                                    &mut nav_target,
                                );
                            }
                        }
                        Page::Frequency => {
                            if is_cal {
                                draw_frequency(ui, &mut self.frequency, &mut self.bridge)
                            } else {
                                draw_v2_frequency(
                                    ui,
                                    &self.ctx,
                                    &mut self.v2_dsp,
                                    &mut self.bridge,
                                );
                            }
                        }
                        Page::Features => {
                            if is_cal {
                                draw_features(ui, &mut self.features, &mut self.bridge)
                            } else {
                                draw_v2_features(ui, &self.ctx, &mut self.v2_dsp, &mut self.bridge);
                            }
                        }
                        Page::Pca => {
                            if is_cal {
                                draw_pca(ui, &mut self.pca, &mut self.bridge)
                            } else {
                                draw_v2_pca(ui, &self.ctx, &mut self.v2_dsp, &mut self.bridge);
                            }
                        }
                        Page::Drift | Page::Silhouette => {
                            if is_cal {
                                if self.active_page == Page::Silhouette {
                                    self.drift.active_subtab = "silhouette".into();
                                    self.active_page = Page::Drift;
                                }
                                draw_drift_and_silhouette(
                                    ui,
                                    &mut self.drift,
                                    &mut self.silhouette,
                                    &mut self.bridge,
                                );
                            } else {
                                let (_, reason) = self.ctx.cap("batch_drift");
                                unsupported_state_card(
                                    ui,
                                    "Cross-Batch Drift & Silhouette Protocol",
                                    &format!(
                                        "{} Switch to Dataset '07 Calibration Chemicals' in the top header to run multi-batch calibration alignment.",
                                        reason
                                    ),
                                );
                            }
                        }
                        Page::Classification => {
                            if is_cal {
                                draw_classification(ui, &mut self.classification, &mut self.bridge)
                            } else {
                                draw_v2_ml_regression(
                                    ui,
                                    &self.ctx,
                                    &mut self.v2_dsp,
                                    &mut self.bridge,
                                )
                            }
                        }
                        Page::DatasetSpecific => {
                            draw_dataset_specific(ui, &self.ctx, &mut self.v2_lab, &mut self.bridge)
                        }
                        Page::ValidationCenter => {
                            draw_validation_center(ui, &mut self.v2_lab, &mut self.bridge)
                        }
                        Page::ExportInfo => {
                            let (clean_cfg, fm) = if is_cal {
                                (
                                    self.digital_filter.cleaning.clone(),
                                    self.digital_filter.method.clone(),
                                )
                            } else {
                                (
                                    self.v2_dsp.cleaning.clone(),
                                    self.v2_dsp.filter_method.clone(),
                                )
                            };
                            draw_export_center(
                                ui,
                                &self.ctx,
                                &clean_cfg,
                                &fm,
                                &self.last_export_path,
                                &mut self.bridge,
                            );
                        }
                    });
            });

        if trigger_reconnect {
            self.last_error.clear();
            self.bootstrap();
        }
        if let Some(ds_id) = pending_dataset_switch {
            self.switch_dataset(ds_id);
        }
        if quick_filter_jump {
            nav_target = Some(Page::DigitalFilter);
        }
        if let Some(pg) = nav_target {
            self.active_page = pg;
            self.on_page_enter(pg);
        }

        self.drive_screenshot_tour(ctx);
    }
}
