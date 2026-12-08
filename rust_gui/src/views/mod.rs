pub mod clf_export;
pub mod overview_explorer;
pub mod pca_silhouette_drift;
pub mod signal_conv_filter;
pub mod spectral_features;
pub mod v2_dsp;
pub mod v2_labs;

use egui::{Frame, Margin, RichText, Rounding, Stroke};
use serde_json::Value;

use crate::backend_bridge::BackendBridge;
use crate::components::{primary_gradient_button, unsupported_state_card, xy_points_decimated};
use crate::icons::{icon_widget, SciIcon};
use crate::models::{dataset_workstation_title, DatasetRegistryEntry};
use crate::theme::{
    card_shadow, BG_CARD, BORDER_PANEL, ELECTRIC_BLUE, RAD_CARD, TEXT_MUTED, TEXT_PRIMARY,
};

#[derive(Debug, Clone)]
pub struct ActiveDatasetContext {
    pub dataset_id: String,
    pub dataset_generation: u64,
    pub short_name: String,
    pub status: String,
    pub status_reason: String,
    pub restriction_mode: String,
    pub axis_type: String,
    pub axis_unit: String,
    pub frequency_unit: Option<String>,
    pub sampling_interval: Option<f64>,
    pub sampling_hz: Option<f64>,
    pub sampling_regular: bool,
    pub sampling_provenance: String,
    pub channels: Vec<String>,
    pub active_recording_id: String,
    pub selected_channel: String,
    pub capabilities: Value,
}

impl Default for ActiveDatasetContext {
    fn default() -> Self {
        Self {
            dataset_id: "calibration".into(),
            dataset_generation: 1,
            short_name: "Calibration Chemicals".into(),
            status: "OK".into(),
            status_reason: String::new(),
            restriction_mode: "standard".into(),
            axis_type: "time".into(),
            axis_unit: "s".into(),
            frequency_unit: Some("Hz".into()),
            sampling_interval: Some(1.0),
            sampling_hz: Some(1.0),
            sampling_regular: true,
            sampling_provenance: "documented_txt_1Hz (Ts = 1.0 s)".into(),
            channels: (1..=39).map(|i| format!("G{:02}", i)).collect(),
            active_recording_id: "20211210-anqi-100ppm-1".into(),
            selected_channel: "G01".into(),
            capabilities: Value::Null,
        }
    }
}

impl ActiveDatasetContext {
    pub fn apply_entry(&mut self, entry: &DatasetRegistryEntry) {
        self.dataset_id = entry.dataset_id.clone();
        self.short_name =
            dataset_workstation_title(&entry.dataset_id, &entry.short_name).to_string();
        self.status = entry.status.clone();
        self.status_reason = entry.status_reason.clone();
        self.restriction_mode = entry.restriction_mode.clone();
        self.axis_type = entry.axis_type.clone();
        self.axis_unit = entry.axis_unit.clone();
        self.frequency_unit = entry.frequency_unit.clone();
        self.sampling_interval = entry.default_sampling_interval;
        self.sampling_hz = entry.default_sampling_hz;
        self.sampling_regular = entry.sampling_regular;
        self.sampling_provenance = entry.sampling_provenance.clone();
        self.capabilities = entry.capabilities.clone();
    }

    pub fn is_blocked(&self) -> bool {
        self.status == "BLOCKED"
    }

    pub fn cap(&self, key: &str) -> (bool, String) {
        if self.is_blocked() {
            return (false, self.status_reason.clone());
        }
        if let Some(obj) = self.capabilities.get(key) {
            let sup = obj["supported"].as_bool().unwrap_or(true);
            let reason = obj["reason"].as_str().unwrap_or("").to_string();
            return (sup, reason);
        }
        (true, String::new())
    }

    /// Scientifically verified sampling description for summary cards & status bar (PART 17 & PART 26).
    pub fn verified_sampling_display(&self) -> (String, String) {
        match self.dataset_id.as_str() {
            "staircase" => (
                "dV = 0.20 V".to_string(),
                "Heater sweep (cycles/V)".to_string(),
            ),
            "nh3_h2" => (
                "Sample index".to_string(),
                "Unverified Hz (cycles/sample)".to_string(),
            ),
            "fruit" => (
                "Irregular UTC".to_string(),
                "Async streams (FFT disabled)".to_string(),
            ),
            _ => {
                if let Some(fs) = self.sampling_hz {
                    if fs >= 0.1 {
                        (
                            format!("{:.2} Hz", fs),
                            format!("Ts = {:.2} s (regular)", 1.0 / fs),
                        )
                    } else {
                        let ts = self.sampling_interval.unwrap_or(1.0 / fs.max(1e-9));
                        (
                            format!("Ts = {:.0} s", ts),
                            format!("fs = {:.4} Hz (regular)", fs),
                        )
                    }
                } else if !self.sampling_regular {
                    ("Irregular sampling".to_string(), self.axis_type.clone())
                } else {
                    (
                        format!("{} ({})", self.axis_type, self.axis_unit),
                        self.frequency_unit
                            .clone()
                            .unwrap_or_else(|| "Index domain".into()),
                    )
                }
            }
        }
    }

    pub fn send(&self, bridge: &mut BackendBridge, action: &str, params: Value) {
        bridge.send_with_gen(action, params, Some(self.dataset_generation));
    }
}

pub fn f64_vec(v: &Value) -> Vec<f64> {
    v.as_array()
        .map(|arr| arr.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect())
        .unwrap_or_default()
}

pub fn xy_points(xs: &[f64], ys: &[f64]) -> Vec<[f64; 2]> {
    xy_points_decimated(xs, ys, 2400)
}

pub fn capability_notice(ui: &mut egui::Ui, label: &str, reason: &str) {
    unsupported_state_card(ui, label, reason);
}

pub fn empty_state_panel(ui: &mut egui::Ui, title: &str, cause: &str, cta: &str) -> bool {
    let mut clicked = false;
    Frame::none()
        .fill(BG_CARD)
        .rounding(Rounding::same(RAD_CARD))
        .shadow(card_shadow())
        .inner_margin(Margin::same(18.0))
        .stroke(Stroke::new(1.0_f32, BORDER_PANEL))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                icon_widget(ui, SciIcon::Info, 20.0, ELECTRIC_BLUE);
                ui.label(RichText::new(title).strong().size(14.5).color(TEXT_PRIMARY));
            });
            ui.add_space(4.0);
            ui.label(RichText::new(cause).color(TEXT_MUTED).size(12.5));
            ui.add_space(10.0);
            if primary_gradient_button(ui, SciIcon::Play, cta, false).clicked() {
                clicked = true;
            }
        });
    clicked
}
