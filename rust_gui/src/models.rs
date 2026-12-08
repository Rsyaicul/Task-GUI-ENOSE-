use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

fn null_to_empty<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let v = Value::deserialize(deserializer)?;
    Ok(match v {
        Value::Null => String::new(),
        Value::String(s) => s,
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        other => other.to_string(),
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct BackendRequest {
    pub request_id: String,
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset_generation: Option<u64>,
    pub parameters: Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BackendErrorInfo {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct BackendResponse {
    pub request_id: Option<String>,
    #[serde(default)]
    pub protocol_version: Option<String>,
    #[serde(default)]
    pub dataset_generation: Option<u64>,
    #[serde(default)]
    pub elapsed_ms: Option<f64>,
    pub status: String,
    #[serde(default)]
    pub data: Value,
    #[serde(default)]
    pub error: Option<BackendErrorInfo>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[allow(dead_code)]
pub struct DatasetSummary {
    pub total_files: usize,
    pub readable_recordings: usize,
    pub unreadable_recordings: usize,
    pub valid_for_modeling: usize,
    pub excluded_from_modeling: usize,
    pub n_batches: usize,
    pub n_chemicals: usize,
    #[serde(default)]
    pub chemicals: Vec<String>,
    #[serde(default)]
    pub concentrations_ppm: Vec<i32>,
    pub n_numeric_columns: usize,
    pub n_env_channels: usize,
    pub n_gas_channels: usize,
    pub length_min: usize,
    pub length_median: f64,
    pub length_max: usize,
    pub total_samples: usize,
    pub sampling_dt_median_s: f64,
    pub nominal_fs_hz: f64,
    pub n_duplicate_groups: usize,
    pub n_recordings_with_short_sat: usize,
    pub n_recordings_with_long_sat: usize,
    pub n_recordings_with_ts_anomalies: usize,
    pub mean_gas_hold_fraction: f64,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[allow(dead_code)]
pub struct RecordingInfo {
    pub recording_id: String,
    pub batch: i32,
    #[serde(default, deserialize_with = "null_to_empty")]
    pub date: String,
    #[serde(default, deserialize_with = "null_to_empty")]
    pub chemical_key: String,
    #[serde(default, deserialize_with = "null_to_empty")]
    pub chemical: String,
    pub label: i32,
    pub concentration: i32,
    pub repetition: i32,
    pub n_samples: usize,
    pub n_sat_rows: usize,
    pub n_spikes_total: usize,
    pub n_dropouts_total: usize,
    pub valid_for_modeling: bool,
    #[serde(default, deserialize_with = "null_to_empty")]
    pub exclusion_reason: String,
    #[serde(default, deserialize_with = "null_to_empty")]
    pub duplicate_group: String,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[allow(dead_code)]
pub struct CapabilityEntry {
    pub supported: bool,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub prerequisites: Vec<String>,
    #[serde(default)]
    pub available_parameters: Value,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[allow(dead_code)]
pub struct DatasetRegistryEntry {
    pub dataset_id: String,
    pub display_name: String,
    pub short_name: String,
    #[serde(default)]
    pub module_project: String,
    pub axis_type: String,
    pub axis_unit: String,
    #[serde(default)]
    pub default_sampling_interval: Option<f64>,
    #[serde(default)]
    pub default_sampling_hz: Option<f64>,
    #[serde(default)]
    pub sampling_regular: bool,
    #[serde(default)]
    pub sampling_provenance: String,
    #[serde(default)]
    pub frequency_unit: Option<String>,
    #[serde(default)]
    pub restriction_mode: String,
    pub status: String,
    #[serde(default)]
    pub status_reason: String,
    #[serde(default)]
    pub doc_notes: String,
    #[serde(default)]
    pub n_recordings: usize,
    #[serde(default)]
    pub n_valid: usize,
    #[serde(default)]
    pub n_channels: usize,
    #[serde(default)]
    pub capabilities: Value,
}

impl DatasetRegistryEntry {
    pub fn catalog_number(&self) -> &'static str {
        dataset_catalog_number(&self.dataset_id)
    }

    pub fn selector_label(&self) -> String {
        let num = self.catalog_number();
        let title = dataset_workstation_title(&self.dataset_id, &self.short_name);
        if self.status == "BLOCKED" {
            format!("{} {} [BLOCKED]", num, title)
        } else if self.restriction_mode == "generic_dsp_only" {
            format!("{} {} [DSP Only]", num, title)
        } else {
            format!("{} {}", num, title)
        }
    }
}

pub fn dataset_catalog_number(dataset_id: &str) -> &'static str {
    match dataset_id {
        "beef" => "01",
        "pork" => "02",
        "nh3_h2" => "03",
        "explosives" => "04",
        "polymer" => "05",
        "staircase" => "06",
        "calibration" => "07",
        "fruit" => "08",
        _ => "00",
    }
}

pub fn dataset_workstation_title<'a>(dataset_id: &str, fallback: &'a str) -> &'a str {
    match dataset_id {
        "beef" => "Beef Cuts Spoilage",
        "pork" => "Pork Adulteration",
        "nh3_h2" => "NH3/H2 Gas Mixture",
        "explosives" => "Mixed Explosives",
        "polymer" => "Polymer Vapour Array",
        "staircase" => "Staircase Thermal Modulation",
        "calibration" => "Calibration Chemicals",
        "fruit" => "Fruit and Vegetable Quality",
        _ => fallback,
    }
}

pub const CATALOG_DATASET_ORDER: [&str; 8] = [
    "beef",
    "pork",
    "nh3_h2",
    "explosives",
    "polymer",
    "staircase",
    "calibration",
    "fruit",
];

#[derive(Debug, Clone, Deserialize, Default)]
#[allow(dead_code)]
pub struct RecordingV2Summary {
    pub dataset_id: String,
    pub recording_id: String,
    pub name: String,
    pub n_samples: usize,
    pub n_channels: usize,
    pub axis_type: String,
    pub axis_unit: String,
    #[serde(default)]
    pub sampling_interval: Option<f64>,
    #[serde(default)]
    pub sampling_frequency_hz: Option<f64>,
    pub sampling_regular: bool,
    #[serde(default)]
    pub frequency_unit: Option<String>,
    #[serde(default)]
    pub class_label: Value,
    #[serde(default, deserialize_with = "null_to_empty")]
    pub label_mapping_status: String,
    #[serde(default, deserialize_with = "null_to_empty")]
    pub group: String,
    pub valid: bool,
    #[serde(default, deserialize_with = "null_to_empty")]
    pub exclusion_reason: String,
    #[serde(default, deserialize_with = "null_to_empty")]
    pub duplicate_group: String,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[allow(dead_code)]
pub struct SegmentsInfo {
    pub preparation: [usize; 2],
    pub baseline: [usize; 2],
    pub exposure: [usize; 2],
    pub recovery: [usize; 2],
    pub source: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    Overview,
    Explorer,
    DataQuality,
    SignalOps,
    Convolution,
    DigitalFilter,
    Frequency,
    Features,
    Pca,
    DatasetSpecific,
    Silhouette,
    Drift,
    Classification,
    ValidationCenter,
    ExportInfo,
}

impl Page {
    #[cfg(test)]
    pub const ALL: [Page; 15] = [
        Page::Overview,
        Page::DataQuality,
        Page::Explorer,
        Page::SignalOps,
        Page::Convolution,
        Page::DigitalFilter,
        Page::Frequency,
        Page::Features,
        Page::Pca,
        Page::Silhouette,
        Page::Drift,
        Page::Classification,
        Page::DatasetSpecific,
        Page::ValidationCenter,
        Page::ExportInfo,
    ];

    pub const SIDEBAR_ITEMS: [Page; 14] = [
        Page::Overview,
        Page::Explorer,
        Page::DataQuality,
        Page::SignalOps,
        Page::Convolution,
        Page::DigitalFilter,
        Page::Frequency,
        Page::Features,
        Page::Pca,
        Page::DatasetSpecific,
        Page::Drift,
        Page::Classification,
        Page::ValidationCenter,
        Page::ExportInfo,
    ];

    pub fn number(self) -> &'static str {
        match self {
            Page::Overview => "01",
            Page::Explorer => "02",
            Page::DataQuality => "03",
            Page::SignalOps => "04",
            Page::Convolution => "05",
            Page::DigitalFilter => "06",
            Page::Frequency => "07",
            Page::Features => "08",
            Page::Pca => "09",
            Page::DatasetSpecific => "10",
            Page::Drift | Page::Silhouette => "11",
            Page::Classification => "12",
            Page::ValidationCenter => "13",
            Page::ExportInfo => "14",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Page::Overview => "Overview",
            Page::Explorer => "Dataset Explorer",
            Page::DataQuality => "Data Quality",
            Page::SignalOps => "Signal Operations",
            Page::Convolution => "Convolution Lab",
            Page::DigitalFilter => "Digital Filter Lab",
            Page::Frequency => "Frequency Analysis",
            Page::Features => "Feature Analysis",
            Page::Pca => "PCA Visualization",
            Page::DatasetSpecific => "Dataset-Specific",
            Page::Silhouette => "Silhouette Analysis",
            Page::Drift => "Drift Compensation",
            Page::Classification => "Classification & Reg.",
            Page::ValidationCenter => "Validation Center",
            Page::ExportInfo => "Export Results",
        }
    }

    pub fn nav_label(self) -> String {
        format!("{}  {}", self.number(), self.title())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_request_serialization_and_response_deserialization() {
        let req = BackendRequest {
            request_id: "r1".into(),
            action: "apply_filter_v2".into(),
            dataset_generation: Some(2),
            parameters: serde_json::json!({"dataset_id": "beef", "method": "savgol"}),
        };
        let s = serde_json::to_string(&req).unwrap();
        assert!(s.contains("\"action\":\"apply_filter_v2\""));
        assert!(s.contains("\"dataset_generation\":2"));

        let raw_resp = r#"{"request_id":"r1","protocol_version":"2.0","dataset_generation":2,"elapsed_ms":12.5,"status":"success","data":{"metrics":{"score":0.91}},"warnings":[]}"#;
        let resp: BackendResponse = serde_json::from_str(raw_resp).unwrap();
        assert_eq!(resp.status, "success");
        assert_eq!(resp.dataset_generation, Some(2));
        assert!((resp.data["metrics"]["score"].as_f64().unwrap() - 0.91).abs() < 1e-12);
    }

    #[test]
    fn test_page_count_is_fifteen() {
        assert_eq!(Page::ALL.len(), 15);
        assert_eq!(Page::SIDEBAR_ITEMS.len(), 14);
    }
}
