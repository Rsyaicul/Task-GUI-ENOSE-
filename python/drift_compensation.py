"""Kompensasi drift antar-batch berbasis gas kalibrasi & Silhouette Coefficient (Modul Bab 5.4 & Bab 7 P6).

Membedakan:
1. Drift intra-rekaman (ditangani di preprocessing / baseline / high-pass jika tren bukan informasi).
2. Drift sensitivitas/distribusi fitur antar-batch (memerlukan gas referensi kalibrasi atau domain adaptation).

Protokol Kalibrasi Jujur (P5):
- Pembagian data (source train, target calibration, target evaluation) ditetapkan SEBELUM pemilihan
  gas referensi maupun estimasi parameter kompensasi.
- Gas referensi dan parameter kompensasi hanya dihitung dari (source + target_cal).
- Evaluasi akhir diukur pada target_eval (termasuk laporan terpisah untuk non-reference chemicals).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
import feature_extraction as FE
import silhouette_analysis as SIL

DRIFT_METHODS = ("none", "ratio", "additive", "affine")


def split_target_honest(df: pd.DataFrame, calibration_reps: list[int] | None = None,
                        source_batch: int = 1, target_batch: int = 2) -> dict[str, pd.DataFrame]:
    """Pisahkan dataset menjadi source, target_cal, dan target_eval tanpa data leakage.

    Jika ada grup duplikat di target_batch yang melintasi cal & eval, seluruh anggota grup
    ditempatkan di salah satu split (prioritas: jika ada rep di calibration_reps, seluruh grup masuk
    target_cal; sisanya masuk target_eval) agar tidak ada salinan identik di cal dan eval.
    """
    cfg = C.load_config()
    cal_reps = set(int(r) for r in (calibration_reps or cfg["drift"]["calibration_repetitions"]))
    src = df[df["batch"] == source_batch].copy().reset_index(drop=True)
    tgt = df[df["batch"] == target_batch].copy().reset_index(drop=True)

    is_cal = tgt["repetition"].isin(cal_reps).to_numpy()
    if "duplicate_group" in tgt.columns:
        dup_groups = tgt["duplicate_group"].fillna("").astype(str)
        cal_groups = set(dup_groups[is_cal & (dup_groups != "")])
        if cal_groups:
            is_cal = is_cal | dup_groups.isin(cal_groups).to_numpy()

    tgt_cal = tgt.loc[is_cal].copy().reset_index(drop=True)
    tgt_eval = tgt.loc[~is_cal].copy().reset_index(drop=True)
    return {"source": src, "target_cal": tgt_cal, "target_eval": tgt_eval}


def select_reference_from_calibration(source_df: pd.DataFrame, target_cal_df: pd.DataFrame,
                                      feature_cols: list[str] | None = None) -> dict:
    """Pilih kandidat gas referensi dengan silhouette terendah & tertinggi HANYA dari (source + target_cal)."""
    cal_combined = pd.concat([source_df, target_cal_df], ignore_index=True)
    sil_res = SIL.compute_batch_silhouette(cal_combined, feature_cols=feature_cols, global_scale=True)
    df_s = sil_res["per_chemical"]
    valid = df_s[df_s["silhouette"].notna()].reset_index(drop=True)
    if valid.empty:
        raise ValueError("tidak ada bahan kimia yang memenuhi syarat silhouette pada subset kalibrasi")
    low_row = valid.iloc[0].to_dict()
    high_row = valid.iloc[-1].to_dict()
    return {
        "ranking": df_s,
        "lowest_silhouette": low_row,
        "highest_silhouette": high_row,
        "n_source": int(len(source_df)),
        "n_target_cal": int(len(target_cal_df)),
    }


def _suitable_ratio_map() -> dict[str, bool]:
    fdict = FE.feature_dictionary()
    return dict(zip(fdict["feature"], fdict["suitable_for_ratio_scaling"]))


def fit_compensation(source_df: pd.DataFrame, target_cal_df: pd.DataFrame, reference_chemical: str,
                     method: str = "ratio", feature_cols: list[str] | None = None,
                     eps: float = 1e-6, max_abs_factor: float = 100.0) -> dict:
    """Estimasi parameter kompensasi drift dari (source_df, target_cal_df) untuk satu gas referensi."""
    if method not in DRIFT_METHODS:
        raise ValueError(f"metode kompensasi harus salah satu dari {DRIFT_METHODS}")
    cols = feature_cols or FE.feature_columns(source_df)
    src_ref = source_df[source_df["chemical_key"] == reference_chemical]
    tgt_ref = target_cal_df[target_cal_df["chemical_key"] == reference_chemical]
    if src_ref.empty or tgt_ref.empty:
        raise ValueError(f"sampel gas referensi '{reference_chemical}' tidak tersedia di source ({len(src_ref)}) "
                         f"atau target_cal ({len(tgt_ref)})")

    ratio_ok_map = _suitable_ratio_map()
    params = {}
    status_rows = []
    warnings = []

    for col in cols:
        feat_name = col.split("__", 1)[1] if "__" in col else col
        v1 = src_ref[col].dropna().to_numpy(float)
        v2 = tgt_ref[col].dropna().to_numpy(float)
        if v1.size == 0 or v2.size == 0:
            params[col] = {"op": "skip"}
            status_rows.append({"feature": col, "status": "skipped_missing", "scale": 1.0, "offset": 0.0,
                                "mean_b1": float("nan"), "mean_b2": float("nan")})
            continue
        m1, m2 = float(np.mean(v1)), float(np.mean(v2))
        s1, s2 = float(np.std(v1, ddof=1)) if v1.size > 1 else 0.0, float(np.std(v2, ddof=1)) if v2.size > 1 else 0.0

        if method == "none":
            params[col] = {"op": "identity"}
            status_rows.append({"feature": col, "status": "unchanged", "scale": 1.0, "offset": 0.0,
                                "mean_b1": m1, "mean_b2": m2})
        elif method == "ratio":
            if not ratio_ok_map.get(feat_name, True):
                params[col] = {"op": "identity"}
                status_rows.append({"feature": col, "status": "skipped_unsuitable_for_ratio",
                                    "scale": 1.0, "offset": 0.0, "mean_b1": m1, "mean_b2": m2})
            elif abs(m2) < eps:
                params[col] = {"op": "identity"}
                status_rows.append({"feature": col, "status": "skipped_zero_denom",
                                    "scale": 1.0, "offset": 0.0, "mean_b1": m1, "mean_b2": m2})
            elif m1 * m2 < 0:
                params[col] = {"op": "identity"}
                status_rows.append({"feature": col, "status": "skipped_sign_flip",
                                    "scale": 1.0, "offset": 0.0, "mean_b1": m1, "mean_b2": m2})
            else:
                r = m1 / m2
                if abs(r) > max_abs_factor or abs(r) < (1.0 / max_abs_factor):
                    params[col] = {"op": "identity"}
                    status_rows.append({"feature": col, "status": "flagged_unstable_skipped",
                                        "scale": float(r), "offset": 0.0, "mean_b1": m1, "mean_b2": m2})
                else:
                    params[col] = {"op": "ratio", "r": float(r)}
                    status_rows.append({"feature": col, "status": "applied",
                                        "scale": float(r), "offset": 0.0, "mean_b1": m1, "mean_b2": m2})
        elif method == "additive":
            shift = m1 - m2
            params[col] = {"op": "additive", "shift": float(shift)}
            status_rows.append({"feature": col, "status": "applied", "scale": 1.0, "offset": float(shift),
                                "mean_b1": m1, "mean_b2": m2})
        elif method == "affine":
            if v1.size < 2 or v2.size < 2 or s2 < eps:
                shift = m1 - m2
                params[col] = {"op": "additive", "shift": float(shift)}
                status_rows.append({"feature": col, "status": "fallback_additive_low_std",
                                    "scale": 1.0, "offset": float(shift), "mean_b1": m1, "mean_b2": m2})
            else:
                a = s1 / s2
                if a > max_abs_factor or a < (1.0 / max_abs_factor):
                    shift = m1 - m2
                    params[col] = {"op": "additive", "shift": float(shift)}
                    status_rows.append({"feature": col, "status": "fallback_additive_unstable_scale",
                                        "scale": float(a), "offset": float(shift), "mean_b1": m1, "mean_b2": m2})
                else:
                    params[col] = {"op": "affine", "scale": float(a), "m1": m1, "m2": m2}
                    status_rows.append({"feature": col, "status": "applied", "scale": float(a),
                                        "offset": float(m1 - a * m2), "mean_b1": m1, "mean_b2": m2})

    df_status = pd.DataFrame(status_rows)
    n_flagged = int(df_status["status"].str.startswith(("flagged", "skipped")).sum()) if len(df_status) else 0
    if n_flagged > 0:
        warnings.append(f"{n_flagged} fitur dilewati/ditandai tidak stabil pada metode '{method}' "
                        f"(lihat tabel status per fitur).")

    return {
        "method": method,
        "reference_chemical": reference_chemical,
        "n_source_ref": int(len(src_ref)),
        "n_target_cal_ref": int(len(tgt_ref)),
        "params": params,
        "feature_status": df_status,
        "warnings": warnings,
    }


def apply_compensation(target_df: pd.DataFrame, model: dict) -> pd.DataFrame:
    """Terapkan parameter kompensasi ke DataFrame target (HANYA memodifikasi kolom fitur, metadata utuh)."""
    out = target_df.copy()
    for col, p in model["params"].items():
        if col not in out.columns:
            continue
        op = p["op"]
        if op == "ratio":
            out[col] = out[col].to_numpy(float) * p["r"]
        elif op == "additive":
            out[col] = out[col].to_numpy(float) + p["shift"]
        elif op == "affine":
            out[col] = (out[col].to_numpy(float) - p["m2"]) * p["scale"] + p["m1"]
    return out


def centroid_distance_summary(source_df: pd.DataFrame, target_df: pd.DataFrame,
                              feature_cols: list[str] | None = None) -> dict:
    """Jarak centroid antar-batch dalam ruang fitur terstandardisasi (scaler di-fit pada source_df)."""
    from sklearn.preprocessing import StandardScaler
    cols = feature_cols or FE.feature_columns(source_df)
    cols = [c for c in cols if c in source_df.columns and c in target_df.columns]
    X1 = source_df[cols].to_numpy(float)
    X2 = target_df[cols].to_numpy(float)
    m1 = np.all(np.isfinite(X1), axis=1)
    m2 = np.all(np.isfinite(X2), axis=1)
    X1, X2 = X1[m1], X2[m2]
    scaler = StandardScaler().fit(X1)
    Z1, Z2 = scaler.transform(X1), scaler.transform(X2)
    global_dist = float(np.linalg.norm(Z1.mean(axis=0) - Z2.mean(axis=0)))

    per_chem = []
    s_meta = source_df.loc[m1].reset_index(drop=True)
    t_meta = target_df.loc[m2].reset_index(drop=True)
    for chem in sorted(set(s_meta["chemical_key"]) & set(t_meta["chemical_key"])):
        c1 = Z1[s_meta["chemical_key"].to_numpy() == chem].mean(axis=0)
        c2 = Z2[t_meta["chemical_key"].to_numpy() == chem].mean(axis=0)
        per_chem.append({"chemical_key": chem, "centroid_distance": float(np.linalg.norm(c1 - c2))})
    return {
        "global_centroid_distance": global_dist,
        "mean_per_chemical_centroid_distance": float(np.mean([x["centroid_distance"] for x in per_chem])) if per_chem else float("nan"),
        "per_chemical": per_chem,
    }
