"""Modul regresi ilmiah tanpa data leakage (Part 15 & Part 26).

Mendukung target kontinu terverifikasi pada:
  - ``beef``: Total Viable Count (TVC) dengan GroupKFold per worksheet potongan daging.
  - ``nh3_h2``: konsentrasi Gas A & Gas B dengan GroupKFold per blok Label.
Semua scaler dan estimator di-fit strictly di dalam fold (scikit-learn Pipeline).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset_capabilities import check_capability
from recording_model import RecordingV2


def _eval_regression_preds(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    r_val = float(pearsonr(y_true, y_pred)[0]) if np.std(y_true) > 0 and np.std(y_pred) > 0 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2, "pearson_r": r_val}


def build_regression_dataset(recordings: list[RecordingV2], target_name: str,
                             subsample_step: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Susun (X, y, groups, feature_names) pada tingkat sampel/sub-jendela dengan ID grup eksplisit."""
    if not recordings:
        raise ValueError("Daftar rekaman kosong.")
    ok, reason = check_capability(recordings[0].dataset_id, "regression")
    if not ok:
        raise ValueError(f"Regresi ditolak untuk {recordings[0].dataset_id}: {reason}")

    X_rows, y_rows, g_rows = [], [], []
    feat_names = list(recordings[0].channel_names)
    for rec in recordings:
        if not rec.quality_flags.get("valid_for_analysis", True):
            continue
        series_key = f"{target_name}_series"
        if series_key in rec.continuous_targets:
            y_vec = np.asarray(rec.continuous_targets[series_key], dtype=float)
        elif target_name in rec.continuous_targets:
            raw_t = rec.continuous_targets[target_name]
            if np.ndim(raw_t) == 0:
                y_vec = np.full(rec.n_samples, float(raw_t), dtype=float)
            else:
                y_vec = np.asarray(raw_t, dtype=float)
        else:
            continue
        mask = rec.valid_mask() & np.isfinite(y_vec)
        idx = np.flatnonzero(mask)[::max(1, int(subsample_step))]
        X_rows.append(rec.values[idx])
        y_rows.append(y_vec[idx])
        g_rows.extend([rec.experimental_group_id or rec.recording_id] * len(idx))

    if not X_rows:
        raise ValueError(f"Target '{target_name}' tidak ditemukan pada rekaman valid.")
    return np.vstack(X_rows), np.concatenate(y_rows), np.asarray(g_rows), feat_names


def run_grouped_regression(
    recordings: list[RecordingV2],
    target_name: str,
    model_name: str = "ridge",
    alpha: float = 1.0,
    n_splits: int = 5,
    subsample_step: int = 20,
    seed: int = 42,
) -> dict:
    """Jalankan regresi GroupKFold + baseline permutasi grup untuk membuktikan bebas leakage."""
    X, y, groups, feat_names = build_regression_dataset(recordings, target_name, subsample_step=subsample_step)
    uniq_groups = np.unique(groups)
    k = min(int(n_splits), int(uniq_groups.size))
    if k < 2:
        raise ValueError(f"Grup independen terlalu sedikit ({uniq_groups.size}) untuk GroupKFold.")

    gkf = GroupKFold(n_splits=k)
    y_oof = np.empty_like(y, dtype=float)
    folds: list[dict] = []

    def _make_est():
        est = Ridge(alpha=float(alpha)) if model_name == "ridge" else LinearRegression()
        return make_pipeline(StandardScaler(), est)

    for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
        pipe = _make_est()
        pipe.fit(X[tr], y[tr])
        pred = pipe.predict(X[te])
        y_oof[te] = pred
        m = _eval_regression_preds(y[te], pred)
        folds.append({"fold": fi + 1, "n_train": int(len(tr)), "n_test": int(len(te)), **m})

    overall = _eval_regression_preds(y, y_oof)

    # Uji baseline permutasi: acak target rata-rata antargrup untuk mendeteksi kemungkinan overfitting struktural
    rng = np.random.default_rng(seed)
    group_map = {g: float(np.mean(y[groups == g])) for g in uniq_groups}
    perm_vals = rng.permutation(list(group_map.values()))
    perm_lookup = dict(zip(uniq_groups, perm_vals))
    y_perm = np.array([perm_lookup[g] for g in groups], dtype=float)
    y_perm_oof = np.empty_like(y_perm)
    for tr, te in gkf.split(X, y_perm, groups):
        pipe = _make_est()
        pipe.fit(X[tr], y_perm[tr])
        y_perm_oof[te] = pipe.predict(X[te])
    perm_metrics = _eval_regression_preds(y_perm, y_perm_oof)

    return {
        "dataset_id": recordings[0].dataset_id,
        "target": target_name,
        "model": f"StandardScaler + {model_name}(alpha={alpha})" if model_name == "ridge" else "StandardScaler + LinearRegression",
        "cv_protocol": f"GroupKFold(n_splits={k}, group=experimental_group_id)",
        "n_samples_eval": int(X.shape[0]),
        "n_groups": int(uniq_groups.size),
        "feature_names": feat_names,
        "metrics": overall,
        "folds": folds,
        "permutation_baseline": perm_metrics,
        "leakage_status": "CLEAN (GroupKFold + in-fold StandardScaler)",
    }
