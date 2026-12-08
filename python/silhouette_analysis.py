"""Analisis Silhouette Coefficient antar-batch (Modul Bab 5.4, pers. 5.1, hal. cetak 24-25).

    s(i) = (b(i) - a(i)) / max(a(i), b(i))   in [-1, 1]

Kelompok adalah BATCH pengukuran (Batch 1 vs Batch 2), BUKAN jenis bahan kimia.
- Mendekati +1 : dua batch terpisah kuat -> indikasi drift/pergeseran distribusi antar-batch besar.
- Mendekati  0 : dua batch bertumpang tindih -> respons relatif stabil antar-batch.
- Negatif      : sampel lebih dekat ke batch lain daripada batch-nya sendiri.

Penting: silhouette antar-batch tinggi TIDAK berarti performa sensor lebih baik.
Ruang evaluasi utama adalah fitur terstandardisasi; PCA 2D disediakan sebagai analisis tambahan
yang diberi label terpisah. Kelompok yang tidak memenuhi syarat mengembalikan None/NaN beserta alasan
(TIDAK pernah diganti angka 0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import feature_extraction as FE


def silhouette_samples_manual(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Implementasi manual Silhouette Coefficient per sampel dari definisi matematis.

    Untuk sampel i di klaster C_k:
      a(i) = rata-rata jarak Euclidean ke anggota lain di C_k (jika |C_k| == 1 -> s(i) = 0 sesuai Rousseeuw 1987).
      b(i) = min_{m != k} rata-rata jarak Euclidean ke anggota di C_m.
      s(i) = (b(i) - a(i)) / max(a(i), b(i))
    """
    X = np.asarray(X, float)
    labels = np.asarray(labels)
    n = X.shape[0]
    if n < 2:
        raise ValueError("minimal 2 sampel")
    uniq = np.unique(labels)
    if uniq.size < 2:
        raise ValueError("minimal 2 kelompok berbeda untuk menghitung silhouette")
    D = cdist(X, X, metric="euclidean")
    s = np.zeros(n, dtype=float)
    for i in range(n):
        c_i = labels[i]
        same = (labels == c_i)
        n_same = int(same.sum())
        if n_same <= 1:
            s[i] = 0.0
            continue
        a_i = float(D[i, same].sum() / (n_same - 1))
        b_i = float("inf")
        for c_other in uniq:
            if c_other == c_i:
                continue
            other = (labels == c_other)
            mean_d = float(D[i, other].mean())
            if mean_d < b_i:
                b_i = mean_d
        denom = max(a_i, b_i)
        s[i] = (b_i - a_i) / denom if denom > 0 else 0.0
    return s


def silhouette_score_manual(X: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(silhouette_samples_manual(X, labels)))


def _eval_group_silhouette(X: np.ndarray, batches: np.ndarray, scale: bool = True,
                           use_pca2d: bool = False) -> tuple[float | None, np.ndarray | None, str]:
    """Hitung silhouette antar-batch untuk satu sub-kelompok (satu gas atau satu gas+konsentrasi)."""
    mask = np.all(np.isfinite(X), axis=1)
    X = X[mask]
    batches = batches[mask]
    uniq, counts = np.unique(batches, return_counts=True)
    if uniq.size < 2:
        return None, None, f"hanya {uniq.size} batch tersedia (butuh >= 2)"
    if np.any(counts < 2):
        return None, None, f"jumlah sampel per batch terlalu sedikit ({dict(zip(uniq.tolist(), counts.tolist()))})"
    if scale:
        # Standarisasi lokal hanya untuk kelompok ini atau global? Pada pemanggilan per-kelompok,
        # caller dapat memilih memakai fitur yang sudah distandardisasi secara global.
        stds = np.std(X, axis=0)
        keep = stds > 0
        if not keep.any():
            return None, None, "seluruh fitur konstan pada kelompok ini"
        X = (X[:, keep] - np.mean(X[:, keep], axis=0)) / stds[keep]
    if use_pca2d:
        if X.shape[0] < 3 or X.shape[1] < 2:
            return None, None, "dimensi tidak cukup untuk PCA 2D"
        X = PCA(n_components=2, random_state=42).fit_transform(X)
    vals = silhouette_samples_manual(X, batches)
    return float(np.mean(vals)), vals, ""


def compute_batch_silhouette(df: pd.DataFrame, feature_cols: list[str] | None = None,
                             concentrations: list[int] | None = None,
                             global_scale: bool = True, use_pca2d: bool = False) -> dict:
    """Hitung silhouette antar-batch per bahan kimia (dan per bahan kimia x konsentrasi).

    Mengembalikan tabel ranking per bahan kimia, tabel per konsentrasi, serta distribusi nilai per sampel.
    """
    sub = df.copy()
    if concentrations:
        sub = sub[sub["concentration"].isin([int(c) for c in concentrations])]
    cols = feature_cols or FE.feature_columns(sub)
    cols = [c for c in cols if c in sub.columns and sub[c].notna().any()]

    X_raw = sub[cols].to_numpy(float)
    valid_row = np.all(np.isfinite(X_raw), axis=1)
    sub = sub.loc[valid_row].reset_index(drop=True)
    X = sub[cols].to_numpy(float)

    if X.shape[0] < 4 or X.shape[1] < 1:
        raise ValueError("data valid tidak cukup untuk analisis silhouette")

    if global_scale:
        scaler = StandardScaler()
        X_eval = scaler.fit_transform(X)
    else:
        X_eval = X.copy()

    if use_pca2d:
        X_eval_pca = PCA(n_components=2, random_state=42).fit_transform(X_eval)
    else:
        X_eval_pca = None

    chem_rows = []
    sample_values = []
    for chem_key, g in sub.groupby("chemical_key", sort=True):
        idx = g.index.to_numpy()
        batches = g["batch"].to_numpy()
        Xg = X_eval_pca[idx] if use_pca2d else X_eval[idx]
        score, vals, reason = _eval_group_silhouette(Xg, batches, scale=False, use_pca2d=False)
        b_counts = {int(b): int((batches == b).sum()) for b in np.unique(batches)}
        chem_name = str(g["chemical"].iloc[0]) if "chemical" in g.columns else str(chem_key)
        chem_rows.append({
            "chemical_key": str(chem_key),
            "chemical": chem_name,
            "n_total": int(len(g)),
            "n_batch1": b_counts.get(1, 0),
            "n_batch2": b_counts.get(2, 0),
            "silhouette": score,
            "status": "valid" if score is not None else "N/A",
            "reason": reason,
            "space": "PCA_2D_standardized" if use_pca2d else "standardized_features",
        })
        if vals is not None:
            for k, r_idx in enumerate(idx):
                sample_values.append({
                    "recording_id": str(sub.loc[r_idx, "recording_id"]),
                    "chemical_key": str(chem_key),
                    "chemical": chem_name,
                    "batch": int(sub.loc[r_idx, "batch"]),
                    "concentration": int(sub.loc[r_idx, "concentration"]),
                    "silhouette_sample": float(vals[k]),
                })

    df_chem = pd.DataFrame(chem_rows)
    # Urutkan dari silhouette terendah ke tertinggi (valid di atas, N/A di bawah)
    df_chem["_sort"] = df_chem["silhouette"].fillna(999.0)
    df_chem = df_chem.sort_values("_sort", ascending=True).drop(columns=["_sort"]).reset_index(drop=True)

    # Per chemical x concentration
    conc_rows = []
    for (chem_key, conc), g in sub.groupby(["chemical_key", "concentration"], sort=True):
        idx = g.index.to_numpy()
        batches = g["batch"].to_numpy()
        Xg = X_eval_pca[idx] if use_pca2d else X_eval[idx]
        score, _, reason = _eval_group_silhouette(Xg, batches, scale=False, use_pca2d=False)
        b_counts = {int(b): int((batches == b).sum()) for b in np.unique(batches)}
        chem_name = str(g["chemical"].iloc[0]) if "chemical" in g.columns else str(chem_key)
        conc_rows.append({
            "chemical_key": str(chem_key),
            "chemical": chem_name,
            "concentration": int(conc),
            "n_total": int(len(g)),
            "n_batch1": b_counts.get(1, 0),
            "n_batch2": b_counts.get(2, 0),
            "silhouette": score,
            "status": "valid" if score is not None else "N/A",
            "reason": reason,
        })
    df_conc = pd.DataFrame(conc_rows)

    valid_chems = df_chem[df_chem["silhouette"].notna()]
    mean_sil = float(valid_chems["silhouette"].mean()) if len(valid_chems) else None
    lowest = valid_chems.iloc[0].to_dict() if len(valid_chems) else None
    highest = valid_chems.iloc[-1].to_dict() if len(valid_chems) else None

    return {
        "per_chemical": df_chem,
        "per_chemical_concentration": df_conc,
        "per_sample": pd.DataFrame(sample_values),
        "mean_silhouette": mean_sil,
        "lowest_drift_candidate": lowest,
        "highest_drift_candidate": highest,
        "space": "PCA_2D_standardized" if use_pca2d else "standardized_features",
        "n_features": int(X.shape[1]),
        "n_samples": int(X.shape[0]),
    }
