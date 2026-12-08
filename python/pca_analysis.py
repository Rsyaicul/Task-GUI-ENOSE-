"""Analisis Principal Component Analysis (PCA) untuk data e-nose (Modul Bab 5.2, hal. cetak 22-23).

Memisahkan PCA eksploratif dari PCA prediktif:
- PCA eksploratif: melihat struktur klaster, outlier, dan pergeseran batch.
- PCA prediktif: ``fit_pca_transform`` hanya di-fit pada data latih/kalibrasi, lalu di-transform pada data uji.
Mendukung proyeksi 2D/3D, explained variance ratio, cumulative variance, dan loadings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import feature_extraction as FE


def prepare_matrix(df: pd.DataFrame, feature_cols: list[str] | None = None,
                   concentrations: list[int] | None = None,
                   batches: list[int] | None = None) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Ambil matriks fitur bersih (tanpa baris NaN) beserta metadata terpisah."""
    sub = df.copy()
    if concentrations:
        sub = sub[sub["concentration"].isin([int(c) for c in concentrations])]
    if batches:
        sub = sub[sub["batch"].isin([int(b) for b in batches])]
    cols = feature_cols or FE.feature_columns(sub)
    # Buang kolom yang seluruhnya NaN atau tak bervariasi tidak ditolak, tapi baris NaN dibuang
    valid_cols = [c for c in cols if c in sub.columns and sub[c].notna().any()]
    X_df = sub[valid_cols].copy()
    mask = np.all(np.isfinite(X_df.to_numpy(float)), axis=1)
    sub = sub.loc[mask].reset_index(drop=True)
    X = X_df.loc[mask].to_numpy(float)
    meta_cols = [c for c in FE.METADATA_COLUMNS if c in sub.columns]
    return X, sub[meta_cols], valid_cols


def run_pca(df: pd.DataFrame, n_components: int = 3, feature_cols: list[str] | None = None,
            concentrations: list[int] | None = None, batches: list[int] | None = None,
            scale: bool = True, max_scree: int = 15) -> dict:
    """Jalankan PCA eksploratif pada DataFrame fitur. Kembalikan skor, variansi, loadings, dan metadata."""
    X, meta, cols = prepare_matrix(df, feature_cols, concentrations, batches)
    if X.shape[0] < 3 or X.shape[1] < 2:
        raise ValueError(f"sampel ({X.shape[0]}) atau fitur ({X.shape[1]}) terlalu sedikit untuk PCA")
    scaler = StandardScaler() if scale else None
    Xs = scaler.fit_transform(X) if scaler else X.copy()
    n_full = min(Xs.shape[0], Xs.shape[1], max_scree)
    pca_full = PCA(n_components=n_full, random_state=42)
    scores_full = pca_full.fit_transform(Xs)
    k = min(int(n_components), n_full)
    evr = pca_full.explained_variance_ratio_
    cum = np.cumsum(evr)

    # Top loadings untuk PC1 & PC2
    loadings_df = pd.DataFrame(pca_full.components_[:k].T, index=cols,
                               columns=[f"PC{i + 1}" for i in range(k)])
    top_loadings = {}
    for pc in loadings_df.columns:
        s = loadings_df[pc].abs().sort_values(ascending=False).head(10)
        top_loadings[pc] = [{"feature": idx, "loading": float(loadings_df.loc[idx, pc]), "abs": float(val)}
                            for idx, val in s.items()]

    points = []
    for i in range(len(meta)):
        row = meta.iloc[i].to_dict()
        row["pc1"] = float(scores_full[i, 0])
        row["pc2"] = float(scores_full[i, 1]) if k >= 2 else 0.0
        row["pc3"] = float(scores_full[i, 2]) if k >= 3 else 0.0
        points.append(row)

    return {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "scaled": bool(scale),
        "n_components": k,
        "explained_variance_ratio": evr.tolist(),
        "cumulative_variance_ratio": cum.tolist(),
        "points": points,
        "top_loadings": top_loadings,
        "scores_matrix": scores_full[:, :k],
        "meta": meta,
        "feature_cols": cols,
        "scaler": scaler,
        "pca_model": pca_full,
    }


def project_shared_pca(df_ref: pd.DataFrame, df_other: pd.DataFrame, n_components: int = 2,
                       feature_cols: list[str] | None = None, scale: bool = True) -> dict:
    """Proyeksikan df_other ke ruang PCA yang di-fit pada df_ref (ruang PCA bersama untuk perbandingan adil)."""
    X_ref, meta_ref, cols = prepare_matrix(df_ref, feature_cols)
    X_oth, meta_oth, _ = prepare_matrix(df_other, cols)
    scaler = StandardScaler() if scale else None
    X_refs = scaler.fit_transform(X_ref) if scaler else X_ref
    X_oths = scaler.transform(X_oth) if scaler else X_oth
    k = min(int(n_components), X_refs.shape[0], X_refs.shape[1])
    pca = PCA(n_components=k, random_state=42).fit(X_refs)
    return {
        "ref_scores": pca.transform(X_refs),
        "ref_meta": meta_ref,
        "other_scores": pca.transform(X_oths),
        "other_meta": meta_oth,
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
    }


def fit_predictive_pca(X_train: np.ndarray, X_test: np.ndarray, n_components: int = 10,
                       scale: bool = True) -> tuple[np.ndarray, np.ndarray, PCA, StandardScaler | None]:
    """PCA prediktif bebas leakage: fit scaler & PCA HANYA pada X_train."""
    scaler = StandardScaler() if scale else None
    Xtr = scaler.fit_transform(X_train) if scaler else X_train
    Xte = scaler.transform(X_test) if scaler else X_test
    k = min(int(n_components), Xtr.shape[0], Xtr.shape[1])
    pca = PCA(n_components=k, random_state=42).fit(Xtr)
    return pca.transform(Xtr), pca.transform(Xte), pca, scaler
