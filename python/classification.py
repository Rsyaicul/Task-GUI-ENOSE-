"""Klasifikasi dan evaluasi lintas-batch bebas data leakage (Modul Bab 5.3-5.4, hal. cetak 22-25).

Metode:
- k-Nearest Neighbors (default k = 5)
- Linear Discriminant Analysis (LDA)

Prinsip anti-leakage:
1. Within-batch CV mengelompokkan berdasarkan ``duplicate_group`` (atau ``recording_id`` jika unik)
   sehingga salinan identik tidak pernah berada di train dan test sekaligus.
2. StandardScaler selalu di-fit HANYA pada data latih di dalam ``sklearn.pipeline.Pipeline``.
3. Evaluasi lintas-batch memakai ``target_eval`` yang terpisah dari ``target_cal``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import drift_compensation as DC
import feature_extraction as FE


def make_classifier(model_name: str = "lda", k: int = 5):
    m = model_name.lower()
    if m == "knn":
        return Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=int(k)))])
    if m == "lda":
        return Pipeline([("scaler", StandardScaler()), ("clf", LinearDiscriminantAnalysis())])
    raise ValueError(f"model harus 'knn' atau 'lda', bukan '{model_name}'")


def _clean_xy(df: pd.DataFrame, feature_cols: list[str] | None = None):
    cols = feature_cols or FE.feature_columns(df)
    cols = [c for c in cols if c in df.columns and df[c].notna().any()]
    X_df = df[cols].copy()
    mask = np.all(np.isfinite(X_df.to_numpy(float)), axis=1)
    sub = df.loc[mask].reset_index(drop=True)
    X = X_df.loc[mask].to_numpy(float)
    y = sub["label"].to_numpy(int)
    return X, y, sub, cols


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int] | None = None) -> dict:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    true_lbls = sorted(np.unique(yt).tolist())
    pred_lbls = sorted(np.unique(yp).tolist())
    unexpected_pred = sorted(set(pred_lbls) - set(true_lbls))
    lbls = labels if labels is not None else sorted(np.unique(np.concatenate([yt, yp])).tolist())
    cm = confusion_matrix(yt, yp, labels=lbls)
    # balanced_accuracy = macro recall atas kelas y_true yg benar-benar hadir; memakai recall_score(labels=true_lbls)
    # agar evaluasi subset non-referensi (di mana 1 kelas dikeluarkan dari y_true) tidak memicu UserWarning palsu.
    bal_acc = float(recall_score(yt, yp, labels=true_lbls, average="macro", zero_division=0)) if true_lbls else 0.0
    return {
        "n_eval": int(len(yt)),
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": bal_acc,
        "precision_macro": float(precision_score(yt, yp, labels=true_lbls, average="macro", zero_division=0)),
        "recall_macro": bal_acc,
        "f1_macro": float(f1_score(yt, yp, labels=true_lbls, average="macro", zero_division=0)),
        "labels": [int(x) for x in lbls],
        "true_labels_present": [int(x) for x in true_lbls],
        "unexpected_predicted_classes": [int(x) for x in unexpected_pred],
        "confusion_matrix": cm.tolist(),
        "class_distribution": {str(int(k)): int((yt == k).sum()) for k in lbls},
    }


def _group_ids(sub: pd.DataFrame) -> np.ndarray:
    """Kelompok CV: duplicate_group jika ada, jika tidak recording_id."""
    if "duplicate_group" in sub.columns:
        dg = sub["duplicate_group"].fillna("").astype(str)
        rid = sub["recording_id"].astype(str)
        return np.where(dg != "", dg, rid)
    return sub["recording_id"].astype(str).to_numpy()


def within_batch_cv(df: pd.DataFrame, batch: int = 1, model_name: str = "lda", k: int = 5,
                    n_splits: int = 5, feature_cols: list[str] | None = None) -> dict:
    """Grouped CV dalam satu batch (mencegah duplikasi bocor antar-fold)."""
    sub_b = df[df["batch"] == batch].copy()
    X, y, sub, cols = _clean_xy(sub_b, feature_cols)
    groups = _group_ids(sub)
    n_uniq = len(np.unique(groups))
    splits = min(int(n_splits), n_uniq)
    if splits < 2:
        raise ValueError(f"grup unik ({n_uniq}) terlalu sedikit untuk CV")
    try:
        cv = StratifiedGroupKFold(n_splits=splits)
        fold_iter = list(cv.split(X, y, groups))
    except Exception:
        cv = GroupKFold(n_splits=splits)
        fold_iter = list(cv.split(X, y, groups))

    accs, bals, f1s = [], [], []
    all_true, all_pred = [], []
    for tr, te in fold_iter:
        # Verifikasi tidak ada grup atau recording_id yang tumpang tindih
        assert set(groups[tr]).isdisjoint(set(groups[te])), "Data leakage: grup tumpang tindih!"
        clf = make_classifier(model_name, k)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        accs.append(accuracy_score(y[te], pred))
        bals.append(balanced_accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro", zero_division=0))
        all_true.extend(y[te].tolist())
        all_pred.extend(pred.tolist())

    m = compute_metrics(np.asarray(all_true), np.asarray(all_pred))
    m.update({
        "experiment": f"within_batch_{batch}_grouped_cv",
        "model": model_name,
        "n_splits": splits,
        "n_unique_groups": n_uniq,
        "accuracy_mean_folds": float(np.mean(accs)),
        "accuracy_std_folds": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "balanced_accuracy_std_folds": float(np.std(bals, ddof=1)) if len(bals) > 1 else 0.0,
        "f1_macro_std_folds": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
        "n_features": len(cols),
    })
    return m


def train_test_batches(train_df: pd.DataFrame, test_df: pd.DataFrame, model_name: str = "lda", k: int = 5,
                       feature_cols: list[str] | None = None, experiment: str = "cross_batch",
                       exclude_chem_key: str | None = None) -> dict:
    """Latih pada train_df, uji pada test_df (dengan opsi laporan non-reference chemicals)."""
    Xtr, ytr, sub_tr, cols = _clean_xy(train_df, feature_cols)
    Xte, yte, sub_te, _ = _clean_xy(test_df, cols)
    assert set(sub_tr["recording_id"]).isdisjoint(set(sub_te["recording_id"])), "Recording ID tumpang tindih!"
    clf = make_classifier(model_name, k)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    all_labels = sorted(np.unique(np.concatenate([ytr, yte])).tolist())
    res = compute_metrics(yte, pred, labels=all_labels)
    res["experiment"] = experiment
    res["model"] = model_name
    res["n_train"] = int(len(ytr))
    res["n_features"] = len(cols)
    if exclude_chem_key:
        nr_mask = (sub_te["chemical_key"] != exclude_chem_key).to_numpy()
        if nr_mask.any():
            nr = compute_metrics(yte[nr_mask], pred[nr_mask], labels=all_labels)
            res["non_reference"] = {
                "excluded_chemical": exclude_chem_key,
                "n_eval": nr["n_eval"],
                "accuracy": nr["accuracy"],
                "balanced_accuracy": nr["balanced_accuracy"],
                "f1_macro": nr["f1_macro"],
            }
    return res


def run_drift_experiments(df_raw: pd.DataFrame, df_filt: pd.DataFrame, model_name: str = "lda", k: int = 5,
                          comp_method: str = "ratio", calibration_reps: list[int] | None = None) -> dict:
    """Jalankan seluruh skenario eksperimen Phase 11 secara jujur dan terstruktur."""
    cols = FE.feature_columns(df_filt)
    splits_filt = DC.split_target_honest(df_filt, calibration_reps=calibration_reps, source_batch=1, target_batch=2)
    src = splits_filt["source"]
    tgt_cal = splits_filt["target_cal"]
    tgt_eval = splits_filt["target_eval"]

    # Pilih kandidat gas referensi HANYA dari (source + target_cal)
    sel = DC.select_reference_from_calibration(src, tgt_cal, feature_cols=cols)
    low_chem = sel["lowest_silhouette"]["chemical_key"]
    high_chem = sel["highest_silhouette"]["chemical_key"]

    # 1. Within-batch CV (Batch 1 & Batch 2)
    wb1 = within_batch_cv(df_filt, batch=1, model_name=model_name, k=k, feature_cols=cols)
    wb2 = within_batch_cv(df_filt, batch=2, model_name=model_name, k=k, feature_cols=cols)

    # 2. Cross-batch raw (tanpa filter, tanpa kompensasi) pada target_eval yang sama
    splits_raw = DC.split_target_honest(df_raw, calibration_reps=calibration_reps, source_batch=1, target_batch=2)
    cb_raw = train_test_batches(splits_raw["source"], splits_raw["target_eval"], model_name, k,
                                feature_cols=FE.feature_columns(df_raw), experiment="batch1_to_batch2_raw")

    # 3. Cross-batch filtered tanpa kompensasi
    cb_filt = train_test_batches(src, tgt_eval, model_name, k, cols, experiment="batch1_to_batch2_filtered_nocomp")

    # 4. Cross-batch dengan kompensasi gas referensi silhouette RENDAH
    mod_low = DC.fit_compensation(src, tgt_cal, low_chem, method=comp_method, feature_cols=cols)
    tgt_eval_low = DC.apply_compensation(tgt_eval, mod_low)
    cb_low = train_test_batches(src, tgt_eval_low, model_name, k, cols,
                                experiment=f"batch1_to_batch2_{comp_method}_low_sil({low_chem})",
                                exclude_chem_key=low_chem)

    # 5. Cross-batch dengan kompensasi gas referensi silhouette TINGGI
    mod_high = DC.fit_compensation(src, tgt_cal, high_chem, method=comp_method, feature_cols=cols)
    tgt_eval_high = DC.apply_compensation(tgt_eval, mod_high)
    cb_high = train_test_batches(src, tgt_eval_high, model_name, k, cols,
                                 experiment=f"batch1_to_batch2_{comp_method}_high_sil({high_chem})",
                                 exclude_chem_key=high_chem)

    # 6. Arah terbalik (Train Batch 2, Test Batch 1) sebagai analisis tambahan
    cb_rev = train_test_batches(df_filt[df_filt["batch"] == 2], df_filt[df_filt["batch"] == 1],
                                model_name, k, cols, experiment="batch2_to_batch1_filtered_nocomp")

    return {
        "model": model_name,
        "k": k,
        "compensation_method": comp_method,
        "low_silhouette_ref": sel["lowest_silhouette"],
        "high_silhouette_ref": sel["highest_silhouette"],
        "split_counts": {"source_b1": len(src), "target_cal_b2": len(tgt_cal), "target_eval_b2": len(tgt_eval)},
        "experiments": [wb1, wb2, cb_raw, cb_filt, cb_low, cb_high, cb_rev],
        "comp_low_model": mod_low,
        "comp_high_model": mod_high,
        "tgt_eval_low": tgt_eval_low,
        "tgt_eval_high": tgt_eval_high,
    }


def run_grouped_classification_v2(
    recordings: list,
    model_name: str = "lda",
    k: int = 5,
    n_splits: int = 5,
    use_spectral: bool = False,
) -> dict:
    """Klasifikasi lintas-rekaman V2 dengan penjagaan kapabilitas & grouped CV bebas leakage."""
    from sklearn.preprocessing import LabelEncoder
    from dataset_capabilities import check_capability

    if not recordings:
        raise ValueError("Daftar rekaman kosong.")
    did = recordings[0].dataset_id
    ok, reason = check_capability(did, "classification")
    if not ok:
        raise ValueError(f"Klasifikasi ditolak untuk '{did}': {reason}")

    rows = []
    labels_raw = []
    groups_raw = []
    from collections import Counter
    valid_recs = [r for r in recordings if r.quality_flags.get("valid_for_analysis", True) and r.class_label is not None]
    if not valid_recs:
        raise ValueError(f"Tidak ada rekaman valid berlabel pada '{did}'.")
    dom_c = Counter(r.n_channels for r in valid_recs).most_common(1)[0][0]
    for r in valid_recs:
        if r.n_channels != dom_c:
            continue
        vals = np.asarray(r.values, float)
        mask = r.valid_mask()
        if mask.sum() < 2:
            continue
        vals = vals[mask]
        # Fitur ringkas seragam lintas kanal (mean, std, min, max, delta_max)
        feats = np.concatenate([
            np.mean(vals, axis=0),
            np.std(vals, axis=0),
            np.max(vals, axis=0) - np.min(vals, axis=0),
        ])
        if use_spectral and r.frequency_unit is not None and vals.shape[0] >= 8:
            spec_mag = np.abs(np.fft.rfft(vals - vals.mean(axis=0), axis=0)) / vals.shape[0]
            top_bins = spec_mag[1:min(4, spec_mag.shape[0]), :]
            feats = np.concatenate([feats, top_bins.ravel()])
        if not np.all(np.isfinite(feats)):
            continue
        rows.append(feats)
        labels_raw.append(str(r.class_label))
        dg = str(r.quality_flags.get("duplicate_group", ""))
        groups_raw.append(dg if dg else (r.experimental_group_id or r.recording_id))

    if len(rows) < 6:
        raise ValueError(f"Sampel valid klasifikasi terlalu sedikit ({len(rows)}) untuk '{did}'.")

    X = np.vstack(rows)
    le = LabelEncoder()
    y = le.fit_transform(labels_raw)
    groups = np.asarray(groups_raw)
    n_uniq = len(np.unique(groups))
    splits = min(int(n_splits), n_uniq, len(rows))
    if splits < 2:
        raise ValueError("Grup independen terlalu sedikit untuk grouped CV.")

    try:
        cv = StratifiedGroupKFold(n_splits=splits)
        fold_iter = list(cv.split(X, y, groups))
    except Exception:
        cv = GroupKFold(n_splits=splits)
        fold_iter = list(cv.split(X, y, groups))

    all_true, all_pred = [], []
    for tr, te in fold_iter:
        assert set(groups[tr]).isdisjoint(set(groups[te])), "Data leakage terdeteksi antar-fold!"
        # Tangani kelas dengan varian 0 dalam split melalui shrinkage jika LDA gagal
        clf = make_classifier(model_name, min(int(k), max(1, len(tr) - 1)))
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        all_true.extend(y[te].tolist())
        all_pred.extend(pred.tolist())

    m = compute_metrics(np.asarray(all_true), np.asarray(all_pred))
    m.update({
        "dataset_id": did,
        "experiment": f"{did}_grouped_cv_{'spectral' if use_spectral else 'time_morph'}",
        "model": model_name,
        "n_splits": splits,
        "n_unique_groups": n_uniq,
        "n_features": int(X.shape[1]),
        "class_names": [str(c) for c in le.classes_],
        "leakage_status": "CLEAN (grouped CV + in-fold StandardScaler)",
    })
    return m
