"""Ekspor hasil analisis ilmiah ke CSV, JSON, PNG (300 DPI), dan SVG (Phase V & Page 12).

Setiap hasil ekspor mencatat recording ID, kanal, parameter, metode, dan sumber data.
Grafik ekspor selalu menggunakan background putih.
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C


def sanitize_json(obj):
    """Konversi NaN/Inf menjadi None (null) dan tipe NumPy menjadi tipe Python standar."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return [sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    return str(obj)


def export_dataframe_csv(df: pd.DataFrame, path: Path, metadata: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    if metadata:
        meta_path = path.with_suffix(".meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(sanitize_json({**metadata, "exported_at": datetime.now().isoformat()}), f, indent=2)
    return path


def export_json_payload(payload: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sanitize_json({**payload, "exported_at": datetime.now().isoformat()}), f, indent=2, ensure_ascii=False)
    return path


def export_signal_figure(time_s, y_series: dict[str, np.ndarray], title: str, xlabel: str, ylabel: str,
                         out_path: Path, fmt: str = "png", dpi: int = 300,
                         caption: str = "") -> Path:
    """Simpan grafik dengan background putih, resolusi >= 300 DPI (PNG) atau vektor (SVG)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "font.size": 10,
    })
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = ["#475569", "#0284C7", "#0D9488", "#D97706", "#DC2626"]
    for i, (lbl, vals) in enumerate(y_series.items()):
        ax.plot(time_s, vals, label=lbl, color=colors[i % len(colors)], linewidth=1.4)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25, linestyle="--")
    if len(y_series) > 0:
        ax.legend(frameon=True, facecolor="white")
    if caption:
        fig.text(0.5, 0.01, caption, ha="center", fontsize=8, color="#475569")
        fig.tight_layout(rect=[0, 0.04, 1, 1])
    else:
        fig.tight_layout()
    fig.savefig(out_path, dpi=dpi if fmt.lower() == "png" else None, format=fmt.lower())
    plt.close(fig)
    return out_path
