"""Utilitas ekspor figur & data ilmiah V2 terorganisasi per dataset (Part 31)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
import export_results as EX
from recording_model import RecordingV2


def dataset_results_dir(dataset_id: str, sub: str = "") -> Path:
    d = C.results_dir(dataset_id) / sub if sub else C.results_dir(dataset_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def export_v2_signal_figure(
    x_axis,
    y_series: dict[str, np.ndarray],
    title: str,
    xlabel: str,
    ylabel: str,
    dataset_id: str,
    filename_stem: str,
    caption: str = "",
    formats: tuple[str, ...] = ("png",),
) -> list[str]:
    out_dir = dataset_results_dir(dataset_id, "figures")
    paths: list[str] = []
    for fmt in formats:
        p = out_dir / f"{filename_stem}.{fmt}"
        EX.export_signal_figure(x_axis, y_series, title, xlabel, ylabel, p, fmt=fmt, dpi=300, caption=caption)
        paths.append(str(p))
    return paths


def export_v2_heatmap(
    Z: np.ndarray,
    x_coords,
    y_coords,
    title: str,
    xlabel: str,
    ylabel: str,
    cbar_label: str,
    dataset_id: str,
    filename_stem: str,
) -> str:
    out_dir = dataset_results_dir(dataset_id, "figures")
    p = out_dir / f"{filename_stem}.png"
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    im = ax.pcolormesh(x_coords, y_coords, Z, shading="auto", cmap="viridis")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return str(p)


def export_v2_bar(
    labels: list[str],
    values: list[float],
    title: str,
    xlabel: str,
    ylabel: str,
    dataset_id: str,
    filename_stem: str,
) -> str:
    out_dir = dataset_results_dir(dataset_id, "figures")
    p = out_dir / f"{filename_stem}.png"
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    ax.bar(labels, values, color="#0284C7", edgecolor="#0F172A", linewidth=0.6)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return str(p)


def export_v2_scatter(
    x, y, groups,
    title: str,
    xlabel: str,
    ylabel: str,
    dataset_id: str,
    filename_stem: str,
) -> str:
    out_dir = dataset_results_dir(dataset_id, "figures")
    p = out_dir / f"{filename_stem}.png"
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.size": 10})
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    g_arr = np.asarray(groups).astype(str)
    uniq = sorted(set(g_arr.tolist()))
    cmap = plt.get_cmap("tab20")
    for idx, g in enumerate(uniq[:20]):
        m = g_arr == g
        ax.scatter(np.asarray(x)[m], np.asarray(y)[m], s=26, alpha=0.82, label=g, color=cmap(idx % 20))
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25, linestyle="--")
    if 1 < len(uniq) <= 14:
        ax.legend(fontsize=8, ncol=2, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return str(p)


def export_v2_table(df: pd.DataFrame, dataset_id: str, filename_stem: str, metadata: dict | None = None) -> str:
    out_dir = dataset_results_dir(dataset_id)
    p = out_dir / f"{filename_stem}.csv"
    EX.export_dataframe_csv(df, p, metadata=metadata)
    return str(p)


def export_v2_json(payload: dict, dataset_id: str, filename_stem: str) -> str:
    out_dir = dataset_results_dir(dataset_id)
    p = out_dir / f"{filename_stem}.json"
    EX.export_json_payload(payload, p)
    return str(p)
