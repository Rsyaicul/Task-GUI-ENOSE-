"""Pemuatan dataset kalibrasi e-nose (dua batch, berkas TXT berkolom spasi).

Format baris (diverifikasi pada audit, lihat docs/DATA_DICTIONARY.md)::

    rowid device date time state n0 ... n45 year text1 text2 text3 lastcol   (56 token)

Dilarang membuang kolom metadata secara diam-diam: seluruh token metadata disimpan.
Berkas mentah tidak pernah diubah; semua koreksi dilakukan pada salinan di memori.
"""
from __future__ import annotations

import hashlib
import pickle
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

import config as C

FILENAME_RE = re.compile(r"^(?P<date>\d{8})-(?P<chem>[a-z]+)-(?P<conc>\d+)-?ppm-(?P<rep>\d+)\.txt$", re.I)


class DatasetError(Exception):
    """Dataset tidak ditemukan / tidak dapat dibaca."""


@dataclass
class Recording:
    recording_id: str
    batch: int
    folder: str
    rel_path: str
    date: str
    chemical_key: str
    chemical: str
    label: int
    concentration: int
    repetition: int
    sha256: str
    encoding: str
    data: np.ndarray                      # (N, 46) float64, nilai ASLI (tidak dimodifikasi)
    time_s: np.ndarray                    # (N,) detik sejak baris pertama, dari timestamp
    states: list[str] = field(default_factory=list)
    device: str = ""
    year_token: str = ""
    text_tokens: tuple = ()
    lastcol: str = ""
    n_lines: int = 0
    n_bad_lines: int = 0
    read_ok: bool = True
    error: str = ""

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[0])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_filename(name: str) -> dict | None:
    m = FILENAME_RE.match(name)
    if not m:
        return None
    chem_key = m.group("chem").lower()
    info = C.CHEMICALS.get(chem_key)
    return {
        "date": m.group("date"),
        "chemical_key": chem_key,
        "chemical": info["name"] if info else f"UNKNOWN({chem_key})",
        "label": info["label"] if info else -1,
        "concentration": int(m.group("conc")),
        "repetition": int(m.group("rep")),
    }


def _decode(raw: bytes) -> tuple[str, str]:
    for enc in ("utf-8", "gb18030"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1"), "latin-1"


def _parse_time(date_s: str, time_s: str) -> float:
    try:
        return datetime.strptime(f"{date_s} {time_s}", "%Y/%m/%d %H:%M:%S").timestamp()
    except ValueError:
        return float("nan")


def read_recording_file(path: Path, folder: str, batch: int, root: Path | None = None) -> Recording:
    """Baca satu berkas. Tidak melempar exception untuk berkas rusak; status dicatat."""
    path = Path(path)
    fn = parse_filename(path.name)
    rel = str(path.relative_to(root)) if root else str(path)
    base = dict(
        recording_id=path.stem, batch=batch, folder=folder, rel_path=rel.replace("\\", "/"),
        date=fn["date"] if fn else "", chemical_key=fn["chemical_key"] if fn else "",
        chemical=fn["chemical"] if fn else "", label=fn["label"] if fn else -1,
        concentration=fn["concentration"] if fn else -1, repetition=fn["repetition"] if fn else -1,
    )
    empty = np.empty((0, C.N_NUMERIC))
    try:
        raw = path.read_bytes()
    except OSError as e:
        return Recording(**base, sha256="", encoding="", data=empty, time_s=np.empty(0),
                         read_ok=False, error=f"OSError: {e}")
    sha = hashlib.sha256(raw).hexdigest()
    if not raw.strip():
        return Recording(**base, sha256=sha, encoding="", data=empty, time_s=np.empty(0),
                         read_ok=False, error="berkas kosong")
    text, enc = _decode(raw)
    rows, times, states = [], [], []
    n_lines = n_bad = 0
    device = year = last = ""
    texts: tuple = ()
    for line in text.splitlines():
        if not line.strip():
            continue
        n_lines += 1
        tok = line.split()
        if len(tok) != C.EXPECTED_TOKENS:
            n_bad += 1
            continue
        try:
            vals = [float(v) for v in tok[C.TOKEN_NUM_START:C.TOKEN_NUM_STOP]]
        except ValueError:
            n_bad += 1
            continue
        rows.append(vals)
        times.append(_parse_time(tok[C.TOKEN_DATE], tok[C.TOKEN_TIME]))
        states.append(tok[C.TOKEN_STATE])
        if not device:
            device, year = tok[C.TOKEN_DEVICE], tok[C.TOKEN_YEAR]
            texts = tuple(tok[i] for i in C.TOKEN_TEXT)
            last = tok[C.TOKEN_LASTCOL]
    if not rows:
        return Recording(**base, sha256=sha, encoding=enc, data=empty, time_s=np.empty(0),
                         n_lines=n_lines, n_bad_lines=n_bad, read_ok=False,
                         error="tidak ada baris valid (56 token)")
    t = np.asarray(times, float)
    t_rel = t - t[0] if np.isfinite(t[0]) else np.full_like(t, np.nan)
    return Recording(**base, sha256=sha, encoding=enc, data=np.asarray(rows, float), time_s=t_rel,
                     states=states, device=device, year_token=year, text_tokens=texts,
                     lastcol=last, n_lines=n_lines, n_bad_lines=n_bad)


def find_raw_dir() -> Path:
    cfg = C.load_config()
    d = C.resolve(cfg["paths"]["raw_dir"])
    if d.exists() and any(d.rglob("*.txt")):
        return d
    for folder in (
        "calibration",
        "Calibration chemicals selection for electronic noses based on Silhouette coefficient",
    ):
        ds_cand = C.datasets_root() / folder / "data" / "dataset"
        if ds_cand.exists() and any(ds_cand.rglob("*.txt")):
            return ds_cand
    raise DatasetError(
        f"Folder dataset tidak ditemukan: {d}. Jalankan scripts/setup.ps1."
    )


def list_files(raw_dir: Path | None = None) -> list[tuple[Path, str, int]]:
    raw_dir = raw_dir or find_raw_dir()
    out = []
    for folder, batch in C.BATCH_FOLDERS.items():
        fdir = raw_dir / folder
        if not fdir.is_dir():
            raise DatasetError(f"Sub-folder dataset tidak ditemukan: {fdir}")
        for p in sorted(fdir.glob("*.txt")):
            out.append((p, folder, batch))
    return out


def load_all(raw_dir: Path | None = None, use_cache: bool = True) -> list[Recording]:
    """Muat semua rekaman. Cache .npz di dataset/processed (kunci = hash gabungan SHA-256 berkas)."""
    raw_dir = raw_dir or find_raw_dir()
    files = list_files(raw_dir)
    cache = C.PROJECT_ROOT / "dataset" / "processed" / "recordings_cache.pkl"
    fingerprint = hashlib.sha256(
        ("|".join(f"{p.name}:{p.stat().st_size}:{int(p.stat().st_mtime)}" for p, _, _ in files)
         + f"|loader-v2|{C.PIPELINE_VERSION}").encode()
    ).hexdigest()[:16]
    if use_cache and cache.exists():
        try:
            with open(cache, "rb") as f:
                blob = pickle.load(f)
            if blob.get("fingerprint") == fingerprint:
                return blob["recs"]
        except Exception:      # cache korup -> baca ulang dari sumber
            pass
    recs = [read_recording_file(p, folder, batch, raw_dir) for p, folder, batch in files]
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump({"fingerprint": fingerprint, "recs": recs}, f, protocol=pickle.HIGHEST_PROTOCOL)
    return recs


def stack_numeric(recs: list[Recording]) -> dict:
    """Ringkasan numerik gabungan untuk audit."""
    return {r.recording_id: r.data for r in recs if r.read_ok}


# ---------------------------------------------------------------------------------------
# Fasad terpadu V2 (8 keluarga dataset -> RecordingV2 / LoadResult)
# ---------------------------------------------------------------------------------------

_V2_CACHE: dict[tuple[str, str], object] = {}


def load_dataset(dataset_id: str, root: Path | None = None, use_cache: bool = True):
    """Muat salah satu dari 8 keluarga dataset V2 secara dinamis dengan cache memori."""
    from dataset_registry import get_dataset_spec
    from loaders import LOADER_MAP

    get_dataset_spec(dataset_id)
    key = (dataset_id, str(root) if root is not None else "")
    if use_cache and key in _V2_CACHE:
        return _V2_CACHE[key]
    res = LOADER_MAP[dataset_id](root)
    if use_cache:
        _V2_CACHE[key] = res
    return res


def clear_v2_cache() -> None:
    _V2_CACHE.clear()


def load_all_datasets(root: Path | None = None, use_cache: bool = True) -> dict:
    from dataset_registry import DATASET_ORDER
    return {did: load_dataset(did, root=root, use_cache=use_cache) for did in DATASET_ORDER}
