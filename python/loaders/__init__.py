"""Paket loader dataset E-NOSE SIGNAL LAB V2.0."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from loaders.beef_loader import load_beef
from loaders.calibration_loader import load_calibration
from loaders.explosives_loader import load_explosives
from loaders.fruit_loader import load_fruit
from loaders.nh3_h2_loader import load_nh3_h2
from loaders.polymer_loader import load_polymer
from loaders.pork_loader import load_pork
from loaders.staircase_loader import load_staircase
from recording_model import LoadResult

LOADER_MAP: dict[str, Callable[[Path | None], LoadResult]] = {
    "calibration": load_calibration,
    "beef": load_beef,
    "pork": load_pork,
    "nh3_h2": load_nh3_h2,
    "explosives": load_explosives,
    "staircase": load_staircase,
    "fruit": load_fruit,
    "polymer": load_polymer,
}

__all__ = [
    "LOADER_MAP",
    "load_beef",
    "load_pork",
    "load_nh3_h2",
    "load_explosives",
    "load_polymer",
    "load_staircase",
    "load_calibration",
    "load_fruit",
]
