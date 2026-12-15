"""Helpers for the eel round-2 figures (skipped by build_figures.py).

- post(): import eel_round2.py of this post.
- bars(): labelled horizontal bars with a value text.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from svglib import INK, Diagram

POST = Path(__file__).resolve().parents[1]
SERIES_NAME = "Weight-Space Programming"


def post() -> ModuleType:
    spec = importlib.util.spec_from_file_location("eel_round2", POST / "eel_round2.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["eel_round2"] = module
    spec.loader.exec_module(module)
    return module


def bars(d: Diagram, y: float, rows: list, vmax: float, x: float = 40, lw: float = 330, bw: float = 520,
         pitch: float = 34, lo: float = 0.0) -> float:
    """rows: (label, value, text, color). Bars start at value lo."""
    for i, (label, v, txt, col) in enumerate(rows):
        yy = y + i * pitch
        d.text(x + lw - 12, yy + 15, label, 12.5, INK, anchor="end")
        d.rect(x + lw, yy, max(2.0, bw * (v - lo) / (vmax - lo)), 22, fill=col, stroke=None, rx=3)
        d.text(x + lw + bw + 16, yy + 15, txt, 12.5, INK, mono=True)
    return y + len(rows) * pitch
