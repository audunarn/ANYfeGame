"""Section and material palette (SI units: m, N, Pa).

Only doubly symmetric closed sections are offered, so a beam needs no roll
angle: the result is the same for any rotation about its own axis.
"""

from __future__ import annotations

import math

MATERIALS: dict[str, dict] = {
    "steel": {"label": "Steel S355", "E": 210.0e9, "nu": 0.3, "density": 7850.0, "fy": 355.0e6},
    "aluminium": {
        "label": "Aluminium 6082-T6", "E": 70.0e9, "nu": 0.33, "density": 2700.0, "fy": 260.0e6,
    },
}
DEFAULT_MATERIAL = "steel"


def _shs(b: float, t: float) -> dict:
    """Square hollow section, outer width b and wall t (thin-wall torsion constant)."""
    inner = b - 2.0 * t
    inertia = (b**4 - inner**4) / 12.0
    return {
        "label": f"SHS {b * 1000:g}x{t * 1000:g}",
        "shape": "shs",
        "width": b,
        "wall": t,
        "props": {
            "area": b * b - inner * inner,
            "Iy": inertia,
            "Iz": inertia,
            "J": t * (b - t) ** 3,
            "c_y": b / 2.0,
            "c_z": b / 2.0,
        },
    }


def _chs(d: float, t: float) -> dict:
    """Circular hollow section, outer diameter d and wall t."""
    inner = d - 2.0 * t
    inertia = math.pi * (d**4 - inner**4) / 64.0
    return {
        "label": f"CHS {d * 1000:g}x{t * 1000:g}",
        "shape": "chs",
        "width": d,
        "wall": t,
        "props": {
            "area": math.pi * (d * d - inner * inner) / 4.0,
            "Iy": inertia,
            "Iz": inertia,
            "J": 2.0 * inertia,
            "c_y": d / 2.0,
            "c_z": d / 2.0,
        },
    }


SECTIONS: dict[str, dict] = {
    "shs60x4": _shs(0.060, 0.004),
    "shs100x5": _shs(0.100, 0.005),
    "shs150x6.3": _shs(0.150, 0.0063),
    "shs200x8": _shs(0.200, 0.008),
    "shs300x12": _shs(0.300, 0.012),
    "shs400x16": _shs(0.400, 0.016),
    "chs114.3x5": _chs(0.1143, 0.005),
    "chs219.1x8": _chs(0.2191, 0.008),
    "chs406.4x12.5": _chs(0.4064, 0.0125),
}
DEFAULT_SECTION = "shs200x8"
