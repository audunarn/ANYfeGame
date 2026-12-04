"""Section and material palette (SI units: m, N, Pa)."""

from __future__ import annotations

STEEL = {"name": "steel", "E": 210.0e9, "nu": 0.3, "density": 7850.0, "fy": 355.0e6}


def _shs(b: float, t: float) -> dict[str, float]:
    """Square hollow section, outer width b and wall t (thin-wall torsion constant)."""
    inner = b - 2.0 * t
    inertia = (b**4 - inner**4) / 12.0
    return {
        "area": b * b - inner * inner,
        "Iy": inertia,
        "Iz": inertia,
        "J": t * (b - t) ** 3,
        "c_y": b / 2.0,
        "c_z": b / 2.0,
        "width": b,
    }


SECTIONS: dict[str, dict[str, float]] = {
    "light": _shs(0.100, 0.005),
    "medium": _shs(0.200, 0.008),
    "heavy": _shs(0.300, 0.012),
}
SECTION_LABELS = {
    "light": "SHS 100x5",
    "medium": "SHS 200x8",
    "heavy": "SHS 300x12",
}
