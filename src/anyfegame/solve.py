"""Turn a list of game pieces into an ANYfeSolver model and solve it.

Pieces (plain JSON, SI units, z up):

    {"beams":    [{"id": 1, "a": [x, y, z], "b": [x, y, z],
                  "section": "shs200x8", "material": "steel"}],
     "supports": [{"id": 1, "p": [x, y, z], "kind": "fixed" | "pinned"}],
     "loads":    [{"id": 1, "p": [x, y, z], "f": [Fx, Fy, Fz]}],
     "gravity":  true}

The result is either ``status == "ok"`` with numbers, or a refusal
(``"empty"``, ``"invalid"``, ``"unstable"``) with a message and no numbers.
"""

from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np

from .sections import DEFAULT_MATERIAL, DEFAULT_SECTION, MATERIALS, SECTIONS

MAX_SEGMENT = 0.5  # m, longest beam element
POINT_TOL = 1.0e-6  # m, points closer than this are the same node
MAX_ELEMENTS = 20000

_SOLVE_LOCK = threading.Lock()


class PieceError(ValueError):
    """The pieces cannot be turned into a model."""


def _point(value: Any, what: str) -> np.ndarray:
    try:
        p = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise PieceError(f"{what}: not a point") from exc
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise PieceError(f"{what}: needs three finite coordinates")
    return p


def _key(p: np.ndarray) -> tuple[int, int, int]:
    return tuple(int(round(c / POINT_TOL)) for c in p)  # type: ignore[return-value]


def _stations(a: np.ndarray, b: np.ndarray, others: list[np.ndarray]) -> list[float]:
    """Parameters in [0, 1] where the beam a-b gets a node.

    Even subdivision, plus every other piece point that lies on the beam, so
    a beam, support or load that touches the span is connected to it.
    """
    d = b - a
    length = float(np.linalg.norm(d))
    ts = {0.0, 1.0}
    count = max(2, math.ceil(length / MAX_SEGMENT))
    ts.update(i / count for i in range(1, count))
    for p in others:
        t = float(np.dot(p - a, d)) / (length * length)
        if POINT_TOL / length < t < 1.0 - POINT_TOL / length:
            if float(np.linalg.norm(a + t * d - p)) < POINT_TOL:
                ts.add(t)
    ordered = sorted(ts)
    merged = [ordered[0]]
    for t in ordered[1:]:
        if (t - merged[-1]) * length > 10.0 * POINT_TOL:
            merged.append(t)
        elif t == 1.0:
            merged[-1] = 1.0
    return merged


def build(pieces: dict[str, Any]):
    """Return (model, load_case, layout) for the pieces. Raises PieceError."""
    from anyfesolver import BoundaryCondition, FixedSupport, LoadCase
    from anyfesolver.elements import BeamElement
    from anyfesolver.fe_core import FEModel

    beams = list(pieces.get("beams") or [])
    supports = list(pieces.get("supports") or [])
    loads = list(pieces.get("loads") or [])

    ends: list[tuple[np.ndarray, np.ndarray]] = []
    for beam in beams:
        a = _point(beam.get("a"), "beam start")
        b = _point(beam.get("b"), "beam end")
        if float(np.linalg.norm(b - a)) < 1.0e-3:
            raise PieceError("beam: start and end coincide")
        if beam.get("section", DEFAULT_SECTION) not in SECTIONS:
            raise PieceError(f"beam: unknown section {beam.get('section')!r}")
        if beam.get("material", DEFAULT_MATERIAL) not in MATERIALS:
            raise PieceError(f"beam: unknown material {beam.get('material')!r}")
        ends.append((a, b))
    support_points = [_point(s.get("p"), "support") for s in supports]
    load_points = [_point(l.get("p"), "load") for l in loads]
    load_forces = [_point(l.get("f"), "load force") for l in loads]
    for s in supports:
        if s.get("kind", "fixed") not in ("fixed", "pinned"):
            raise PieceError(f"support: unknown kind {s.get('kind')!r}")

    touch = [p for pair in ends for p in pair] + support_points + load_points

    model = FEModel("anyfegame")
    for name in sorted({beam.get("material", DEFAULT_MATERIAL) for beam in beams}):
        m = MATERIALS[name]
        model.add_material(name, m["E"], m["nu"], density=m["density"])
    node_ids: dict[tuple[int, int, int], int] = {}
    coords: list[np.ndarray] = []

    def node(p: np.ndarray) -> int:
        key = _key(p)
        found = node_ids.get(key)
        if found is None:
            found = len(node_ids) + 1
            node_ids[key] = found
            coords.append(p)
            model.add_node(found, float(p[0]), float(p[1]), float(p[2]))
        return found

    layout_beams = []
    element_id = 0
    for beam, (a, b) in zip(beams, ends):
        section_name = beam.get("section", DEFAULT_SECTION)
        material_name = beam.get("material", DEFAULT_MATERIAL)
        section = dict(SECTIONS[section_name]["props"])
        chain = [node(a + t * (b - a)) for t in _stations(a, b, touch)]
        elements = []
        for n1, n2 in zip(chain[:-1], chain[1:]):
            element_id += 1
            if element_id > MAX_ELEMENTS:
                raise PieceError("structure is too large")
            model.add_element(
                element_id, BeamElement(element_id, [n1, n2], material_name, section)
            )
            elements.append(element_id)
        layout_beams.append(
            {
                "id": beam.get("id"),
                "section": section_name,
                "material": material_name,
                "nodes": chain,
                "elements": elements,
            }
        )

    layout_supports = []
    for index, (s, p) in enumerate(zip(supports, support_points)):
        found = node_ids.get(_key(p))
        if found is None:
            raise PieceError("support: not on the structure")
        name = f"support{index}"
        if s.get("kind", "fixed") == "fixed":
            model.add_boundary_condition(FixedSupport(name, [found]))
        else:
            model.add_boundary_condition(
                BoundaryCondition(name, [found], {"ux": 0.0, "uy": 0.0, "uz": 0.0})
            )
        layout_supports.append({"id": s.get("id"), "node": found})

    load_case = LoadCase("game")
    for p, f in zip(load_points, load_forces):
        found = node_ids.get(_key(p))
        if found is None:
            raise PieceError("load: not on the structure")
        load_case.add_nodal_load(found, [float(f[0]), float(f[1]), float(f[2]), 0.0, 0.0, 0.0])
    if pieces.get("gravity", True):
        load_case.set_gravity(0.0, 0.0, -9.81)

    layout = {"beams": layout_beams, "supports": layout_supports, "coords": coords}
    return model, load_case, layout


def _refusal(status: str, message: str) -> dict[str, Any]:
    return {"status": status, "message": message}


def solve(pieces: dict[str, Any]) -> dict[str, Any]:
    """Solve the pieces. Never returns numbers for a failed or unstable solve."""
    if not (pieces.get("beams") or []):
        return _refusal("empty", "Place a beam to start.")
    try:
        model, load_case, layout = build(pieces)
    except PieceError as exc:
        return _refusal("invalid", str(exc))

    from anyfesolver import solve_linear
    from anyfesolver.assembly import compute_reactions, compute_stresses

    with _SOLVE_LOCK:
        try:
            u, info = solve_linear(model, load_case)
        except Exception as exc:  # solver refusal: report, never guess
            return _refusal("unstable", f"Solver refused: {exc}")
        convergence = info.get("convergence_info") or {}
        nullspace = info.get("nullspace_info") or {}
        if convergence.get("status") != "converged":
            reason = convergence.get("error") or convergence.get("status") or "unknown"
            return _refusal("unstable", f"Unstable: {reason}")
        if int(nullspace.get("rank", 0)) != 0:
            return _refusal("unstable", "Unstable: part of the structure is not supported.")
        u = np.asarray(u, dtype=float)
        if not np.all(np.isfinite(u)):
            return _refusal("unstable", "Unstable: non-finite displacements.")
        stresses = compute_stresses(model, u)
        reactions = compute_reactions(model, u, load_case)

    dofs = model.mesh.dof_manager
    out_beams = []
    max_disp = 0.0
    max_util = 0.0
    for beam in layout["beams"]:
        points = [layout["coords"][n - 1].tolist() for n in beam["nodes"]]
        disp = [u[dofs.get_node_dofs(n)][:3].tolist() for n in beam["nodes"]]
        fy = MATERIALS[beam["material"]]["fy"]
        util = []
        for element_id in beam["elements"]:
            value = float(np.max(np.abs(np.asarray(stresses[element_id]["von_mises"])))) / fy
            if not math.isfinite(value):
                return _refusal("unstable", "Unstable: non-finite stresses.")
            util.append(value)
        max_disp = max(max_disp, max(float(np.linalg.norm(d)) for d in disp))
        max_util = max(max_util, max(util))
        out_beams.append(
            {
                "id": beam["id"],
                "section": beam["section"],
                "material": beam["material"],
                "points": points,
                "disp": disp,
                "util": util,
            }
        )
    out_supports = []
    for support in layout["supports"]:
        r = np.asarray(reactions.get(support["node"], np.zeros(6)), dtype=float)
        out_supports.append({"id": support["id"], "force": r[:3].tolist(), "moment": r[3:6].tolist()})
    return {
        "status": "ok",
        "message": "",
        "beams": out_beams,
        "supports": out_supports,
        "max_displacement": max_disp,
        "max_utilisation": max_util,
        "dofs": int(u.size),
        "solve_seconds": float((info.get("phase_timings_seconds") or {}).get("total", 0.0)),
    }
