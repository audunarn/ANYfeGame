"""Turn a list of game pieces into an ANYfeSolver model and solve it.

Pieces (plain JSON, SI units, z up):

    {"beams":    [{"id": 1, "a": [x, y, z], "b": [x, y, z],
                  "section": "shs200x8", "material": "steel"}],
     "plates":   [{"id": 2, "corners": [[x, y, z]] * 4, "thickness": 0.02,
                  "material": "steel", "q": 0.0}],
     "supports": [{"id": 3, "p": [x, y, z], "kind": "fixed" | "pinned"}],
     "loads":    [{"id": 4, "p": [x, y, z], "f": [Fx, Fy, Fz]}],
     "gravity":  true}

A plate is a flat four-sided panel meshed on a regular grid; ``q`` is a load
in N per m2 of plate acting straight down. Beams are joined wherever they
touch or cross each other. A beam or plate that meets a plate must do so at
one of the plate's grid points, and beams must not lie on top of each other,
otherwise the pieces are refused: nothing is ever solved as connected when it
is not.

Beam utilisation is an upper bound computed here from the section forces at
both ends of every element: the largest normal stress in the section combined
(von Mises) with the largest shear stress, wherever in the section each
occurs. Plate utilisation is the solver's von Mises stress at its sampling
points.

The result is either ``status == "ok"`` with numbers, or a refusal
(``"empty"``, ``"invalid"``, ``"unstable"``) with a message and no numbers.
"""

from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np

from .sections import DEFAULT_MATERIAL, DEFAULT_SECTION, MATERIALS, SECTIONS

MAX_SEGMENT = 0.5  # m, longest beam element and plate grid pitch
POINT_TOL = 1.0e-6  # m, points closer than this are the same node
MAX_ELEMENTS = 20000
MAX_PIECES = 2000
MAX_COORDINATE = 1.0e4  # m
MIN_EDGE = 0.1  # m, shortest plate edge
THICKNESS_RANGE = (0.002, 1.0)  # m
MIN_ELEMENT = 1.0e-3  # m, closest two separate connections on one beam
GRAVITY = 9.81

_SOLVE_LOCK = threading.Lock()


class PieceError(ValueError):
    """The pieces cannot be turned into a model."""


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PieceError(f"{what}: not a number")
    if not math.isfinite(value):
        raise PieceError(f"{what}: not finite")
    return float(value)


def _vector(value: Any, what: str, limit: float | None = None) -> np.ndarray:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise PieceError(f"{what}: needs three numbers")
    p = np.array([_number(c, what) for c in value], dtype=float)
    if limit is not None and float(np.max(np.abs(p))) > limit:
        raise PieceError(f"{what}: outside the building area")
    return p


def _point(value: Any, what: str) -> np.ndarray:
    return _vector(value, what, MAX_COORDINATE)


def _list(pieces: dict[str, Any], name: str) -> list[dict[str, Any]]:
    items = pieces.get(name) or []
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise PieceError(f"{name}: must be a list of pieces")
    if len(items) > MAX_PIECES:
        raise PieceError(f"{name}: too many pieces")
    return items


def _choice(piece: dict[str, Any], field: str, default: str, table: dict, what: str) -> str:
    value = piece.get(field, default)
    if not isinstance(value, str) or value not in table:
        raise PieceError(f"{what}: unknown {field} {value!r}")
    return value


class _Nodes:
    """Nodes merged by true distance: two points within POINT_TOL are one node."""

    def __init__(self, model: Any):
        self.model = model
        self.coords: list[np.ndarray] = []
        self.cells: dict[tuple[int, int, int], list[int]] = {}

    @staticmethod
    def _cell(p: np.ndarray) -> tuple[int, int, int]:
        return tuple(int(math.floor(float(c) / POINT_TOL)) for c in p)  # type: ignore[return-value]

    def find(self, p: np.ndarray) -> int | None:
        cx, cy, cz = self._cell(p)
        best, best_distance = None, POINT_TOL
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for n in self.cells.get((cx + dx, cy + dy, cz + dz), ()):
                        distance = float(np.linalg.norm(self.coords[n - 1] - p))
                        if distance <= best_distance:
                            best, best_distance = n, distance
        return best

    def get(self, p: np.ndarray) -> int:
        found = self.find(p)
        if found is None:
            found = len(self.coords) + 1
            self.coords.append(p)
            self.cells.setdefault(self._cell(p), []).append(found)
            self.model.add_node(found, float(p[0]), float(p[1]), float(p[2]))
        return found


def beam_frame(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Section axes of a beam: x along it, y horizontal, z towards up.

    A vertical beam has y along global x. The browser draws square sections
    with the same axes.
    """
    ex = (b - a) / float(np.linalg.norm(b - a))
    ey = np.cross(np.array([0.0, 0.0, 1.0]), ex)
    size = float(np.linalg.norm(ey))
    ey = ey / size if size > 1.0e-6 else np.array([1.0, 0.0, 0.0])
    return ex, ey, np.cross(ex, ey)


def beam_stress_bound(shape: str, dims: dict, props: dict, forces: np.ndarray) -> float:
    """Upper bound on the von Mises stress in a hollow section.

    ``forces`` is (N, Vy, Vz, T, My, Mz) in the section axes.
    """
    n, vy, vz, torque, my, mz = (abs(float(x)) for x in forces)
    width, wall = dims["width"], dims["wall"]
    inner = width - 2.0 * wall
    inertia = props["Iy"]
    if shape == "shs":
        sigma = n / props["area"] + (my + mz) * (width / 2.0) / inertia
        first_moment = (width**3 - inner**3) / 8.0
        tau = (vy + vz) * first_moment / (inertia * 2.0 * wall)
        tau += torque / (2.0 * (width - wall) ** 2 * wall)
    else:
        sigma = n / props["area"] + math.hypot(my, mz) * (width / 2.0) / inertia
        first_moment = (width**3 - inner**3) / 12.0
        tau = math.hypot(vy, vz) * first_moment / (inertia * 2.0 * wall)
        tau += torque * (width / 2.0) / props["J"]
    return math.sqrt(sigma * sigma + 3.0 * tau * tau)


def _count(length: float) -> int:
    return max(1, math.ceil(length / MAX_SEGMENT - 1.0e-9))


class _Plate:
    """A flat four-sided panel and its grid of nodes."""

    def __init__(self, piece: dict[str, Any]):
        corners = piece.get("corners")
        if not isinstance(corners, (list, tuple)) or len(corners) != 4:
            raise PieceError("plate: needs four corners")
        c = [_point(p, "plate corner") for p in corners]
        edges = [c[(k + 1) % 4] - c[k] for k in range(4)]
        lengths = [float(np.linalg.norm(e)) for e in edges]
        if min(lengths) < MIN_EDGE:
            raise PieceError("plate: an edge is too short")
        normal = np.cross(c[1] - c[0], c[3] - c[0])
        size = float(np.linalg.norm(normal))
        if size < MIN_EDGE * MIN_EDGE * 1.0e-3:
            raise PieceError("plate: corners are in a line")
        normal = normal / size
        if abs(float(np.dot(c[2] - c[0], normal))) > POINT_TOL:
            raise PieceError("plate: the four corners are not in one plane")
        for k in range(4):
            turn = float(np.dot(np.cross(edges[k], edges[(k + 1) % 4]), normal))
            if turn <= 1.0e-9 * lengths[k] * lengths[(k + 1) % 4]:
                raise PieceError("plate: corners must go round a convex outline")
        self.piece = piece
        self.corners = c
        self.edges = edges
        self.lengths = lengths
        self.normal = normal
        self.material = _choice(piece, "material", DEFAULT_MATERIAL, MATERIALS, "plate")
        self.thickness = _number(piece.get("thickness", 0.02), "plate thickness")
        if not THICKNESS_RANGE[0] <= self.thickness <= THICKNESS_RANGE[1]:
            raise PieceError("plate: thickness out of range")
        self.q = _number(piece.get("q", 0.0), "plate load")
        if self.q < 0.0:
            raise PieceError("plate: load must not be negative")
        self.nx = _count(max(lengths[0], lengths[2]))
        self.ny = _count(max(lengths[1], lengths[3]))
        points = []
        for j in range(self.ny + 1):
            v = j / self.ny
            for i in range(self.nx + 1):
                u = i / self.nx
                points.append(
                    (1 - u) * (1 - v) * c[0] + u * (1 - v) * c[1] + u * v * c[2] + (1 - u) * v * c[3]
                )
        self.points = points
        self.nodes: list[int] = []
        self.elements: list[int] = []
        self.areas: list[float] = []

    def contains(self, p: np.ndarray) -> bool:
        if abs(float(np.dot(p - self.corners[0], self.normal))) > POINT_TOL:
            return False
        for k in range(4):
            side = float(np.dot(np.cross(self.edges[k], p - self.corners[k]), self.normal))
            if side < -POINT_TOL * self.lengths[k]:
                return False
        return True

    def pierced_by(self, a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
        d = b - a
        slope = float(np.dot(d, self.normal))
        if abs(slope) < 1.0e-9 * float(np.linalg.norm(d)):
            return None
        t = float(np.dot(self.corners[0] - a, self.normal)) / slope
        if not 0.0 <= t <= 1.0:
            return None
        p = a + t * d
        return p if self.contains(p) else None


def _crossings(ends: list[tuple[np.ndarray, np.ndarray]]) -> list[np.ndarray]:
    """Points where two beams cross, so that they are joined there.

    Raises PieceError if two beams lie on top of each other.
    """
    if len(ends) < 2:
        return []
    a = np.array([e[0] for e in ends])
    d = np.array([e[1] - e[0] for e in ends])
    found: list[np.ndarray] = []
    for i in range(len(ends) - 1):
        a2, d2 = a[i + 1:], d[i + 1:]
        r = a2 - a[i]
        dd = float(np.dot(d[i], d[i]))
        ee = np.einsum("ij,ij->i", d2, d2)
        de = d2 @ d[i]
        denom = dd * ee - de * de
        skew = denom > 1.0e-12 * dd * ee
        # Parallel beams on one line must not share a stretch of it.
        length = math.sqrt(dd)
        s0 = (r @ d[i]) / dd
        s1 = ((r + d2) @ d[i]) / dd
        off = np.linalg.norm(r - s0[:, None] * d[i], axis=1)
        shared = np.minimum(np.maximum(s0, s1), 1.0) - np.maximum(np.minimum(s0, s1), 0.0)
        if np.any(~skew & (off < POINT_TOL) & (shared * length > POINT_TOL)):
            raise PieceError("Two beams lie on top of each other.")
        if not np.any(skew):
            continue
        safe = np.where(skew, denom, 1.0)
        rd = r @ d[i]
        re = np.einsum("ij,ij->i", r, d2)
        s = (rd * ee - re * de) / safe
        t = (rd * de - re * dd) / safe
        p = a[i] + s[:, None] * d[i]
        q = a2 + t[:, None] * d2
        gap = np.linalg.norm(p - q, axis=1)
        hit = skew & (gap < POINT_TOL) & (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0)
        found.extend(p[hit])
    return found


def _stations(a: np.ndarray, b: np.ndarray, others: np.ndarray) -> list[float]:
    """Parameters in [0, 1] where the beam a-b gets a node.

    Every other piece point that lies on the beam becomes a node, so a beam,
    plate, support or load that touches the span is connected to it. The
    stretches between those nodes are then divided evenly.
    """
    d = b - a
    length = float(np.linalg.norm(d))
    same = POINT_TOL / length
    fixed = [0.0]
    if len(others):
        t = (others - a) @ d / (length * length)
        off = np.linalg.norm(a + t[:, None] * d - others, axis=1)
        for x in sorted(float(x) for x in t[(off < POINT_TOL) & (t > same) & (t < 1.0 - same)]):
            if x - fixed[-1] > same:
                fixed.append(x)
    fixed.append(1.0)
    stations = [0.0]
    for t0, t1 in zip(fixed[:-1], fixed[1:]):
        gap = (t1 - t0) * length
        if gap < MIN_ELEMENT:
            raise PieceError("Two connections on a beam are less than 1 mm apart.")
        count = _count(gap)
        if len(fixed) == 2:
            count = max(2, count)
        stations.extend(t0 + (t1 - t0) * k / count for k in range(1, count))
        stations.append(t1)
    return stations


def build(pieces: dict[str, Any]):
    """Return (model, load_case, layout) for the pieces. Raises PieceError."""
    from anyfesolver import BoundaryCondition, FixedSupport, LoadCase
    from anyfesolver.elements import BeamElement, create_shell_element
    from anyfesolver.fe_core import FEModel

    if not isinstance(pieces, dict):
        raise PieceError("pieces: must be an object")
    beams = _list(pieces, "beams")
    plate_pieces = _list(pieces, "plates")
    supports = _list(pieces, "supports")
    loads = _list(pieces, "loads")

    ends: list[tuple[np.ndarray, np.ndarray]] = []
    beam_sections: list[str] = []
    beam_materials: list[str] = []
    for beam in beams:
        a = _point(beam.get("a"), "beam start")
        b = _point(beam.get("b"), "beam end")
        if float(np.linalg.norm(b - a)) < 1.0e-3:
            raise PieceError("beam: start and end coincide")
        beam_sections.append(_choice(beam, "section", DEFAULT_SECTION, SECTIONS, "beam"))
        beam_materials.append(_choice(beam, "material", DEFAULT_MATERIAL, MATERIALS, "beam"))
        ends.append((a, b))
    plates = [_Plate(p) for p in plate_pieces]
    support_points = [_point(s.get("p"), "support") for s in supports]
    load_points = [_point(l.get("p"), "load") for l in loads]
    load_forces = [_vector(l.get("f"), "load force") for l in loads]
    for s in supports:
        if s.get("kind", "fixed") not in ("fixed", "pinned"):
            raise PieceError(f"support: unknown kind {s.get('kind')!r}")

    touch = [p for pair in ends for p in pair] + support_points + load_points
    touch += [p for plate in plates for p in plate.points]
    touch += _crossings(ends)
    for a, b in ends:
        for plate in plates:
            hit = plate.pierced_by(a, b)
            if hit is not None:
                touch.append(hit)
    touch_array = np.array(touch) if touch else np.zeros((0, 3))

    model = FEModel("anyfegame")
    for name in sorted(set(beam_materials) | {plate.material for plate in plates}):
        m = MATERIALS[name]
        model.add_material(name, m["E"], m["nu"], density=m["density"])
    nodes = _Nodes(model)
    node = nodes.get
    coords = nodes.coords

    element_id = 0
    mass = 0.0

    def next_element() -> int:
        nonlocal element_id
        element_id += 1
        if element_id > MAX_ELEMENTS:
            raise PieceError("structure is too large")
        return element_id

    for plate in plates:
        plate.nodes = [node(p) for p in plate.points]
        if len(set(plate.nodes)) != len(plate.nodes):
            raise PieceError("plate: grid points coincide")
        row = plate.nx + 1
        for j in range(plate.ny):
            for i in range(plate.nx):
                quad = [j * row + i, j * row + i + 1, (j + 1) * row + i + 1, (j + 1) * row + i]
                eid = next_element()
                model.add_element(
                    eid,
                    create_shell_element(
                        eid, [plate.nodes[k] for k in quad], plate.material, thickness=plate.thickness
                    ),
                )
                p = [plate.points[k] for k in quad]
                area = 0.5 * float(np.linalg.norm(np.cross(p[2] - p[0], p[3] - p[1])))
                plate.elements.append(eid)
                plate.areas.append(area)
                mass += area * plate.thickness * MATERIALS[plate.material]["density"]

    layout_beams = []
    for beam, (a, b), section_name, material_name in zip(beams, ends, beam_sections, beam_materials):
        section = dict(SECTIONS[section_name]["props"])
        chain = [node(a + t * (b - a)) for t in _stations(a, b, touch_array)]
        if len(set(chain)) != len(chain):
            raise PieceError("beam: connections coincide")
        elements = []
        for n1, n2 in zip(chain[:-1], chain[1:]):
            eid = next_element()
            element = BeamElement(eid, [n1, n2], material_name, section)
            model.add_element(eid, element)
            elements.append(element)
        mass += section["area"] * float(np.linalg.norm(b - a)) * MATERIALS[material_name]["density"]
        layout_beams.append(
            {
                "id": beam.get("id"),
                "section": section_name,
                "material": material_name,
                "nodes": chain,
                "elements": elements,
                "frame": beam_frame(a, b),
            }
        )

    # Anything that touches a plate must do so at one of its grid points.
    for plate in plates:
        own = set(plate.nodes)
        for other in plates:
            if other is not plate:
                for n in other.nodes:
                    if n not in own and plate.contains(coords[n - 1]):
                        raise PieceError("Two plates meet between grid points; line their corners up.")
        for beam in layout_beams:
            for n in beam["nodes"]:
                if n not in own and plate.contains(coords[n - 1]):
                    raise PieceError("A beam meets a plate between the plate's grid points.")

    layout_supports = []
    seen_supports: set[int] = set()
    for index, (s, p) in enumerate(zip(supports, support_points)):
        found = nodes.find(p)
        if found is None:
            raise PieceError("support: not on the structure")
        if found in seen_supports:
            raise PieceError("support: two supports share a point")
        seen_supports.add(found)
        name = f"support{index}"
        if s.get("kind", "fixed") == "fixed":
            model.add_boundary_condition(FixedSupport(name, [found]))
        else:
            model.add_boundary_condition(
                BoundaryCondition(name, [found], {"ux": 0.0, "uy": 0.0, "uz": 0.0})
            )
        layout_supports.append({"id": s.get("id"), "node": found})

    nodal: dict[int, np.ndarray] = {}
    for p, f in zip(load_points, load_forces):
        found = nodes.find(p)
        if found is None:
            raise PieceError("load: not on the structure")
        nodal[found] = nodal.get(found, np.zeros(3)) + f
    for plate in plates:
        if plate.q > 0.0:
            row = plate.nx + 1
            for index, area in enumerate(plate.areas):
                j, i = divmod(index, plate.nx)
                for k in (j * row + i, j * row + i + 1, (j + 1) * row + i + 1, (j + 1) * row + i):
                    n = plate.nodes[k]
                    nodal[n] = nodal.get(n, np.zeros(3)) + np.array([0.0, 0.0, -plate.q * area / 4.0])
    load_case = LoadCase("game")
    for n in sorted(nodal):
        f = nodal[n]
        load_case.add_nodal_load(n, [float(f[0]), float(f[1]), float(f[2]), 0.0, 0.0, 0.0])
    gravity = pieces.get("gravity", True)
    if not isinstance(gravity, bool):
        raise PieceError("gravity: must be true or false")
    if gravity:
        load_case.set_gravity(0.0, 0.0, -9.81)

    layout = {
        "beams": layout_beams,
        "plates": plates,
        "supports": layout_supports,
        "coords": coords,
        "mass": mass,
        "gravity": gravity,
    }
    return model, load_case, layout


def _refusal(status: str, message: str) -> dict[str, Any]:
    return {"status": status, "message": message}


def solve(pieces: dict[str, Any]) -> dict[str, Any]:
    """Solve the pieces. Never returns numbers for a failed or unstable solve."""
    if not isinstance(pieces, dict):
        return _refusal("invalid", "pieces: must be an object")
    if not (pieces.get("beams") or pieces.get("plates")):
        return _refusal("empty", "Place a beam or a plate to start.")
    try:
        model, load_case, layout = build(pieces)
    except PieceError as exc:
        return _refusal("invalid", str(exc))

    from anyfesolver import solve_linear
    from anyfesolver.assembly import compute_stresses

    with _SOLVE_LOCK:
        try:
            u, info = solve_linear(model, load_case)
            convergence = info.get("convergence_info") or {}
            nullspace = info.get("nullspace_info") or {}
            if convergence.get("status") != "converged":
                if convergence.get("status") == "incompatible_free_free_load":
                    return _refusal("unstable", "Unstable: the structure is not held by supports.")
                reason = convergence.get("error") or convergence.get("status") or "unknown"
                return _refusal("unstable", f"Unstable: {reason}")
            if int(nullspace.get("rank", 0)) != 0:
                return _refusal("unstable", "Unstable: part of the structure is not supported.")
            u = np.asarray(u, dtype=float)
            if not np.all(np.isfinite(u)):
                return _refusal("unstable", "Unstable: non-finite displacements.")
            shell_ids = [eid for plate in layout["plates"] for eid in plate.elements]
            stresses = compute_stresses(model, u, element_ids=shell_ids) if shell_ids else {}
            reactions = _reactions(model, u, load_case, info, layout)
            beam_stress = [_beam_stresses(model, u, beam, layout) for beam in layout["beams"]]
        except Exception as exc:  # solver refusal: report, never guess
            return _refusal("unstable", f"Solver refused: {exc}")

    dofs = model.mesh.dof_manager
    coords = layout["coords"]
    max_disp = 0.0
    max_util = 0.0

    def nodes_out(nodes: list[int]) -> tuple[list, list]:
        nonlocal max_disp
        points = [coords[n - 1].tolist() for n in nodes]
        disp = [u[dofs.get_node_dofs(n)][:3].tolist() for n in nodes]
        max_disp = max(max_disp, max(float(np.linalg.norm(d)) for d in disp))
        return points, disp

    def util_out(values: list[float], fy: float) -> list[float] | None:
        nonlocal max_util
        values = [value / fy for value in values]
        if not all(math.isfinite(value) for value in values):
            return None
        max_util = max(max_util, max(values))
        return values

    out_beams = []
    for beam, stress in zip(layout["beams"], beam_stress):
        points, disp = nodes_out(beam["nodes"])
        util = util_out(stress, MATERIALS[beam["material"]]["fy"])
        if util is None:
            return _refusal("unstable", "Unstable: non-finite stresses.")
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
    out_plates = []
    for plate in layout["plates"]:
        points, disp = nodes_out(plate.nodes)
        shell = [
            float(np.max(np.abs(np.asarray(stresses[eid]["von_mises"], dtype=float))))
            for eid in plate.elements
        ]
        util = util_out(shell, MATERIALS[plate.material]["fy"])
        if util is None:
            return _refusal("unstable", "Unstable: non-finite stresses.")
        out_plates.append(
            {
                "id": plate.piece.get("id"),
                "material": plate.material,
                "thickness": plate.thickness,
                "nx": plate.nx,
                "ny": plate.ny,
                "points": points,
                "disp": disp,
                "util": util,
            }
        )
    out_supports = []
    for support in layout["supports"]:
        r = np.asarray(reactions.get(support["node"], np.zeros(6)), dtype=float)
        if not np.all(np.isfinite(r)):
            return _refusal("unstable", "Unstable: non-finite reactions.")
        out_supports.append({"id": support["id"], "force": r[:3].tolist(), "moment": r[3:6].tolist()})
    return {
        "status": "ok",
        "message": "",
        "beams": out_beams,
        "plates": out_plates,
        "supports": out_supports,
        "max_displacement": max_disp,
        "max_utilisation": max_util,
        "mass": layout["mass"],
        "dofs": int(u.size),
        "solve_seconds": float((info.get("phase_timings_seconds") or {}).get("total", 0.0)),
    }


def _reactions(model: Any, u: np.ndarray, load_case: Any, info: dict, layout: dict) -> dict[int, np.ndarray]:
    """Support reactions K u - F at the supported nodes.

    Uses the load vector the solve assembled. If the solver does not hand it
    over, its own (much slower) reaction routine is used instead.
    """
    from anyfesolver.assembly import assemble_system, compute_reactions

    load = info.get("_assembled_load_vector")
    if not isinstance(load, np.ndarray) or load.shape != u.shape:
        return compute_reactions(model, u, load_case)
    stiffness = assemble_system(model)[0]
    residual = stiffness @ u - load
    dofs = model.mesh.dof_manager
    return {s["node"]: residual[dofs.get_node_dofs(s["node"])] for s in layout["supports"]}


def _beam_stresses(model: Any, u: np.ndarray, beam: dict[str, Any], layout: dict[str, Any]) -> list[float]:
    """Upper-bound von Mises stress of every element of one beam."""
    section = SECTIONS[beam["section"]]
    material = MATERIALS[beam["material"]]
    solver_material = model.get_material(beam["material"])
    ex, ey, ez = beam["frame"]
    coords = layout["coords"]
    # Own weight acts between the nodes: bound what it adds inside an element.
    weight = material["density"] * GRAVITY * section["props"]["area"] if layout["gravity"] else 0.0
    weight *= math.hypot(ex[0], ex[1])  # only the part across the beam bends it
    values = []
    for element, n1, n2 in zip(beam["elements"], beam["nodes"][:-1], beam["nodes"][1:]):
        ends = np.array([coords[n1 - 1], coords[n2 - 1]])
        length = float(np.linalg.norm(ends[1] - ends[0]))
        cuts = np.asarray(
            element.recover_linear_section_forces(model.mesh, u, solver_material, ends), dtype=float
        )
        worst = 0.0
        for cut in cuts:
            force, moment = cut[:3], cut[3:6]
            local = np.array(
                [force @ ex, force @ ey, force @ ez, moment @ ex, moment @ ey, moment @ ez]
            )
            local[4] = abs(local[4]) + weight * length * length / 8.0
            local[2] = abs(local[2]) + weight * length / 2.0
            worst = max(worst, beam_stress_bound(section["shape"], section, section["props"], local))
        values.append(worst)
    return values


def warm_up() -> None:
    """Solve a small plate once so compiled kernels are ready before play."""
    solve(
        {
            "plates": [{"corners": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]}],
            "supports": [{"p": [0, 0, 0]}, {"p": [1, 0, 0]}, {"p": [1, 1, 0]}],
            "gravity": True,
        }
    )
