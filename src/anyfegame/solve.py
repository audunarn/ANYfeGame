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
in N per m2 of plate acting straight down.

Connections. Two points within POINT_TOL are one node. Beams are joined
wherever they touch or cross. Everything else that touches must meet at
nodes, or the pieces are refused, so nothing is solved as connected when it
is not and nothing as separate when it looks joined. One rule covers every
near miss: pieces closer than NEAR_TOL that are not joined are refused.

* beams that run on top of each other are refused;
* a beam or a plate edge that enters, leaves or crosses a plate must do so at
  one of that plate's grid points;
* plates in one plane must not overlap.

Utilisation is an engineering check, not a certified peak stress:

* beams: elastic member check from the section forces at both ends of every
  element. The largest normal stress in the section is combined (von Mises)
  with the largest shear stress, wherever in the section each occurs. Own
  weight between the nodes is allowed for. Stress peaks at section corners
  and where loads are introduced are not modelled.
* plates: the solver's surface von Mises stress at its sampling points,
  extrapolated to the element edge using the neighbouring elements. It is a
  mesh estimate on a grid of at most 0.5 m.

Own weight is applied at the nodes, so reactions and deflections carry the
discretisation of that: forces are exact, moments within a 0.5 m element are
not resolved.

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
NEAR_TOL = 1.0e-5  # m, points closer than this must be the same node
MAX_ELEMENTS = 20000
MAX_PIECES = 2000
MAX_COORDINATE = 1.0e4  # m
MAX_FORCE = 1.0e12  # N
MIN_EDGE = 0.1  # m, shortest plate edge
THICKNESS_RANGE = (0.002, 1.0)  # m
MIN_ELEMENT = 1.0e-3  # m, closest two separate connections on one beam
GRAVITY = 9.81

_SOLVE_LOCK = threading.Lock()


class PieceError(ValueError):
    """The pieces cannot be turned into a model."""


class _Empty(PieceError):
    """There is nothing to solve yet."""


# ---------- input ----------

def _number(value: Any, what: str, limit: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PieceError(f"{what}: not a number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise PieceError(f"{what}: too large") from exc
    if not math.isfinite(number):
        raise PieceError(f"{what}: not finite")
    if limit is not None and abs(number) > limit:
        raise PieceError(f"{what}: too large")
    return number


def _vector(value: Any, what: str, limit: float) -> np.ndarray:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise PieceError(f"{what}: needs three numbers")
    return np.array([_number(c, what, limit) for c in value], dtype=float)


def _point(value: Any, what: str) -> np.ndarray:
    return _vector(value, what, MAX_COORDINATE)


def _list(pieces: dict[str, Any], name: str) -> list[dict[str, Any]]:
    items = pieces.get(name)
    if items is None:
        return []
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise PieceError(f"{name}: must be a list of pieces")
    if len(items) > MAX_PIECES:
        raise PieceError(f"{name}: too many pieces")
    return items


def _identifier(piece: dict[str, Any]) -> int | str | None:
    """The piece id, echoed in the answer only if it is a plain integer or short text."""
    value = piece.get("id")
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) < 2**53:
        return value
    if isinstance(value, str) and len(value) <= 64 and value.isprintable():
        return value
    return None


def _choice(piece: dict[str, Any], field: str, default: str, table: dict, what: str) -> str:
    value = piece.get(field, default)
    if not isinstance(value, str) or value not in table:
        raise PieceError(f"{what}: unknown {field} {value!r}")
    return value


def _count(length: float) -> int:
    # A span a rounding error over a whole number of pitches is not split further.
    return max(1, math.ceil((length - NEAR_TOL) / MAX_SEGMENT))


# ---------- nodes ----------

class _Nodes:
    """Nodes merged by true distance.

    Points within POINT_TOL are one node. Points closer than NEAR_TOL that are
    not within POINT_TOL of each other are refused, which makes the merging
    independent of the order the pieces come in.
    """

    def __init__(self, model: Any):
        self.model = model
        self.coords: list[np.ndarray] = []
        self.cells: dict[tuple[int, int, int], list[tuple[np.ndarray, int]]] = {}

    @staticmethod
    def _cell(p: np.ndarray) -> tuple[int, int, int]:
        return tuple(int(math.floor(float(c) / NEAR_TOL)) for c in p)  # type: ignore[return-value]

    def _near(self, p: np.ndarray) -> tuple[int | None, bool, bool]:
        """(node within POINT_TOL, a point is nearer than NEAR_TOL but not merged, p already stored)."""
        cx, cy, cz = self._cell(p)
        node, clash, stored = None, False, False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for q, n in self.cells.get((cx + dx, cy + dy, cz + dz), ()):
                        distance = float(np.linalg.norm(q - p))
                        if distance <= POINT_TOL:
                            if node is not None and node != n:
                                clash = True
                            node = n
                            stored = stored or distance == 0.0
                        elif distance < NEAR_TOL:
                            clash = True
        return node, clash, stored

    def find(self, p: np.ndarray) -> int | None:
        node, clash, _ = self._near(p)
        return None if clash else node

    def get(self, p: np.ndarray) -> int:
        node, clash, stored = self._near(p)
        if clash:
            raise PieceError("Two points are less than 0.01 mm apart without meeting.")
        if node is None:
            node = len(self.coords) + 1
            self.coords.append(p)
            self.model.add_node(node, float(p[0]), float(p[1]), float(p[2]))
        if not stored:
            self.cells.setdefault(self._cell(p), []).append((p, node))
        return node


# ---------- beams ----------

def beam_frame(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Section axes of a beam: x along it, y horizontal, z towards up.

    A vertical beam has y along global x. The browser draws square sections
    with the same axes.
    """
    ex = (b - a) / float(np.linalg.norm(b - a))
    ey = np.cross(np.array([0.0, 0.0, 1.0]), ex)
    size = float(np.linalg.norm(ey))
    if size > 1.0e-6:
        ey = ey / size
    else:
        ey = np.array([1.0, 0.0, 0.0]) - ex[0] * ex
        ey = ey / float(np.linalg.norm(ey))
    return ex, ey, np.cross(ex, ey)


def beam_stress(shape: str, section: dict, nu: float, forces: np.ndarray) -> float:
    """Elastic member check of a hollow section: combined von Mises stress.

    ``forces`` is (N, Vy, Vz, T, My, Mz) in the section axes. Largest normal
    stress and largest shear stress are combined wherever each occurs.
    """
    n, vy, vz, torque, my, mz = (abs(float(x)) for x in forces)
    props = section["props"]
    width, wall = section["width"], section["wall"]
    inner = width - 2.0 * wall
    inertia = props["Iy"]
    if shape == "shs":
        sigma = n / props["area"] + (my + mz) * (width / 2.0) / inertia
        first_moment = (width**3 - inner**3) / 8.0
        tau = (vy + vz) * first_moment / (inertia * 2.0 * wall)
        # Torsion modulus of a hollow section as in EN 10210-2: I_t / (t + 2 A_h / h).
        enclosed = (width - wall) ** 2
        perimeter = 4.0 * (width - wall)
        constant = 4.0 * enclosed**2 * wall / perimeter + perimeter * wall**3 / 3.0
        tau += torque * (wall + 2.0 * enclosed / perimeter) / constant
    else:
        sigma = n / props["area"] + math.hypot(my, mz) * (width / 2.0) / inertia
        # Elasticity solution for a hollow circle: largest shear at the inner wall on the neutral axis.
        outer, bore = width / 2.0, inner / 2.0
        factor = (3.0 + 2.0 * nu) / (8.0 * (1.0 + nu))
        tau = math.hypot(vy, vz) * factor / inertia * (
            2.0 * outer**2 + bore**2 * (1.0 - (1.0 - 2.0 * nu) / (3.0 + 2.0 * nu))
        )
        tau += torque * outer / props["J"]
    return math.sqrt(sigma * sigma + 3.0 * tau * tau)


def _beam_contacts(ends: list[tuple[np.ndarray, np.ndarray]]) -> list[np.ndarray]:
    """Points where two beams cross, so that they are joined there.

    Raises PieceError if two beams run on top of each other.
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
        length = math.sqrt(dd)
        unit = d[i] / length
        ee = np.einsum("ij,ij->i", d2, d2)
        de = d2 @ d[i]

        # Stretch of each other beam that lies within POINT_TOL of this one.
        along_r, along_d = r @ unit, d2 @ unit
        c = r - along_r[:, None] * unit
        e = d2 - along_d[:, None] * unit
        qa = np.einsum("ij,ij->i", e, e)
        qb = 2.0 * np.einsum("ij,ij->i", c, e)
        flat = qa < 1.0e-30
        root_a = np.where(flat, 1.0, 2.0 * qa)
        moving = np.abs(along_d) > 1.0e-30
        s0 = np.where(moving, -along_r / np.where(moving, along_d, 1.0), 0.0)
        s1 = np.where(moving, (length - along_r) / np.where(moving, along_d, 1.0), 0.0)
        beside = moving | ((along_r >= 0.0) & (along_r <= length))
        # On the line for more than 1 mm, or merely near it for more than 20 mm.
        for radius, longest in ((POINT_TOL, MIN_ELEMENT), (NEAR_TOL, 20.0 * MIN_ELEMENT)):
            qc = np.einsum("ij,ij->i", c, c) - radius**2
            disc = qb * qb - 4.0 * qa * qc
            inside = np.where(flat, qc < 0.0, disc > 0.0) & beside
            root = np.sqrt(np.maximum(disc, 0.0))
            lo = np.where(flat, 0.0, np.maximum(0.0, (-qb - root) / root_a))
            hi = np.where(flat, 1.0, np.minimum(1.0, (-qb + root) / root_a))
            # ... and beside this beam's own length: 0 <= along_r + s * along_d <= length.
            lo = np.where(moving, np.maximum(lo, np.minimum(s0, s1)), lo)
            hi = np.where(moving, np.minimum(hi, np.maximum(s0, s1)), hi)
            if np.any(inside & ((hi - lo) * np.sqrt(ee) > longest)):
                raise PieceError("Two beams lie on top of each other.")

        denom = dd * ee - de * de
        skew = denom > 1.0e-12 * dd * ee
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
        within = skew & (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0)
        if np.any(within & (gap >= POINT_TOL) & (gap < NEAR_TOL)):
            raise PieceError("Two beams pass less than 0.01 mm apart without meeting.")
        found.extend(p[within & (gap < POINT_TOL)])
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
        if np.any((off >= POINT_TOL) & (off < NEAR_TOL) & (t >= -same) & (t <= 1.0 + same)):
            raise PieceError("A point is less than 0.01 mm from a beam without meeting it.")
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


# ---------- plates ----------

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
        self.q = _number(piece.get("q", 0.0), "plate load", MAX_FORCE)
        if self.q < 0.0:
            raise PieceError("plate: load must not be negative")
        # At least two elements each way, so a stress gradient can be seen.
        self.nx = max(2, _count(max(lengths[0], lengths[2])))
        self.ny = max(2, _count(max(lengths[1], lengths[3])))
        if self.nx * self.ny > MAX_ELEMENTS:
            raise PieceError("plate: too large")
        self.lo = np.min(c, axis=0) - NEAR_TOL
        self.hi = np.max(c, axis=0) + NEAR_TOL
        self.points: list[np.ndarray] = []
        self.nodes: list[int] = []
        self.elements: list[int] = []

    def mesh(self) -> None:
        """Make the grid points (only after the size of the whole model is checked)."""
        c = self.corners
        u = np.linspace(0.0, 1.0, self.nx + 1)[None, :, None]
        v = np.linspace(0.0, 1.0, self.ny + 1)[:, None, None]
        grid = (1 - u) * (1 - v) * c[0] + u * (1 - v) * c[1] + u * v * c[2] + (1 - u) * v * c[3]
        self.points = [p for p in grid.reshape(-1, 3)]

    def quad(self, index: int) -> list[int]:
        j, i = divmod(index, self.nx)
        row = self.nx + 1
        return [j * row + i, j * row + i + 1, (j + 1) * row + i + 1, (j + 1) * row + i]

    def grid_edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Both ends of every element edge."""
        row = self.nx + 1
        pairs = [(j * row + i, j * row + i + 1) for j in range(self.ny + 1) for i in range(self.nx)]
        pairs += [(j * row + i, (j + 1) * row + i) for j in range(self.ny) for i in range(self.nx + 1)]
        points = np.array(self.points)
        index = np.array(pairs)
        return points[index[:, 0]], points[index[:, 1]]

    def contains(self, p: np.ndarray) -> bool:
        """True if p is on the plate or closer to it than NEAR_TOL."""
        if abs(float(np.dot(p - self.corners[0], self.normal))) > NEAR_TOL:
            return False
        for k in range(4):
            side = float(np.dot(np.cross(self.edges[k], p - self.corners[k]), self.normal))
            if side < -NEAR_TOL * self.lengths[k]:
                return False
        return True

    def clip(self, p0: np.ndarray, p1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Part of each segment p0-p1 that lies in the plate or within NEAR_TOL of it.

        Returns (first parameter, last parameter, any) per segment. Where the
        segment really lies in the plate the parameters are those of the plate
        itself, so that they fall on its edges and grid points.
        """
        lo, hi, hit = self._clip(p0, p1, NEAR_TOL)
        exact_lo, exact_hi, exact = self._clip(p0, p1, 1.0e-9)
        return np.where(exact, exact_lo, lo), np.where(exact, exact_hi, hi), hit

    def _clip(self, p0: np.ndarray, p1: np.ndarray, pad: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = p1 - p0
        lo = np.zeros(len(p0))
        hi = np.ones(len(p0))
        ok = np.ones(len(p0), dtype=bool)

        def keep(base: np.ndarray, slope: np.ndarray) -> None:
            # base + slope * t >= 0
            nonlocal lo, hi, ok
            rising = slope > 1.0e-15
            falling = slope < -1.0e-15
            cut = -base / np.where(rising | falling, slope, 1.0)
            lo = np.where(rising, np.maximum(lo, cut), lo)
            hi = np.where(falling, np.minimum(hi, cut), hi)
            ok &= rising | falling | (base >= 0.0)

        height0 = (p0 - self.corners[0]) @ self.normal
        slope = d @ self.normal
        keep(height0 + pad, slope)
        keep(pad - height0, -slope)
        for k in range(4):
            inward = np.cross(self.normal, self.edges[k]) / self.lengths[k]
            keep((p0 - self.corners[k]) @ inward + pad, d @ inward)
        return lo, hi, ok & (lo <= hi)

    def overlaps(self, other: "_Plate") -> bool:
        """True if the two plates lie in one plane and share some area."""
        if float(np.linalg.norm(np.cross(self.normal, other.normal))) > 1.0e-9:
            return False
        if any(abs(float(np.dot(c - self.corners[0], self.normal))) > NEAR_TOL for c in other.corners):
            return False
        mine, theirs = np.array(self.corners), np.array(other.corners)
        for plate in (self, other):
            for k in range(4):
                axis = np.cross(plate.normal, plate.edges[k]) / plate.lengths[k]
                m, t = mine @ axis, theirs @ axis
                if min(m.max(), t.max()) - max(m.min(), t.min()) <= POINT_TOL:
                    return False
        return True


def _contact(lo: float, hi: float, span: np.ndarray) -> list[float]:
    """Where a segment meets a plate: one point for a crossing, both ends of a shared stretch."""
    if (hi - lo) * float(np.linalg.norm(span)) < NEAR_TOL:
        return [0.5 * (lo + hi)]
    return [float(lo), float(hi)]


def _shape_weights(points: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """Integral of each corner shape function over a flat four-sided element, and its area."""
    weights = np.zeros(4)
    g = 1.0 / math.sqrt(3.0)
    for xi in (-g, g):
        for eta in (-g, g):
            shape = 0.25 * np.array(
                [(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)]
            )
            d_xi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
            d_eta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
            tangent_xi = sum(w * p for w, p in zip(d_xi, points))
            tangent_eta = sum(w * p for w, p in zip(d_eta, points))
            weights += shape * float(np.linalg.norm(np.cross(tangent_xi, tangent_eta)))
    return weights, float(weights.sum())


# ---------- model ----------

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
    gravity = pieces.get("gravity", True)
    if not isinstance(gravity, bool):
        raise PieceError("gravity: must be true or false")
    if not beams and not plate_pieces:
        raise _Empty("Place a beam or a plate to start.")

    ends: list[tuple[np.ndarray, np.ndarray]] = []
    beam_sections: list[str] = []
    beam_materials: list[str] = []
    for beam in beams:
        a = _point(beam.get("a"), "beam start")
        b = _point(beam.get("b"), "beam end")
        if float(np.linalg.norm(b - a)) < 2.0 * MIN_ELEMENT:
            raise PieceError("beam: too short")
        beam_sections.append(_choice(beam, "section", DEFAULT_SECTION, SECTIONS, "beam"))
        beam_materials.append(_choice(beam, "material", DEFAULT_MATERIAL, MATERIALS, "beam"))
        ends.append((a, b))
    plates = [_Plate(p) for p in plate_pieces]
    size = sum(plate.nx * plate.ny for plate in plates)
    size += sum(_count(float(np.linalg.norm(b - a))) for a, b in ends)
    if size > MAX_ELEMENTS:
        raise PieceError("structure is too large")
    for plate in plates:
        plate.mesh()
    support_points = [_point(s.get("p"), "support") for s in supports]
    load_points = [_point(l.get("p"), "load") for l in loads]
    load_forces = [_vector(l.get("f"), "load force", MAX_FORCE) for l in loads]
    for s in supports:
        if s.get("kind", "fixed") not in ("fixed", "pinned"):
            raise PieceError(f"support: unknown kind {s.get('kind')!r}")

    for index, plate in enumerate(plates):
        for other in plates[index + 1:]:
            if np.all(plate.lo <= other.hi) and np.all(other.lo <= plate.hi) and plate.overlaps(other):
                raise PieceError("Two plates lie on top of each other.")

    touch = [p for pair in ends for p in pair] + support_points + load_points
    touch += [p for plate in plates for p in plate.points]
    touch += _beam_contacts(ends)
    if ends and plates:
        starts = np.array([e[0] for e in ends])
        stops = np.array([e[1] for e in ends])
        for plate in plates:
            lo, hi, hit = plate.clip(starts, stops)
            for k in np.nonzero(hit)[0]:
                span = stops[k] - starts[k]
                touch.extend(starts[k] + t * span for t in _contact(lo[k], hi[k], span))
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
    nodal: dict[int, np.ndarray] = {}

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
        for index in range(plate.nx * plate.ny):
            quad = plate.quad(index)
            eid = next_element()
            model.add_element(
                eid,
                create_shell_element(
                    eid, [plate.nodes[k] for k in quad], plate.material, thickness=plate.thickness
                ),
            )
            plate.elements.append(eid)
            weights, area = _shape_weights([plate.points[k] for k in quad])
            mass += area * plate.thickness * MATERIALS[plate.material]["density"]
            if plate.q > 0.0:
                for k, weight in zip(quad, weights):
                    n = plate.nodes[k]
                    nodal[n] = nodal.get(n, np.zeros(3)) + np.array([0.0, 0.0, -plate.q * weight])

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
                "id": _identifier(beam),
                "section": section_name,
                "material": material_name,
                "nodes": chain,
                "elements": elements,
                "frame": beam_frame(a, b),
            }
        )

    # Anything that touches a plate must do so at one of its grid points.
    beam_nodes = np.array(sorted({n for beam in layout_beams for n in beam["nodes"]}), dtype=int)
    beam_points = np.array([coords[n - 1] for n in beam_nodes])
    for plate in plates:
        own = set(plate.nodes)
        if len(beam_nodes):
            near = np.all((beam_points >= plate.lo) & (beam_points <= plate.hi), axis=1)
            for n in beam_nodes[near]:
                if int(n) not in own and plate.contains(coords[int(n) - 1]):
                    raise PieceError("A beam meets a plate between the plate's grid points.")
        for other in plates:
            if other is plate or not (np.all(plate.lo <= other.hi) and np.all(other.lo <= plate.hi)):
                continue
            for n in other.nodes:
                if n not in own and plate.contains(coords[n - 1]):
                    raise PieceError("Two plates meet between grid points; line their corners up.")
            starts, stops = other.grid_edges()
            lo, hi, hit = plate.clip(starts, stops)
            for k in np.nonzero(hit)[0]:
                span = stops[k] - starts[k]
                reach = POINT_TOL / float(np.linalg.norm(span))
                for t in _contact(lo[k], hi[k], span):
                    at_end = t <= reach or t >= 1.0 - reach
                    if not at_end or nodes.find(starts[k] + t * span) not in own:
                        raise PieceError("Two plates meet between grid points; line their corners up.")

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
        layout_supports.append({"id": _identifier(s), "node": found})

    for p, f in zip(load_points, load_forces):
        found = nodes.find(p)
        if found is None:
            raise PieceError("load: not on the structure")
        nodal[found] = nodal.get(found, np.zeros(3)) + f
    load_case = LoadCase("game")
    for n in sorted(nodal):
        f = nodal[n]
        load_case.add_nodal_load(n, [float(f[0]), float(f[1]), float(f[2]), 0.0, 0.0, 0.0])
    if gravity:
        load_case.set_gravity(0.0, 0.0, -GRAVITY)

    layout = {
        "beams": layout_beams,
        "plates": plates,
        "supports": layout_supports,
        "coords": coords,
        "mass": mass,
        "gravity": gravity,
    }
    return model, load_case, layout


# ---------- solve ----------

def _refusal(status: str, message: str) -> dict[str, Any]:
    return {"status": status, "message": message}


def solve(pieces: dict[str, Any]) -> dict[str, Any]:
    """Solve the pieces. Never returns numbers for a failed or unstable solve."""
    try:
        model, load_case, layout = build(pieces)
    except _Empty as exc:
        return _refusal("empty", str(exc))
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
            beam_values = [_beam_stresses(model, u, beam, layout) for beam in layout["beams"]]
            plate_values = [_plate_stresses(plate, stresses) for plate in layout["plates"]]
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
    for beam, stress in zip(layout["beams"], beam_values):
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
    for plate, stress in zip(layout["plates"], plate_values):
        points, disp = nodes_out(plate.nodes)
        util = util_out(stress, MATERIALS[plate.material]["fy"])
        if util is None:
            return _refusal("unstable", "Unstable: non-finite stresses.")
        out_plates.append(
            {
                "id": _identifier(plate.piece),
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
    """Member-check von Mises stress of every element of one beam."""
    section = SECTIONS[beam["section"]]
    material = MATERIALS[beam["material"]]
    solver_material = model.get_material(beam["material"])
    ex, ey, ez = beam["frame"]
    coords = layout["coords"]
    # Own weight sits at the nodes: allow for what it adds inside an element.
    weight = material["density"] * GRAVITY * section["props"]["area"] if layout["gravity"] else 0.0
    across = weight * math.hypot(ex[0], ex[1])
    along = weight * abs(float(ex[2]))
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
            local = np.abs(
                [force @ ex, force @ ey, force @ ez, moment @ ex, moment @ ey, moment @ ez]
            )
            local[0] += along * length / 2.0
            local[2] += across * length / 2.0
            local[4] += across * length * length / 8.0
            worst = max(worst, beam_stress(section["shape"], section, material["nu"], local))
        values.append(worst)
    return values


def _plate_stresses(plate: _Plate, stresses: dict[int, Any]) -> list[float]:
    """Von Mises stress of every element of one plate, extrapolated to its edges.

    The solver gives the stress at sampling points inside each element. Where
    a neighbour is less stressed, half the difference is added: the stress
    carried on to the element's far edge.
    """
    sampled = np.array(
        [
            float(np.max(np.abs(np.asarray(stresses[eid]["von_mises"], dtype=float))))
            for eid in plate.elements
        ]
    ).reshape(plate.ny, plate.nx)
    rise = np.zeros_like(sampled)
    rise[:, 1:] = np.maximum(rise[:, 1:], sampled[:, 1:] - sampled[:, :-1])
    rise[:, :-1] = np.maximum(rise[:, :-1], sampled[:, :-1] - sampled[:, 1:])
    rise[1:, :] = np.maximum(rise[1:, :], sampled[1:, :] - sampled[:-1, :])
    rise[:-1, :] = np.maximum(rise[:-1, :], sampled[:-1, :] - sampled[1:, :])
    return (sampled + 0.5 * rise).reshape(-1).tolist()


def warm_up() -> None:
    """Solve a small plate once so compiled kernels are ready before play."""
    solve(
        {
            "plates": [{"corners": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]}],
            "supports": [{"p": [0, 0, 0]}, {"p": [1, 0, 0]}, {"p": [1, 1, 0]}],
            "gravity": True,
        }
    )
