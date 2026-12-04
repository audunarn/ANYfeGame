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

Everything is built on a lattice: every coordinate is a multiple of 0.25 m,
and plates are rectangles along the axes with corners on the 0.5 m grid.
Connections are decided with exact whole-number arithmetic, without
tolerances: what shares a point is joined, nothing else is.

* Beams are joined where they cross or touch.
* Beams that run on top of each other, and plates that overlap, are refused.
* Plates that meet always share nodes (one common grid).
* A beam may meet a plate only at the plate's grid points: where it ends on
  it, passes through it, or crosses its grid lines. Otherwise it is refused.
* Two connections on one beam closer than 1 mm are refused: exact, but too
  short an element to solve reliably.
* Every separate part needs a support, and there can be at most MAX_PARTS.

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

Before that answer, ``solve`` can hand a ``"shape"`` message to ``on_shape``:
geometry, displacements, largest displacement and mass, once the convergence,
nullspace and finite-displacement checks have passed. The stress and reaction
checks still come after it and can refuse.
"""

from __future__ import annotations

import math
import threading
from fractions import Fraction
from typing import Any, Callable

import numpy as np

from .cache import StructureCache
from .sections import DEFAULT_MATERIAL, DEFAULT_SECTION, MATERIALS, SECTIONS

LATTICE = 0.25  # m, every coordinate is a multiple of this
PLATE_STEP = 2  # plate grid pitch in lattice steps (0.5 m)
MIN_PLATE_CELLS = 2  # at least this many plate elements along each side
MAX_SEGMENT = 0.5  # m, longest beam element away from plates
MAX_COORDINATE = 100.0  # m
MIN_ELEMENT = 1.0e-3  # m, closest two separate connections on one beam
MAX_ELEMENTS = 20000
MAX_PIECES = 2000
MAX_PARTS = 50  # separate parts; the solver's memory grows with their number
MAX_PAIRS = 200000  # piece pairs examined for a connection
MAX_FORCE = 1.0e12  # N
THICKNESS_RANGE = (0.002, 1.0)  # m
GRAVITY = 9.81

_SOLVE_LOCK = threading.Lock()
_CACHE = StructureCache()  # only touched while holding _SOLVE_LOCK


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


def _point(value: Any, what: str) -> tuple[int, int, int]:
    """A lattice point, returned as whole numbers of lattice steps."""
    xyz = _vector(value, what, MAX_COORDINATE)
    steps = [float(c) / LATTICE for c in xyz]
    if not all(c.is_integer() for c in steps):
        raise PieceError(f"{what}: not on the 0.25 m grid")
    return (int(steps[0]), int(steps[1]), int(steps[2]))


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


# ---------- exact grid geometry ----------
#
# All geometry is done on whole numbers: a coordinate is a number of lattice
# steps (LATTICE m). Intersections are exact fractions. There are no tolerances.

Point = tuple  # (x, y, z) in lattice steps, int or Fraction


def _sub(a: Point, b: Point) -> Point:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: Point, b: Point):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Point, b: Point) -> Point:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _along(a: Point, d: Point, t) -> Point:
    return tuple(a[k] + t * d[k] for k in range(3))


def _parameter(p: Point, a: Point, d: Point) -> Fraction | None:
    """Where p lies on the segment a .. a+d (0 to 1), or None if it does not."""
    r = _sub(p, a)
    if _cross(r, d) != (0, 0, 0):
        return None
    along, length = _dot(r, d), _dot(d, d)
    return Fraction(along, length) if 0 <= along <= length else None


def _meet(a1: Point, d1: Point, a2: Point, d2: Point) -> tuple[Fraction, Fraction] | None:
    """Parameters where two beams cross. Raises if they run along each other."""
    r = _sub(a2, a1)
    n = _cross(d1, d2)
    if n == (0, 0, 0):
        if _cross(r, d1) == (0, 0, 0):
            length = _dot(d1, d1)
            s0, s1 = _dot(r, d1), _dot(r, d1) + _dot(d2, d1)
            if min(max(s0, s1), length) > max(min(s0, s1), 0):
                raise PieceError("Two beams lie on top of each other.")
        return None  # end to end is handled by the end points
    if _dot(r, n) != 0:
        return None
    nn = _dot(n, n)
    s = Fraction(_dot(_cross(r, d2), n), nn)
    t = Fraction(_dot(_cross(r, d1), n), nn)
    return (s, t) if 0 <= s <= 1 and 0 <= t <= 1 else None


def _is_grid_point(p: Point) -> bool:
    """A point of the plate grid: every coordinate a whole number of plate pitches."""
    return all(c % PLATE_STEP == 0 for c in p)


# ---------- plates ----------

class _Plate:
    """A rectangle in a coordinate plane, meshed on the common 0.5 m grid."""

    def __init__(self, piece: dict[str, Any]):
        corners = piece.get("corners")
        if not isinstance(corners, (list, tuple)) or len(corners) != 4:
            raise PieceError("plate: needs four corners")
        c = [_point(p, "plate corner") for p in corners]
        if not all(_is_grid_point(p) for p in c):
            raise PieceError("plate: corners must be on the 0.5 m grid")
        for k in range(4):
            if sum(c[k][i] != c[(k + 1) % 4][i] for i in range(3)) != 1:
                raise PieceError("plate: must be a rectangle along the grid axes")
        lo = tuple(min(p[i] for p in c) for i in range(3))
        hi = tuple(max(p[i] for p in c) for i in range(3))
        flat = [i for i in range(3) if lo[i] == hi[i]]
        if len(set(c)) != 4 or len(flat) != 1:
            raise PieceError("plate: must be a rectangle along the grid axes")
        self.piece = piece
        self.corners = c
        self.lo, self.hi = lo, hi
        self.axis = flat[0]
        self.material = _choice(piece, "material", DEFAULT_MATERIAL, MATERIALS, "plate")
        self.thickness = _number(piece.get("thickness", 0.02), "plate thickness")
        if not THICKNESS_RANGE[0] <= self.thickness <= THICKNESS_RANGE[1]:
            raise PieceError("plate: thickness out of range")
        self.q = _number(piece.get("q", 0.0), "plate load", MAX_FORCE)
        if self.q < 0.0:
            raise PieceError("plate: load must not be negative")
        # Grid directions follow the first two edges of the outline.
        self.u = _sub(c[1], c[0])
        self.v = _sub(c[3], c[0])
        sides = [sum(abs(x) for x in edge) // PLATE_STEP for edge in (self.u, self.v)]
        if min(sides) < MIN_PLATE_CELLS:
            raise PieceError("plate: sides must be at least 1 m")
        self.nx, self.ny = sides
        self.points: list[Point] = []
        self.nodes: list[int] = []
        self.elements: list[int] = []

    def mesh(self) -> None:
        self.points = [
            tuple(
                self.corners[0][k] + self.u[k] // self.nx * i + self.v[k] // self.ny * j
                for k in range(3)
            )
            for j in range(self.ny + 1)
            for i in range(self.nx + 1)
        ]

    def quad(self, index: int) -> list[int]:
        j, i = divmod(index, self.nx)
        row = self.nx + 1
        return [j * row + i, j * row + i + 1, (j + 1) * row + i + 1, (j + 1) * row + i]

    def cells(self):
        """The grid cells covered, as (axis, level, first, second)."""
        a, b = [k for k in range(3) if k != self.axis]
        for first in range(self.lo[a], self.hi[a], PLATE_STEP):
            for second in range(self.lo[b], self.hi[b], PLATE_STEP):
                yield (self.axis, self.lo[self.axis], first, second)

    def contains(self, p: Point) -> bool:
        return all(self.lo[k] <= p[k] <= self.hi[k] for k in range(3))

    def meeting(self, a: Point, d: Point) -> tuple[Fraction, Fraction] | None:
        """Stretch (t0, t1) of the segment a .. a+d that lies on the plate."""
        t0, t1 = Fraction(0), Fraction(1)
        for k in range(3):
            if d[k] == 0:
                if not self.lo[k] <= a[k] <= self.hi[k]:
                    return None
                continue
            first, last = sorted((Fraction(self.lo[k] - a[k], d[k]), Fraction(self.hi[k] - a[k], d[k])))
            t0, t1 = max(t0, first), min(t1, last)
        return (t0, t1) if t0 <= t1 else None

    def connections(self, a: Point, d: Point, t0: Fraction, t1: Fraction) -> list[Fraction]:
        """Where a beam meeting this plate joins it. Raises if that is between grid points.

        These are the ends of the stretch on the plate and every place it
        crosses a grid line; each must be a grid point.
        """
        found = {t0, t1}
        for k in range(3):
            if k == self.axis or d[k] == 0:
                continue
            low, high = sorted((a[k] + t0 * d[k], a[k] + t1 * d[k]))
            line = math.ceil(low / PLATE_STEP) * PLATE_STEP
            while line <= high:
                found.add(Fraction(line - a[k], d[k]))
                line += PLATE_STEP
        if not all(_is_grid_point(_along(a, d, t)) for t in found):
            raise PieceError("A beam meets a plate between the plate's grid points.")
        return sorted(found)


# ---------- model ----------

def _parts(nodes: int, groups: list[list[int]], supported: set[int]) -> tuple[int, int]:
    """(number of separate parts, how many of them have no support).

    ``groups`` are the node lists of the pieces; each piece is one connected set.
    """
    root = list(range(nodes + 1))

    def find(n: int) -> int:
        while root[n] != n:
            root[n] = root[root[n]]
            n = root[n]
        return n

    for group in groups:
        for n in group[1:]:
            root[find(n)] = find(group[0])
    parts = {find(n) for n in range(1, nodes + 1)}
    held = {find(n) for n in supported}
    return len(parts), len(parts - held)


def _candidates(lo: np.ndarray, hi: np.ndarray, other_lo: np.ndarray, other_hi: np.ndarray):
    """Indices of the boxes that touch the box lo..hi."""
    return np.nonzero(np.all((other_lo <= hi) & (other_hi >= lo), axis=1))[0]


def _connections(ends, plates, extra_points):
    """Where each beam gets a node, and which stretches lie on a plate.

    Returns (list of sets of parameters, list of lists of plate stretches).
    """
    fixed = [{Fraction(0), Fraction(1)} for _ in ends]
    covered: list[list[tuple[Fraction, Fraction]]] = [[] for _ in ends]
    if not ends:
        return fixed, covered
    starts = np.array([a for a, _ in ends])
    stops = np.array([b for _, b in ends])
    lo, hi = np.minimum(starts, stops), np.maximum(starts, stops)
    steps = [_sub(b, a) for a, b in ends]
    pairs = 0

    def count(n: int) -> None:
        nonlocal pairs
        pairs += n
        if pairs > MAX_PAIRS:
            raise PieceError("structure is too large")

    for i in range(len(ends) - 1):
        near = _candidates(lo[i], hi[i], lo[i + 1:], hi[i + 1:]) + i + 1
        count(len(near))
        for j in near:
            hit = _meet(ends[i][0], steps[i], ends[j][0], steps[j])
            if hit is not None:
                fixed[i].add(hit[0])
                fixed[j].add(hit[1])
    if extra_points:
        points = np.array(extra_points)
        for i in range(len(ends)):
            near = _candidates(lo[i], hi[i], points, points)
            count(len(near))
            for k in near:
                t = _parameter(extra_points[k], ends[i][0], steps[i])
                if t is not None:
                    fixed[i].add(t)
    if plates:
        plate_lo = np.array([p.lo for p in plates])
        plate_hi = np.array([p.hi for p in plates])
        for i in range(len(ends)):
            near = _candidates(lo[i], hi[i], plate_lo, plate_hi)
            count(len(near))
            for k in near:
                stretch = plates[k].meeting(ends[i][0], steps[i])
                if stretch is None:
                    continue
                fixed[i].update(plates[k].connections(ends[i][0], steps[i], *stretch))
                if stretch[0] < stretch[1]:
                    covered[i].append(stretch)
    return fixed, covered


def _stations(length: float, fixed: set, covered: list) -> list[Fraction]:
    """Node parameters of a beam: the connections, and even division between them.

    A stretch lying on a plate is not divided further, so that the beam never
    has a node inside a plate that is not one of the plate's.
    """
    ordered = sorted(fixed)
    stations = [ordered[0]]
    for t0, t1 in zip(ordered[:-1], ordered[1:]):
        gap = float(t1 - t0) * length
        if gap < MIN_ELEMENT:
            raise PieceError("Two connections on a beam are less than 1 mm apart.")
        on_plate = any(a <= t0 and t1 <= b for a, b in covered)
        count = 1 if on_plate else max(1, math.ceil(gap / MAX_SEGMENT - 1.0e-9))
        if len(ordered) == 2 and not on_plate:
            count = max(2, count)
        stations.extend(t0 + (t1 - t0) * Fraction(k, count) for k in range(1, count))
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
    gravity = pieces.get("gravity", True)
    if not isinstance(gravity, bool):
        raise PieceError("gravity: must be true or false")
    if not beams and not plate_pieces:
        raise _Empty("Place a beam or a plate to start.")

    ends: list[tuple[Point, Point]] = []
    lengths: list[float] = []
    beam_sections: list[str] = []
    beam_materials: list[str] = []
    for beam in beams:
        a = _point(beam.get("a"), "beam start")
        b = _point(beam.get("b"), "beam end")
        if a == b:
            raise PieceError("beam: start and end coincide")
        beam_sections.append(_choice(beam, "section", DEFAULT_SECTION, SECTIONS, "beam"))
        beam_materials.append(_choice(beam, "material", DEFAULT_MATERIAL, MATERIALS, "beam"))
        ends.append((a, b))
        lengths.append(math.sqrt(_dot(_sub(b, a), _sub(b, a))) * LATTICE)
    plates = [_Plate(p) for p in plate_pieces]
    # Size is checked before anything is meshed.
    size = sum(plate.nx * plate.ny for plate in plates)
    size += sum(math.ceil(length / MAX_SEGMENT) for length in lengths)
    if size > MAX_ELEMENTS:
        raise PieceError("structure is too large")
    support_points = [_point(s.get("p"), "support") for s in supports]
    load_points = [_point(l.get("p"), "load") for l in loads]
    load_forces = [_vector(l.get("f"), "load force", MAX_FORCE) for l in loads]
    for s in supports:
        if s.get("kind", "fixed") not in ("fixed", "pinned"):
            raise PieceError(f"support: unknown kind {s.get('kind')!r}")

    cells: set = set()
    for plate in plates:
        for cell in plate.cells():
            if cell in cells:
                raise PieceError("Two plates lie on top of each other.")
            cells.add(cell)
        plate.mesh()
    # All plates share one grid, so plates that meet always meet at common nodes.
    fixed, covered = _connections(ends, plates, support_points + load_points)

    model = FEModel("anyfegame")
    for name in sorted(set(beam_materials) | {plate.material for plate in plates}):
        m = MATERIALS[name]
        model.add_material(name, m["E"], m["nu"], density=m["density"])
    node_ids: dict[Point, int] = {}
    coords: list[np.ndarray] = []

    def node(p: Point) -> int:
        found = node_ids.get(p)  # exact: int and Fraction of equal value are one key
        if found is None:
            found = len(coords) + 1
            node_ids[p] = found
            xyz = np.array([float(c) * LATTICE for c in p])
            coords.append(xyz)
            model.add_node(found, float(xyz[0]), float(xyz[1]), float(xyz[2]))
        return found

    element_id = 0
    mass = 0.0
    nodal: dict[int, np.ndarray] = {}

    def next_element() -> int:
        nonlocal element_id
        element_id += 1
        if element_id > MAX_ELEMENTS:
            raise PieceError("structure is too large")
        return element_id

    area = (PLATE_STEP * LATTICE) ** 2
    for plate in plates:
        plate.nodes = [node(p) for p in plate.points]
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
            mass += area * plate.thickness * MATERIALS[plate.material]["density"]
            if plate.q > 0.0:
                for k in quad:
                    n = plate.nodes[k]
                    nodal[n] = nodal.get(n, np.zeros(3)) + np.array([0.0, 0.0, -plate.q * area / 4.0])
    plate_nodes = set(node_ids)

    layout_beams = []
    for index, (beam, (a, b)) in enumerate(zip(beams, ends)):
        section = dict(SECTIONS[beam_sections[index]]["props"])
        d = _sub(b, a)
        points = [_along(a, d, t) for t in _stations(lengths[index], fixed[index], covered[index])]
        for p in points:
            if p not in plate_nodes and any(plate.contains(p) for plate in plates):
                raise PieceError("A beam meets a plate between the plate's grid points.")
        chain = [node(p) for p in points]
        elements = []
        element_ids = []
        for n1, n2 in zip(chain[:-1], chain[1:]):
            eid = next_element()
            element = BeamElement(eid, [n1, n2], beam_materials[index], section)
            model.add_element(eid, element)
            elements.append(element)
            element_ids.append(eid)
        mass += section["area"] * lengths[index] * MATERIALS[beam_materials[index]]["density"]
        layout_beams.append(
            {
                "id": _identifier(beam),
                "section": beam_sections[index],
                "material": beam_materials[index],
                "nodes": chain,
                "elements": elements,
                "element_ids": element_ids,
                "frame": beam_frame(coords[chain[0] - 1], coords[chain[-1] - 1]),
            }
        )

    layout_supports = []
    support_kinds = []
    seen_supports: set[int] = set()
    for index, (s, p) in enumerate(zip(supports, support_points)):
        found = node_ids.get(p)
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
        support_kinds.append((found, s.get("kind", "fixed")))

    for p, f in zip(load_points, load_forces):
        found = node_ids.get(p)
        if found is None:
            raise PieceError("load: not on the structure")
        nodal[found] = nodal.get(found, np.zeros(3)) + f
    load_case = LoadCase("game")
    for n in sorted(nodal):
        f = nodal[n]
        load_case.add_nodal_load(n, [float(f[0]), float(f[1]), float(f[2]), 0.0, 0.0, 0.0])
    if gravity:
        load_case.set_gravity(0.0, 0.0, -GRAVITY)

    parts, loose = _parts(
        len(coords),
        [b["nodes"] for b in layout_beams] + [p.nodes for p in plates],
        seen_supports,
    )
    if parts > MAX_PARTS:
        raise PieceError("Too many separate parts.")

    # Everything the solver model is made of (loads and gravity are not part of it).
    structure = (
        tuple(node_ids),  # lattice points in node-number order
        tuple(
            (tuple(p.nodes), tuple(map(tuple, map(p.quad, range(p.nx * p.ny)))),
             p.material, p.thickness)
            for p in plates
        ),
        tuple(
            (tuple(b["nodes"]), b["material"], tuple(sorted(SECTIONS[b["section"]]["props"].items())))
            for b in layout_beams
        ),
        tuple(
            (name, MATERIALS[name]["E"], MATERIALS[name]["nu"], MATERIALS[name]["density"])
            for name in sorted(set(beam_materials) | {plate.material for plate in plates})
        ),
        tuple(support_kinds),
    )

    layout = {
        "structure": structure,
        "nodal": nodal,
        "loose": loose,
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


def _loads_with_weight(weight: np.ndarray, model: Any, nodal: dict[int, np.ndarray]):
    """The same loads as the load case, with own weight as ready-made nodal loads."""
    from anyfesolver import LoadCase

    dofs = model.mesh.dof_manager
    case = LoadCase("game")
    for node_id in range(1, len(model.mesh.nodes) + 1):
        force = np.array(weight[dofs.get_node_dofs(node_id)], dtype=float)
        if node_id in nodal:
            force[:3] += nodal[node_id]
        if np.any(force):
            case.add_nodal_load(node_id, force.tolist())
    return case


def _shape(
    model: Any, u: np.ndarray, layout: dict[str, Any]
) -> tuple[list[dict], list[dict], float]:
    """Beams and plates with their displaced nodes, and the largest displacement."""
    dofs = model.mesh.dof_manager
    coords = layout["coords"]
    largest = 0.0

    def nodes_out(nodes: list[int]) -> tuple[list, list]:
        nonlocal largest
        points = [coords[n - 1].tolist() for n in nodes]
        disp = [u[dofs.get_node_dofs(n)][:3].tolist() for n in nodes]
        largest = max(largest, max(float(np.linalg.norm(d)) for d in disp))
        return points, disp

    beams = []
    for beam in layout["beams"]:
        points, disp = nodes_out(beam["nodes"])
        beams.append(
            {
                "id": beam["id"],
                "section": beam["section"],
                "material": beam["material"],
                "points": points,
                "disp": disp,
            }
        )
    plates = []
    for plate in layout["plates"]:
        points, disp = nodes_out(plate.nodes)
        plates.append(
            {
                "id": _identifier(plate.piece),
                "material": plate.material,
                "thickness": plate.thickness,
                "nx": plate.nx,
                "ny": plate.ny,
                "points": points,
                "disp": disp,
            }
        )
    return beams, plates, largest


OnShape = Callable[[dict[str, Any]], None]


def solve(
    pieces: dict[str, Any], *, reuse: bool = True, on_shape: OnShape | None = None
) -> dict[str, Any]:
    """Solve the pieces. Never returns numbers for a failed or unstable solve.

    With ``reuse`` the solver model of an unchanged structure is kept from the
    previous call; without it everything is built and solved afresh. The kept
    route assembles the same loads in another order, which at the edge of the
    solver's accuracy check can differ, so a refusal from it is never final:
    nothing stays kept and the fresh solve decides.

    ``on_shape`` is called with the ``"shape"`` message ahead of the stress and
    reaction work. It runs while the solve lock is held, so it must only hand
    the message on and return. It can be called twice (kept route, then the
    fresh solve): the later one counts. The returned answer is the same with
    or without it.
    """
    used: list = []  # the cache key of the structure, once one is taken
    result = _solve(pieces, reuse, used, on_shape)
    if reuse and result["status"] == "unstable":
        with _SOLVE_LOCK:
            for key in used:
                _CACHE.discard(key)
        result = _solve(pieces, False, [], on_shape)
    return result


def _solve(
    pieces: dict[str, Any], reuse: bool, used: list, on_shape: OnShape | None
) -> dict[str, Any]:
    try:
        model, load_case, layout = build(pieces)
    except _Empty as exc:
        return _refusal("empty", str(exc))
    except PieceError as exc:
        return _refusal("invalid", str(exc))
    if layout["loose"]:
        return _refusal("unstable", "Unstable: part of the structure has no support.")

    from anyfesolver import solve_linear
    from anyfesolver.assembly import compute_stresses

    with _SOLVE_LOCK:
        entry = None
        kept = False
        try:
            session = None
            if reuse:
                key = layout["structure"]
                used.append(key)
                entry = _CACHE.take(key, model)
                model, session = entry.model, entry.session
                for beam in layout["beams"]:
                    beam["elements"] = [model.mesh.elements[eid] for eid in beam["element_ids"]]
                weight = (
                    entry.weight((0.0, 0.0, -GRAVITY)) if layout["gravity"]
                    else np.zeros(entry.dofs)
                )
                load_case = _loads_with_weight(weight, model, layout["nodal"])
            if session is not None:
                # The session would otherwise scale an earlier load vector with
                # the same pattern, which differs in the last bit from
                # assembling it: a repeated request would not repeat its answer.
                # A new mass revision drops only the kept load vectors (and
                # mass matrices, unused here), not stiffness or factorisation.
                model.bump_revision("mass")
            u, info = solve_linear(model, load_case, session=session)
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
            beams, plates, max_disp = _shape(model, u, layout)
            if on_shape is not None and math.isfinite(max_disp):
                on_shape(
                    {
                        "status": "shape",
                        "beams": beams,
                        "plates": plates,
                        "max_displacement": max_disp,
                        "mass": layout["mass"],
                    }
                )
            shell_ids = [eid for plate in layout["plates"] for eid in plate.elements]
            stresses = compute_stresses(model, u, element_ids=shell_ids) if shell_ids else {}
            reactions = _reactions(
                model, u, load_case, info, layout, entry.stiffness() if entry else None
            )
            beam_values = [_beam_stresses(model, u, beam, layout) for beam in layout["beams"]]
            plate_values = [_plate_stresses(plate, stresses) for plate in layout["plates"]]
            if entry is not None:
                # Only a structure that solved cleanly is kept; a refusal or an
                # exception above drops it.
                kept = True
                _CACHE.keep(key, entry)
        except Exception as exc:  # solver refusal: report, never guess
            return _refusal("unstable", f"Solver refused: {exc}")
        finally:
            if entry is not None and not kept:
                entry.close()

    max_util = 0.0

    def util_out(values: list[float], fy: float) -> list[float] | None:
        nonlocal max_util
        values = [value / fy for value in values]
        if not all(math.isfinite(value) for value in values):
            return None
        max_util = max(max_util, max(values))
        return values

    # New dicts: the shape message may still be on its way and gains no numbers.
    out_beams = []
    for beam, stress in zip(beams, beam_values):
        util = util_out(stress, MATERIALS[beam["material"]]["fy"])
        if util is None:
            return _refusal("unstable", "Unstable: non-finite stresses.")
        out_beams.append({**beam, "util": util})
    out_plates = []
    for plate, stress in zip(plates, plate_values):
        util = util_out(stress, MATERIALS[plate["material"]]["fy"])
        if util is None:
            return _refusal("unstable", "Unstable: non-finite stresses.")
        out_plates.append({**plate, "util": util})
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


def _reactions(
    model: Any, u: np.ndarray, load_case: Any, info: dict, layout: dict, stiffness: Any = None
) -> dict[int, np.ndarray]:
    """Support reactions K u - F at the supported nodes.

    Uses the load vector the solve assembled. If the solver does not hand it
    over, its own (much slower) reaction routine is used instead.
    """
    from anyfesolver.assembly import assemble_system, compute_reactions

    load = info.get("_assembled_load_vector")
    if not isinstance(load, np.ndarray) or load.shape != u.shape:
        return compute_reactions(model, u, load_case)
    if stiffness is None:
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
