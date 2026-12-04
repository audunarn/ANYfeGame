from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from anyfegame.sections import SECTIONS, STEEL
from anyfegame.server import app
from anyfegame.solve import solve

E, NU = STEEL["E"], STEEL["nu"]
G = E / (2.0 * (1.0 + NU))


def _beam(i, a, b, section="medium"):
    return {"id": i, "a": a, "b": b, "section": section}


def test_cantilever_tip_matches_timoshenko():
    sec = SECTIONS["medium"]
    length, load = 3.0, 10.0e3
    pieces = {
        "beams": [_beam(1, [0, 0, 0], [length, 0, 0])],
        "supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}],
        "loads": [{"id": 1, "p": [length, 0, 0], "f": [0, 0, -load]}],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["status"] == "ok"
    expected = load * length**3 / (3 * E * sec["Iy"]) + load * length / (5 / 6 * G * sec["area"])
    tip = result["beams"][0]["disp"][-1]
    assert tip[2] == pytest.approx(-expected, rel=1e-9)
    assert result["max_displacement"] == pytest.approx(expected, rel=1e-9)
    # root bending stress M c / I
    sigma = load * length * sec["c_z"] / sec["Iy"]
    assert result["max_utilisation"] * STEEL["fy"] == pytest.approx(sigma, rel=0.1)


def test_column_axial_shortening_and_reaction():
    sec = SECTIONS["light"]
    pieces = {
        "beams": [_beam(1, [0, 0, 0], [0, 0, 4], "light")],
        "supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}],
        "loads": [{"id": 1, "p": [0, 0, 4], "f": [0, 0, -50.0e3]}],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["status"] == "ok"
    assert result["beams"][0]["disp"][-1][2] == pytest.approx(-50.0e3 * 4 / (E * sec["area"]), rel=1e-9)
    assert result["supports"][0]["force"][2] == pytest.approx(50.0e3, rel=1e-9)


def test_gravity_reactions_carry_the_weight():
    sec = SECTIONS["heavy"]
    pieces = {
        "beams": [_beam(1, [0, 0, 0], [6, 0, 0], "heavy")],
        "supports": [
            {"id": 1, "p": [0, 0, 0], "kind": "fixed"},
            {"id": 2, "p": [6, 0, 0], "kind": "pinned"},
        ],
        "loads": [],
        "gravity": True,
    }
    result = solve(pieces)
    assert result["status"] == "ok"
    weight = sec["area"] * 6.0 * STEEL["density"] * 9.81
    total = sum(s["force"][2] for s in result["supports"])
    assert total == pytest.approx(weight, rel=1e-9)


def test_unsupported_structure_is_refused_without_numbers():
    pieces = {
        "beams": [_beam(1, [0, 0, 0], [3, 0, 0])],
        "supports": [],
        "loads": [{"id": 1, "p": [3, 0, 0], "f": [0, 0, -1.0e3]}],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["status"] == "unstable"
    assert set(result) == {"status", "message"}


def test_pinned_cantilever_is_a_mechanism():
    pieces = {
        "beams": [_beam(1, [0, 0, 0], [3, 0, 0])],
        "supports": [{"id": 1, "p": [0, 0, 0], "kind": "pinned"}],
        "loads": [{"id": 1, "p": [3, 0, 0], "f": [0, 0, -1.0e3]}],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["status"] == "unstable"
    assert set(result) == {"status", "message"}


def test_unsupported_second_part_is_refused():
    pieces = {
        "beams": [_beam(1, [0, 0, 0], [3, 0, 0]), _beam(2, [0, 5, 0], [3, 5, 0])],
        "supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}],
        "loads": [],
        "gravity": True,
    }
    assert solve(pieces)["status"] == "unstable"


def test_beam_touching_a_span_is_connected():
    # A post under mid-span carries load only if the T-junction is joined.
    pieces = {
        "beams": [_beam(1, [0, 0, 3], [3, 0, 3]), _beam(2, [1.3, 0, 0], [1.3, 0, 3])],
        "supports": [
            {"id": 1, "p": [0, 0, 3], "kind": "fixed"},
            {"id": 2, "p": [1.3, 0, 0], "kind": "fixed"},
        ],
        "loads": [{"id": 1, "p": [3, 0, 3], "f": [0, 0, -10.0e3]}],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["status"] == "ok"
    assert abs(result["supports"][1]["force"][2]) > 1.0e3
    total = sum(s["force"][2] for s in result["supports"])
    assert total == pytest.approx(10.0e3, rel=1e-9)


def test_load_off_the_structure_is_invalid():
    pieces = {
        "beams": [_beam(1, [0, 0, 0], [3, 0, 0])],
        "supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}],
        "loads": [{"id": 1, "p": [9, 9, 9], "f": [0, 0, -1.0]}],
    }
    assert solve(pieces)["status"] == "invalid"


def test_portal_frame_over_http_matches_direct_model():
    """G1 acceptance: the game route gives the same numbers as a scripted model."""
    from anyfesolver import FixedSupport, LoadCase, solve_linear
    from anyfesolver.elements import BeamElement
    from anyfesolver.fe_core import FEModel

    pieces = {
        "beams": [
            _beam(1, [0, 0, 0], [0, 0, 3]),
            _beam(2, [0, 0, 3], [4, 0, 3]),
            _beam(3, [4, 0, 3], [4, 0, 0]),
        ],
        "supports": [
            {"id": 1, "p": [0, 0, 0], "kind": "fixed"},
            {"id": 2, "p": [4, 0, 0], "kind": "fixed"},
        ],
        "loads": [{"id": 1, "p": [0, 0, 3], "f": [20.0e3, 0, 0]}],
        "gravity": True,
    }
    response = TestClient(app).post("/api/solve", json=pieces)
    assert response.status_code == 200
    game = response.json()
    assert game["status"] == "ok"

    section = {k: v for k, v in SECTIONS["medium"].items() if k != "width"}
    model = FEModel("direct")
    model.add_material("steel", E, NU, density=STEEL["density"])
    path = [(0.0, 0.0, 0.5 * i) for i in range(7)]
    path += [(0.5 * i, 0.0, 3.0) for i in range(1, 9)]
    path += [(4.0, 0.0, 3.0 - 0.5 * i) for i in range(1, 7)]
    for i, (x, y, z) in enumerate(path, start=1):
        model.add_node(i, x, y, z)
    for i in range(1, len(path)):
        model.add_element(i, BeamElement(i, [i, i + 1], "steel", section))
    model.add_boundary_condition(FixedSupport("a", [1]))
    model.add_boundary_condition(FixedSupport("b", [len(path)]))
    case = LoadCase("direct")
    case.add_nodal_load(7, [20.0e3, 0, 0, 0, 0, 0])
    case.set_gravity(0.0, 0.0, -9.81)
    u, _ = solve_linear(model, case)
    dofs = model.mesh.dof_manager
    direct = np.array([u[dofs.get_node_dofs(i)][:3] for i in range(1, len(path) + 1)])

    chained = game["beams"][0]["disp"] + game["beams"][1]["disp"][1:] + game["beams"][2]["disp"][1:]
    assert np.allclose(np.array(chained), direct, rtol=1e-9, atol=1e-15)
    assert float(np.abs(direct).max()) > 1.0e-4
