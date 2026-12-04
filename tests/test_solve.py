from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from anyfegame.sections import MATERIALS, SECTIONS
from anyfegame.server import app
from anyfegame.solve import solve

STEEL = MATERIALS["steel"]
E, NU = STEEL["E"], STEEL["nu"]
G = E / (2.0 * (1.0 + NU))


def _beam(i, a, b, section="shs200x8", material="steel"):
    return {"id": i, "a": a, "b": b, "section": section, "material": material}


def test_cantilever_tip_matches_timoshenko():
    sec = SECTIONS["shs200x8"]["props"]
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
    # Root bending stress M c / I; the reported bound also carries the shear.
    sigma = load * length * sec["c_z"] / sec["Iy"]
    b, t = 0.2, 0.008
    tau = load * ((b**3 - (b - 2 * t) ** 3) / 8) / (sec["Iy"] * 2 * t)
    bound = (sigma**2 + 3 * tau**2) ** 0.5
    assert result["max_utilisation"] * STEEL["fy"] == pytest.approx(bound, rel=1e-9)
    assert sigma <= bound <= 1.005 * sigma


def test_column_axial_shortening_and_reaction():
    sec = SECTIONS["shs100x5"]["props"]
    pieces = {
        "beams": [_beam(1, [0, 0, 0], [0, 0, 4], "shs100x5")],
        "supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}],
        "loads": [{"id": 1, "p": [0, 0, 4], "f": [0, 0, -50.0e3]}],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["status"] == "ok"
    assert result["beams"][0]["disp"][-1][2] == pytest.approx(-50.0e3 * 4 / (E * sec["area"]), rel=1e-9)
    assert result["supports"][0]["force"][2] == pytest.approx(50.0e3, rel=1e-9)


def test_gravity_reactions_carry_the_weight():
    sec = SECTIONS["shs300x12"]["props"]
    pieces = {
        "beams": [_beam(1, [0, 0, 0], [6, 0, 0], "shs300x12")],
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
        "beams": [_beam(1, [0, 0, 3], [3, 0, 3]), _beam(2, [1.25, 0, 0], [1.25, 0, 3])],
        "supports": [
            {"id": 1, "p": [0, 0, 3], "kind": "fixed"},
            {"id": 2, "p": [1.25, 0, 0], "kind": "fixed"},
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

    section = dict(SECTIONS["shs200x8"]["props"])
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


def test_aluminium_chs_cantilever_uses_its_own_stiffness_and_yield():
    sec = SECTIONS["chs219.1x8"]["props"]
    alu = MATERIALS["aluminium"]
    g = alu["E"] / (2.0 * (1.0 + alu["nu"]))
    length, load = 2.0, 5.0e3
    pieces = {
        "beams": [_beam(1, [0, 0, 0], [0, length, 0], "chs219.1x8", "aluminium")],
        "supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}],
        "loads": [{"id": 1, "p": [0, length, 0], "f": [0, 0, -load]}],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["status"] == "ok"
    expected = load * length**3 / (3 * alu["E"] * sec["Iy"]) + load * length / (5 / 6 * g * sec["area"])
    assert result["beams"][0]["disp"][-1][2] == pytest.approx(-expected, rel=1e-9)
    steel = solve({**pieces, "beams": [_beam(1, [0, 0, 0], [0, length, 0], "chs219.1x8", "steel")]})
    ratio = result["max_utilisation"] / steel["max_utilisation"]
    # Same load, same section forces: utilisation scales with the yield strength.
    assert ratio == pytest.approx(STEEL["fy"] / alu["fy"], rel=1e-3)  # shear term varies with nu


def test_mixed_materials_share_one_model():
    pieces = {
        "beams": [
            _beam(1, [0, 0, 0], [2, 0, 0], "shs100x5", "steel"),
            _beam(2, [2, 0, 0], [4, 0, 0], "shs100x5", "aluminium"),
        ],
        "supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}],
        "loads": [{"id": 1, "p": [4, 0, 0], "f": [30.0e3, 0, 0]}],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["status"] == "ok"
    area = SECTIONS["shs100x5"]["props"]["area"]
    expected = 30.0e3 * 2 / (E * area) + 30.0e3 * 2 / (MATERIALS["aluminium"]["E"] * area)
    assert result["beams"][1]["disp"][-1][0] == pytest.approx(expected, rel=1e-9)


def test_unknown_material_or_section_is_invalid():
    base = {"supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}], "loads": []}
    assert solve({**base, "beams": [_beam(1, [0, 0, 0], [1, 0, 0], "nope")]})["status"] == "invalid"
    assert solve({**base, "beams": [_beam(1, [0, 0, 0], [1, 0, 0], material="wood")]})["status"] == "invalid"


def test_save_file_round_trip_gives_identical_results():
    """G3 acceptance: a saved and reloaded model solves to the same bits."""
    import json

    pieces = {
        "beams": [
            _beam(1, [0, 0, 0], [0, 0, 3], "chs219.1x8"),
            _beam(2, [0, 0, 3], [4.5, 1.5, 3.75], "shs150x6.3", "aluminium"),
            _beam(3, [4.5, 1.5, 3.75], [4, 0, 0]),
        ],
        "supports": [
            {"id": 4, "p": [0, 0, 0], "kind": "fixed"},
            {"id": 5, "p": [4, 0, 0], "kind": "pinned"},
        ],
        "loads": [{"id": 6, "p": [1.5, 0.5, 3.25], "f": [1234.5, -0.1, -9876.5]}],
        "gravity": True,
    }
    document = json.dumps({"format": "anyfegame", "version": 1, "pieces": pieces}, indent=1)
    first = solve(pieces)
    second = solve(json.loads(document)["pieces"])
    assert first["status"] == "ok"
    first.pop("solve_seconds"), second.pop("solve_seconds")
    assert json.dumps(first) == json.dumps(second)


# ---------- plates ----------

def _plate(i, corners, thickness=0.02, material="steel", q=0.0):
    return {"id": i, "corners": corners, "thickness": thickness, "material": material, "q": q}


def _edge_pins(a, pitch=0.5):
    n = round(a / pitch)
    pins = []
    for i in range(n + 1):
        for j in range(n + 1):
            if i in (0, n) or j in (0, n):
                pins.append({"id": 100 + len(pins), "p": [i * pitch, j * pitch, 0], "kind": "pinned"})
    return pins


def test_simply_supported_plate_matches_plate_theory():
    """G4 acceptance: uniformly loaded simply supported square plate."""
    a, t, q = 4.0, 0.02, 5.0e3
    pieces = {
        "plates": [_plate(1, [[0, 0, 0], [a, 0, 0], [a, a, 0], [0, a, 0]], t, q=q)],
        "supports": _edge_pins(a),
        "loads": [],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["status"] == "ok"
    plate = result["plates"][0]
    assert (plate["nx"], plate["ny"]) == (8, 8)
    centre = plate["disp"][4 * 9 + 4]
    rigidity = E * t**3 / (12 * (1 - NU**2))
    assert centre[2] == pytest.approx(-0.00406 * q * a**4 / rigidity, rel=0.01)
    assert sum(s["force"][2] for s in result["supports"]) == pytest.approx(q * a * a, rel=1e-9)
    assert result["mass"] == pytest.approx(a * a * t * STEEL["density"], rel=1e-12)


def test_table_carries_plate_load_and_weight_through_its_legs():
    top = [[0, 0, 1], [2, 0, 1], [2, 2, 1], [0, 2, 1]]
    legs = [_beam(10 + k, [x, y, 0], [x, y, 1], "shs60x4") for k, (x, y, _) in enumerate(top)]
    pieces = {
        "beams": legs,
        "plates": [_plate(1, top, 0.01, q=2.0e3)],
        "supports": [{"id": 20 + k, "p": [x, y, 0], "kind": "fixed"} for k, (x, y, _) in enumerate(top)],
        "loads": [],
        "gravity": True,
    }
    result = solve(pieces)
    assert result["status"] == "ok"
    assert sum(s["force"][2] for s in result["supports"]) == pytest.approx(
        2.0e3 * 4.0 + result["mass"] * 9.81, rel=1e-9
    )
    for s in result["supports"]:
        assert s["force"][2] == pytest.approx((2.0e3 * 4.0 + result["mass"] * 9.81) / 4, rel=1e-6)


def test_wall_plate_carries_in_plane_load():
    pieces = {
        "plates": [_plate(1, [[0, 0, 0], [2, 0, 0], [2, 0, 3], [0, 0, 3]], 0.01)],
        "supports": [{"id": k, "p": [0.5 * k, 0, 0], "kind": "fixed"} for k in range(5)],
        "loads": [{"id": 9, "p": [0, 0, 3], "f": [10.0e3, 0, 0]}],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["status"] == "ok"
    assert sum(s["force"][0] for s in result["supports"]) == pytest.approx(-10.0e3, rel=1e-9)


def test_beam_meeting_a_plate_off_grid_is_refused():
    plate = _plate(1, [[0, 0, 1], [2, 0, 1], [2, 2, 1], [0, 2, 1]])
    base = {"plates": [plate], "supports": [{"id": 1, "p": [0, 0, 1], "kind": "fixed"}], "loads": []}
    ending = solve({**base, "beams": [_beam(2, [0.7, 0.7, 0], [0.7, 0.7, 1])]})
    piercing = solve({**base, "beams": [_beam(2, [0.7, 0.7, 0], [0.7, 0.7, 2])]})
    on_grid = solve({**base, "beams": [_beam(2, [0.5, 0.5, 0], [0.5, 0.5, 2])]})
    assert ending["status"] == "invalid" and set(ending) == {"status", "message"}
    assert piercing["status"] == "invalid"
    assert on_grid["status"] == "ok"


def test_bad_plates_are_refused():
    def bad(corners, **kw):
        return solve({"plates": [_plate(1, corners, **kw)], "supports": [], "loads": []})["status"]

    assert bad([[0, 0, 0], [2, 0, 0], [2, 2, 0.3], [0, 2, 0]]) == "invalid"   # not planar
    assert bad([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]]) == "invalid"     # bow tie
    assert bad([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]) == "invalid"     # in a line
    assert bad([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], thickness=0) == "invalid"
    assert bad([[0, 0, 0], [2, 0, 0], [2, 2, 0]]) == "invalid"


def test_unsupported_plate_is_unstable():
    pieces = {"plates": [_plate(1, [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]])], "supports": [], "loads": []}
    result = solve(pieces)
    assert result["status"] == "unstable" and set(result) == {"status", "message"}


# ---------- joining and input checks ----------

def test_crossing_beams_are_joined():
    pieces = {
        "beams": [_beam(1, [0, 0, 1], [3, 0, 1]), _beam(2, [1.25, -1, 1], [1.25, 1, 1])],
        "supports": [
            {"id": 1, "p": [0, 0, 1], "kind": "fixed"},
            {"id": 2, "p": [3, 0, 1], "kind": "fixed"},
        ],
        "loads": [{"id": 1, "p": [1.25, 1, 1], "f": [0, 0, -5.0e3]}],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["status"] == "ok"
    assert sum(s["force"][2] for s in result["supports"]) == pytest.approx(5.0e3, rel=1e-9)


def test_two_loads_on_one_point_add_up():
    pieces = {
        "beams": [_beam(1, [0, 0, 0], [0, 0, 2])],
        "supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}],
        "loads": [
            {"id": 1, "p": [0, 0, 2], "f": [0, 0, -3.0e3]},
            {"id": 2, "p": [0, 0, 2], "f": [0, 0, -4.0e3]},
        ],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["supports"][0]["force"][2] == pytest.approx(7.0e3, rel=1e-9)


@pytest.mark.parametrize(
    "pieces",
    [
        [],
        {"beams": "x"},
        {"beams": [1]},
        {"beams": [{"a": [0, 0, 0], "b": [1, 0]}]},
        {"beams": [{"a": [0, 0, 0], "b": [1, 0, "z"]}]},
        {"beams": [{"a": [0, 0, 0], "b": [1, 0, 1e300]}]},
        {"beams": [{"a": [0, 0, 0], "b": [1, 0, True]}]},
        {"beams": [{"a": [0, 0, 0], "b": [1, 0, 0], "section": ["x"]}]},
        {"beams": [{"a": [0, 0, 0], "b": [1, 0, 0]}], "supports": [{"p": None}]},
        {"beams": [{"a": [0, 0, 0], "b": [1, 0, 0]}], "loads": [{"p": [0, 0, 0], "f": [1, 2]}]},
        {"beams": [{"a": [0, 0, 0], "b": [1, 0, 0]}], "gravity": "yes"},
        {"beams": [{"a": [0, 0, 0], "b": [1, 0, 0]}],
         "supports": [{"p": [0, 0, 0]}, {"p": [0, 0, 0], "kind": "pinned"}]},
    ],
)
def test_malformed_pieces_are_invalid_not_errors(pieces):
    result = solve(pieces)
    assert result["status"] == "invalid" and set(result) == {"status", "message"}


# ---------- review findings (Codex round 1) ----------

def test_biaxial_bending_does_not_hide_yielding():
    sec = SECTIONS["shs200x8"]["props"]
    pieces = {
        "beams": [_beam(1, [0, 0, 0], [2, 0, 0])],
        "supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}],
        "loads": [{"id": 1, "p": [2, 0, 0], "f": [0, -50.0e3, -50.0e3]}],
        "gravity": False,
    }
    result = solve(pieces)
    corner = 2 * (50.0e3 * 2.0) * sec["c_z"] / sec["Iy"]
    assert corner / STEEL["fy"] > 1.0
    assert corner <= result["max_utilisation"] * STEEL["fy"] <= 1.01 * corner


def test_torsion_is_not_understated():
    sec = SECTIONS["chs219.1x8"]
    pieces = {
        "beams": [
            _beam(1, [0, 0, 0], [2, 0, 0], "chs219.1x8"),
            _beam(2, [2, -1, 0], [2, 1, 0], "shs400x16"),
        ],
        "supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}],
        "loads": [
            {"id": 1, "p": [2, 1, 0], "f": [0, 0, 100.0e3]},
            {"id": 2, "p": [2, -1, 0], "f": [0, 0, -100.0e3]},
        ],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["status"] == "ok"
    assert result["supports"][0]["moment"][0] == pytest.approx(-200.0e3, rel=1e-9)
    shear = 200.0e3 * (sec["width"] / 2) / sec["props"]["J"]
    shaft = max(result["beams"][0]["util"])
    assert shaft == pytest.approx(3**0.5 * shear / STEEL["fy"], rel=1e-9)


def test_gravity_bound_covers_midspan_moment():
    sec = SECTIONS["shs100x5"]["props"]
    w = sec["area"] * STEEL["density"] * 9.81
    pieces = {
        "beams": [_beam(1, [0, 0, 0], [6, 0, 0], "shs100x5")],
        "supports": [
            {"id": 1, "p": [0, 0, 0], "kind": "pinned"},
            {"id": 2, "p": [6, 0, 0], "kind": "pinned"},
            {"id": 3, "p": [3, 0, 0], "kind": "fixed"},
        ],
        "loads": [],
        "gravity": True,
    }
    result = solve(pieces)
    hogging = w * 3.0**2 / 8 * sec["c_z"] / sec["Iy"]
    assert hogging <= result["max_utilisation"] * STEEL["fy"] <= 1.05 * hogging


def test_beams_on_top_of_each_other_are_refused():
    def two(second):
        return solve({
            "beams": [_beam(1, [0, 0, 0], [2, 0, 0]), second],
            "supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}],
            "loads": [],
        })["status"]

    assert two(_beam(2, [1, 0, 0], [3, 0, 0])) == "invalid"
    assert two(_beam(2, [0, 0, 0], [2, 0, 0])) == "invalid"
    assert two(_beam(2, [2, 0, 0], [0, 0, 0])) == "invalid"
    assert two(_beam(2, [2, 0, 0], [4, 0, 0])) == "ok"       # end to end
    assert two(_beam(2, [0, 0, 1], [2, 0, 1])) == "unstable"  # parallel, apart, unsupported


def test_far_away_coordinates_are_refused():
    pieces = {
        "beams": [_beam(1, [1e16, 0, 0], [1e16 + 2, 0, 0])],
        "supports": [{"id": 1, "p": [1e16, 0, 0], "kind": "fixed"}],
        "loads": [],
    }
    assert solve(pieces)["status"] == "invalid"


def test_http_route_never_answers_500_for_bad_pieces():
    client = TestClient(app)
    for body in ({"beams": [None]}, {"beams": [{"a": [0, 0, 0], "b": [1e200, 0, 0]}]},
                 {"beams": [{"a": [0, 0, 0], "b": [1, 0, 0], "section": []}]}):
        response = client.post("/api/solve", json=body)
        assert response.status_code == 200 and response.json()["status"] == "invalid"


def test_reactions_match_the_solver_reaction_routine():
    from anyfesolver import solve_linear
    from anyfesolver.assembly import compute_reactions

    from anyfegame.solve import build

    top = [[0, 0, 1], [2, 0, 1], [2, 2, 1], [0, 2, 1]]
    pieces = {
        "beams": [_beam(10 + k, [x, y, 0], [x, y, 1], "shs60x4") for k, (x, y, _) in enumerate(top)]
        + [_beam(20, [2, 2, 1], [4, 2, 2], "chs114.3x5", "aluminium")],
        "plates": [_plate(1, top, 0.01, q=2.0e3)],
        "supports": [{"id": 30 + k, "p": [x, y, 0], "kind": "fixed" if k % 2 else "pinned"}
                     for k, (x, y, _) in enumerate(top)] + [{"id": 40, "p": [4, 2, 2], "kind": "pinned"}],
        "loads": [{"id": 50, "p": [1, 1, 1], "f": [3.0e3, -1.0e3, -8.0e3]}],
        "gravity": True,
    }
    game = solve(pieces)
    assert game["status"] == "ok"
    model, load_case, layout = build(pieces)
    u, _ = solve_linear(model, load_case)
    oracle = compute_reactions(model, u, load_case)
    scale = max(float(np.abs(v).max()) for v in oracle.values())
    for support, out in zip(layout["supports"], game["supports"]):
        expected = np.asarray(oracle.get(support["node"], np.zeros(6)))
        assert np.allclose(out["force"] + out["moment"], expected, rtol=1e-9, atol=1e-9 * scale)


# ---------- review findings (Codex round 2) ----------

def _torque_on_shaft(section, torque):
    return {
        "beams": [_beam(1, [0, 0, 0], [1, 0, 0], section), _beam(2, [1, -1, 0], [1, 1, 0], "shs400x16")],
        "supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}],
        "loads": [
            {"id": 1, "p": [1, 1, 0], "f": [0, 0, torque / 2]},
            {"id": 2, "p": [1, -1, 0], "f": [0, 0, -torque / 2]},
        ],
        "gravity": False,
    }


def test_shs_torsion_uses_the_hollow_section_torsion_modulus():
    b, t, torque = 0.060, 0.004, 5.0e3
    enclosed, perimeter = (b - t) ** 2, 4 * (b - t)
    constant = 4 * enclosed**2 * t / perimeter + perimeter * t**3 / 3
    tau = torque * (t + 2 * enclosed / perimeter) / constant
    result = solve(_torque_on_shaft("shs60x4", torque))
    shaft = max(result["beams"][0]["util"])
    assert shaft == pytest.approx(3**0.5 * tau / STEEL["fy"], rel=1e-9)
    assert shaft > 1.10


def test_chs_shear_uses_the_inner_wall_peak():
    from anyfegame.solve import beam_stress

    section = SECTIONS["chs114.3x5"]
    d, t = section["width"], section["wall"]
    mean = 1.0 * ((d**3 - (d - 2 * t) ** 3) / 12) / (section["props"]["Iy"] * 2 * t)
    peak = beam_stress("chs", section, 0.3, np.array([0, 0, 1.0, 0, 0, 0])) / 3**0.5
    assert 1.03 * mean < peak < 1.05 * mean


def test_plates_on_top_of_each_other_are_refused():
    def two(second):
        first = _plate(1, [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        return solve({"plates": [first, second], "supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}],
                      "loads": []})["status"]

    assert two(_plate(2, [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])) == "invalid"
    assert two(_plate(2, [[0.5, 0.5, 0], [1.5, 0.5, 0], [1.5, 1.5, 0], [0.5, 1.5, 0]])) == "invalid"
    assert two(_plate(2, [[-0.5, 0, 0], [1.5, 0, 0], [1.5, 1, 0], [-0.5, 1, 0]])) == "invalid"
    assert two(_plate(2, [[1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0]])) == "ok"        # side by side
    assert two(_plate(2, [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]])) == "ok"        # wall on the edge


def test_vertical_beam_carries_its_own_weight():
    result = solve({
        "beams": [_beam(1, [0, 0, 0], [0, 0, 1])],
        "supports": [{"id": 1, "p": [0, 0, 0], "kind": "fixed"}],
        "loads": [],
        "gravity": True,
    })
    assert result["max_utilisation"] >= STEEL["density"] * 9.81 * 1.0 / STEEL["fy"]


def test_more_malformed_input_is_refused():
    beam = {"a": [0, 0, 0], "b": [1, 0, 0]}
    fixed = [{"p": [0, 0, 0]}]
    for pieces in (
        {"beams": [beam], "supports": fixed, "loads": {}},
        {"beams": {}},
        {"beams": [beam], "supports": fixed, "loads": [{"p": [1, 0, 0], "f": [0, 0, 10**400]}]},
        {"plates": [{"corners": [[0, 0, 0], [9000, 0, 0], [9000, 9000, 0], [0, 9000, 0]]}]},
    ):
        result = solve(pieces)
        assert result["status"] == "invalid" and set(result) == {"status", "message"}
    response = TestClient(app).post("/api/solve", content='{"beams":[{"a":[0,0,0],"b":[1,0,1e999]}]}',
                                    headers={"Content-Type": "application/json"})
    assert response.status_code in (200, 400, 422)


# ---------- review findings (Codex round 3) ----------

@pytest.mark.parametrize("y", [0.0, 1.0, 2.0])
def test_beam_along_a_floor_grid_line_is_accepted(y):
    pieces = {
        "plates": [_plate(1, [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]])],
        "beams": [_beam(2, [-1, y, 0], [3, y, 0])],
        "supports": [{"id": 3, "p": [-1, y, 0], "kind": "fixed"}],
        "loads": [],
    }
    assert solve(pieces)["status"] == "ok"


def test_oversized_models_are_refused_before_meshing():
    import tracemalloc

    big = [[0, 0, 0], [50, 0, 0], [50, 100, 0], [0, 100, 0]]
    tracemalloc.start()
    result = solve({"plates": [_plate(k, big) for k in range(200)]})
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert result == {"status": "invalid", "message": "structure is too large"}
    assert peak < 50_000_000
    long = [_beam(k, [0, k, 0], [9000, k, 0]) for k in range(5)]
    assert solve({"beams": long})["status"] == "invalid"


def test_unreadable_bodies_and_odd_ids_never_give_500():
    client = TestClient(app)
    headers = {"Content-Type": "application/json"}
    for body in ("[1e309]", "{", "", "[" * 200000, '"x"'):
        response = client.post("/api/solve", content=body, headers=headers)
        assert response.status_code == 200 and response.json()["status"] == "invalid", body[:10]
    odd = ('{"beams":[{"id":1e999,"a":[0,0,0],"b":[1,0,0]}],'
           '"supports":[{"id":{"x":1e999},"p":[0,0,0]}]}')
    response = client.post("/api/solve", content=odd, headers=headers)
    assert response.status_code == 200 and response.json()["status"] == "ok"
    assert response.json()["beams"][0]["id"] is None


# ---------- grid rules (owner decision 2026-12-04) ----------

def _floor(a=2.0, z=0.0, i=9, **kw):
    return _plate(i, [[0, 0, z], [a, 0, z], [a, a, z], [0, a, z]], **kw)


def test_plate_root_stress_is_not_hidden_by_sampling():
    pieces = {
        "plates": [_floor(1.0)],
        "supports": [{"id": k, "p": [0, 0.5 * k, 0], "kind": "fixed"} for k in range(3)],
        "loads": [{"id": 9, "p": [1, 0, 0], "f": [0, 0, -15.0e3]},
                  {"id": 10, "p": [1, 1, 0], "f": [0, 0, -15.0e3]}],
        "gravity": False,
    }
    result = solve(pieces)
    root = 6 * 30.0e3 * 1.0 / (1.0 * 0.02**2)  # mean bending stress at the root
    # With the transverse stress held at the clamp, von Mises is this share of it.
    von_mises = root * (1 - NU + NU**2) ** 0.5
    assert result["max_utilisation"] * STEEL["fy"] > 0.99 * von_mises


@pytest.mark.parametrize("pieces", [
    {"beams": [_beam(1, [0, 0, 0], [1.3, 0, 0])]},
    {"beams": [_beam(1, [0, 0, 0], [1.000002, 0, 0])]},
    {"beams": [_beam(1, [0, 0, 0], [1, 0, 5e-6])]},
    {"beams": [_beam(1, [0, 0, 0], [101, 0, 0])]},
    {"beams": [_beam(1, [0, 0, 0], [1, 0, 0])], "supports": [{"p": [0.1, 0, 0]}]},
    {"plates": [_plate(1, [[0, 0, 0], [1.25, 0, 0], [1.25, 1, 0], [0, 1, 0]])]},
    {"plates": [_plate(1, [[0, 0, 0], [0.5, 0, 0], [0.5, 1, 0], [0, 1, 0]])]},
    {"plates": [_plate(1, [[0, 0, 0], [2, 0, 0], [1, 1, 0], [0, 1, 0]])]},
    {"plates": [_plate(1, [[0, 0, 0], [1, 1, 0], [0, 2, 0], [-1, 1, 0]])]},
])
def test_off_grid_pieces_are_refused(pieces):
    result = solve(pieces)
    assert result["status"] == "invalid" and set(result) == {"status", "message"}


def test_diagonal_beam_across_a_floor_is_joined_at_its_grid_points():
    pieces = {
        "plates": [_floor()],
        "beams": [_beam(2, [0, 0, 0], [2, 2, 0])],
        "supports": [{"id": 3, "p": [x, y, 0], "kind": "fixed"} for x, y in ((0, 0), (2, 0), (0, 2))],
        "loads": [{"id": 4, "p": [2, 2, 0], "f": [0, 0, -5.0e3]}],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["status"] == "ok"
    beam, plate = result["beams"][0], result["plates"][0]
    assert len(beam["points"]) == 5
    for point, disp in zip(beam["points"], beam["disp"]):
        assert point in plate["points"]
        assert disp == plate["disp"][plate["points"].index(point)]
    assert sum(s["force"][2] for s in result["supports"]) == pytest.approx(5.0e3, rel=1e-9)


@pytest.mark.parametrize("a,b", [
    ([0, 0, 0], [2, 1, 0]),          # crosses grid lines between grid points
    ([0.25, 0.5, 0], [0.25, 0.5, 1]),  # ends on the plate between grid points
    ([-1, 0.25, 0], [3, 0.25, 0]),   # runs between two grid rows
    ([0.75, 0.75, -1], [0.75, 0.75, 1]),  # pierces a cell
])
def test_beam_meeting_a_plate_between_grid_points_is_refused(a, b):
    result = solve({"plates": [_floor()], "beams": [_beam(2, a, b)], "supports": [{"p": [0, 0, 0]}]})
    assert result["status"] == "invalid" and set(result) == {"status", "message"}


def test_crossing_between_lattice_points_is_joined_exactly():
    pieces = {
        "beams": [_beam(1, [0, 0, 1], [0.75, 0.25, 1]), _beam(2, [0, 0.25, 1], [0.75, 0, 1])],
        "supports": [{"p": [0, 0, 1]}],
        "loads": [{"p": [0.75, 0, 1], "f": [0, 0, -100.0]}],
        "gravity": False,
    }
    result = solve(pieces)
    assert result["status"] == "ok"
    assert result["supports"][0]["force"][2] == pytest.approx(100.0, rel=1e-9)


def test_pieces_that_share_no_point_are_not_joined():
    # One lattice step apart: clearly separate, and the loose one is refused as unsupported.
    pieces = {
        "beams": [_beam(1, [0, 0, 1], [2, 0, 1]), _beam(2, [1, -1, 1.25], [1, 1, 1.25])],
        "supports": [{"p": [0, 0, 1]}],
    }
    assert solve(pieces)["status"] == "unstable"


def test_crossing_plates_share_their_line_of_nodes():
    wall = _plate(10, [[1, 0, -1], [1, 2, -1], [1, 2, 1], [1, 0, 1]])
    result = solve({
        "plates": [_floor(), wall],
        "supports": [{"p": [1, 0, -1]}, {"p": [1, 2, -1]}, {"p": [1, 1, -1]}],
    })
    assert result["status"] == "ok"
    assert sum(s["force"][2] for s in result["supports"]) == pytest.approx(
        result["mass"] * 9.81, rel=1e-9
    )


def test_many_close_plates_do_not_take_quadratic_time():
    import time

    panels = [
        _plate(k, [[k * 0.5, 0, 0], [k * 0.5, 1, 0], [k * 0.5, 1, 1], [k * 0.5, 0, 1]])
        for k in range(190)
    ]
    # A floor joins them into one part.
    panels.append(_plate(999, [[0, 0, 0], [95, 0, 0], [95, 1, 0], [0, 1, 0]]))
    from anyfegame.solve import build

    started = time.perf_counter()
    build({"plates": panels, "gravity": False})
    assert time.perf_counter() - started < 5.0


# ---------- review findings (Codex round 5) ----------

def test_many_loose_parts_are_refused_before_the_solver_runs(monkeypatch):
    import anyfesolver

    def forbidden(*args, **kwargs):
        raise AssertionError("solver must not run")

    monkeypatch.setattr(anyfesolver, "solve_linear", forbidden)
    beams = [_beam(k, [0, 0.25 * k, 0], [0.5, 0.25 * k, 0]) for k in range(200)]
    loose = solve({"beams": beams})
    assert loose == {"status": "invalid", "message": "Too many separate parts."}
    held = solve({"beams": beams, "supports": [{"p": [0, 0.25 * k, 0]} for k in range(200)]})
    assert held["status"] == "invalid"
    few = solve({"beams": beams[:3], "supports": [{"p": [0, 0, 0]}]})
    assert few["status"] == "unstable" and set(few) == {"status", "message"}


def test_a_few_separate_supported_parts_still_solve():
    beams = [_beam(k, [0, k, 0], [1, k, 0]) for k in range(5)]
    result = solve({"beams": beams, "supports": [{"p": [0, k, 0]} for k in range(5)]})
    assert result["status"] == "ok"
