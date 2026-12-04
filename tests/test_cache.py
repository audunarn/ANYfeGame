"""The kept-structure route must answer exactly as a fresh solve does."""

from __future__ import annotations

import copy
import json
import math
import threading

import pytest

from anyfegame import solve as solve_module
from anyfegame.cache import StructureCache
from anyfegame.solve import solve


@pytest.fixture(autouse=True)
def empty_cache():
    solve_module._CACHE.clear()
    yield
    solve_module._CACHE.clear()


def _table() -> dict:
    corners = [[0, 0], [2, 0], [2, 2], [0, 2]]
    return {
        "beams": [
            {"id": i + 1, "a": [x, y, 0], "b": [x, y, 2], "section": "shs200x8", "material": "steel"}
            for i, (x, y) in enumerate(corners)
        ],
        "plates": [
            {"id": 9, "corners": [[x, y, 2] for x, y in corners], "thickness": 0.02,
             "material": "steel", "q": 2000.0}
        ],
        "supports": [
            {"id": 20 + i, "p": [x, y, 0], "kind": "fixed"} for i, (x, y) in enumerate(corners)
        ],
        "loads": [{"id": 30, "p": [1, 1, 2], "f": [500.0, -200.0, -1.0e4]}],
        "gravity": True,
    }


def _changed(change) -> dict:
    pieces = _table()
    change(pieces)
    return pieces


CHANGES = {
    "same": lambda p: None,
    "load value": lambda p: p["loads"][0].update(f=[-300.0, 900.0, -2.5e4]),
    "plate load": lambda p: p["plates"][0].update(q=7500.0),
    "no loads": lambda p: (p["loads"].clear(), p["plates"][0].update(q=0.0), p.update(gravity=False)),
    "load moved": lambda p: p["loads"][0].update(p=[0.5, 1.0, 2.0]),
    "load added": lambda p: p["loads"].append({"id": 31, "p": [0, 0, 2], "f": [0, 0, -3.0e3]}),
    "gravity off": lambda p: p.update(gravity=False),
    "support kind": lambda p: p["supports"][0].update(kind="pinned"),
    "support moved": lambda p: p["supports"][0].update(p=[0.0, 0.0, 0.5]),
    "support removed": lambda p: p["supports"].pop(),
    "thickness": lambda p: p["plates"][0].update(thickness=0.012),
    "section": lambda p: p["beams"][0].update(section="shs100x5"),
    "plate material": lambda p: p["plates"][0].update(material="aluminium"),
    "beam material": lambda p: p["beams"][1].update(material="aluminium"),
    "beam added": lambda p: p["beams"].append(
        {"id": 8, "a": [0, 0, 2], "b": [-1, 0, 2], "section": "shs100x5", "material": "steel"}
    ),
    "pieces renumbered": lambda p: (p["beams"][0].update(id=101), p["supports"][0].update(id="a")),
}


# Entries that share a size: a moment that is zero up to rounding is judged
# against the reactions as a whole, not against itself.
QUANTITY = {"force": "reaction", "moment": "reaction", "disp": "disp", "util": "util"}


def _numbers(value, name=None):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _numbers(item, QUANTITY.get(key, key))
    elif isinstance(value, list):
        for item in value:
            yield from _numbers(item, name)
    elif isinstance(value, float) and name != "solve_seconds":
        yield name, abs(value)


def _assert_same(answer, fresh):
    """Equal structure and text; numbers to 1e-9 of the largest of their quantity."""
    scales: dict = {}
    for name, value in _numbers(fresh):
        scales[name] = max(value, scales.get(name, 0.0))

    def walk(a, b, name, path):
        if isinstance(b, dict):
            assert isinstance(a, dict) and a.keys() == b.keys(), path
            for key in b:
                if key != "solve_seconds":
                    walk(a[key], b[key], QUANTITY.get(key, key), f"{path}.{key}")
        elif isinstance(b, list):
            assert isinstance(a, list) and len(a) == len(b), path
            for index, (x, y) in enumerate(zip(a, b)):
                walk(x, y, name, f"{path}[{index}]")
        elif isinstance(b, float):
            assert abs(a - b) <= 1e-9 * scales[name], (path, a, b)
        else:
            assert a == b, path

    walk(answer, fresh, None, "answer")


@pytest.mark.parametrize("name", CHANGES)
def test_edit_after_a_kept_structure_equals_a_fresh_solve(name):
    assert solve(_table())["status"] == "ok"
    pieces = _changed(CHANGES[name])
    fresh = solve(pieces, reuse=False)
    first = solve(pieces)
    again = solve(pieces)
    _assert_same(first, fresh)
    _assert_same(again, fresh)
    # A miss and a hit of the same request give the same bits.
    first.pop("solve_seconds", None), again.pop("solve_seconds", None)
    assert json.dumps(first) == json.dumps(again)


@pytest.mark.parametrize(
    "name, same_structure",
    [("load value", True), ("plate load", True), ("gravity off", True), ("pieces renumbered", True),
     ("support kind", False), ("thickness", False), ("section", False), ("plate material", False),
     ("beam material", False), ("beam added", False), ("load moved", True)],
)
def test_what_shares_a_kept_structure(name, same_structure):
    solve(_table())
    hits = solve_module._CACHE.hits
    solve(_changed(CHANGES[name]))
    assert solve_module._CACHE.hits - hits == int(same_structure)


def test_many_load_changes_in_a_row_stay_equal_to_fresh():
    for step in range(12):
        pieces = _table()
        pieces["loads"][0]["f"][2] = -1.0e3 * (step % 5 + 1)
        pieces["gravity"] = step % 3 != 0
        _assert_same(solve(pieces), solve(pieces, reuse=False))


def _portal(kind="fixed", force=(5.0e3, 0.0, -2.0e4)):
    def beam(i, a, b):
        return {"id": i, "a": a, "b": b, "section": "shs200x8", "material": "steel"}

    return {
        "beams": [beam(1, [0, 0, 0], [0, 0, 3]), beam(2, [4, 0, 0], [4, 0, 3]),
                  beam(3, [0, 0, 3], [4, 0, 3])],
        "supports": [{"id": 4, "p": [0, 0, 0], "kind": kind}, {"id": 5, "p": [4, 0, 0], "kind": kind}],
        "loads": [{"id": 6, "p": [0, 0, 3], "f": list(force)}],
        "gravity": True,
    }


def test_refusals_are_the_same_carry_no_numbers_and_are_not_kept():
    solve(_portal())
    loose = _portal()
    loose["beams"].append(
        {"id": 7, "a": [10, 0, 0], "b": [11, 0, 0], "section": "shs200x8", "material": "steel"}
    )
    off = _portal()
    off["loads"][0]["p"] = [9, 9, 9]
    for pieces in (_portal("pinned"), loose, off, {"beams": []}):
        fresh = solve(pieces, reuse=False)
        assert fresh["status"] != "ok" and set(fresh) == {"status", "message"}
        for _ in range(2):
            assert solve(pieces) == fresh
    assert len(solve_module._CACHE.entries) == 1


def test_a_failure_drops_the_structure(monkeypatch):
    solve(_table())

    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(solve_module, "_reactions", broken)
    answer = solve(_table())
    assert answer == {"status": "unstable", "message": "Solver refused: boom"}
    assert not solve_module._CACHE.entries


def test_cache_is_bounded_by_count_and_size():
    solve_module._CACHE.max_entries, kept = 2, solve_module._CACHE.max_entries
    try:
        for thickness in (0.01, 0.012, 0.015, 0.02):
            pieces = _table()
            pieces["plates"][0]["thickness"] = thickness
            solve(pieces)
        assert len(solve_module._CACHE.entries) == 2
    finally:
        solve_module._CACHE.max_entries = kept

    class Fake:
        def __init__(self, dofs):
            self.dofs, self.closed = dofs, False

        def close(self):
            self.closed = True

    cache = StructureCache(max_entries=10, max_total_dofs=100)
    big, a, b = Fake(101), Fake(60), Fake(60)
    cache.keep("big", big)
    cache.keep("a", a)
    cache.keep("b", b)
    assert big.closed and a.closed and not b.closed and list(cache.entries) == ["b"]


def test_concurrent_solves_get_their_own_answers():
    requests = []
    for index in range(6):
        pieces = _portal(force=(1.0e3 * (index + 1), 0.0, -1.0e4))
        if index % 2:
            pieces["beams"][2]["section"] = "shs100x5"
        requests.append(pieces)
    expected = [solve(copy.deepcopy(p), reuse=False) for p in requests]
    answers: list = [None] * len(requests)

    def work(i):
        for _ in range(5):
            answers[i] = solve(requests[i])

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(requests))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    for answer, fresh in zip(answers, expected):
        _assert_same(answer, fresh)


def test_a_refusal_on_the_kept_route_is_settled_by_a_fresh_solve():
    """Review finding: loads that cancel own weight were refused only on the kept route."""
    from anyfegame import solve as module

    def pieces(force):
        return {
            "beams": [{"a": [0, 0, 0], "b": [0, 0, 0.75], "section": "shs60x4", "material": "steel"}],
            "supports": [{"p": [0, 0, 0]}, {"p": [0, 0, 0.75]}],
            "loads": [{"p": [0, 0, 0.25], "f": force}],
            "gravity": True,
        }

    module.solve(pieces([0, 0, -1]))
    awkward = pieces([5e-324, 0, 25.87485600000001])
    fresh = module.solve(awkward, reuse=False)
    kept = module.solve(awkward)
    assert fresh["status"] == "ok"
    assert kept["status"] == fresh["status"]


def test_a_late_refusal_leaves_nothing_kept(monkeypatch):
    from anyfegame import solve as module

    pieces = {"beams": [{"a": [0, 0, 0], "b": [0, 0, 2]}], "supports": [{"p": [0, 0, 0]}]}
    monkeypatch.setattr(module, "_reactions", lambda *a, **k: {1: __import__("numpy").full(6, float("nan"))})
    result = module.solve(pieces)
    assert result["status"] == "unstable" and set(result) == {"status", "message"}
    assert not module._CACHE.entries
