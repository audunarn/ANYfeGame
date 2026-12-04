"""Time whole solve() calls for the edits a player makes.

    .venv\Scripts\python.exe benchmarks/bench.py [--repeat 7] [--only plate6]

Every measured call gets pieces it has not seen before in the way the edit
kind says: "cold" is a structure never solved, "load" changes only a load
value, "support" changes only a support kind, "addbeam" adds one beam.
Times are wall-clock milliseconds, minimum and median.
"""

from __future__ import annotations

import argparse
import copy
import statistics
import time

from anyfegame.solve import solve, warm_up


def _beam(i, a, b, section="shs200x8"):
    return {"id": i, "a": a, "b": b, "section": section, "material": "steel"}


def _pieces(beams, plates=(), supports=(), loads=()):
    return {
        "beams": beams,
        "plates": list(plates),
        "supports": [{"id": 1000 + i, "p": p, "kind": "fixed"} for i, p in enumerate(supports)],
        "loads": [{"id": 2000 + i, "p": p, "f": f} for i, (p, f) in enumerate(loads)],
        "gravity": True,
    }


def portal():
    beams = [
        _beam(1, [0, 0, 0], [0, 0, 3]),
        _beam(2, [4, 0, 0], [4, 0, 3]),
        _beam(3, [0, 0, 3], [4, 0, 3]),
    ]
    return _pieces(beams, supports=[[0, 0, 0], [4, 0, 0]], loads=[([0, 0, 3], [5e3, 0, -2e4])])


def plate_on_legs(side):
    corners = [[0, 0], [side, 0], [side, side], [0, side]]
    beams = [_beam(i + 1, [x, y, 0], [x, y, 3]) for i, (x, y) in enumerate(corners)]
    plate = {
        "id": 9, "corners": [[x, y, 3] for x, y in corners],
        "thickness": 0.02, "material": "steel", "q": 2000.0,
    }
    return _pieces(
        beams, [plate], supports=[[x, y, 0] for x, y in corners],
        loads=[([side / 2, side / 2, 3], [0, 0, -1e4])],
    )


def frame(nx=4, ny=4, nz=4, bay=2.0):
    """A space frame; 5x5 columns, 4 storeys gives 260 beams."""
    beams, supports = [], []
    def add(a, b):
        beams.append(_beam(len(beams) + 1, a, b))
    for k in range(nz + 1):
        z = k * bay
        for j in range(ny + 1):
            for i in range(nx + 1):
                x, y = i * bay, j * bay
                if k == 0:
                    supports.append([x, y, z])
                    add([x, y, 0], [x, y, bay])
                    continue
                if k < nz:
                    add([x, y, z], [x, y, z + bay])
                if i < nx:
                    add([x, y, z], [x + bay, y, z])
                if j < ny:
                    add([x, y, z], [x, y + bay, z])
    top = nz * bay
    return _pieces(beams, supports=supports, loads=[([0, 0, top], [1e4, 0, -1e4])])


CASES = {
    "portal": portal,
    "plate2": lambda: plate_on_legs(2.0),
    "plate6": lambda: plate_on_legs(6.0),
    "frame": frame,
}


def _shift(pieces, dx):
    out = copy.deepcopy(pieces)
    for b in out["beams"]:
        b["a"][0] += dx
        b["b"][0] += dx
    for p in out["plates"]:
        for c in p["corners"]:
            c[0] += dx
    for s in out["supports"] + out["loads"]:
        s["p"][0] += dx
    return out


def edit(base, kind, n):
    """The pieces after an edit of this kind of ``base`` (n numbers the repetition)."""
    out = copy.deepcopy(base)
    if kind == "load":
        out["loads"][0]["f"][2] -= 100.0 * n
    elif kind == "support":
        out["supports"][0]["kind"] = "pinned"
    elif kind == "addbeam":
        # A stub standing out from the first column top.
        top = out["beams"][0]["b"]
        out["beams"].append(_beam(5000, list(top), [top[0] - 0.5, top[1], top[2]]))
    return out


def measure(name, kind, repeat):
    times = []
    base = CASES[name]()
    solve(base)
    for n in range(0, repeat + 1):
        # "cold", "support" and "addbeam" get a structure that no earlier repetition had.
        if kind == "cold":
            pieces = _shift(base, 0.5 * (n + 1))
        else:
            start_from = base if kind == "load" else _shift(base, -0.5 * (n + 1) - (20 if kind == "addbeam" else 0))
            solve(start_from)  # the player was looking at this
            pieces = edit(start_from, kind, n + 1)
        start = time.perf_counter()
        answer = solve(pieces)
        elapsed = (time.perf_counter() - start) * 1000.0
        assert answer["status"] == "ok", (name, kind, answer["message"])
        if n:  # the first is warm-up
            times.append(elapsed)
    return min(times), statistics.median(times), answer["dofs"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--only", nargs="*", default=list(CASES))
    parser.add_argument("--kinds", nargs="*", default=["cold", "load", "support", "addbeam"])
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    warm_up()
    print(f"{'case':8} {'edit':8} {'beams':>5} {'dofs':>6} {'min ms':>8} {'median':>8}")
    for name in args.only:
        for kind in args.kinds:
            low, mid, dofs = measure(name, kind, args.repeat)
            print(f"{name:8} {kind:8} {len(CASES[name]()['beams']):5} {dofs:6} {low:8.1f} {mid:8.1f}", flush=True)


if __name__ == "__main__":
    main()
