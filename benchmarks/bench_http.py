"""Time to the shape message and to the final answer over real HTTP.

    .venv\\Scripts\\python.exe benchmarks/bench_http.py [--repeat 7]

Starts its own server on a free port and stops only that process. The edits
are those of bench.py. "/api/solve" is the same edit answered in one message.
"""

from __future__ import annotations

import argparse
import http.client
import json
import socket
import statistics
import subprocess
import sys
import time

from bench import CASES, _shift, edit


def request(port, path, pieces):
    """(ms to the first line, ms to the end, messages)."""
    body = json.dumps(pieces)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        start = time.perf_counter()
        connection.request("POST", path, body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == 200, response.status
        first_line = response.readline()
        first = (time.perf_counter() - start) * 1000.0
        rest = response.read()
        end = (time.perf_counter() - start) * 1000.0
    finally:
        connection.close()
    messages = [json.loads(line) for line in (first_line + rest).splitlines()]
    return first, end, messages


def measure(port, name, kind, repeat):
    """Times of the streamed route, then of the one-message route."""
    firsts, ends, plain = [], [], []
    base = CASES[name]()
    # Each route gets values and positions the other has not used.
    for route, path in enumerate(("/api/solve_stream", "/api/solve")):
        request(port, path, base)
        for n in range(repeat + 1):
            if kind == "load":
                start_from, count = base, 1 + n + route * (repeat + 1)
            else:
                shift = 0.5 * (n + 1) + 12 * route + (24 if kind == "addbeam" else 0)
                start_from, count = _shift(base, -shift), n + 1
                request(port, path, start_from)  # the player was looking at this
            first, end, messages = request(port, path, edit(start_from, kind, count))
            statuses = [m["status"] for m in messages]
            assert statuses == (["ok"] if route else ["shape", "ok"]), (name, kind, messages[-1])
            if not n:
                continue  # warm-up
            if route:
                plain.append(end)
            else:
                firsts.append(first)
                ends.append(end)
    return firsts, ends, plain


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--only", nargs="*", default=list(CASES))
    parser.add_argument("--kinds", nargs="*", default=["load", "support", "addbeam"])
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen([sys.executable, "-m", "anyfegame.server", "--port", str(port)])
    try:
        deadline = time.monotonic() + 120
        while True:
            assert server.poll() is None, "the server stopped"
            try:
                request(port, "/api/solve", CASES["plate2"]())  # also waits for warm-up
                break
            except OSError:
                assert time.monotonic() < deadline, "the server did not start"
                time.sleep(0.2)
        print(f"server pid {server.pid}, port {port}")
        print(f"{'case':8} {'edit':8} {'shape min/med':>15} {'final min/med':>15} {'/api/solve med':>14}")
        for name in args.only:
            for kind in args.kinds:
                firsts, ends, plain = measure(port, name, kind, args.repeat)
                pair = lambda v: f"{min(v):.1f} / {statistics.median(v):.1f}"
                print(f"{name:8} {kind:8} {pair(firsts):>15} {pair(ends):>15} "
                      f"{statistics.median(plain):14.1f}", flush=True)
    finally:
        server.terminate()
        server.wait(timeout=30)
    # A venv's python.exe starts the interpreter as a child, which ends a moment later.
    deadline = time.monotonic() + 15
    while listening(port) and time.monotonic() < deadline:
        time.sleep(0.2)
    print(f"PORT {port} STILL OPEN" if listening(port) else "server stopped")


def listening(port):
    with socket.socket() as probe:
        probe.settimeout(2)
        return probe.connect_ex(("127.0.0.1", port)) == 0


if __name__ == "__main__":
    main()
