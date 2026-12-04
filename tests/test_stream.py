"""Shape first, final answer second: /api/solve_stream and its browser parser."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from anyfegame import server
from anyfegame import solve as module
from anyfegame.server import app
from anyfegame.solve import solve

SHAPE_KEYS = {"status", "beams", "plates", "max_displacement", "mass"}
BEAM_KEYS = {"id", "section", "material", "points", "disp"}
PLATE_KEYS = {"id", "material", "thickness", "nx", "ny", "points", "disp"}


@pytest.fixture(autouse=True)
def empty_cache():
    module._CACHE.clear()
    yield
    module._CACHE.clear()


def _table(load=-1.0e4) -> dict:
    corners = [[0, 0], [2, 0], [2, 2], [0, 2]]
    return {
        "beams": [
            {"id": i + 1, "a": [x, y, 0], "b": [x, y, 2], "section": "shs200x8", "material": "steel"}
            for i, (x, y) in enumerate(corners)
        ],
        "plates": [{"id": 9, "corners": [[x, y, 2] for x, y in corners], "thickness": 0.02,
                    "material": "steel", "q": 2000.0}],
        "supports": [{"id": 20 + i, "p": [x, y, 0], "kind": "fixed"}
                     for i, (x, y) in enumerate(corners)],
        "loads": [{"id": 30, "p": [1, 1, 2], "f": [500.0, -200.0, load]}],
        "gravity": True,
    }


def _stream(pieces=None, content=None) -> list[dict]:
    kwargs = {"content": content} if content is not None else {"json": pieces}
    response = TestClient(app).post("/api/solve_stream", **kwargs)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert response.text.endswith("\n")
    return [json.loads(line) for line in response.text.split("\n")[:-1]]


def _timeless(answer: dict) -> dict:
    return {k: v for k, v in answer.items() if k != "solve_seconds"}


def _check_shape(shape: dict, final: dict) -> None:
    assert set(shape) == SHAPE_KEYS and shape["status"] == "shape"
    for name, keys in (("beams", BEAM_KEYS), ("plates", PLATE_KEYS)):
        assert all(set(item) == keys for item in shape[name])
        assert shape[name] == [{k: item[k] for k in keys} for item in final[name]]
    assert shape["max_displacement"] == final["max_displacement"]
    assert shape["mass"] == final["mass"]


@pytest.mark.parametrize("reuse", [True, False])
def test_solve_with_a_callback_answers_the_same_bits(reuse):
    plain = solve(_table(), reuse=reuse)
    module._CACHE.clear()
    shapes: list = []
    answer = solve(_table(), reuse=reuse, on_shape=shapes.append)
    assert json.dumps(_timeless(answer)) == json.dumps(_timeless(plain))
    assert len(shapes) == 1
    _check_shape(shapes[0], answer)


def test_the_shape_comes_before_stresses_and_reactions(monkeypatch):
    order: list = []
    for name in ("_beam_stresses", "_plate_stresses", "_reactions"):
        real = getattr(module, name)
        monkeypatch.setattr(
            module, name, lambda *a, _r=real, _n=name, **k: (order.append(_n), _r(*a, **k))[1]
        )
    solve(_table(), on_shape=lambda shape: order.append("shape"))
    assert order[0] == "shape" and len(order) > 3


def test_stream_is_a_shape_and_then_the_answer_of_solve():
    for load in (-1.0e4, -3.0e4):  # a fresh structure, then a kept one
        shape, final = _stream(_table(load))
        _check_shape(shape, final)
        assert final["status"] == "ok"
        assert _timeless(final) == _timeless(json.loads(json.dumps(solve(_table(load)))))


def _loose() -> dict:
    pieces = _table()
    pieces["supports"] = []
    return pieces


@pytest.mark.parametrize("pieces", [{"beams": []}, _loose(), {"beams": 3}, []])
def test_a_refusal_before_the_shape_is_the_only_message(pieces):
    messages = _stream(pieces)
    assert messages == [solve(pieces)]
    assert set(messages[0]) == {"status", "message"}


def test_an_unreadable_body_is_the_only_message():
    (message,) = _stream(content=b"{oops")
    assert set(message) == {"status", "message"} and message["status"] == "invalid"
    (message,) = _stream(content=b" " * (server.MAX_BODY + 1))
    assert message == {"status": "invalid", "message": "The model file is too large."}


def test_a_refusal_after_the_shape_carries_no_numbers(monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(module, "_reactions", broken)
    # The kept route and then the fresh solve both get as far as the shape.
    first, second, final = _stream(_table())
    assert first["status"] == second["status"] == "shape"
    assert set(first) == set(second) == SHAPE_KEYS
    assert final == {"status": "unstable", "message": "Solver refused: boom"}
    assert not module._CACHE.entries


def test_a_kept_route_refusal_is_still_settled_by_the_fresh_solve(monkeypatch):
    real, calls = module._reactions, []

    def once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("only the first")
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "_reactions", once)
    first, second, final = _stream(_table())
    assert first["status"] == second["status"] == "shape" and final["status"] == "ok"
    _check_shape(second, final)


def test_an_exception_ends_the_stream_with_a_refusal(monkeypatch):
    def explode(pieces, *, on_shape):
        on_shape({"status": "shape"})
        raise MemoryError("secret detail")

    monkeypatch.setattr(server, "solve", explode)
    assert _stream(_table()) == [{"status": "shape"}, server._FAILED]


def test_a_final_answer_that_is_not_json_becomes_a_refusal(monkeypatch):
    monkeypatch.setattr(server, "solve", lambda p, *, on_shape: {"status": "ok", "x": float("nan")})
    assert _stream(_table()) == [server._FAILED]


def _drive(send, body: bytes):
    """Call the app as a server would, with our own ``send``."""
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/api/solve_stream",
        "raw_path": b"/api/solve_stream", "query_string": b"", "root_path": "",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 80),
    }

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    return app(scope, receive, send)


def _lock_comes_free() -> bool:
    if not module._SOLVE_LOCK.acquire(timeout=30):
        return False
    module._SOLVE_LOCK.release()
    return True


def test_the_shape_is_sent_while_the_stresses_are_still_being_worked_out(monkeypatch):
    release = threading.Event()
    real = module._beam_stresses

    def held(*args):
        assert release.wait(30)
        return real(*args)

    monkeypatch.setattr(module, "_beam_stresses", held)
    seen: list = []

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            seen.append((json.loads(message["body"])["status"], release.is_set()))
            release.set()

    asyncio.run(asyncio.wait_for(_drive(send, json.dumps(_table()).encode()), 60))
    assert seen == [("shape", False), ("ok", True)]


def test_a_client_that_stops_reading_does_not_hold_the_solve_lock():
    async def run():
        stuck = asyncio.Event()

        async def send(message):
            if message["type"] == "http.response.body":
                stuck.set()
                await asyncio.Event().wait()  # never reads on

        task = asyncio.create_task(_drive(send, json.dumps(_table()).encode()))
        await asyncio.wait_for(stuck.wait(), 60)
        assert await asyncio.to_thread(_lock_comes_free)
        other = await asyncio.wait_for(asyncio.to_thread(solve, _table(-2.0e4)), 60)
        assert other["status"] == "ok" and not task.done()
        task.cancel()

    asyncio.run(run())


def test_a_disconnect_leaves_no_lock_and_no_unfinished_solve(monkeypatch):
    finished = threading.Event()
    real = server.solve

    def watched(*args, **kwargs):
        try:
            return real(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(server, "solve", watched)

    async def send(message):
        if message["type"] == "http.response.body":
            raise OSError("client gone")

    with pytest.raises(Exception):
        asyncio.run(_drive(send, json.dumps(_table()).encode()))
    assert finished.wait(60)
    assert _lock_comes_free()
    assert solve(_table())["status"] == "ok"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
def test_browser_stream_parser():
    script = Path(__file__).with_name("stream_test.mjs")
    done = subprocess.run(["node", "--test", str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]


# ---------- review findings: bounded work and uploads ----------

def test_waiting_solves_are_limited_and_abandoned_ones_are_skipped(monkeypatch):
    gate, calls = threading.Event(), []

    def slow(pieces, **_kwargs):
        calls.append(1)
        gate.wait(10)
        return {"status": "ok", "message": ""}

    monkeypatch.setattr(server, "solve", slow)
    jobs = server._Jobs(limit=2)
    answers: list = []
    assert jobs.take() and jobs.take()
    assert not jobs.take()
    jobs.give_back()
    jobs.give_back()
    abandoned = threading.Event()
    abandoned.set()
    server._run_solve({}, answers.append, abandoned)
    assert calls == [] and answers == []
    gate.set()
    server._run_solve({}, answers.append, threading.Event())
    assert calls == [1] and answers[-1]["status"] == "ok"


def test_a_full_server_answers_busy_without_solving(monkeypatch):
    monkeypatch.setattr(server, "_JOBS", server._Jobs(limit=0))
    messages = _stream(_table())
    assert [m["status"] for m in messages] == ["error"]
    assert set(messages[0]) == {"status", "message"}


@pytest.mark.parametrize("end", ["disconnect", "stall"])
def test_an_upload_that_never_finishes_is_refused(monkeypatch, end):
    from starlette.requests import Request

    monkeypatch.setattr(server, "UPLOAD_SECONDS", 0.2)
    sent = []

    async def receive():
        if not sent:
            sent.append(1)
            return {"type": "http.request", "body": b'{"beams"', "more_body": True}
        if end == "disconnect":
            return {"type": "http.disconnect"}
        await asyncio.sleep(30)

    request = Request({"type": "http", "method": "POST", "headers": []}, receive)
    pieces, refusal = asyncio.run(asyncio.wait_for(server._read_pieces(request), 5))
    assert pieces is None and refusal["status"] == "invalid"


def test_a_solve_abandoned_while_waiting_its_turn_is_skipped(monkeypatch):
    calls: list = []
    monkeypatch.setattr(server, "solve", lambda *a, **k: calls.append(1) or {"status": "ok", "message": ""})
    abandoned = threading.Event()
    server._TURN.acquire()
    try:
        waiting = threading.Thread(target=server._run_solve, args=({}, lambda m: None, abandoned))
        waiting.start()
        waiting.join(0.2)
        abandoned.set()
    finally:
        server._TURN.release()
    waiting.join(5)
    assert not waiting.is_alive() and calls == []


def test_a_response_that_fails_before_its_body_still_abandons_the_solve():
    abandoned = threading.Event()

    async def body():
        yield b"x"

    async def send(message):
        raise OSError("gone")

    async def receive():
        return {"type": "http.disconnect"}

    response = server._Answer(body(), abandoned)
    with pytest.raises(BaseException):
        asyncio.run(response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send))
    assert abandoned.is_set()


def test_a_solve_that_cannot_be_started_gives_its_place_back(monkeypatch):
    jobs = server._Jobs(limit=1)
    monkeypatch.setattr(server, "_JOBS", jobs)

    def refuse(*_args, **_kwargs):
        raise RuntimeError("cannot start new thread")

    class NoThreads:
        run_in_executor = staticmethod(refuse)

    assert jobs.take()
    assert server._start(NoThreads(), lambda: None, jobs) is False
    assert jobs.count == 0

    async def cancelled():
        loop = asyncio.get_running_loop()
        unstarted = loop.create_future()

        class Queued:
            run_in_executor = staticmethod(lambda *_: unstarted)

        assert jobs.take() and server._start(Queued(), lambda: None, jobs)
        unstarted.cancel()
        await asyncio.sleep(0)

    asyncio.run(cancelled())
    assert jobs.count == 0
