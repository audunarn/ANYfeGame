"""Local server: serves the browser game and solves on request."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.requests import ClientDisconnect

from . import __version__
from .sections import DEFAULT_MATERIAL, DEFAULT_SECTION, MATERIALS, SECTIONS
from .solve import solve, warm_up

WEB = Path(__file__).parent / "web"
MAX_BODY = 2_000_000  # bytes
UPLOAD_SECONDS = 10.0  # longest a request may take to arrive
MAX_PENDING = 4  # streamed solves running or waiting at one time

app = FastAPI(title="ANYfeGame", version=__version__)

# Compile and load the solver kernels in the background so the first plate is not slow.
# The very first run on a machine compiles them once (about half a minute).
threading.Thread(target=warm_up, name="anyfegame-warm-up", daemon=True).start()


@app.get("/api/info")
def info() -> dict[str, Any]:
    import anyfesolver

    return {
        "version": __version__,
        "solver": anyfesolver.__version__,
        "default_section": DEFAULT_SECTION,
        "default_material": DEFAULT_MATERIAL,
        "sections": [
            {"name": name, "label": s["label"], "shape": s["shape"], "width": s["width"]}
            for name, s in SECTIONS.items()
        ],
        "materials": [
            {"name": name, "label": m["label"], "fy": m["fy"]} for name, m in MATERIALS.items()
        ],
    }


async def _read_pieces(request: Request) -> tuple[Any, dict[str, Any] | None]:
    """The pieces of a request, or the refusal to answer with."""
    # The body is parsed here: every bad request gets a plain refusal, never an error page.
    body = bytearray()

    async def receive() -> bool:
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > MAX_BODY:
                return False
        return True

    try:
        if not await asyncio.wait_for(receive(), UPLOAD_SECONDS):
            return None, {"status": "invalid", "message": "The model file is too large."}
    except (TimeoutError, asyncio.TimeoutError, ClientDisconnect):
        return None, {"status": "invalid", "message": "The request did not arrive."}
    try:
        pieces = json.loads(bytes(body))
    except (ValueError, RecursionError):
        return None, {"status": "invalid", "message": "The request is not readable."}
    return pieces, None


@app.post("/api/solve")
async def api_solve(request: Request) -> dict[str, Any]:
    pieces, refusal = await _read_pieces(request)
    return refusal or await run_in_threadpool(solve, pieces)


_FAILED = {"status": "error", "message": "The solver failed."}


def _line(message: dict[str, Any]) -> bytes:
    text = json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return (text + "\n").encode("utf-8")


class _Jobs:
    """Counts the solves that are running or waiting, up to a limit."""

    def __init__(self, limit: int):
        self.limit = limit
        self.count = 0
        self.lock = threading.Lock()

    def take(self) -> bool:
        with self.lock:
            if self.count >= self.limit:
                return False
            self.count += 1
            return True

    def give_back(self) -> None:
        with self.lock:
            self.count -= 1


_JOBS = _Jobs(MAX_PENDING)
_TURN = threading.Lock()  # streamed solves run one at a time, in this queue
_BUSY = {"status": "error", "message": "The solver is busy. Change something to try again."}


def _run_solve(pieces: Any, put: Any, abandoned: threading.Event) -> None:
    """Solve and hand the messages to ``put``; nothing to do if no one is waiting."""
    with _TURN:
        # Asked after waiting: the client may have left in the meantime.
        if abandoned.is_set():
            return
        answer = _FAILED
        try:
            answer = solve(pieces, on_shape=put)
        except Exception:
            logging.getLogger(__name__).exception("solve failed")
        finally:
            put(answer)  # the stream always ends


def _start(loop: asyncio.AbstractEventLoop, work: Any, jobs: _Jobs) -> bool:
    """Run ``work`` in a thread. Its place is given back however it ends, or if it never starts."""
    try:
        future = loop.run_in_executor(None, work)
    except RuntimeError:  # no thread to be had, or the server is shutting down
        jobs.give_back()
        return False
    future.add_done_callback(lambda _: jobs.give_back())  # also when cancelled unstarted
    return True


class _Answer(StreamingResponse):
    """Marks the solve as abandoned when the response ends, even before its body began."""

    def __init__(self, content: Any, abandoned: threading.Event):
        super().__init__(content, media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})
        self.abandoned = abandoned

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.abandoned.set()


@app.post("/api/solve_stream")
async def api_solve_stream(request: Request) -> StreamingResponse:
    """One solve, answered as lines of JSON.

    Any number of ``"shape"`` messages (the later one counts), then exactly one
    final message: what ``/api/solve`` would answer. The solve runs in its own
    thread and only queues messages, so a slow or vanished client never holds
    the solve lock; the thread finishes and is given back either way.
    """
    pieces, refusal = await _read_pieces(request)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def put(message: dict[str, Any]) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, message)
        except RuntimeError:  # the server is shutting down
            pass

    abandoned = threading.Event()
    jobs = _JOBS

    def work() -> None:
        _run_solve(pieces, put, abandoned)

    if refusal is not None:
        queue.put_nowait(refusal)
    elif not (jobs.take() and _start(loop, work, jobs)):
        queue.put_nowait(_BUSY)

    async def lines():
        while True:
            message = await queue.get()
            final = message.get("status") != "shape"
            try:
                data = _line(message)
            except (TypeError, ValueError):
                data, final = _line(_FAILED), True
            yield data
            if final:
                return

    return _Answer(lines(), abandoned)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


app.mount("/", StaticFiles(directory=WEB), name="web")


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="ANYfeGame local server")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    args = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
