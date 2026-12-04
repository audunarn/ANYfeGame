"""Local server: serves the browser game and solves on request."""

from __future__ import annotations

import argparse
import json
import os
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .sections import DEFAULT_MATERIAL, DEFAULT_SECTION, MATERIALS, SECTIONS
from .solve import solve, warm_up

WEB = Path(__file__).parent / "web"
MAX_BODY = 2_000_000  # bytes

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


@app.post("/api/solve")
async def api_solve(request: Request) -> dict[str, Any]:
    # The body is parsed here: every bad request gets a plain refusal, never an error page.
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY:
            return {"status": "invalid", "message": "The model file is too large."}
    try:
        pieces = json.loads(bytes(body))
    except (ValueError, RecursionError):
        return {"status": "invalid", "message": "The request is not readable."}
    return await run_in_threadpool(solve, pieces)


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
