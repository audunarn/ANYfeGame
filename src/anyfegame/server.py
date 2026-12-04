"""Local server: serves the browser game and solves on request."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .sections import SECTION_LABELS, SECTIONS, STEEL
from .solve import solve

WEB = Path(__file__).parent / "web"

app = FastAPI(title="ANYfeGame", version=__version__)


@app.get("/api/info")
def info() -> dict[str, Any]:
    import anyfesolver

    return {
        "version": __version__,
        "solver": anyfesolver.__version__,
        "fy": STEEL["fy"],
        "sections": [
            {"name": name, "label": SECTION_LABELS[name], "width": SECTIONS[name]["width"]}
            for name in SECTIONS
        ],
    }


@app.post("/api/solve")
def api_solve(pieces: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return solve(pieces)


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
