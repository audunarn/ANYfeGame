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
from .sections import DEFAULT_MATERIAL, DEFAULT_SECTION, MATERIALS, SECTIONS
from .solve import solve

WEB = Path(__file__).parent / "web"

app = FastAPI(title="ANYfeGame", version=__version__)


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
