# ANYfeGame

Game-style 3D structure builder in the browser, with live results from ANYfeSolver.

Run:

    .venv\Scripts\python.exe -m anyfegame.server

then open http://127.0.0.1:8765 (set `PORT` or `--port` for another port).

Test:

    .venv\Scripts\python.exe -m pytest -q

State (0.0.1): beams (square and circular hollow sections, steel or aluminium), a move tool, save/open files, fixed and pinned supports, point
loads, gravity, linear static. The server is stateless: the browser owns the
pieces and posts them to `/api/solve`. A structure the solver cannot solve is
reported as unstable with no numbers. three.js 0.160.0 (MIT) is vendored in `src/anyfegame/web/vendor`.
