# ANYfeGame

Game-style 3D structure builder in the browser, with live results from ANYfeSolver.

Run:

    .venv\Scripts\python.exe -m anyfegame.server

then open http://127.0.0.1:8765 (set `PORT` or `--port` for another port).

Test:

    .venv\Scripts\python.exe -m pytest -q

State (0.1.0):

- Pieces: beams (square and circular hollow sections, steel or aluminium), flat
  plates (floors and walls, with an optional load per m2), fixed and pinned
  supports, point loads, gravity. Linear static.
- Tools: beam, supports, load, erase, move, plate; undo; save/open files.
- Challenges: bridge, mast and wall crane, scored by mass.
- The server is stateless: the browser owns the pieces and posts them to
  `/api/solve`.
- Grid rules: every point is on a 0.25 m lattice; plates are rectangles along
  the axes, corners on the 0.5 m grid, sides at least 1 m. Connections are
  decided exactly: what shares a point is joined. A beam may meet a plate only
  at the plate's grid points. Connections on a beam closer than 1 mm, parts
  without a support and more than 50 separate parts are refused. A refusal
  carries no numbers.
- Beam utilisation is an upper bound from the section forces (see `solve.py`);
  plate utilisation is the solver's von Mises stress at its sampling points.
- numba is required: without it the plate kernels run about 60 times slower.
  The first plate solved on a machine compiles them once (about half a minute).
- three.js 0.160.0 (MIT) is vendored in `src/anyfegame/web/vendor`.

Measured on the development PC (rebuild and solve per change): 3-beam frame
11 ms; 2x2 m plate on legs 0.1 s; 6x6 m plate on legs (1158 DOF) 0.6 s;
310-beam frame (12444 DOF) about 0.8 s.
