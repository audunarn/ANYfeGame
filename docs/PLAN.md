# ANYfeGame plan and state

Updated 2026-12-04.

## Done
G0-G4: beams, plates, supports, loads, gravity, move tool, save/open, challenges.
Eight Codex review rounds; the last one has no high or medium findings. One low
is open: an empty string in the v2 autosave hides an older v1 save (the v1 data
stays in storage).

Owner decision 2026-12-04 after review round 4: build on a grid. Points on a
0.25 m lattice, plate corners on 0.5 m, connections by exact arithmetic with no
tolerances; this replaced the tolerance-based rules of rounds 1-3. Rotated
plates and off-grid coordinates are gone.

Contract points still to confirm: utilisation is an engineering check, not a
certified peak stress; own weight is applied at the nodes.

## Next: G5 real time (owner requirement 2026-12-04)
"This is a game. Close to real-time solves are needed. Presolving, warming,
premeshing etc."

Baseline on the development PC (min of 5, whole `solve()` per change):
- 3-beam portal: about 11 ms
- 2x2 m plate on legs (294 DOF): 95 ms
- 6x6 m plate on legs (1158 DOF): 918 ms before the grid rewrite, 430 ms after
- 310-beam frame (12444 DOF): about 850 ms

Where the 6x6 plate time goes:
- On a model that already exists: solve_linear 146 ms (assembly 148, factor 9),
  shell stress 191 ms, reactions 43 ms, build 44 ms: about 430 ms.
- A freshly built model costs about twice that: first-use set-up of the
  qualified shell elements is repeated on every edit.
- A session re-solve with gravity still took 130-190 ms: the load vector is
  rebuilt over all shells.
- 310-beam frame: assembly 234 ms, beam section forces 274 ms (one solver call
  per element), reactions 204 ms before the K u - F change.

Leads, in the order to try (measure each, keep results identical):
1. Keep the model alive on the server between edits; rebuild only when the
   structure changes, re-solve through AnalysisSession when only loads change.
2. Incremental edits on the live model (add/remove elements, bump_revision,
   set_element_activity) instead of a rebuild.
3. Cheaper recovery: beam section forces in one vectorised pass; shell stress
   only for elements whose displacements changed, or computed after the
   displacements are sent (two-stage answer: shape first, colours next).
4. Solve while dragging at a coarser plate pitch, full pitch on release.
5. Solver side (hand to the ANYfeSolver owner session, do not edit there):
   per-element authority guards dominate the shell path; compute_reactions and
   get_load_vector with gravity are slow for shells.
6. Stateful transport (WebSocket) and a warm worker so nothing waits on import.

Acceptance for G5: a stated latency budget per model size, measured before and
after with the same script, results bit-identical to the current route.

## Solver findings to hand over (not fixed in ANYfeSolver)
1. BeamElement.compute_stresses von_mises: signed biaxial bending cancels and
   element-average curvature misses the end peak.
2. Torsion stress default uses 2A instead of J/r without `torsion_modulus`.
3. compute_reactions: about 1 s for 144 qualified E4-PL shells with gravity.

## G5 slice 1 (2026-12-04)
Done: solved structures are kept on the server, so a change of loads only is
faster (6x6 plate about 440 -> 190 ms; see docs/PERF.md). Budget not yet met;
structure edits are no faster. A refusal from the kept route is re-solved from
scratch. Open lows from review: a refusal can discard an entry another request
has just stored (costs one rebuild); structures with a loose part are built
twice before being refused. Next candidates: two-stage answer (shape first),
coarse solve while dragging, then solver-side shell speed.

## G5 slice 2: shape first (2026-12-04, local branch claude/g5-shape-first)
Done: the deformed shape is sent and drawn before stresses and reactions
(docs/PERF.md). A challenge is scored only from the final answer. Not yet
reviewed independently or pushed. Next candidates: coarse solve while dragging,
then solver-side shell speed and faster structure edits.

Open lows on the shape-first stream (G5 slice 2): a client that leaves while its
worker waits for the solver lock itself still gets solved; if an executor thread
fails to start, the rejected work may still run once.
