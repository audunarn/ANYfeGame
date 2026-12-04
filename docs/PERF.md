# Solve speed (G5)

Measured with `.venv\Scripts\python.exe benchmarks/bench.py`: wall time of the
whole `solve()` call in the server process, 7 repetitions after warm-up, on the
development PC (Python 3.14.2, ANYfeSolver 0.5.0 from the local checkout,
2026-12-04). HTTP, JSON and drawing are not included. The PC was not reserved
for the measurement.

Edit kinds: `cold` a structure not solved before; `load` only a load value
changed; `support` one support changed from fixed to pinned; `addbeam` one
beam added.

## Result (min / median, ms)

| case | DOF | edit | before (064e9ba) | kept structure |
|---|---:|---|---:|---:|
| 3-beam portal | 126 | cold | 9.6 / 9.7 | 10.0 / 10.8 |
| | | load | 9.6 / 9.7 | 5.4 / 5.6 |
| | | support | 8.9 / 9.7 | 9.9 / 10.1 |
| | 138 | addbeam | 9.7 / 10.0 | 10.7 / 11.2 |
| 2x2 m plate, 4 legs | 294 | cold | 90.6 / 91.9 | 90.9 / 92.2 |
| | | load | 90.5 / 92.5 | 49.4 / 50.7 |
| | | support | 91.1 / 93.5 | 90.3 / 92.1 |
| | 306 | addbeam | 93.6 / 94.7 | 93.6 / 95.7 |
| 6x6 m plate, 4 legs | 1158 | cold | 423 / 442 | 422 / 425 |
| | | load | 426 / 439 | 187 / 190 |
| | | support | 419 / 427 | 423 / 435 |
| | 1170 | addbeam | 429 / 435 | 428 / 434 |
| 260-beam frame | 5430 | cold | 322 / 325 | 322 / 328 |
| | | load | 322 / 327 | 192 / 195 |
| | | support | 325 / 331 | 328 / 332 |
| | 5442 | addbeam | 325 / 332 | 330 / 344 |

Structure edits did not get faster; they may be a few per cent slower on small
and beam models (the cost of preparing an entry).

## Proposed budget (not yet decided by the owner)

| target | state |
|---|---|
| load-only change <= 50 ms, plate cases | 2x2 m: at the limit (median 51); 6x6 m: **not met** (190) |
| any edit <= 150 ms to a first answer, up to about 1500 DOF | **not met** for the 6x6 m plate (structure edits 430, load 190) |

## What is kept between edits

`anyfegame/cache.py`: up to 4 structures and 40 000 DOF in total, each with the
solver model, its `AnalysisSession` (stiffness, constraints, factorisation) and
the own-weight load vector. Every request is still built and checked in full;
the key is taken from the built model. A structure is dropped on any refusal.

Measured on load-only changes (median ms, one run):

| | 2x2 m | 6x6 m | frame |
|---|---:|---:|---:|
| all kept | 50 | 190 | 193 |
| without reusing the stiffness for reactions | 59 | 223 | 219 |
| without keeping the own-weight vector | 65 | 270 | 246 |

Traced Python memory retained after one solve: about 11 MB (6x6 m plate) and
19 MB (frame). Native factorisation memory is not included in that number.

Answers from a kept structure differ from fresh ones by rounding only (largest
difference on the four cases 1.7e-12 of the largest value of the same
quantity). `solve(pieces, reuse=False)` gives bit-for-bit the earlier answers
on the four cases.

## What is left, and where the time is

- 6x6 m plate, load change: shell stress recovery about 145 ms (about 1 ms per
  element, mostly the solver's authority guards), model build about 17 ms,
  solve about 25 ms. No cheaper route without the solver.
- Frame, load change: beam section forces about 120 ms (one solver call per
  element; no public batch call), model build about 40 ms.
- Support and add-beam edits rebuild everything. Changing supports on the kept
  model, or editing it incrementally, was not tried.
- Not taken: superposing unit-load answers (the stress recovery, which
  dominates, would still be needed); computing beam forces outside the solver
  (a second implementation of its formulas).

## Shape first (two-stage answer)

`/api/solve_stream` sends the deformed shape once the convergence, nullspace
and finite-displacement checks have passed, then the usual final answer, from
one solve. The stress and reaction checks come after the shape and can still
refuse (owner decision 2026-12-04). `/api/solve` is unchanged, and the final
answers on the four cases (fresh and kept, two loads each) are bit-identical to
1b8f85a.

Measured over HTTP on the same PC with `benchmarks/bench_http.py --repeat 15`
(2026-12-04, own server on a free port, PC not reserved). Time from sending the
request to the first line and to the end, ms, min / median. JSON parsing and
drawing in the browser are not included. The last column is the same kind of
edit through `/api/solve`.

| case | edit | shape | final | `/api/solve` median |
|---|---|---:|---:|---:|
| portal | load | 4 / 15 | 7 / 17 | 24 |
| | support | 9 / 12 | 12 / 12 | 31 |
| | addbeam | 9 / 27 | 12 / 30 | 30 |
| 2x2 m plate | load | 18 / 30 | 50 / 62 | 63 |
| | support | 75 / 78 | 107 / 111 | 109 |
| | addbeam | 63 / 79 | 96 / 110 | 110 |
| 6x6 m plate | load | 58 / 76 | 198 / 208 | 203 |
| | support | 281 / 309 | 413 / 440 | 444 |
| | addbeam | 286 / 301 | 422 / 437 | 443 |
| frame | load | 76 / 92 | 196 / 213 | 214 |
| | support | 204 / 227 | 327 / 348 | 343 |
| | addbeam | 210 / 225 | 333 / 350 | 341 |

Small cases scatter widely between runs of one edit (min far below median);
the cause was not examined. HTTP medians are also above the in-process
`solve()` times at the top of this page.

Against the proposed 150 ms to a first answer: met by the median for load
changes on all four cases; still not met for structure edits of the 6x6 m
plate (about 300 ms) and the frame (about 225 ms).
