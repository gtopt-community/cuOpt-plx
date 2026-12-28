cuOpt-plx: cuOpt 26.10.01 with the gtopt fixes, revision 4

Changes since revision 3 (tag gtopt-26.10.1-plx.3). What its notes say still
holds unless it is changed here.

## Mixed-integer programs

- **The cut loop at the root no longer stalls behind a heuristic.** While it
  waited for the clique table, its thread could get another OpenMP task: a root
  heuristic that solves a sub-MIP. No cuts were made until that ended, in some
  runs until the time limit. The code comes from upstream, and revision 3 has the
  fault. On the public instance air05 with 4 threads, 8 of 60 runs stalled without
  the fix (1 of 20 with revision 3, 7 of 40 with two later builds) and 0 of 40
  with it.
- **No GPU heuristic runs while barrier solves the root LP on the same GPU**,
  whatever the value of `mip_hyper_heuristic_root_lp_max_time`. The heuristics
  start when barrier has ended, also when it ends with an error, at a limit or
  because another method solved the root first. The log says "GPU heuristics held"
  and "GPU heuristics released".
- `mip_hyper_heuristic_root_lp_max_time` (-2, 0 or a time in seconds) now limits
  only the work of PDLP on the root LP and the wait for a barrier that runs on
  another GPU. It no longer starts heuristics beside barrier on one GPU. In a run
  without branch and bound it still stops barrier. PDLP is not a heuristic here:
  with the method Concurrent it still runs beside barrier on the same GPU.
- Strong branching at the root starts each child LP from the factors of the root
  basis. Before, it factorized the basis again for every child. Its last log line
  now shows the simplex iterations and how many variables got their LPs.

### New options, both off by default

| Option | What it limits | -1 (default) |
|---|---|---|
| `mip_strong_branching_total_iteration_limit` | simplex iterations of all strong branching LPs **at the root** together | no limit |
| `mip_reliability_branching_iteration_limit` | simplex iterations of the trial LPs that reliability branching solves **in the tree**: this number plus half of the iterations of the node LPs, without the root LP | automatic: 100000 plus half of all iterations, the root LP included |

- Both count simplex iterations, not seconds.
- With the root limit, the variables with the best single-pivot estimates get
  their LPs first and the others keep the estimate. The outcome of strong
  branching does not depend on the number of threads.
- They help when the solver spends its time before the second node. On a large
  unit-commitment MIP the root limit alone was not enough, because the
  trial LPs in the tree took the time it saved. That case needs the second option
  too.
- They are not a default because fewer trial LPs can also mean worse branching.

## Native crossover

- It is more robust and faster. The ratio tests of its pushes now choose among
  the blocking variables the one with the largest pivot. Before, pivots down to
  1e-13 could enter the basis, the next factorization found it singular, and the
  crossover of some large root LPs ended with "numerical issues".
- With `crossover_cleanup` = 1 (the default) dual simplex starts from the basis of
  the dual push, if that basis is dual feasible to a relative 1e-6. The primal
  push runs only if it is not, or if dual simplex does not end at an optimal
  basis. `crossover_cleanup` = 0 always runs the primal push.
- On a large unit-commitment MIP the root crossover took 23 to 24 s in 3 of 3
  runs. Before, 9 of 12 runs ended in 246 to 391 s, 2 failed and 1 reached the
  time limit of 600 s.
- A crossover that reaches the time limit in dual phase 1 of its clean-up now says
  so. Before, it said "numerical issues".

## Command line

- `cuopt_cli --gpu-memory-limit` with a value that is not a number is an error
  message with exit code 1. Before, the program ended with an uncaught exception.

## Known limits, new or changed

- **NVIDIA A40.** In earlier versions a large MIP could hang on this GPU when the
  GPU feasibility jump ran at the same time as the barrier factorization. With
  normal kernel launches it hung in 4 of 4 runs with load balancing in the
  feasibility jump (several builds) and in 1 of 3 without it. The cause is not
  known. This version does not run the two at the same time on one GPU. The same
  MIP with `mip_hyper_heuristic_root_lp_max_time` = -2 passed the root barrier in
  3 of 3 runs on an A40, and in 1 of 1 with PDLP beside barrier. These runs were
  stopped when barrier had ended. They used the change that keeps the two apart,
  without the later changes of this revision.
- **Large MIPs with many continuous variables need a MIP start.** On a large
  unit-commitment MIP the runs without a start ended at three to six times the
  best known cost. In the two solutions examined, about 90 % of the excess was in
  the continuous variables: solving the LP with the integers fixed removed it.
- **A MIP solution can be slightly infeasible after presolve is undone.** This
  happened in 6 of 25 runs of two versions of that MIP without a MIP start, with
  revision 3 too.
  In the one that was measured, 2 of 211167 rows were violated by more than 1e-6,
  at most 1.2e-4. The log says "The solution is not feasible after post solve",
  but the status is still FeasibleFound. Check the solution, or solve the LP with
  its integers fixed.
- **The crossover of a very large LP is still slow.** One with 1.19 million rows
  did not end within 3300 to 3500 s, on one core, by any route tried, the HiGHS
  crossover included.
- On one of 22 test points the crossover with the native LU is slower than before
  (90 s against 57 s); with `simplex_factor_backend` = 1 the same point takes 29 s.

## Times

The solver measures its times and time limits on the monotonic clock of the
machine. On the laptop of these tests (WSL) that clock ran about 6 % slow when it
was compared with another host at the end of the tests: a limit of 600 s took
about 635 s of real time. The times above can be short by about that much. How
constant the difference was during the tests is not known.

## Tests

All programs built from commit b9c671ec, on one laptop GPU with 8 GB, CUDA 12.9.

| Program | Passed | Skipped | Failed |
|---|---|---|---|
| Internal C++ tests | 779 | 3 | 0 |
| C API | 85 | 1 | 3 |
| LP | 60 | 0 | 0 |
| QP | 22 | 0 | 0 |
| Host-only | 101 | 1 | 0 |
| Heuristic parameters | 19 | 0 | 0 |
| Command line | 11 | 0 | 0 |
| Incumbent callback | 4 | 0 | 0 |
| Semi-continuous variables | 3 | 0 | 0 |
| Documentation examples | 2 | 0 | 0 |
| Logger | 6 | 0 | 0 |
| Log callback | 3 | 0 | 0 |
| MPS parser | 25 | 1 | 0 |

The 3 failures in the C API are the tests of the gRPC server
(CpuOnlyWithServerTest). This build has no gRPC support, so they did not test
anything.

The 18 tests that failed in revision 3 for lack of datasets now have them and
pass: ns1687037 (12), nug08-3rd (2), datt256_lp (2), square41 (2). They also
pass on the sources of revision 3.

Not run on this version: the Python tests (last run before revision 3: 87
passed, 6 skipped, 6 failed that need the gRPC server), Python routing, the
Python gRPC client, and the C++ tests of gRPC, routing and PDLP on several GPUs.
