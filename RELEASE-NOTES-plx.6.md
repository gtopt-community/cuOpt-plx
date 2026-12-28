cuOpt-plx: cuOpt 26.10.01 with the gtopt fixes, revision 6

Changes since revision 5 (tag gtopt-26.10.1-plx.5). What its notes say still
holds unless it is changed here.

## Barrier on linear programs

The changes of this section are for linear programs solved on the normal
equations. Problems with a quadratic objective or cones are unchanged.

- **Columns with equal bounds are taken out before the solve.** They have no
  interior, and their bound multipliers grew until the dual residual could no
  longer reach the tolerance. `barrier_hyper_remove_fixed_variables` = false gives
  the old behaviour.
- **A small proximal term on the primal step** keeps the diagonal D bounded near
  the optimum, where the primal residual used to grow again. The residuals and the
  stopping tests are those of the LP. `barrier_hyper_primal_proximal` = 0 turns it
  off.
- **Dense columns are taken out of A A' only when it gets much smaller.**
- A failed solve returns the best iterate that it had.
- **The starting point is computed from A A' without the relative shift.** With
  dependent rows the shift made this point useless, and the solve ended in a
  numerical error and had to be repeated. The shift applies from the first
  iteration on, and to the starting point only when its factorization fails.

Relaxations of two public MIPs, barrier without presolve and crossover, 3 runs each
on an RTX 5060 Laptop GPU:

| LP | Revision 5 | Revision 6 |
|---|---|---|
| sct2 | Suboptimal, 117 to 141 iterations | Optimal, 84 iterations |
| swath1 | Suboptimal, 51 to 84 iterations | Optimal, 22 iterations |

## Presolve

- **"Infeasible" from presolve is checked on the original LP.** A feasible point
  overrules it. When the check has no answer in the time left, the claim is kept
  and the log says NOT confirmed. A claim of the solver on the presolved LP has to
  be confirmed; without that the status of the original LP is returned.
- The warning "Post solved solution violates constraints" no longer appears for a
  barrier or PDLP point that meets the constraints. Papilo also tests optimality
  there, and that was the test that failed.

## Final point of a MIP

- **The point that is returned meets the tolerances on the rows of the caller.** The
  solver tests scaled rows of the presolved problem, so after presolve is undone a
  row could be off by up to 256 times the absolute tolerance. When a row is off by
  more than the tolerance, the integers are kept and the continuous variables are
  adjusted by a small LP. The log names the row, and gives the objective before and
  after.
- When this LP finds no point, the limits of revision 5 hold: the point is returned
  up to 256 times the absolute tolerance, and beyond that the status is numerical
  error. The log says that the point is returned, which row it breaks and by how
  much. The messages that contradicted the status are gone.
- The status and the gap are those of the repaired point: when its objective is
  further from the bound than the gap that was asked for, the status is feasible, not
  optimal.
- The repair runs after the search, so also after the time limit. All its LPs share
  one budget of simplex work, which does not depend on the clock. The flag of
  `cuOptSetInterruptFlag` stops it; the search of a MIP still ignores the flag.
- The fault was seen in 3 of 25 runs with presolve on a unit commitment problem. With
  the change it came up once in 10 points of the same problem: a row was off by 8.7e-5,
  and the repaired point is within 1e-6 in every row. The repair was also tried on
  two other points of this problem, disturbed on purpose or taken with a tighter
  tolerance, and took 5 s at most.

## Errors of the GPU

- **A failed CUDA or cuDSS call in barrier no longer ends the process of its
  caller.** It used to call exit(); it is an error status now. Some internal
  consistency checks still call exit(). A cut with a
  coefficient that is not a number is dropped; it used to end the process as well.
  After a failed allocation the next solve in the same process works; the pending
  error used to reach it. The exit() of the wrapper and the pending error are reported
  as #2491.
- **A lost GPU context is reported.** CUDA cannot be used again in a process after a
  device error. The solve that meets it returns an error, and so does every later
  one, with the reason. The caller has to continue in a new process or without a
  GPU. Tested with barrier, PDLP, concurrent and MIP, before and during the solve.
- When no GPU context can be created, for example with an old driver or a full GPU,
  the message says that instead of a lost context.

## cuDSS 1.0

- The fork needs cuDSS 1.0 (#2236, #2389).
- A memory failure inside cuDSS ends the solve as out of memory.

## Known limits, new or changed

- On one NVIDIA A40 with driver 595.91.07, GPU memory faults (Xid 31) were seen
  only while another GPU process ran on the same card. Run cuOpt alone on a GPU.
- An unbounded LP whose objective falls very slowly along its ray (3e-6 per unit)
  is not recognized as unbounded by barrier. It ends in a numerical error.
- A MIP point that breaks a row by more than the tolerance and cannot be repaired is
  returned up to 256 times the absolute tolerance; beyond that the status is numerical
  error. An earlier incumbent that meets the tolerance is not looked for.

- A MIP start combined with presolve can make the root LP much slower: 139 s against
  18 s on one large unit-commitment MIP. The cause is not confirmed.
- With the automatic limit of reliability branching, a large unit commitment can stay
  in its first nodes. `mip_reliability_branching_iteration_limit` = 10000 helped.
- In cuOpt 26.10 knapsack cuts together with other cuts gave an invalid bound on some
  MIPs, so a wrong "Optimal". Revision 4 and later correct one cause. gtopt still sets
  `mip_knapsack_cuts` = 0, and we advise the same.

## Tests

The test programs ran on this version with CUDA 12.9 on an RTX 5060 Laptop GPU:

| Program | Passed | Skipped | Failed |
|---|---|---|---|
| NUMOPT_INTERNAL_TEST | 1157 | 20 | 0 |
| NUMOPT_HOST_TEST | 117 | 7 | 0 |
| C_API_TEST | 89 | 1 | 3 |
| LP_UNIT_TEST | 61 | 0 | 0 |
| MPS_FAST_PARSER_TEST | 25 | 1 | 0 |
| QP_UNIT_TEST | 22 | 0 | 0 |
| HEURISTICS_HYPER_PARAMS_TEST | 19 | 0 | 0 |
| CLI_TEST | 11 | 0 | 0 |
| INCUMBENT_CALLBACK_TEST | 5 | 0 | 0 |
| Four smaller programs | 14 | 0 | 0 |
| PDLP_MG_TEST | 0 | 8 | 0 |

- The three failed tests of C_API_TEST need the gRPC server, which was not built. So
  remote solves were not tested on this version.
- PDLP_MG_TEST needs more than one GPU.
- One skipped test loses the GPU context on purpose, which can disturb other
  processes on the card. It was run on its own and passed.
- On an NVIDIA A40 with CUDA 13 the internal program was not run to its end on this
  version.
