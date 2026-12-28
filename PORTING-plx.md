# Porting cuOpt-plx to a new cuOpt version

Points to check each time the fork moves to another upstream version. A merge
that compiles does not show any of them.

## Numbers of the C API that only the fork has

Compare them with `cpp/include/cuopt/mathematical_optimization/constants.h` of
the new version. The configuration stops if two attributes, or two termination
statuses, have the same number (`cpp/cmake/check_api_numbers.cmake`). It cannot
see a number that upstream gives another meaning after our define was dropped.

| Number | Name | Used for |
|---|---|---|
| attribute 311 | `CUOPT_SOLUTION_ATTR_LP_STOPPING_CRITERION` | which tolerances an "Optimal" LP point meets |
| attribute 312 | `CUOPT_SOLUTION_ATTR_LP_RELATIVE_OBJECTIVE_GAP` | its relative gap |
| termination status 12 | `CUOPT_TERMINATION_STATUS_INTERRUPTED` | the caller stopped the solve |
| termination status 6 for a MIP | `CUOPT_TERMINATION_STATUS_NUMERICAL_ERROR` | the number is upstream's; only the fork returns it for a MIP |

If upstream takes one of our numbers, ours has to move, and the programs that use
it have to be compiled again. Do not keep two meanings.

## Settings with the same name and other values

- `barrier_iterative_refinement`: here 0 is off and 1 is on. In upstream's main
  branch -1 is the default, 0 off, 1 always and 2 dynamic.

## gRPC

The enum numbers in `cpp/src/grpc/codegen/field_registry.yaml` go over the wire.
Take upstream's list first and append ours after it, then run the generator. A
client and a server from different versions must not be mixed.

## Behaviour that upstream changes may undo

- The answer "no optimum" of the LP presolve is confirmed on the original LP
  (`confirm_on_original_lp` in `cpp/src/pdlp/solve.cu`). Keep it also with a newer
  PSLP.
- Every status of the root LP has its own case in branch and bound. A new status
  needs one too: no path may lead into the tree by default.
- A result passes `reject_point_beyond_limits` (MIP) and
  `reject_non_finite_point` (LP and MIP) before it leaves the solver. New ways to
  return a result must pass them as well.

## Upstream changes that were read and not taken (December 2026)

- #2372, bounds from a row with one infinite term: it gives stronger bounds, not
  other answers. It is still open and touches every user of the row activities on
  the GPU. Take it when it is merged.
- #2127, #2128 and #2129, the new bound propagation: written on top of moved files
  and new settings, and in conflict with our changes in branch and bound. They
  come with 26.12.
- PSLP after `5dc0db92`: #155 there keeps equality rows of two columns whose
  coefficients differ by more than 1e5. No wrong answer is known without it. It
  comes with a later cuOpt version.

## Known limits

- Papilo 3.0.4 can still call a feasible MIP infeasible when large bounds are
  tightened step by step in one row (scipopt/papilo#101, open). Look at that issue
  before taking another Papilo.
