cuOpt-plx: cuOpt 26.10.01 with the gtopt fixes, revision 5

Changes since revision 4 (tag gtopt-26.10.1-plx.4). What its notes say still
holds unless it is changed here.

## Wrong answers that are fixed

Mixed-integer programs:

- **An unbounded MIP could be reported optimal** with presolve off (cuopt issue
  #2486). It is now unbounded, or "unbounded or infeasible" when no feasible
  point is known. A feasible MIP start of the caller counts as such a point.
- **A column that is in no row and has no finite best bound** gave an infinite or
  NaN objective with status Optimal (#2450). Without a cost it now gets a finite
  value; with a cost the MIP is unbounded.
- **A violated row whose columns are all fixed was dropped**, and the MIP was
  reported optimal at a point that breaks the row (#2485). The same holds for a
  row without any entry.
- **Presolve lost a bound smaller than the tolerance** of a row with a large
  coefficient, such as -1e6 x <= -7 with x integer (#2382). Papilo is now
  version 3.0.4.
- **A MIP that presolve reduces to an LP** kept an infinite bound, and its optimal
  solution was reported as only feasible (#2442).
- **A point that breaks the problem after presolve is undone is no longer
  returned as a solution.** The final point is tested on the problem of the
  caller, and the log names the row or column, the violation and the limit. In
  revision 4 this was only a warning. The solver then returns the best other
  point that passes the test, with status FeasibleFound: the last one that a
  solution callback got, an early incumbent or a MIP start of the caller. Without
  one the status is NumericalError.
- **"Infeasible" with a known feasible point.** When presolve or the solver says
  infeasible, but an early heuristic or a MIP start of the caller has given a
  feasible point, the point is returned as FeasibleFound without a bound. The log
  says that the two contradict each other. "Unbounded or infeasible" becomes
  Unbounded.
- **An early incumbent that breaks the original problem no longer cuts off other
  solutions.** It was used as an upper bound although nobody could return it.

Linear programs:

- **"Infeasible" or "unbounded" after presolve has to hold on the original LP.**
  Such an answer is checked by a solve without presolve, and that answer counts.
  It costs a second solve, only when the first one finds no optimum.
- **Infinite dual values with status Optimal.** Papilo fixes a column whose two
  bounds are almost equal. When this was undone, the reduced cost moved to a
  row that had nothing to do with it, and that row got an infinite or a wrong dual
  value. The reduced cost now stays with the column.
- PSLP is now at commit 5dc0db92, which includes version 0.3.1.

Any result with an objective or a primal value that is not finite has the status
numerical error. For an optimal LP the same holds for the dual values and the
reduced costs. Problems with quadratic constraints have no dual values and still
return NaN there.

## Crashes and early stops that are fixed

- The GPU feasibility jump wrote past two work arrays when many columns are in no
  row, and the process ended with an illegal memory access (#2484).
- When cuts led to numerical trouble, solving the root LP from scratch ended the
  whole MIP (#2441).
- A MIP start of the caller was lost when the time ended before the main solve
  (#2317).
- An error while pinned host memory is released is logged and does not end the
  process.

## Changed values: barrier without crossover

For a linear program **the dual objective and the gap of a barrier solve are now
real values** (#2318). Before, the dual objective was a copy of the primal one and
the gap was 0.

- The dual objective is that of the returned point, with the sign of the caller's
  problem and with the constant of the objective.
- The relative gap is gap / (1 + |primal| + |dual|), as for PDLP.
- A program that tested for a gap of exactly 0 has to compare with a tolerance.
- A vertex, from simplex or crossover, still has equal objectives and gap 0. With
  a quadratic objective the barrier still reports 0.

## Search

- New option `mip_hyper_cpufj_lp_relaxation`, default false: the CPU feasibility
  jump lanes of the neighbourhood searches and of the early heuristics start from the
  LP relaxation and optimize the continuous columns. They skip both otherwise. It can
  help when the relaxation takes long and the CPU lanes find nothing. On 32 public
  instances (60 s, one seed) the best objective was better on 5 and worse on 4, the
  bound better on 6 and worse on 5.
- GPU probing computes only the rows that a probe changes (#2380).
- No further LP is solved after branch and bound has proven the optimum (#2456).

## C API

- cuOptGetForkRevision returns the revision of this fork, 5. cuOptGetVersion cannot
  tell it: it gives 26.10.1 for cuOpt and for every revision. The function does not
  exist in cuOpt nor in revisions before 5, so look it up with dlsym.

## Conic programs

- The shift of a lower bound lost half of the linear cost when a column of a cone
  is in a product of the quadratic objective (#2470).

## Known limits, new or changed

- Presolve can still call a feasible MIP infeasible when large bounds are
  tightened step by step in one row (scipopt/papilo#101, open). For a MIP this
  answer is not checked without presolve, as it is for an LP. If a MIP that should
  be feasible ends as infeasible, solve it again with presolve off.
- A MIP solution may still break a row of the original problem by a little: the
  solver tests the scaled rows, so the limit is up to 256 times the absolute
  tolerance (2.6e-4 by default), plus the relative tolerance times the right side.
  A point beyond this limit is now rejected.
- A barrier solve without crossover that makes no more progress accepts a point
  with a relative gap of up to 1e-4, and the status is Optimal. The log then says
  "relaxed tolerances only". Read the gap, or use crossover, when this matters.
- An LP that is Optimal may still break rows of the original problem after presolve
  is undone. The log says "Post solved solution violates constraints".
- A barrier solve without crossover can return very large dual values, finite but
  useless as prices. This was seen on one large LP, without presolve and with
  Papilo, and not with PSLP. Use PSLP or crossover when the dual values are used as
  prices.
- With PSLP the point after crossover can be optimal but not a vertex of the
  original LP: on two of four LPs tested, equal columns got equal shares. Turn
  presolve off when a vertex is needed.
- Barrier without crossover and presolve can end in a numerical error, or
  Suboptimal, on an LP that has an optimum. This was seen on five of six large LPs,
  in most runs. The causes are columns with equal bounds, very large diagonal
  entries and dense columns that are taken out. With `augmented` 1, one run each,
  four of the five were Optimal and one Suboptimal, but it is slower. Crossover
  does not help after a numerical error. A fix is planned for the next revision.
- `ordering` 1 with barrier crashes inside cuDSS 0.7.1 when A D A' is diagonal, that
  is, when no column is in two rows. The default ordering does not do this.

## Tests

All 13 test programs ran on this version with CUDA 13 on an NVIDIA A40, while
other programs used the same GPU:

| Program | Passed | Skipped | Failed |
|---|---|---|---|
| NUMOPT_INTERNAL_TEST | 1058 | 19 | 0 |
| NUMOPT_HOST_TEST | 107 | 7 | 0 |
| C_API_TEST | 87 | 5 | 0 |
| LP_UNIT_TEST | 61 | 0 | 0 |
| MPS_FAST_PARSER_TEST | 26 | 0 | 0 |
| QP_UNIT_TEST | 22 | 0 | 0 |
| HEURISTICS_HYPER_PARAMS_TEST | 19 | 0 | 0 |
| CLI_TEST | 11 | 0 | 0 |
| INCUMBENT_CALLBACK_TEST | 4 | 0 | 1 |
| Four smaller programs | 14 | 0 | 0 |

- The failed test (incumbent_get_set_callback_test on swath1) allows 30 s, and
  presolve alone took 28.5 s on the busy GPU. A repeat of the program on the same
  GPU passed all 5 tests.
- With CUDA 12 on an RTX 5060 these four programs ran: NUMOPT_INTERNAL_TEST (1058
  passed, 19 skipped), C_API_TEST (88 passed, 4 skipped), LP_UNIT_TEST (61 passed)
  and INCUMBENT_CALLBACK_TEST (5 passed).
- The remote-server tests of C_API_TEST need the gRPC server, which was not built.
  They are skipped, or fail when a server program of another installation is in the
  path.
- The examples of #2318, #2382, #2430, #2450, #2484, #2485 and #2486 are tests of
  this fork.
