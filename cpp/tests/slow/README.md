# Slow test tier

Long regression solves of real models, off by default. Configure with
`-DCUOPT_SLOW_TESTS=ON`; the tests get the ctest label `slow` and run one at a
time on the GPU (`RESOURCE_LOCK cuopt_gpu`):

```bash
ctest -L slow --no-tests=error --output-on-failure
```

A plain `ctest` run never includes them.

## Data

The models are not in this repository. Each manifest names a data-only release
whose assets are fetched on first use into `$CUOPT_TESTDATA_CACHE` (default
`~/.cache/cuopt-testdata/<tag>`) and checked against pinned sha256 sums, of the
compressed file and of the decompressed MPS. Without network access and without
a cached copy a test is skipped (ctest skip code 77). `CUOPT_TESTDATA_URL`
points at a mirror (`file:///path` works).

## pcp_week

`pcp_week.manifest`: LPs of a 168-hour unit-commitment week of the Chilean
national system (SEN), built by gtopt from public data of the Coordinador
Eléctrico Nacional (CEN, https://www.coordinador.cl). Release
`solver-tests-pcp-week-1` of
[gtopt-community/gtopt-cases](https://github.com/gtopt-community/gtopt-cases/releases/tag/solver-tests-pcp-week-1);
the case, its generation, the checksums and the reference results are described
in `solver_tests/pcp_week/` there (`README.md`, `manifest.json`).

| Case | Model | Rows | Columns | Non-zeros | File (xz -9e) | MPS |
|------|-------|------|---------|-----------|---------------|-----|
| `relaxation` | LP relaxation of the week MIP | 1,382,491 | 800,958 | 3,857,908 | 7.5 MB | 480 MB |
| `verify_r1` | the MIP with its integers fixed at gtopt's round-1 MIP start | 1,382,491 | 800,958 | 3,857,908 | 7.5 MB | 480 MB |

The files are compressed with `xz -9e`, the smallest of `xz -9e`, `zstd -19`
and `zstd --ultra -22 --long=31` on these LPs (`zstd -19` is about 11.5 MB).

Options: gtopt's cuOpt settings (barrier, no presolve, no crossover, 2 CPU
threads, primal tolerance and relative gap 1e-6). The barrier checks the
objective gap of an LP at the relative gap tolerance by default, so 1e-6 here.
No time limit: the wall time is logged as information, never a pass condition;
the ctest `TIMEOUT` of 2 h only guards against a hang.

Pass rule: the barrier returns a solution (Optimal, or Suboptimal: an iterate
within the relaxed tolerances, termination status Optimal in the API) and its
objective is within a relative 1e-5 of the HiGHS reference (HiGHS dse.5 basic
solutions: 959789.547265 and 960704.414157). 1e-5 admits a barrier solution
without crossover at a 1e-6 gap.

Measured with cuOpt 26.10.1 dse1z (a88eb2a5; NVIDIA A40 shared with other
jobs, 2 CPU threads, so the wall times are indicative):

| Case | Status | Iterations | Wall | Objective | vs reference |
|------|--------|------------|------|-----------|--------------|
| `relaxation` | Suboptimal | 133 | 246 s | 959790.185 | 6.6e-7 |
| `verify_r1` | Suboptimal | 146 | 284 s | 960705.377 | 1.0e-6 |

Earlier runs of the same build line, with the gap check on: `relaxation`
6.8e-7 to 8.1e-7, `verify_r1` 1.7e-6 to 2.9e-6 off the reference, 173 to
195 s. Without the gap check one `verify_r1` run stopped "Optimal" 1.35e-5 off
the reference (primal and dual objectives 5.6e-5 apart): the reason the check
is on by default.
