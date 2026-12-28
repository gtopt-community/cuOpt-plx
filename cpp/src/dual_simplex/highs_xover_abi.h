/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

// C ABI of HiGHS/IPX crossover (HIGHS_XOVER_ABI_VERSION 1, additive
// revision 2: highs_xover_compute_v2 with a simplex clean-up; additive
// revision 3: highs_xover_compute_v3 with a stop callback), mirroring
// HiGHS's lp_data/HighsCrossoverCApi.h (MIT License). Declared here so
// cuOpt resolves highs_xover_* at run time (dlopen/dlsym) without a build-
// or link-time dependency on libhighs.

#include <stdint.h>

#define HIGHS_XOVER_ABI_VERSION  1
#define HIGHS_XOVER_ABI_REVISION 3

/* Clean-up after IPX crossover (HighsXoverOptions::cleanup, revision 2) */
#define HIGHS_XOVER_CLEANUP_NONE    0
#define HIGHS_XOVER_CLEANUP_SIMPLEX 1

#define HIGHS_XOVER_STATUS_OPTIMAL              0
#define HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL 1
#define HIGHS_XOVER_STATUS_FAILURE              2
/* Revision 3, highs_xover_compute_v3 only; the output buffers are not set */
#define HIGHS_XOVER_STATUS_STOPPED    3 /* the callback asked to stop */
#define HIGHS_XOVER_STATUS_TIME_LIMIT 4 /* HighsXoverOptions::time_limit reached */

/* Basis status codes (HiGHS HighsBasisStatus):
 * 0 = lower (at lower bound, including fixed), 1 = basic,
 * 2 = upper (at upper bound), 3 = zero (nonbasic free at zero). */
#define HIGHS_XOVER_BASIS_LOWER 0
#define HIGHS_XOVER_BASIS_BASIC 1
#define HIGHS_XOVER_BASIS_UPPER 2
#define HIGHS_XOVER_BASIS_ZERO  3

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HighsXoverProblem {
  int32_t num_col, num_row;
  const double* col_cost;
  const double* col_lower;
  const double* col_upper;
  const double* row_lower;
  const double* row_upper;
  const int32_t* a_start;
  const int32_t* a_index;
  const double* a_value; /* CSC: a_start has num_col + 1 entries */
  int32_t sense;         /* +1 minimize, -1 maximize */
  double offset;
} HighsXoverProblem;

typedef struct HighsXoverPoint {
  const double* primal;       /* num_col (required) */
  const double* dual;         /* num_row (optional with reduced_cost) */
  const double* reduced_cost; /* num_col (optional with dual) */
  double primal_tol;          /* <= 0 or NaN => HiGHS default (1e-7) */
  double dual_tol;            /* <= 0 or NaN => HiGHS default (1e-7) */
} HighsXoverPoint;

typedef struct HighsXoverResult {
  int32_t status;
  double* primal;       /* caller buffer of num_col doubles (required) */
  double* dual;         /* caller buffer of num_row doubles (optional) */
  double* reduced_cost; /* caller buffer of num_col doubles (optional) */
  int32_t* col_status;  /* caller buffer of num_col int32_t (required) */
  int32_t* row_status;  /* caller buffer of num_row int32_t (optional) */
  double objective;
  double max_primal_violation;
  double max_dual_violation;
  int32_t num_pushes;
  int32_t num_iterations;
} HighsXoverResult;

/* Revision 2 */
typedef struct HighsXoverOptions {
  int32_t cleanup;          /* HIGHS_XOVER_CLEANUP_* */
  int32_t simplex_strategy; /* < 0 automatic (primal simplex) */
  double time_limit;        /* <= 0 or non-finite: none */
} HighsXoverOptions;

typedef struct HighsXoverStats {
  int32_t crossover_status;
  int32_t cleanup_run;
  int32_t cleanup_strategy;
  int32_t cleanup_iterations;
  double crossover_time;
  double cleanup_time;
  double crossover_objective;
  double crossover_max_primal_violation;
  double crossover_max_dual_violation;
} HighsXoverStats;

/* Revision 3: polled during crossover and clean-up; nonzero = stop */
typedef int32_t (*HighsXoverShouldStop)(void* user_data);

uint32_t highs_xover_abi_version(void);
uint32_t highs_xover_abi_revision(void);
const char* highs_xover_build_info(void);
int32_t highs_xover_compute(const HighsXoverProblem* prob,
                            const HighsXoverPoint* pt,
                            HighsXoverResult* out,
                            char* err_buf,
                            int32_t err_buf_size);
int32_t highs_xover_compute_v2(const HighsXoverProblem* prob,
                               const HighsXoverPoint* pt,
                               const HighsXoverOptions* opts,
                               HighsXoverResult* out,
                               HighsXoverStats* stats,
                               char* err_buf,
                               int32_t err_buf_size);
int32_t highs_xover_compute_v3(const HighsXoverProblem* prob,
                               const HighsXoverPoint* pt,
                               const HighsXoverOptions* opts,
                               HighsXoverShouldStop should_stop,
                               void* user_data,
                               HighsXoverResult* out,
                               HighsXoverStats* stats,
                               char* err_buf,
                               int32_t err_buf_size);

#ifdef __cplusplus
} /* extern "C" */
#endif

typedef uint32_t (*highs_xover_abi_version_fn)(void);
typedef const char* (*highs_xover_build_info_fn)(void);
typedef int32_t (*highs_xover_compute_fn)(
  const HighsXoverProblem*, const HighsXoverPoint*, HighsXoverResult*, char*, int32_t);
typedef uint32_t (*highs_xover_abi_revision_fn)(void);
typedef int32_t (*highs_xover_compute_v2_fn)(const HighsXoverProblem*,
                                             const HighsXoverPoint*,
                                             const HighsXoverOptions*,
                                             HighsXoverResult*,
                                             HighsXoverStats*,
                                             char*,
                                             int32_t);
typedef int32_t (*highs_xover_compute_v3_fn)(const HighsXoverProblem*,
                                             const HighsXoverPoint*,
                                             const HighsXoverOptions*,
                                             HighsXoverShouldStop,
                                             void*,
                                             HighsXoverResult*,
                                             HighsXoverStats*,
                                             char*,
                                             int32_t);
