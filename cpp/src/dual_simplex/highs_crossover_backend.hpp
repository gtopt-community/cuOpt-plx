/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

// Run-time loader of the HiGHS crossover C ABI (highs_xover_*) and host-side
// marshalling into HiGHS's CSC / point / result structures.
//
// This header and its .cpp are pure host C++ (no CUDA, RAFT, RMM or cuOpt
// solver headers) so the loader, the CSC marshalling and a mock/real
// libhighs can be exercised by CPU-only unit tests.

#include <dual_simplex/highs_xover_abi.h>

#include <cstdint>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::simplex {

// Resolves the crossover backend setting (0 native, 1 highs, 2 off),
// honouring CUOPT_CROSSOVER_BACKEND=native|highs|off (or 0|1|2).
int resolve_crossover_backend(int setting);
const char* crossover_backend_name(int backend);

// Clean-up of a non-optimal HiGHS crossover basis (crossover_highs_cleanup):
// 0 none (ABI revision-1 behaviour: the vertex is returned as is),
// 1 highs: HiGHS primal simplex from the crossover basis inside libhighs
//   (highs_xover_compute_v2; needs ABI revision >= 2, else falls back to 2),
// 2 cuopt: cuOpt primal simplex (phase 2) from the returned basis, when the
//   HiGHS vertex is primal feasible.
// Honours CUOPT_CROSSOVER_HIGHS_CLEANUP=none|highs|cuopt (or 0|1|2).
int resolve_crossover_highs_cleanup(int setting);
const char* crossover_highs_cleanup_name(int cleanup);

// Path of the libhighs fixed when cuOpt was built (CMake CUOPT_HIGHS_LIBRARY); empty if none.
const char* default_highs_xover_library();

// Loads highs_xover_* from one shared library, given by its absolute path. Nothing is searched:
// no library name for the dynamic linker to resolve, no environment variable, no symbols some
// other library brought into the process. Loading a library runs its code, so which one is the
// decision of whoever configures cuOpt or builds it.
class highs_xover_loader_t {
 public:
  highs_xover_loader_t() = default;
  ~highs_xover_loader_t();
  highs_xover_loader_t(const highs_xover_loader_t&)            = delete;
  highs_xover_loader_t& operator=(const highs_xover_loader_t&) = delete;

  // library_path empty: default_highs_xover_library(). Returns available().
  bool load(const std::string& library_path = "");
  bool available() const { return compute_ != nullptr; }
  const std::string& diagnostic() const { return diagnostic_; }
  // File the symbols come from (symbolic links resolved); empty when not available
  const std::string& library_path() const { return library_path_; }
  const std::string& build_info() const { return build_info_; }
  highs_xover_compute_fn compute() const { return compute_; }
  // Revision-2 entry point (nullptr when libhighs only has revision 1).
  highs_xover_compute_v2_fn compute_v2() const { return compute_v2_; }
  // Revision-3 entry point, with a stop callback (nullptr before revision 3).
  highs_xover_compute_v3_fn compute_v3() const { return compute_v3_; }
  uint32_t revision() const { return revision_; }

 private:
  void reset();
  void* handle_                         = nullptr;
  highs_xover_compute_fn compute_       = nullptr;
  highs_xover_compute_v2_fn compute_v2_ = nullptr;
  highs_xover_compute_v3_fn compute_v3_ = nullptr;
  uint32_t revision_                    = 0;
  std::string build_info_;
  std::string diagnostic_;
  std::string library_path_;
};

// Process-wide loader of a library_path (as highs_xover_loader_t::load), loaded on first use.
const highs_xover_loader_t& shared_highs_xover_loader(const std::string& library_path = "");
// Test hook: drops the cached process-wide loaders so the next solve reloads.
void reset_shared_highs_xover_loader_for_tests();

struct highs_xover_problem_view_t {
  int32_t num_col         = 0;
  int32_t num_row         = 0;
  const double* col_cost  = nullptr;
  const double* col_lower = nullptr;
  const double* col_upper = nullptr;
  const double* row_lower = nullptr;
  const double* row_upper = nullptr;
  const int32_t* a_start  = nullptr;
  const int32_t* a_index  = nullptr;
  const double* a_value   = nullptr;
  int32_t sense           = 1;
  double offset           = 0.0;
};

struct highs_xover_point_view_t {
  const double* primal       = nullptr;
  const double* dual         = nullptr;
  const double* reduced_cost = nullptr;
  double primal_tol          = 1e-7;
  double dual_tol            = 1e-7;
};

struct highs_xover_options_view_t {
  int32_t cleanup          = HIGHS_XOVER_CLEANUP_NONE;
  int32_t simplex_strategy = -1;
  double time_limit        = 0.0;
};

struct highs_xover_result_t {
  int32_t status = HIGHS_XOVER_STATUS_FAILURE;
  std::vector<double> primal;
  std::vector<double> dual;
  std::vector<double> reduced_cost;
  std::vector<int32_t> col_status;
  std::vector<int32_t> row_status;
  double objective            = 0.0;
  double max_primal_violation = 0.0;
  double max_dual_violation   = 0.0;
  int32_t num_pushes          = 0;
  int32_t num_iterations      = 0;
  double wall_time            = 0.0;
  // Revision-2 diagnostics (has_stats == false with the revision-1 call).
  bool has_stats = false;
  HighsXoverStats stats{};
  std::string error;
};

// Validates the views, allocates the caller buffers and invokes fn.
highs_xover_result_t compute_highs_xover(highs_xover_compute_fn fn,
                                         const highs_xover_problem_view_t& prob,
                                         const highs_xover_point_view_t& pt);

// Revision-2 call (fn_v2 must not be null): crossover plus the clean-up
// selected in opts, with HighsXoverStats returned in the result.
highs_xover_result_t compute_highs_xover_v2(highs_xover_compute_v2_fn fn_v2,
                                            const highs_xover_problem_view_t& prob,
                                            const highs_xover_point_view_t& pt,
                                            const highs_xover_options_view_t& opts);

// Revision-3 call (fn_v3 must not be null): as revision 2, and HiGHS polls
// should_stop(user_data) and stops when it returns nonzero. The result may
// have status HIGHS_XOVER_STATUS_STOPPED or HIGHS_XOVER_STATUS_TIME_LIMIT.
highs_xover_result_t compute_highs_xover_v3(highs_xover_compute_v3_fn fn_v3,
                                            const highs_xover_problem_view_t& prob,
                                            const highs_xover_point_view_t& pt,
                                            const highs_xover_options_view_t& opts,
                                            HighsXoverShouldStop should_stop,
                                            void* user_data);

}  // namespace cuopt::mathematical_optimization::simplex
