/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

// gtlu (gtopt-lu, gtlu::BasisLu) as an alternative basis factorisation of
// basis_update_mpf_t, selected at run time by the solver setting
// simplex_factor_backend = 1 or the environment variable
// CUOPT_SIMPLEX_FACTOR_BACKEND=gtlu, in a build with CUOPT_GTLU_FACTOR=ON.
//
// This header names no gtlu type (PIMPL): only gtlu_basis_factor.cpp,
// compiled with gtlu's C++26 in the object library cuopt_gtlu, includes
// gtlu, so the rest of cuOpt keeps its own language standard.
//
// Index convention: gtlu factors B with column ("slot") k = column
// basic_list[k] of A and keeps that order through its updates, so the
// basis position k of cuOpt (b_solve result, b_transpose_solve rhs, the
// leaving index of update) is the slot k: no permutation, and the basic
// list is never reordered (cuOpt's own LU reorders it by its column
// permutation q).

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::simplex {

struct gtlu_factor_counters_t {
  int64_t factors        = 0;  // factor calls (repairs included)
  int64_t singular       = 0;  // factor calls that found B singular
  int64_t failures       = 0;  // factor errors other than singular
  int64_t updates        = 0;
  int64_t refactor_asked = 0;  // update applied, refactor asked
  int64_t unstable       = 0;  // update refused (stability test)
  int64_t invalid        = 0;  // update refused (no spike / bad slot)
  int64_t ftrans         = 0;
  int64_t btrans         = 0;
  // solve vectors not of the basis dimension (thrown as logic_error)
  int64_t size_mismatches = 0;
};

// Compiled in a build with CUOPT_GTLU_FACTOR=ON
bool gtlu_factor_available();

class gtlu_basis_factor_t {
 public:
  gtlu_basis_factor_t();
  ~gtlu_basis_factor_t();
  gtlu_basis_factor_t(const gtlu_basis_factor_t& other);
  gtlu_basis_factor_t& operator=(const gtlu_basis_factor_t& other);

  enum update_result_t : int {
    update_ok              = 0,
    update_refactor_needed = 1,
    update_unstable        = 2,
    update_invalid         = 3,
  };

  // Binds the options. roundoff_drop < 0 keeps gtlu's default relative
  // roundoff floor; update_limit is a safety net above cuOpt's own
  // refactor clock.
  void setup(double pivot_threshold,
             double pivot_tolerance,
             int update_limit,
             double roundoff_drop);

  // Factors B = A(:, basic_list), A m x n column-wise (A includes the
  // slack columns, so every basic index is < n). Returns 0 when B was
  // factored, the rank deficiency k > 0 when B is singular (then
  // deficient[0..k) are the unpivoted basis positions and slacks_needed
  // [0..k) the unpivoted rows, the convention of cuOpt's basis_repair),
  // or -1 on another failure.
  int factor(int m,
             int n,
             const int* col_start,
             const int* row_index,
             const double* values,
             const std::vector<int>& basic_list,
             std::vector<int>& deficient,
             std::vector<int>& slacks_needed);

  // B x = rhs in place, dense (rhs by row, x by basis position).
  void ftran_dense(std::vector<double>& x);
  // B x = rhs, sparse (index / value lists, length n = m). save_spike
  // keeps the spike for update() and the solved column for its pivot.
  void ftran_sparse(const std::vector<int>& rhs_index,
                    const std::vector<double>& rhs_value,
                    std::vector<int>& x_index,
                    std::vector<double>& x_value,
                    bool save_spike);
  // B^T y = rhs in place, dense (rhs by basis position, y by row).
  void btran_dense(std::vector<double>& y);
  // B^T y = rhs, sparse. leaving_row (rhs = e_p): a solve of the basis
  // change, whose density gtlu predicts apart from the other solves.
  void btran_sparse(const std::vector<int>& rhs_index,
                    const std::vector<double>& rhs_value,
                    std::vector<int>& y_index,
                    std::vector<double>& y_value,
                    bool leaving_row = false);

  // Basis change at position `slot`: the entering column is the column of
  // the last ftran_sparse(..., save_spike = true); its pivot is read from
  // that solve (Forrest-Tomlin from the kept spike, no second FTRAN).
  update_result_t update(int slot);

  // gtlu's work estimates (entries touched): of the last factor and the
  // last solve, for cuOpt's refactor clock (work_estimate_).
  double factor_work() const;
  double last_solve_work() const;
  // The part of the solve work since the factor caused by the updates,
  // estimated here from gtlu's public counters: reinverting when it reaches factor_work()
  // is the classic minimum-average-cost refactor rule.
  double growth_work_since_factor() const;
  // gtlu's growth ratio of the current factorization (BasisLuStats::growth).
  double growth() const;

  int dim() const;
  int64_t lu_nnz() const;
  const gtlu_factor_counters_t& counters() const { return counters_; }
  // One line with gtlu's own statistics (BasisLuStats).
  std::string stats_string() const;

  struct impl_t;  // gtlu state (gtlu_basis_factor.cpp only)

 private:
  std::unique_ptr<impl_t> impl_;
  gtlu_factor_counters_t counters_;
};

// The gtlu factor of one basis_update_mpf_t: deep-copied with it (strong
// branching and the degenerate-pivot code copy basis factors), null
// until the first gtlu refactor. `active` says that the current factors
// are gtlu's (set by refactor_basis, cleared by reset(L, U, p)).
class gtlu_factor_handle_t {
 public:
  gtlu_factor_handle_t();
  ~gtlu_factor_handle_t();
  gtlu_factor_handle_t(const gtlu_factor_handle_t& other);
  gtlu_factor_handle_t& operator=(const gtlu_factor_handle_t& other);
  gtlu_factor_handle_t(gtlu_factor_handle_t&& other) noexcept;
  gtlu_factor_handle_t& operator=(gtlu_factor_handle_t&& other) noexcept;

  gtlu_basis_factor_t& get();  // creates it on first use
  gtlu_basis_factor_t* operator->() const { return p_.get(); }
  bool active() const { return active_ && p_ != nullptr; }
  void set_active(bool a) { active_ = a; }

 private:
  std::unique_ptr<gtlu_basis_factor_t> p_;
  bool active_ = false;
};

// The backend selected by the setting and the environment:
// CUOPT_SIMPLEX_FACTOR_BACKEND=gtlu|native overrides `setting`
// (0 native, 1 gtlu). Returns 0 or 1; 1 only when gtlu is compiled in.
int resolve_simplex_factor_backend(int setting);
// CUOPT_GTLU_ROUNDOFF_DROP overrides `setting` (< 0: gtlu default).
double resolve_gtlu_roundoff_drop(double setting);
// CUOPT_GTLU_REFACTOR_GROWTH when set (a number), else setting.
double resolve_gtlu_refactor_growth(double setting);

}  // namespace cuopt::mathematical_optimization::simplex
