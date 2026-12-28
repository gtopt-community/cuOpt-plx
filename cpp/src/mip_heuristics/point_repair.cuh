/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <mip_heuristics/final_point_check.cuh>
#include <mip_heuristics/known_point.cuh>

#include <dual_simplex/solve.hpp>
#include <dual_simplex/user_problem.hpp>

#include <utilities/logger.hpp>
#include <utilities/user_interrupt.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cuopt::mathematical_optimization::mip {

/// The rows and columns of a problem on the host, in the units of the caller: row_lower <= A x <=
/// row_upper by rows
template <typename i_t, typename f_t>
struct host_rows_t {
  std::vector<i_t> offsets;
  std::vector<i_t> columns;
  std::vector<f_t> values;
  std::vector<f_t> row_lower;
  std::vector<f_t> row_upper;
  std::vector<f_t> lower;
  std::vector<f_t> upper;
  std::vector<f_t> objective;  // to be minimized
  std::vector<uint8_t> is_integer;
};

/**
 * @brief Moves the continuous columns of a point so that it meets the rows it breaks
 *
 * The integer columns are rounded and stay. The LP over the continuous columns of the broken rows
 * is solved first, with all other columns fixed. Without a solution, the columns of the rows that
 * these columns touch are added, and so on up to the LP over all continuous columns. The point is
 * nearly feasible, so the first LP is nearly always small and enough.
 *
 * All these LPs share one budget, so that the effort is the same in every run and is bounded for a
 * large problem: iteration_limit iterations of the simplex method in total, and as much work as
 * this number of iterations takes in an LP with 400000 rows and columns.
 *
 * @param[in] user_interrupt Flag of the caller that ends the repair when it is not 0, or nullptr
 * @return The point, within absolute_tolerance + relative_tolerance * max(|lb|, |ub|) of every row
 *         and within the bounds of all columns, or nothing
 */
template <typename i_t, typename f_t>
std::optional<std::vector<f_t>> repair_point(raft::handle_t const* handle_ptr,
                                             const host_rows_t<i_t, f_t>& problem,
                                             std::vector<f_t> x,
                                             f_t absolute_tolerance,
                                             f_t relative_tolerance,
                                             f_t integrality_tolerance,
                                             const int* user_interrupt = nullptr,
                                             i_t iteration_limit       = 100000)
{
  constexpr f_t inf = std::numeric_limits<f_t>::infinity();
  const i_t m       = static_cast<i_t>(problem.row_lower.size());
  const i_t n       = static_cast<i_t>(problem.lower.size());
  if (static_cast<i_t>(x.size()) != n) { return std::nullopt; }
  for (i_t j = 0; j < n; ++j) {
    if (!std::isfinite(x[j])) { return std::nullopt; }
    if (problem.is_integer[j]) {
      if (std::abs(x[j] - std::round(x[j])) > integrality_tolerance) { return std::nullopt; }
      x[j] = std::round(x[j]);
    }
    x[j] = std::min(std::max(x[j], problem.lower[j]), problem.upper[j]);
  }

  // How far row i is off, less a share of what it may be off
  const auto violation = [&](i_t i, f_t share) {
    f_t activity = 0;
    for (i_t p = problem.offsets[i]; p < problem.offsets[i + 1]; ++p) {
      activity += problem.values[p] * x[problem.columns[p]];
    }
    f_t side = 0;
    if (std::isfinite(problem.row_lower[i])) { side = std::abs(problem.row_lower[i]); }
    if (std::isfinite(problem.row_upper[i])) {
      side = std::max(side, std::abs(problem.row_upper[i]));
    }
    return std::max(problem.row_lower[i] - activity, activity - problem.row_upper[i]) -
           share * (absolute_tolerance + relative_tolerance * side);
  };

  enum class row_state_t : uint8_t { outside, inside, broken };
  std::vector<row_state_t> rows(m, row_state_t::outside);
  std::vector<uint8_t> is_free(n, 0);
  bool is_broken = false;
  for (i_t i = 0; i < m; ++i) {
    // The rows of the LP are met only to its tolerance, so it gets all that use up much of theirs
    if (violation(i, f_t(0.5)) > 0) { rows[i] = row_state_t::broken; }
    is_broken = is_broken || rows[i] == row_state_t::broken;
  }
  if (!is_broken) { return x; }

  int64_t work_left = int64_t{400000} * iteration_limit;
  while (true) {
    if (cuopt::user_interrupt_requested(user_interrupt)) { return std::nullopt; }
    bool grows = false;
    for (i_t i = 0; i < m; ++i) {
      if (rows[i] == row_state_t::outside) { continue; }
      for (i_t p = problem.offsets[i]; p < problem.offsets[i + 1]; ++p) {
        const i_t j = problem.columns[p];
        if (is_free[j] || problem.is_integer[j] || problem.lower[j] == problem.upper[j]) {
          continue;
        }
        is_free[j] = 1;
        grows      = true;
      }
    }
    if (!grows) { return std::nullopt; }

    // Rows with a free column, in terms of the free columns
    std::vector<i_t> lp_column(n, -1);
    simplex::user_problem_t<i_t, f_t> lp(handle_ptr);
    std::vector<i_t> free_columns;
    for (i_t j = 0; j < n; ++j) {
      if (!is_free[j]) { continue; }
      lp_column[j] = static_cast<i_t>(free_columns.size());
      free_columns.push_back(j);
      lp.objective.push_back(problem.objective[j]);
      lp.lower.push_back(problem.lower[j]);
      lp.upper.push_back(problem.upper[j]);
      lp.var_types.push_back(simplex::variable_type_t::CONTINUOUS);
    }
    std::vector<f_t> lp_values;
    std::vector<i_t> lp_columns;
    std::vector<i_t> lp_offsets{0};
    for (i_t i = 0; i < m; ++i) {
      f_t fixed        = 0;
      f_t moving       = 0;
      const auto start = lp_columns.size();
      for (i_t p = problem.offsets[i]; p < problem.offsets[i + 1]; ++p) {
        const i_t j = problem.columns[p];
        if (!is_free[j]) {
          fixed += problem.values[p] * x[j];
          continue;
        }
        moving += problem.values[p] * x[j];
        lp_columns.push_back(lp_column[j]);
        lp_values.push_back(problem.values[p]);
      }
      if (lp_columns.size() == start) { continue; }
      if (rows[i] == row_state_t::outside) { rows[i] = row_state_t::inside; }
      f_t lower = problem.row_lower[i] - fixed;
      f_t upper = problem.row_upper[i] - fixed;
      if (rows[i] == row_state_t::inside) {
        // Within its tolerance as it is: it may stay there
        lower = std::min(lower, moving);
        upper = std::max(upper, moving);
      }
      if (lower == -inf && upper == inf) {
        lp_columns.resize(start);
        lp_values.resize(start);
        continue;
      }
      const i_t row = static_cast<i_t>(lp.rhs.size());
      lp.row_sense.push_back(upper == inf ? 'G' : lower == -inf ? 'L' : 'E');
      lp.rhs.push_back(lower == -inf ? upper : lower);
      if (std::isfinite(lower) && std::isfinite(upper) && lower < upper) {
        lp.range_rows.push_back(row);
        lp.range_value.push_back(upper - lower);
      }
      lp_offsets.push_back(static_cast<i_t>(lp_columns.size()));
    }
    lp.num_rows       = static_cast<i_t>(lp.rhs.size());
    lp.num_cols       = static_cast<i_t>(free_columns.size());
    lp.num_range_rows = static_cast<i_t>(lp.range_rows.size());
    csr_matrix_t<i_t, f_t> by_rows(lp.num_rows, lp.num_cols, static_cast<i_t>(lp_values.size()));
    by_rows.x         = std::move(lp_values);
    by_rows.j         = std::move(lp_columns);
    by_rows.row_start = std::move(lp_offsets);
    by_rows.to_compressed_col(lp.A);

    simplex::simplex_solver_settings_t<i_t, f_t> settings;
    settings.set_log(false);
    settings.primal_tol     = std::min(settings.primal_tol, f_t(0.1) * absolute_tolerance);
    settings.user_interrupt = user_interrupt;
    const int64_t lp_size   = std::max<int64_t>(int64_t{lp.num_rows} + lp.num_cols, 1);
    settings.iteration_limit =
      static_cast<i_t>(std::min<int64_t>(iteration_limit, work_left / lp_size));
    if (settings.iteration_limit < 1) { return std::nullopt; }
    simplex::lp_solution_t<i_t, f_t> solution(lp.num_rows, lp.num_cols);
    const auto status = simplex::solve_linear_program(lp, settings, solution);
    iteration_limit -= solution.iterations;
    // Each LP also costs a pass over all rows, its presolve and its factorizations
    work_left -= int64_t{m} + n + lp_size * (int64_t{solution.iterations} + 100);
    CUOPT_LOG_DEBUG("Repair of the final point: LP with %d rows and %d columns, %s, %d iterations",
                    static_cast<int>(lp.num_rows),
                    static_cast<int>(lp.num_cols),
                    simplex::lp_status_to_string(status).c_str(),
                    static_cast<int>(solution.iterations));
    if (status == simplex::lp_status_t::OPTIMAL) {
      const auto before = x;
      for (std::size_t k = 0; k < free_columns.size(); ++k) {
        const i_t j = free_columns[k];
        x[j]        = std::min(std::max(solution.x[k], problem.lower[j]), problem.upper[j]);
      }
      bool is_met = true;
      for (i_t i = 0; i < m && is_met; ++i) {
        // Also false for a value that is not a number
        is_met = violation(i, f_t(1)) <= 0;
      }
      if (is_met) { return x; }
      x = before;
    } else if (status != simplex::lp_status_t::INFEASIBLE &&
               status != simplex::lp_status_t::UNBOUNDED &&
               status != simplex::lp_status_t::UNBOUNDED_OR_INFEASIBLE &&
               status != simplex::lp_status_t::NUMERICAL_ISSUES) {
      // The budget is used up, or the caller has stopped it
      return std::nullopt;
    }
  }
}

template <typename i_t, typename f_t>
host_rows_t<i_t, f_t> host_rows(const optimization_problem_t<i_t, f_t>& op_problem,
                                const rmm::device_uvector<f_t>& row_scale)
{
  constexpr f_t inf = std::numeric_limits<f_t>::infinity();
  // Readers and callers also use it for "no bound"
  constexpr f_t infinite_side = 1e20;
  const auto stream           = op_problem.get_handle_ptr()->get_stream();
  const std::size_t m         = op_problem.get_n_constraints();
  const std::size_t n         = op_problem.get_n_variables();
  const auto factors          = cuopt::host_copy(row_scale, stream);
  host_rows_t<i_t, f_t> rows;
  rows.offsets         = cuopt::host_copy(op_problem.get_constraint_matrix_offsets(), stream);
  rows.columns         = cuopt::host_copy(op_problem.get_constraint_matrix_indices(), stream);
  rows.values          = cuopt::host_copy(op_problem.get_constraint_matrix_values(), stream);
  rows.row_lower       = cuopt::host_copy(op_problem.get_constraint_lower_bounds(), stream);
  rows.row_upper       = cuopt::host_copy(op_problem.get_constraint_upper_bounds(), stream);
  rows.lower           = cuopt::host_copy(op_problem.get_variable_lower_bounds(), stream);
  rows.upper           = cuopt::host_copy(op_problem.get_variable_upper_bounds(), stream);
  rows.objective       = cuopt::host_copy(op_problem.get_objective_coefficients(), stream);
  const auto types     = cuopt::host_copy(op_problem.get_variable_types(), stream);
  const auto row_types = cuopt::host_copy(op_problem.get_row_types(), stream);
  const auto rhs       = cuopt::host_copy(op_problem.get_constraint_bounds(), stream);
  // A caller gives the two sides of a row, or its type and its right side
  const bool typed = rows.row_lower.empty() && rows.row_upper.empty() && !row_types.empty();
  rows.row_lower.resize(m, -inf);
  rows.row_upper.resize(m, inf);
  rows.lower.resize(n, 0);
  rows.upper.resize(n, inf);
  rows.objective.resize(n, 0);
  for (std::size_t i = 0; i < m; ++i) {
    if (typed && row_types[i] != 'L') { rows.row_lower[i] = rhs[i]; }
    if (typed && row_types[i] != 'G') { rows.row_upper[i] = rhs[i]; }
    const f_t factor  = factors.empty() ? f_t(1) : factors[i];
    rows.row_lower[i] = rows.row_lower[i] <= -infinite_side ? -inf : rows.row_lower[i] / factor;
    rows.row_upper[i] = rows.row_upper[i] >= infinite_side ? inf : rows.row_upper[i] / factor;
    for (i_t p = rows.offsets[i]; p < rows.offsets[i + 1]; ++p) {
      rows.values[p] /= factor;
    }
  }
  rows.is_integer.resize(n, 0);
  for (std::size_t j = 0; j < types.size(); ++j) {
    rows.is_integer[j] = types[j] == var_t::INTEGER;
  }
  if (op_problem.get_sense()) {
    for (auto& c : rows.objective) {
      c = -c;
    }
  }
  return rows;
}

/**
 * @brief Gives the final point the tolerances that the caller has asked for, on the caller's rows
 *
 * The solver tests scaled rows of the presolved problem, so its point can break a row of the caller
 * by more than the tolerance. Then the continuous columns are moved.
 *
 * @return What the point breaks when it could not be repaired. The point stays then, and
 *         reject_point_beyond_limits says whether it can be returned.
 */
template <typename i_t, typename f_t>
std::optional<point_violation_t<i_t, f_t>> repair_final_point(
  mip_solution_t<i_t, f_t>& sol,
  const optimization_problem_t<i_t, f_t>& op_problem,
  const rmm::device_uvector<f_t>& row_scale,
  const typename mip_solver_settings_t<i_t, f_t>::tolerances_t& tolerances,
  const int* user_interrupt = nullptr)
{
  const auto status = sol.get_termination_status();
  if ((status != mip_termination_status_t::Optimal &&
       status != mip_termination_status_t::FeasibleFound) ||
      sol.get_solution().size() != static_cast<std::size_t>(op_problem.get_n_variables())) {
    return std::nullopt;
  }
  const auto stream = op_problem.get_handle_ptr()->get_stream();
  const auto worst  = [&](const rmm::device_uvector<f_t>& point) {
    return worst_point_violation(op_problem, row_scale, false, point, tolerances, stream);
  };
  const auto broken = worst(sol.get_solution());
  if (!broken.exceeds_limit()) { return std::nullopt; }

  const f_t objective = sol.get_objective_value();
  if (!op_problem.has_quadratic_objective() && !op_problem.has_quadratic_constraints()) {
    const auto repaired = repair_point<i_t, f_t>(op_problem.get_handle_ptr(),
                                                 host_rows(op_problem, row_scale),
                                                 cuopt::host_copy(sol.get_solution(), stream),
                                                 tolerances.absolute_tolerance,
                                                 tolerances.relative_tolerance,
                                                 tolerances.integrality_tolerance,
                                                 user_interrupt);
    if (repaired) {
      problem_t<i_t, f_t> full_problem(op_problem, tolerances);
      const auto is_accepted = [&](const rmm::device_uvector<f_t>& point, cuda::stream_ref) {
        return !worst(point).exceeds_limit();
      };
      const auto stats = sol.get_stats();
      mip_solution_t<i_t, f_t> replacement(mip_termination_status_t::NumericalError, stats, stream);
      if (use_original_space_solution_if_better(full_problem,
                                                *repaired,
                                                op_problem.get_sense(),
                                                f_t{0},
                                                stats.presolve_time,
                                                false,
                                                is_accepted,
                                                replacement)) {
        CUOPT_LOG_INFO(
          "The point of the solver breaks %s. The continuous variables were adjusted: objective "
          "%+.9e, before %+.9e",
          violation_text(op_problem, broken).c_str(),
          static_cast<double>(replacement.get_objective_value()),
          static_cast<double>(objective));
        sol = std::move(replacement);
        return std::nullopt;
      }
    }
  }
  return broken;
}

}  // namespace cuopt::mathematical_optimization::mip
