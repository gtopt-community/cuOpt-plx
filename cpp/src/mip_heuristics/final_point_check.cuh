/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cuopt/mathematical_optimization/mip/solver_settings.hpp>
#include <cuopt/mathematical_optimization/mip/solver_solution.hpp>
#include <cuopt/mathematical_optimization/optimization_problem.hpp>

#include <utilities/copy_helpers.hpp>
#include <utilities/logger.hpp>
#include <utilities/macros.cuh>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>
#include <cuda/functional>
#include <cuda/stream>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cuopt::mathematical_optimization::mip {

enum class point_part_t { row, column_bound, integrality };

/// Largest violation of one kind, measured against its limit and given in the units of the caller
template <typename i_t, typename f_t>
struct point_violation_t {
  point_part_t part{point_part_t::row};
  i_t index{-1};
  f_t violation{0};
  f_t limit{0};
  f_t ratio{0};  // violation / limit
  bool exceeds_limit() const { return ratio > f_t{1}; }
};

/// MIP row scaling keeps the factor of each row within [1 / 256, 256]. The solver tests the scaled
/// rows, so a point that it accepts may be off by 256 absolute tolerances in the caller's rows.
constexpr double largest_inverse_row_scale = 256.0;

/**
 * @brief Largest violation of a point relative to what the solver may rightly accept
 *
 * The limit of a row, in the units of the caller, is
 *   s * absolute_tolerance + relative_tolerance * max(|lb|, |ub|) + 1e-15 * k * sum |a_j x_j|
 * over its k entries, with s = 256 if the rows may have been scaled and 1 otherwise. The last term
 * covers the rounding of the sum. The limit of column bounds and integrality is the integrality
 * tolerance, as in the solver.
 *
 * @param[in] row_scale Factor of each row of the problem; empty if no row was scaled
 */
template <typename i_t, typename f_t>
point_violation_t<i_t, f_t> worst_point_violation(
  const optimization_problem_t<i_t, f_t>& op_problem,
  const rmm::device_uvector<f_t>& row_scale,
  bool rows_may_be_scaled,
  const rmm::device_uvector<f_t>& point,
  const typename mip_solver_settings_t<i_t, f_t>::tolerances_t& tolerances,
  cuda::stream_ref stream)
{
  using violation_t    = point_violation_t<i_t, f_t>;
  const auto policy    = rmm::exec_policy(stream);
  const auto the_worst = [] __host__ __device__(violation_t a, violation_t b) -> violation_t {
    return b.ratio > a.ratio || (b.ratio == a.ratio && b.index < a.index) ? b : a;
  };
  const f_t row_absolute =
    tolerances.absolute_tolerance * (rows_may_be_scaled ? f_t(largest_inverse_row_scale) : f_t(1));
  const f_t row_relative      = tolerances.relative_tolerance;
  const f_t column_limit      = tolerances.integrality_tolerance;
  constexpr f_t rounding      = 1e-15;
  constexpr f_t infinite_side = 1e20;  // readers and callers also use it for "no bound"

  const auto of_row = cuda::proclaim_return_type<violation_t>(
    [        =,
     offsets = make_span(op_problem.get_constraint_matrix_offsets()),
     columns = make_span(op_problem.get_constraint_matrix_indices()),
     values  = make_span(op_problem.get_constraint_matrix_values()),
     row_lb  = make_span(op_problem.get_constraint_lower_bounds()),
     row_ub  = make_span(op_problem.get_constraint_upper_bounds()),
     types   = make_span(op_problem.get_row_types()),
     rhs     = make_span(op_problem.get_constraint_bounds()),
     scale   = make_span(row_scale),
     x       = make_span(point)] __device__(i_t i) -> violation_t {
      f_t activity   = 0;
      f_t magnitude  = 0;
      const i_t from = offsets[i];
      const i_t to   = offsets[i + 1];
      for (i_t p = from; p < to; ++p) {
        const f_t term = values[p] * x[columns[p]];
        activity += term;
        magnitude += fabs(term);
      }
      const f_t factor = scale.size() == 0 ? f_t{1} : scale[i];
      // A caller gives the two sides of a row, or its type and its right side
      constexpr f_t inf = std::numeric_limits<f_t>::infinity();
      const bool typed  = row_lb.size() == 0 && row_ub.size() == 0 && types.size() != 0;
      f_t lower         = row_lb.size() == 0 ? -inf : row_lb[i];
      f_t upper         = row_ub.size() == 0 ? inf : row_ub[i];
      if (typed && types[i] != 'L') { lower = rhs[i]; }
      if (typed && types[i] != 'G') { upper = rhs[i]; }
      f_t side = 0;
      if (fabs(lower) < infinite_side) { side = fabs(lower); }
      if (fabs(upper) < infinite_side && fabs(upper) > side) { side = fabs(upper); }
      const f_t below     = lower - activity;
      const f_t above     = activity - upper;
      const f_t violation = (below > above ? below : above) / factor;
      const f_t limit =
        row_absolute + (row_relative * side + rounding * (to - from) * magnitude) / factor;
      return {point_part_t::row, i, violation, limit, violation > 0 ? violation / limit : f_t{0}};
    });
  const auto of_bounds = cuda::proclaim_return_type<violation_t>(
    [      =,
     lower = make_span(op_problem.get_variable_lower_bounds()),
     upper = make_span(op_problem.get_variable_upper_bounds()),
     x     = make_span(point)] __device__(i_t j) -> violation_t {
      const f_t below     = lower.size() == 0 ? -x[j] : lower[j] - x[j];
      const f_t above     = upper.size() == 0 ? f_t{0} : x[j] - upper[j];
      const f_t violation = below > above ? below : above;
      const f_t limit     = column_limit + rounding * fabs(x[j]);
      return {point_part_t::column_bound,
              j,
              violation,
              limit,
              violation > 0 ? violation / limit : f_t{0}};
    });
  const auto of_integrality = cuda::proclaim_return_type<violation_t>(
    [=, types = make_span(op_problem.get_variable_types()), x = make_span(point)] __device__(
      i_t j) -> violation_t {
      const f_t violation = types[j] == var_t::INTEGER ? fabs(x[j] - round(x[j])) : f_t{0};
      return {point_part_t::integrality,
              j,
              violation,
              column_limit,
              violation > 0 ? violation / column_limit : f_t{0}};
    });

  const auto rows  = thrust::make_counting_iterator<i_t>(0);
  const i_t n_rows = op_problem.get_n_constraints();
  const i_t n_cols = op_problem.get_n_variables();
  violation_t result =
    thrust::transform_reduce(policy, rows, rows + n_rows, of_row, violation_t{}, the_worst);
  result = the_worst(
    result,
    thrust::transform_reduce(policy, rows, rows + n_cols, of_bounds, violation_t{}, the_worst));
  if (op_problem.get_variable_types().size() == static_cast<std::size_t>(n_cols)) {
    result = the_worst(result,
                       thrust::transform_reduce(
                         policy, rows, rows + n_cols, of_integrality, violation_t{}, the_worst));
  }
  return result;
}

// Says which row or column a point breaks beyond its limit, and by how much
template <typename i_t, typename f_t>
std::string violation_text(const optimization_problem_t<i_t, f_t>& op_problem,
                           const point_violation_t<i_t, f_t>& worst)
{
  const bool is_row   = worst.part == point_part_t::row;
  const auto& names   = is_row ? op_problem.get_row_names() : op_problem.get_variable_names();
  const bool has_name = static_cast<std::size_t>(worst.index) < names.size();
  return std::format("{} {}{} by {:.3e}, limit {:.3e}",
                     is_row                                     ? "row"
                     : worst.part == point_part_t::column_bound ? "a bound of column"
                                                                : "the integrality of column",
                     worst.index,
                     has_name ? " (" + names[worst.index] + ")" : "",
                     static_cast<double>(worst.violation),
                     static_cast<double>(worst.limit));
}

template <typename i_t, typename f_t>
void log_point_beyond_limits(const std::string& point,
                             const optimization_problem_t<i_t, f_t>& op_problem,
                             const point_violation_t<i_t, f_t>& worst)
{
  CUOPT_LOG_ERROR("%s breaks %s", point.c_str(), violation_text(op_problem, worst).c_str());
}

// Lifts incumbents to the problem of the caller and keeps their order, best last. One that is
// beyond the limits there is left out: nobody can return it, so its objective must not cut anything
// off.
template <typename incumbents_t, typename lift_t, typename accept_t>
std::vector<typename incumbents_t::value_type> accepted_incumbents(const incumbents_t& incumbents,
                                                                   const lift_t& lift,
                                                                   const accept_t& is_accepted,
                                                                   cuda::stream_ref stream)
{
  std::vector<typename incumbents_t::value_type> accepted;
  for (const auto& incumbent : incumbents) {
    auto lifted = lift(incumbent.assignment);
    if (is_accepted && !is_accepted(cuopt::device_copy(lifted, stream), stream)) { continue; }
    accepted.push_back({incumbent.user_obj, std::move(lifted)});
  }
  return accepted;
}

// The point has passed the solver's test on the presolved problem. Postsolve may move it, and then
// it is only a solution as long as it is within the limits on the problem of the caller.
template <typename i_t, typename f_t>
void reject_point_beyond_limits(
  mip_solution_t<i_t, f_t>& sol,
  const optimization_problem_t<i_t, f_t>& op_problem,
  const rmm::device_uvector<f_t>& row_scale,
  bool rows_may_be_scaled,
  const typename mip_solver_settings_t<i_t, f_t>::tolerances_t& tolerances)
{
  const auto status = sol.get_termination_status();
  if ((status != mip_termination_status_t::Optimal &&
       status != mip_termination_status_t::FeasibleFound) ||
      sol.get_solution().size() != static_cast<std::size_t>(op_problem.get_n_variables())) {
    return;
  }
  const auto stream = op_problem.get_handle_ptr()->get_stream();
  const auto worst  = worst_point_violation(
    op_problem, row_scale, rows_may_be_scaled, sol.get_solution(), tolerances, stream);
  if (!worst.exceeds_limit()) { return; }
  log_point_beyond_limits(
    "Numerical error: the " + sol.get_termination_status_string() + " solution", op_problem, worst);
  sol = mip_solution_t<i_t, f_t>(mip_termination_status_t::NumericalError, sol.get_stats(), stream);
}

}  // namespace cuopt::mathematical_optimization::mip
