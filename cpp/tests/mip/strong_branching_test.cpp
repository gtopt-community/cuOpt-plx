/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <branch_and_bound/pseudo_costs.hpp>

#include <dual_simplex/phase2.hpp>
#include <dual_simplex/solve.hpp>
#include <math_optimization/tic_toc.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace cuopt::mathematical_optimization::mip::test {

namespace {

using simplex::basis_update_mpf_t;
using simplex::lp_problem_t;
using simplex::lp_solution_t;
using simplex::lp_status_t;
using simplex::simplex_solver_settings_t;
using simplex::variable_status_t;
using simplex::variable_type_t;

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

// Multidimensional knapsack: maximize the profit, one slack for each row. Fixed coefficients.
lp_problem_t<int, double> knapsack(int rows, int items)
{
  const int n = items + rows;
  lp_problem_t<int, double> lp(nullptr, rows, n, items * rows + rows);
  unsigned state = 12345;
  auto draw      = [&]() {
    state = state * 1103515245u + 12345u;
    return static_cast<double>((state >> 16) % 90 + 10);
  };
  std::vector<double> sum(rows, 0.0);
  int nz = 0;
  for (int j = 0; j < items; ++j) {
    lp.A.col_start[j] = nz;
    for (int i = 0; i < rows; ++i) {
      lp.A.i[nz] = i;
      lp.A.x[nz] = draw();
      sum[i] += lp.A.x[nz++];
    }
    lp.objective[j] = -draw();
    lp.lower[j]     = 0.0;
    lp.upper[j]     = 1.0;
  }
  for (int i = 0; i < rows; ++i) {
    const int j       = items + i;
    lp.A.col_start[j] = nz;
    lp.A.i[nz]        = i;
    lp.A.x[nz++]      = 1.0;
    lp.objective[j]   = 0.0;
    lp.lower[j]       = 0.0;
    lp.upper[j]       = inf;
    lp.rhs[i]         = std::floor(sum[i] / 2.0) + 0.5;
  }
  lp.A.col_start[n] = nz;
  lp.obj_constant   = 0.0;
  lp.obj_scale      = 1.0;
  return lp;
}

class strong_branching_test : public ::testing::TestWithParam<int> {
 protected:
  static constexpr int rows  = 30;
  static constexpr int items = 120;

  strong_branching_test()
    : lp(knapsack(rows, items)), root(rows, items + rows), factors(rows, 100), basic_list(rows)
  {
    settings.set_log(false);
    settings.simplex_factor_backend = GetParam();
    vstatus.resize(items + rows);
    const auto status = simplex::solve_linear_program_with_advanced_basis(
      lp, tic(), settings, root, factors, basic_list, nonbasic_list, vstatus, edge_norms);
    EXPECT_EQ(status, lp_status_t::OPTIMAL);
    root_objective = simplex::compute_objective(lp, root.x);
    for (int j = 0; j < items; ++j) {
      if (std::abs(root.x[j] - std::round(root.x[j])) > 1e-6) { fractional.push_back(j); }
    }
    lp.A.to_compressed_row(rows_of_A);
  }

  // Objective change of each fractional variable: down and up, one after the other
  std::vector<double> changes(int per_child, int total, int threads)
  {
    settings.strong_branching_simplex_iteration_limit = per_child;
    settings.strong_branching_total_iteration_limit   = total;
    settings.num_threads                              = threads;
    pseudo_costs_t<int, double> costs(items + rows, settings);
    costs.Arow = rows_of_A;
    std::vector<variable_type_t> types(items + rows, variable_type_t::INTEGER);
    std::fill(types.begin() + items, types.end(), variable_type_t::CONTINUOUS);
    const std::vector<int> new_slacks;
    // The solves change the state of the factors in the last digits: each run gets its own copy
    basis_update_mpf_t<int, double> own_factors = factors;
#pragma omp parallel num_threads(threads)
#pragma omp single
    strong_branching<int, double>(lp,
                                  settings,
                                  tic(),
                                  new_slacks,
                                  types,
                                  root,
                                  fractional,
                                  root_objective,
                                  inf,
                                  vstatus,
                                  edge_norms,
                                  basic_list,
                                  nonbasic_list,
                                  own_factors,
                                  nullptr,
                                  costs);
    std::vector<double> result;
    for (const int j : fractional) {
      const double part = root.x[j] - std::floor(root.x[j]);
      // NaN if the variable has no pseudo-cost
      result.push_back(costs.get_pseudocost_down(j, nan) * part);
      result.push_back(costs.get_pseudocost_up(j, nan) * (1.0 - part));
      EXPECT_TRUE(std::isfinite(result[result.size() - 2]) && std::isfinite(result.back()));
    }
    return result;
  }

  double change_from_scratch(int j, bool up)
  {
    lp_problem_t<int, double> child     = lp;
    (up ? child.lower : child.upper)[j] = up ? 1.0 : 0.0;
    simplex_solver_settings_t<int, double> cold;
    cold.set_log(false);
    lp_solution_t<int, double> solution(rows, items + rows);
    std::vector<variable_status_t> status(items + rows);
    std::vector<double> norms;
    EXPECT_EQ(simplex::solve_linear_program_advanced(child, tic(), cold, solution, status, norms),
              lp_status_t::OPTIMAL);
    return simplex::compute_objective(child, solution.x) - root_objective;
  }

  lp_problem_t<int, double> lp;
  simplex_solver_settings_t<int, double> settings;
  lp_solution_t<int, double> root;
  basis_update_mpf_t<int, double> factors;
  std::vector<int> basic_list;
  std::vector<int> nonbasic_list;
  std::vector<variable_status_t> vstatus;
  std::vector<double> edge_norms;
  std::vector<int> fractional;
  csr_matrix_t<int, double> rows_of_A{0, 0, 0};
  double root_objective{0.0};
};

}  // namespace

// The children start from the factors of the root: the same optima as LPs solved from scratch
TEST_P(strong_branching_test, children_reach_their_optimum)
{
  ASSERT_GE(fractional.size(), 8u);
  const auto values = changes(1000, -1, 4);
  for (size_t k = 0; k < fractional.size(); ++k) {
    EXPECT_NEAR(values[2 * k], change_from_scratch(fractional[k], false), 1e-6);
    EXPECT_NEAR(values[2 * k + 1], change_from_scratch(fractional[k], true), 1e-6);
  }
}

// With a total limit the best estimates get their LPs and the others keep the estimate, and the
// number of threads makes no difference
TEST_P(strong_branching_test, total_iteration_limit)
{
  ASSERT_GE(fractional.size(), 8u);
  const auto full     = changes(1000, -1, 1);
  const auto estimate = changes(0, -1, 1);
  EXPECT_EQ(changes(1000, 0, 4), estimate);
  const auto no_effect = changes(1000, 1000000, 4);
  for (size_t i = 0; i < full.size(); ++i) {
    EXPECT_NEAR(no_effect[i], full[i], 1e-9);
  }

  const auto limited = changes(1000, 20, 1);
  for (const int threads : {2, 4, 8}) {
    EXPECT_EQ(changes(1000, 20, threads), limited);
  }

  double worst_with_lp   = inf;
  double best_without_lp = 0.0;
  int with_lp            = 0;
  for (size_t k = 0; k < fractional.size(); ++k) {
    auto same = [&](const std::vector<double>& other) {
      return std::abs(limited[2 * k] - other[2 * k]) < 1e-9 &&
             std::abs(limited[2 * k + 1] - other[2 * k + 1]) < 1e-9;
    };
    const bool same_as_estimate = same(estimate);
    const bool same_as_full     = same(full);
    EXPECT_TRUE(same_as_estimate || same_as_full);
    const double score = std::max(estimate[2 * k], 1e-6) * std::max(estimate[2 * k + 1], 1e-6);
    if (same_as_estimate) {
      if (!same_as_full) { best_without_lp = std::max(best_without_lp, score); }
    } else {
      ++with_lp;
      worst_with_lp = std::min(worst_with_lp, score);
    }
  }
  EXPECT_GT(with_lp, 0);
  EXPECT_LT(with_lp, static_cast<int>(fractional.size()));
  EXPECT_GE(worst_with_lp, best_without_lp * (1.0 - 1e-9));
}

// 0 native LU, 1 gtlu
INSTANTIATE_TEST_SUITE_P(factor_backends, strong_branching_test, ::testing::Values(0, 1));

}  // namespace cuopt::mathematical_optimization::mip::test
