/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "../linear_programming/utilities/pdlp_test_utilities.cuh"
#include "mip_utils.cuh"

#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/mip/solver_solution.hpp>
#include <mip_heuristics/presolve/trivial_presolve.cuh>
#include <mip_heuristics/relaxed_lp/relaxed_lp.cuh>
#include <pdlp/pdlp.cuh>
#include <pdlp/utilities/problem_checking.cuh>
#include <utilities/common_utils.hpp>
#include <utilities/error.hpp>
#include <utilities/row_type_form.hpp>

#include <raft/sparse/detail/cusparse_wrappers.h>
#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <thrust/count.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sequence.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cuopt::mathematical_optimization::test {

constexpr double default_time_limit    = 10;
constexpr bool default_heuristics_only = true;

TEST(termination_status, trivial_presolve_optimality_test)
{
  auto [termination_status, obj_val, lb] = test_mps_file(
    "mip/trivial-presolve-optimality.mps", default_time_limit, default_heuristics_only);
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_EQ(obj_val, -1);
}

TEST(termination_status, trivial_presolve_no_obj_vars_test)
{
  auto [termination_status, obj_val, lb] = test_mps_file(
    "mip/trivial-presolve-no-obj-vars.mps", default_time_limit, default_heuristics_only);
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_EQ(obj_val, 0);
}

TEST(termination_status, presolve_optimality_test)
{
  auto [termination_status, obj_val, lb] =
    test_mps_file("mip/sudoku.mps", default_time_limit, default_heuristics_only);
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_EQ(obj_val, 0);
}

TEST(termination_status, presolve_infeasible_test)
{
  auto [termination_status, obj_val, lb] =
    test_mps_file("mip/presolve-infeasible.mps", default_time_limit, default_heuristics_only);
  EXPECT_EQ(termination_status, mip_termination_status_t::Infeasible);
}

TEST(termination_status, feasible_found_test)
{
  auto [termination_status, obj_val, lb] =
    test_mps_file("mip/gen-ip054.mps", default_time_limit, default_heuristics_only);
  EXPECT_EQ(termination_status, mip_termination_status_t::FeasibleFound);
}

TEST(termination_status, timeout_test)
{
  auto [termination_status, obj_val, lb] =
    test_mps_file("mip/stein9inf.mps", default_time_limit, default_heuristics_only);
  EXPECT_EQ(termination_status, mip_termination_status_t::TimeLimit);
}

TEST(termination_status, optimality_test)
{
  auto [termination_status, obj_val, lb] =
    test_mps_file("mip/bb_optimality.mps", default_time_limit, false);
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_NEAR(obj_val, 2, 1e-6);
}

// Ensure the lower bound on maximization problems when BB times out has the right sign
TEST(termination_status, lower_bound_bb_timeout)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/cod105_max.mps", 5.0, false);
  EXPECT_EQ(termination_status, mip_termination_status_t::FeasibleFound);
  EXPECT_GE(obj_val, 6);
  EXPECT_GE(lb, obj_val);
}

TEST(termination_status, crossing_bounds_infeasible)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/crossing_var_bounds.mps", 0.5, false);
  EXPECT_EQ(termination_status, mip_termination_status_t::Infeasible);
}

TEST(termination_status, gf2_presolve_optimal)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/enlight_hard.mps", 1.5, true);
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
}

TEST(termination_status, gf2_presolve_infeasible)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/enlight11.mps", 1.5, true);
  EXPECT_EQ(termination_status, mip_termination_status_t::Infeasible);
}

TEST(termination_status, slda_presolve_optimal)
{
  auto [termination_status, obj_val, lb] = test_mps_file("mip/neos-787933.mps", 30, false);
  EXPECT_EQ(termination_status, mip_termination_status_t::Optimal);
  EXPECT_NEAR(obj_val, 30.0, 1e-6);
}

TEST(termination_status, bb_infeasible_test)
{
  // First, check that presolve doesn't reduce the problem to infeasibility
  {
    auto [termination_status, obj_val, lb] = test_mps_file("mip/stein9inf.mps", 1, true);
    EXPECT_EQ(termination_status, mip_termination_status_t::TimeLimit);
  }
  // Ensure that B&B proves the MIP infeasible
  {
    auto [termination_status, obj_val, lb] = test_mps_file("mip/stein9inf.mps", 30, false);
    EXPECT_EQ(termination_status, mip_termination_status_t::Infeasible);
  }
}

namespace {

constexpr double k_inf = std::numeric_limits<double>::infinity();

struct small_mip_t {
  std::vector<double> values;
  std::vector<int> indices;
  std::vector<int> offsets;
  std::vector<double> row_lb;
  std::vector<double> row_ub;
  std::vector<double> cost;  // of the minimization
  std::vector<double> ub;
  std::vector<char> types;
  std::vector<double> start;
  std::vector<double> lb{};  // empty: 0
};

// x - y = 1 with the ray (1, 1) (cuopt issue #2486)
small_mip_t unbounded_integer()
{
  return {{1, -1}, {0, 1}, {0, 2}, {1}, {1}, {-1, -1}, {k_inf, k_inf}, {'I', 'C'}, {3, 2}};
}

// b + y - z = 1 with binary b and the ray (0, 1, 1)
small_mip_t unbounded_with_binary()
{
  return {{1, 1, -1},
          {0, 1, 2},
          {0, 3},
          {1},
          {1},
          {5, -2, 1},
          {1, k_inf, k_inf},
          {'I', 'C', 'C'},
          {1, 4, 4}};
}

// As unbounded_integer, with an integer column that is in no row and carries the ray (our comment
// on cuopt issue #2450)
small_mip_t unbounded_empty_column()
{
  return {{1, 1},
          {0, 1},
          {0, 2},
          {1},
          {4},
          {1, 1, -1},
          {k_inf, k_inf, k_inf},
          {'I', 'I', 'I'},
          {1, 0, 7}};
}

// x + y >= 3 and x + 2 y <= 2
small_mip_t infeasible_root()
{
  return {{1, 1, 1, 2},
          {0, 1, 0, 1},
          {0, 2, 4},
          {3, -k_inf},
          {k_inf, 2},
          {1, 1},
          {k_inf, k_inf},
          {'I', 'I'},
          {1, 0}};
}

// x is fixed to 1 and x >= 2; the other row is satisfiable (cuopt issue #2485)
small_mip_t infeasible_row_of_fixed_column()
{
  return {{1, 1, 1},
          {0, 1, 2},
          {0, 1, 3},
          {2, 1},
          {k_inf, k_inf},
          {1, 1, 2},
          {1, 5, 5},
          {'I', 'I', 'I'},
          {1, 1, 0},
          {1, 0, 0}};
}

// The second row has no entry and needs an activity of at least 1
small_mip_t infeasible_empty_row()
{
  return {{1, 1}, {0, 1}, {0, 2, 2}, {2, 1}, {k_inf, k_inf}, {1, 1}, {5, 5}, {'I', 'I'}, {1, 1}};
}

// Optimum 2 at x = 2, y = 0. The last two columns are in no row: one has no cost and no upper
// bound (cuopt issue #2450), and one has a cost and its best bound.
small_mip_t optimal_with_unused_columns()
{
  return {{1, 1},
          {0, 1},
          {0, 2},
          {2},
          {4},
          {1, 3, 0, 1},
          {k_inf, k_inf, k_inf, k_inf},
          {'I', 'I', 'C', 'I'},
          {3, 0, 0, 0}};
}

// The ray of unbounded_integer, and two binaries with a + b >= 3: the relaxation is infeasible in
// primal and dual
small_mip_t infeasible_with_ray()
{
  return {{1, -1, 1, 1},
          {0, 1, 2, 3},
          {0, 2, 4},
          {1, 3},
          {1, k_inf},
          {-1, -1, 0, 0},
          {k_inf, k_inf, 1, 1},
          {'I', 'C', 'I', 'I'},
          {1, 0, 1, 1}};
}

// x_0 <= 0, x_{k+1} <= x_k and x_9 >= 1e-5, and a binary b with cost 1 in a row b + x_0 <= 2. The
// start breaks each row by 9.1e-7, less than the tolerance of the MIP, but no point meets the rows.
small_mip_t infeasible_but_for_the_tolerance()
{
  constexpr int n = 10;
  small_mip_t mip;
  mip.offsets        = {0};
  const auto add_row = [&mip](std::vector<std::pair<int, double>> row, double lower, double upper) {
    for (const auto& [column, value] : row) {
      mip.indices.push_back(column);
      mip.values.push_back(value);
    }
    mip.offsets.push_back(mip.values.size());
    mip.row_lb.push_back(lower);
    mip.row_ub.push_back(upper);
  };
  add_row({{0, 1}}, -k_inf, 0);
  for (int k = 1; k < n; ++k) {
    add_row({{k - 1, -1}, {k, 1}}, -k_inf, 0);
  }
  add_row({{n - 1, 1}}, 1e-5, k_inf);
  add_row({{0, 1}, {n, 1}}, -k_inf, 2);
  mip.cost.assign(n + 1, 0);
  mip.cost[n] = 1;
  mip.ub.assign(n + 1, k_inf);
  mip.ub[n] = 1;
  mip.types.assign(n + 1, 'C');
  mip.types[n] = 'I';
  for (int k = 0; k < n; ++k) {
    mip.start.push_back(9.1e-7 * (k + 1));
  }
  mip.start.push_back(1);
  return mip;
}

// x <= 0 and x >= 1e-4, and a binary b with cost 1 in a row b + x <= 2. The rows contradict each
// other by more than the 1e-5 that Papilo tolerates. The start breaks each of the two by 5e-5,
// which the final check accepts: rows may have been scaled, so its limit is 256 times 1e-6.
small_mip_t infeasible_by_two_rows()
{
  return {{1, 1, 1, 1},
          {0, 0, 0, 1},
          {0, 1, 2, 4},
          {-k_inf, 1e-4, -k_inf},
          {0, k_inf, 2},
          {0, 1},
          {1, 1},
          {'C', 'I'},
          {5e-5, 1}};
}

mip_solution_t<int, double> solve_small_mip(const raft::handle_t& handle,
                                            const small_mip_t& mip,
                                            bool maximize,
                                            bool presolve,
                                            bool start,
                                            bool row_types,
                                            bool deterministic = false)
{
  io::mps_data_model_t<int, double> model;
  auto cost = mip.cost;
  if (maximize) {
    for (auto& c : cost) {
      c = -c;
    }
    model.set_maximize(true);
  }
  model.set_csr_constraint_matrix(mip.values, mip.indices, mip.offsets);
  model.set_constraint_lower_bounds(mip.row_lb);
  model.set_constraint_upper_bounds(mip.row_ub);
  model.set_objective_coefficients(cost);
  model.set_variable_lower_bounds(mip.lb.empty() ? std::vector<double>(cost.size(), 0.0) : mip.lb);
  model.set_variable_upper_bounds(mip.ub);
  model.set_variable_types(mip.types);
  auto settings       = mip_solver_settings_t<int, double>{};
  settings.time_limit = 20;
  settings.presolver  = presolve ? presolver_t::Default : presolver_t::None;
  if (deterministic) { settings.determinism_mode = CUOPT_MODE_DETERMINISTIC; }
  if (start) {
    settings.add_initial_solution(
      mip.start.data(), static_cast<int>(mip.start.size()), handle.get_stream());
  }
  return solve_mip(&handle, row_types ? with_row_types(model) : model, settings);
}

}  // namespace

// Maximize, presolve, MIP start, rows given by type and right side
class mip_without_optimum : public testing::TestWithParam<std::tuple<bool, bool, bool, bool>> {};

// The root LP is unbounded: no optimum, and no finite bound
TEST_P(mip_without_optimum, unbounded)
{
  const raft::handle_t handle{};
  const auto [maximize, presolve, start, row_types] = GetParam();
  for (const auto& mip : {unbounded_integer(), unbounded_with_binary(), unbounded_empty_column()}) {
    SCOPED_TRACE(mip.cost.size() == 2 ? "integer" : mip.ub[0] == 1 ? "binary" : "empty column");
    const auto solution = solve_small_mip(handle, mip, maximize, presolve, start, row_types);
    const auto status   = solution.get_termination_status();
    EXPECT_TRUE(status == mip_termination_status_t::Unbounded ||
                status == mip_termination_status_t::UnboundedOrInfeasible)
      << solution.get_termination_status_string();
    // A start is a feasible point, so that the problem is not infeasible
    if (start && !presolve) { EXPECT_EQ(status, mip_termination_status_t::Unbounded); }
    EXPECT_EQ(solution.get_solution_bound(), maximize ? k_inf : -k_inf);
  }
}

// The deterministic mode has no early heuristics, so that only the start of the user can tell the
// two verdicts apart
TEST_P(mip_without_optimum, a_feasible_start_rules_out_infeasible)
{
  const raft::handle_t handle{};
  const auto [maximize, presolve, start, row_types] = GetParam();
  if (!start) { GTEST_SKIP() << "the verdict with a start"; }
  auto mip = unbounded_empty_column();
  EXPECT_EQ(solve_small_mip(handle, mip, maximize, presolve, start, row_types, true)
              .get_termination_status(),
            mip_termination_status_t::Unbounded);
  if (presolve) { return; }
  // A start that breaks the row proves nothing
  mip.start = {5, 5, 7};
  EXPECT_EQ(solve_small_mip(handle, mip, maximize, presolve, start, row_types, true)
              .get_termination_status(),
            mip_termination_status_t::UnboundedOrInfeasible);
}

// With presolve the verdict is that of Papilo
TEST_P(mip_without_optimum, a_feasible_start_contradicts_infeasible)
{
  const raft::handle_t handle{};
  const auto [maximize, presolve, start, row_types] = GetParam();
  if (!start) { GTEST_SKIP() << "the verdict with a start"; }
  auto mip            = infeasible_by_two_rows();
  const auto solution = solve_small_mip(handle, mip, maximize, presolve, start, row_types, true);
  EXPECT_NE(solution.get_termination_status(), mip_termination_status_t::Infeasible);
  if (!presolve) { return; }
  EXPECT_EQ(solution.get_termination_status(), mip_termination_status_t::FeasibleFound)
    << solution.get_termination_status_string();
  EXPECT_EQ(solution.get_solution().size(), mip.start.size());
  EXPECT_EQ(solution.get_solution_bound(), maximize ? k_inf : -k_inf);
  // A start that breaks a row by more proves nothing
  mip.start[0] = 0.5;
  EXPECT_EQ(solve_small_mip(handle, mip, maximize, presolve, start, row_types, true)
              .get_termination_status(),
            mip_termination_status_t::Infeasible);
}

TEST_P(mip_without_optimum, infeasible)
{
  const raft::handle_t handle{};
  const auto [maximize, presolve, start, row_types] = GetParam();
  for (const auto& [name, mip] :
       {std::pair{"root", infeasible_root()},
        std::pair{"row of a fixed column", infeasible_row_of_fixed_column()},
        std::pair{"row without entries", infeasible_empty_row()}}) {
    SCOPED_TRACE(name);
    const auto solution = solve_small_mip(handle, mip, maximize, presolve, start, row_types);
    EXPECT_EQ(solution.get_termination_status(), mip_termination_status_t::Infeasible)
      << solution.get_termination_status_string();
    EXPECT_EQ(solution.get_solution_bound(), maximize ? -k_inf : k_inf);
  }
}

TEST_P(mip_without_optimum, unused_columns_keep_the_objective_finite)
{
  const raft::handle_t handle{};
  const auto [maximize, presolve, start, row_types] = GetParam();
  auto solution =
    solve_small_mip(handle, optimal_with_unused_columns(), maximize, presolve, start, row_types);
  EXPECT_EQ(solution.get_termination_status(), mip_termination_status_t::Optimal)
    << solution.get_termination_status_string();
  EXPECT_NEAR(solution.get_objective_value(), maximize ? -2.0 : 2.0, 1e-6);
  for (const double value : host_copy(solution.get_solution(), handle.get_stream())) {
    EXPECT_TRUE(std::isfinite(value)) << value;
  }
}

TEST_P(mip_without_optimum, infeasible_with_ray)
{
  const raft::handle_t handle{};
  const auto [maximize, presolve, start, row_types] = GetParam();
  const auto solution =
    solve_small_mip(handle, infeasible_with_ray(), maximize, presolve, start, row_types);
  const auto status = solution.get_termination_status();
  EXPECT_TRUE(status == mip_termination_status_t::Infeasible ||
              status == mip_termination_status_t::UnboundedOrInfeasible)
    << solution.get_termination_status_string();
}

// The root LP is infeasible, but the start is feasible within the tolerance and not the best such
// point: neither of the two results may be sold as an optimum
TEST_P(mip_without_optimum, tolerance_does_not_make_the_start_optimal)
{
  const raft::handle_t handle{};
  const auto [maximize, presolve, start, row_types] = GetParam();
  const auto solution                               = solve_small_mip(
    handle, infeasible_but_for_the_tolerance(), maximize, presolve, start, row_types);
  if (solution.get_termination_status() == mip_termination_status_t::Optimal) {
    EXPECT_NEAR(solution.get_objective_value(), 0.0, 1e-6);
  }
}

INSTANTIATE_TEST_SUITE_P(
  termination_status,
  mip_without_optimum,
  testing::Combine(testing::Bool(), testing::Bool(), testing::Bool(), testing::Bool()));

// min of the sum of all columns with x_0 + x_1 >= 1, and no row for the other columns. The early
// heuristics see these columns, because they start before presolve. A work array that is too short
// ends in an illegal access only with many of them; with few, the index check of an assert build
// (DEFINE_ASSERT) finds it. The empty rows test the same in the other direction. (cuopt issue
// #2484)
TEST(termination_status, columns_and_rows_without_entries)
{
  const raft::handle_t handle{};
  for (const auto [n, n_empty_rows] :
       {std::pair{3, 0}, std::pair{40, 40}, std::pair{1000, 1000}, std::pair{100000, 100000}}) {
    const std::vector<double> values{1, 1};
    const std::vector<int> columns{0, 1};
    std::vector<int> offsets(n_empty_rows + 2, 2);
    offsets[0] = 0;
    std::vector<double> row_lower(n_empty_rows + 1, -1.0);
    row_lower[0] = 1;
    io::mps_data_model_t<int, double> model;
    model.set_csr_constraint_matrix(values, columns, offsets);
    model.set_constraint_lower_bounds(row_lower);
    model.set_constraint_upper_bounds(std::vector<double>(n_empty_rows + 1, 4.0));
    model.set_objective_coefficients(std::vector<double>(n, 1.0));
    model.set_variable_lower_bounds(std::vector<double>(n, 0.0));
    model.set_variable_types(std::vector<char>(n, 'I'));
    for (const double upper : {5.0, 1.0}) {  // general integers, then binaries
      model.set_variable_upper_bounds(std::vector<double>(n, upper));
      for (const bool row_types : {false, true}) {
        for (const auto presolver : {presolver_t::Default, presolver_t::None}) {
          mip_solver_settings_t<int, double> settings;
          settings.time_limit = 30;
          settings.presolver  = presolver;
          const auto solution =
            solve_mip(&handle, row_types ? with_row_types(model) : model, settings);
          EXPECT_EQ(solution.get_termination_status(), mip_termination_status_t::Optimal)
            << n << " columns: " << solution.get_termination_status_string();
          EXPECT_NEAR(solution.get_objective_value(), 1.0, 1e-6) << n << " columns";
        }
      }
    }
  }
}

}  // namespace cuopt::mathematical_optimization::test
