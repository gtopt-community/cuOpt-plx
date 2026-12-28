/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <mip_heuristics/final_point_check.cuh>
#include <mip_heuristics/known_point.cuh>
#include <mip_heuristics/point_repair.cuh>
#include <mip_heuristics/presolve/semi_continuous.cuh>
#include <mip_heuristics/solution_publication.cuh>

#include <cuopt/mathematical_optimization/solve.hpp>
#include <utilities/copy_helpers.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace cuopt::mathematical_optimization::test {

namespace {

// Rows: x + y <= 4 and 1000 <= 1000 y <= 3000, with x integer in [0, 3] and y in [0, 3]
class final_point_check : public ::testing::Test {
 protected:
  final_point_check() : problem(&handle), no_scale(0, handle.get_stream())
  {
    const std::vector<double> values{1, 1, 1000};
    const std::vector<int> columns{0, 1, 1};
    const std::vector<int> offsets{0, 2, 3};
    const std::vector<double> row_lower{-std::numeric_limits<double>::infinity(), 1000};
    const std::vector<double> row_upper{4, 3000};
    const std::vector<double> lower{0, 0};
    const std::vector<double> upper{3, 3};
    const std::vector<double> objective{1, 1};
    const std::vector<var_t> types{var_t::INTEGER, var_t::CONTINUOUS};
    problem.set_csr_constraint_matrix(values.data(), 3, columns.data(), 3, offsets.data(), 3);
    problem.set_constraint_lower_bounds(row_lower.data(), 2);
    problem.set_constraint_upper_bounds(row_upper.data(), 2);
    problem.set_variable_lower_bounds(lower.data(), 2);
    problem.set_variable_upper_bounds(upper.data(), 2);
    problem.set_objective_coefficients(objective.data(), 2);
    problem.set_variable_types(types.data(), 2);
  }

  mip::point_violation_t<int, double> worst(const std::vector<double>& x, bool scaled = false)
  {
    return mip::worst_point_violation(problem,
                                      no_scale,
                                      scaled,
                                      cuopt::device_copy(x, handle.get_stream()),
                                      tolerances,
                                      handle.get_stream());
  }

  mip_termination_status_t status_after(const std::vector<double>& x,
                                        mip_termination_status_t status,
                                        bool scaled = false)
  {
    solver_stats_t<int, double> stats;
    stats.set_solution_bound(-3.0);
    mip_solution_t<int, double> solution(cuopt::device_copy(x, handle.get_stream()),
                                         {},
                                         x[0] + x[1],
                                         0.0,
                                         status,
                                         0.0,
                                         0.0,
                                         0.0,
                                         stats);
    mip::reject_point_beyond_limits(solution, problem, no_scale, scaled, tolerances);
    EXPECT_EQ(solution.get_solution_bound(), -3.0);
    const bool rejected =
      solution.get_termination_status() == mip_termination_status_t::NumericalError;
    EXPECT_EQ(solution.get_solution().size(), rejected ? 0 : x.size());
    return solution.get_termination_status();
  }

  raft::handle_t handle;
  optimization_problem_t<int, double> problem;
  rmm::device_uvector<double> no_scale;
  mip_solver_settings_t<int, double>::tolerances_t tolerances{};
};

constexpr auto k_optimal  = mip_termination_status_t::Optimal;
constexpr auto k_feasible = mip_termination_status_t::FeasibleFound;
constexpr auto k_error    = mip_termination_status_t::NumericalError;

}  // namespace

TEST_F(final_point_check, keeps_points_within_the_limits)
{
  EXPECT_EQ(worst({1, 2}).ratio, 0.0);
  EXPECT_EQ(status_after({1, 2}, k_optimal), k_optimal);
  EXPECT_EQ(status_after({1, 2}, k_feasible), k_feasible);
  // Half of the tolerance: row, bound of a column, integrality
  EXPECT_EQ(status_after({2, 2 + 0.5e-6}, k_optimal), k_optimal);
  EXPECT_EQ(status_after({-0.5e-5, 2}, k_optimal), k_optimal);
  EXPECT_EQ(status_after({1 + 0.5e-5, 2}, k_optimal), k_optimal);
}

TEST_F(final_point_check, names_the_largest_violation)
{
  // Row 0 is broken by 1e-3 and row 1 by 1: relative to equal limits, row 1 is the worst
  const auto row = worst({1.001, 3.001});
  EXPECT_EQ(row.part, mip::point_part_t::row);
  EXPECT_EQ(row.index, 1);
  EXPECT_NEAR(row.violation, 1.0, 1e-9);
  EXPECT_NEAR(row.limit, 1e-6, 1e-7);

  const auto bound = worst({-1, 2});
  EXPECT_EQ(bound.part, mip::point_part_t::column_bound);
  EXPECT_EQ(bound.index, 0);
  EXPECT_DOUBLE_EQ(bound.violation, 1.0);

  const auto integrality = worst({1.25, 2});
  EXPECT_EQ(integrality.part, mip::point_part_t::integrality);
  EXPECT_EQ(integrality.index, 0);
  EXPECT_DOUBLE_EQ(integrality.violation, 0.25);
}

TEST_F(final_point_check, rejects_points_beyond_the_limits)
{
  const std::vector<std::vector<double>> points{{2, 2 + 1e-4}, {-1, 2}, {1.25, 2}, {1, 0.5}};
  for (const auto& x : points) {
    EXPECT_EQ(status_after(x, k_optimal), k_error);
    EXPECT_EQ(status_after(x, k_feasible), k_error);
    // A status that claims no solution stays as it is
    EXPECT_EQ(status_after(x, mip_termination_status_t::Unbounded),
              mip_termination_status_t::Unbounded);
  }
}

TEST_F(final_point_check, allows_for_the_scaling_of_the_rows)
{
  // Off by 1e-4: 100 tolerances, which a row scaled by 1/256 may show in the caller's units
  const std::vector<double> x{2, 2 + 1e-4};
  EXPECT_EQ(status_after(x, k_optimal, false), k_error);
  EXPECT_EQ(status_after(x, k_optimal, true), k_optimal);
  EXPECT_EQ(status_after({2, 2 + 3e-4}, k_optimal, true), k_error);

  // The same violation measured on a problem whose first row was multiplied by 1/128
  const auto original = worst({2, 2.5}, true);
  const auto stream   = handle.get_stream();
  auto scale          = cuopt::device_copy(std::vector<double>{1.0 / 128, 1.0}, stream);
  const std::vector<double> values{1.0 / 128, 1.0 / 128, 1000};
  const std::vector<int> columns{0, 1, 1};
  const std::vector<int> offsets{0, 2, 3};
  const std::vector<double> row_upper{4.0 / 128, 3000};
  problem.set_csr_constraint_matrix(values.data(), 3, columns.data(), 3, offsets.data(), 3);
  problem.set_constraint_upper_bounds(row_upper.data(), 2);
  const auto scaled =
    mip::worst_point_violation(problem,
                               scale,
                               true,
                               cuopt::device_copy(std::vector<double>{2, 2.5}, stream),
                               tolerances,
                               stream);
  EXPECT_EQ(scaled.index, original.index);
  EXPECT_DOUBLE_EQ(scaled.violation, original.violation);
  EXPECT_DOUBLE_EQ(scaled.limit, original.limit);
}

// Rows given by a type and a right side: x + y <= 4, y >= 1 and x + 2 y = 5
TEST(final_point_check_rows, given_by_type)
{
  const raft::handle_t handle{};
  const auto stream = handle.get_stream();
  optimization_problem_t<int, double> problem(&handle);
  const std::vector<double> values{1, 1, 1, 1, 2};
  const std::vector<int> columns{0, 1, 1, 0, 1};
  const std::vector<int> offsets{0, 2, 3, 5};
  const std::vector<double> rhs{4, 1, 5};
  const std::vector<char> types{'L', 'G', 'E'};
  problem.set_csr_constraint_matrix(values.data(), 5, columns.data(), 5, offsets.data(), 4);
  problem.set_constraint_bounds(rhs.data(), 3);
  problem.set_row_types(types.data(), 3);
  const std::vector<double> objective{1, 1};
  problem.set_objective_coefficients(objective.data(), 2);

  const rmm::device_uvector<double> no_scale(0, stream);
  const auto worst = [&](const std::vector<double>& x) {
    return mip::worst_point_violation(problem,
                                      no_scale,
                                      false,
                                      cuopt::device_copy(x, stream),
                                      mip_solver_settings_t<int, double>::tolerances_t{},
                                      stream);
  };
  EXPECT_FALSE(worst({1, 2}).exceeds_limit());
  EXPECT_EQ(worst({5, 0}).index, 1);
  EXPECT_EQ(worst({1, 3}).index, 2);
  EXPECT_NEAR(worst({1, 3}).violation, 2.0, 1e-12);
  EXPECT_EQ(worst({4, 2}).index, 2);
  EXPECT_NEAR(worst({3, 1}).violation, 0.0, 1e-12);
}

class count_incumbents_t : public internals::get_solution_callback_t {
 public:
  void get_solution(void*, void*, void*, void*) override { ++calls; }
  int calls{0};
};

// The same limits hold for the incumbents that a callback gets
TEST_F(final_point_check, a_callback_gets_no_incumbent_beyond_the_limits)
{
  count_incumbents_t callback;
  mip_solver_settings_t<int, double> settings;
  settings.set_mip_callback(&callback);
  const solver_stats_t<int, double> stats;
  mip::solution_publication_t<int, double> publication(settings, stats);

  // As after a presolve that lost row 1: the reduced problem accepts what the original rejects
  const std::vector<double> row_lower{-std::numeric_limits<double>::infinity(), 0};
  optimization_problem_t<int, double> reduced(problem);
  reduced.set_constraint_lower_bounds(row_lower.data(), 2);
  mip::problem_t<int, double> solved(reduced);
  solved.preprocess_problem();
  solved.presolve_data.original_point_is_accepted = [this](const rmm::device_uvector<double>& x,
                                                           cuda::stream_ref stream) {
    return !mip::worst_point_violation(problem, no_scale, false, x, tolerances, stream)
              .exceeds_limit();
  };
  // Row 1 needs y >= 1. The rejected point is the better one and must not hide the other.
  EXPECT_FALSE(publication.publish_if_better(&solved, {0, 0.9}, 0.9));
  EXPECT_EQ(callback.calls, 0);
  EXPECT_FALSE(publication.best_accepted().has_value());
  EXPECT_TRUE(publication.publish_if_better(&solved, {0, 1}, 1.0));
  EXPECT_EQ(callback.calls, 1);
  // The solve returns this one when its final point is beyond the limits
  EXPECT_FALSE(publication.publish_if_better(&solved, {0, 0.8}, 0.8));
  ASSERT_TRUE(publication.best_accepted().has_value());
  EXPECT_EQ(publication.best_accepted()->assignment, (std::vector<double>{0, 1}));
  EXPECT_DOUBLE_EQ(publication.best_accepted()->user_objective, 1.0);
}

// An early incumbent that is lost with presolve must not become the cut-off of branch and bound
TEST_F(final_point_check, a_rejected_incumbent_gives_no_upper_bound)
{
  struct incumbent_t {
    double user_obj;
    std::vector<double> assignment;
  };
  // Without the column x, that presolve has fixed at 0. Row 1 needs y >= 1.
  const std::vector<incumbent_t> incumbents{{2, {2}}, {1, {1}}, {0.9, {0.9}}};
  const auto lift = [](const std::vector<double>& y) { return std::vector<double>{0, y[0]}; };
  const std::function<bool(const rmm::device_uvector<double>&, cuda::stream_ref)> is_accepted =
    [this](const auto& x, cuda::stream_ref stream) {
      return !mip::worst_point_violation(problem, no_scale, false, x, tolerances, stream)
                .exceeds_limit();
    };
  const auto stream   = handle.get_stream();
  const auto accepted = mip::accepted_incumbents(incumbents, lift, is_accepted, stream);
  ASSERT_EQ(accepted.size(), 2);
  EXPECT_EQ(accepted.back().user_obj, 1);
  EXPECT_EQ(accepted.back().assignment, (std::vector<double>{0, 1}));

  const std::vector<incumbent_t> none{incumbents.back()};
  EXPECT_TRUE(mip::accepted_incumbents(none, lift, is_accepted, stream).empty());
}

// min x with x binary and a x >= 7, so x = 1. For a > 7e5 the implied bound 7 / a is below 1e-5.
// Presolve then takes it for 0 and removes the row, and x = 0 breaks it by 7.
TEST(final_point_check_solve, a_row_lost_in_presolve_is_no_solution)
{
  const raft::handle_t handle{};
  for (const double a : {1e3, 5e5, 1e6, 1e9}) {
    optimization_problem_t<int, double> problem(&handle);
    const double value = -a;
    const double upper = -7;
    const double lower = -std::numeric_limits<double>::infinity();
    const double zero  = 0;
    const double one   = 1;
    const int column   = 0;
    const int offsets[]{0, 1};
    const var_t type = var_t::INTEGER;
    problem.set_csr_constraint_matrix(&value, 1, &column, 1, offsets, 2);
    problem.set_constraint_lower_bounds(&lower, 1);
    problem.set_constraint_upper_bounds(&upper, 1);
    problem.set_variable_lower_bounds(&zero, 1);
    problem.set_variable_upper_bounds(&one, 1);
    problem.set_objective_coefficients(&one, 1);
    problem.set_variable_types(&type, 1);

    mip_solver_settings_t<int, double> settings;
    settings.time_limit = 10;
    const auto solution = solve_mip(problem, settings);
    const auto status   = solution.get_termination_status();
    if (a <= 5e5) { EXPECT_EQ(status, k_optimal) << a; }
    if (status == k_optimal || status == k_feasible) {
      const auto x = cuopt::host_copy(solution.get_solution(), handle.get_stream());
      EXPECT_GE(a * x[0], 7 - 1e-3) << a;
    } else {
      EXPECT_EQ(status, k_error) << a;
    }
  }
}

// The point of the solver is off by less than the limit for scaled rows, but by more than the
// tolerance that the caller has asked for
TEST_F(final_point_check, a_point_beyond_the_tolerance_is_repaired)
{
  const auto stream = handle.get_stream();
  const auto repair = [&](const std::vector<double>& x) {
    solver_stats_t<int, double> stats;
    stats.set_solution_bound(3.0);
    mip_solution_t<int, double> solution(
      cuopt::device_copy(x, stream), {}, x[0] + x[1], 0.0, k_optimal, 0.0, 0.0, 0.0, stats);
    const auto left = mip::repair_final_point(solution, problem, no_scale, tolerances);
    EXPECT_FALSE(left.has_value());
    return solution;
  };
  // Row 0 is off by 1e-4. x stays at 2, and y goes to its best value.
  const auto solution = repair({2, 2 + 1e-4});
  EXPECT_EQ(solution.get_termination_status(), k_optimal);
  EXPECT_NEAR(solution.get_objective_value(), 3.0, 1e-9);
  const auto x = cuopt::host_copy(solution.get_solution(), stream);
  EXPECT_EQ(x[0], 2.0);
  EXPECT_NEAR(x[1], 1.0, 1e-9);
  // A point within the tolerance is not touched
  const std::vector<double> good{2, 2 + 0.5e-6};
  EXPECT_EQ(cuopt::host_copy(repair(good).get_solution(), stream), good);
}

// The status, bound and gap are those of the point that is returned
TEST_F(final_point_check, a_repaired_point_is_optimal_only_within_the_gap)
{
  const auto stream = handle.get_stream();
  // Row 1 is off: y = 0.9 has to become 1, and the objective goes from 2.9 to 3
  const std::vector<double> x{2, 0.9};
  const auto repair = [&](double bound) {
    solver_stats_t<int, double> stats;
    stats.set_solution_bound(bound);
    mip_solution_t<int, double> solution(
      cuopt::device_copy(x, stream), {}, 2.9, 0.0, k_optimal, 0.0, 0.0, 0.0, stats);
    EXPECT_FALSE(mip::repair_final_point(solution, problem, no_scale, tolerances).has_value());
    EXPECT_NEAR(solution.get_objective_value(), 3.0, 1e-9);
    EXPECT_DOUBLE_EQ(solution.get_solution_bound(), bound);
    return solution;
  };
  const auto worse = repair(2.9);
  EXPECT_EQ(worse.get_termination_status(), k_feasible);
  EXPECT_NEAR(worse.get_mip_gap(), 0.1 / 3, 1e-9);
  EXPECT_EQ(repair(3.0).get_termination_status(), k_optimal);
  tolerances.relative_mip_gap = 0.05;
  EXPECT_EQ(repair(2.9).get_termination_status(), k_optimal);
}

// The solver gets a semi-continuous column as a continuous one with a binary, and that is the
// problem of the repair: the column stays at 0 or within its bounds
TEST(final_point_repair, a_semi_continuous_column_stays_on_its_side)
{
  const raft::handle_t handle{};
  const auto stream    = handle.get_stream();
  constexpr double inf = std::numeric_limits<double>::infinity();
  // min s + 2 y, s + y >= 1, s = 0 or 2 <= s <= 5, y in [0, 5]
  optimization_problem_t<int, double> problem(&handle);
  const std::vector<double> values{1, 1};
  const std::vector<int> columns{0, 1};
  const std::vector<int> offsets{0, 2};
  const std::vector<double> row_lower{1};
  const std::vector<double> row_upper{inf};
  const std::vector<double> lower{2, 0};
  const std::vector<double> upper{5, 5};
  const std::vector<double> objective{1, 2};
  const std::vector<var_t> types{var_t::SEMI_CONTINUOUS, var_t::CONTINUOUS};
  problem.set_csr_constraint_matrix(values.data(), 2, columns.data(), 2, offsets.data(), 2);
  problem.set_constraint_lower_bounds(row_lower.data(), 1);
  problem.set_constraint_upper_bounds(row_upper.data(), 1);
  problem.set_variable_lower_bounds(lower.data(), 2);
  problem.set_variable_upper_bounds(upper.data(), 2);
  problem.set_objective_coefficients(objective.data(), 2);
  problem.set_variable_types(types.data(), 2);
  mip_solver_settings_t<int, double> settings;
  ASSERT_TRUE((mip::reformulate_semi_continuous<int, double>(problem, settings, nullptr)));
  ASSERT_EQ(problem.get_n_variables(), 3);

  const rmm::device_uvector<double> no_scale(0, stream);
  const auto repair = [&](const std::vector<double>& x) {
    solver_stats_t<int, double> stats;
    stats.set_solution_bound(-inf);
    mip_solution_t<int, double> solution(
      cuopt::device_copy(x, stream), {}, x[0] + 2 * x[1], 0.0, k_feasible, 0.0, 0.0, 0.0, stats);
    EXPECT_FALSE(
      mip::repair_final_point(solution, problem, no_scale, settings.tolerances).has_value());
    return cuopt::host_copy(solution.get_solution(), stream);
  };
  // At 0 the row is off by 1e-4, although s would be cheaper than y
  const auto at_zero = repair({0, 1 - 1e-4, 0});
  EXPECT_NEAR(at_zero[0], 0.0, 1e-6);
  EXPECT_NEAR(at_zero[1], 1.0, 1e-6);
  // Active, but below its lower bound
  const auto active = repair({2 - 1e-4, 0, 1});
  EXPECT_NEAR(active[0], 2.0, 1e-6);
  EXPECT_NEAR(active[1], 0.0, 1e-6);
}

// The rows are given in the units of the caller again, whatever their factor
TEST_F(final_point_check, rows_on_the_host_have_the_units_of_the_caller)
{
  const auto stream = handle.get_stream();
  const auto scale  = cuopt::device_copy(std::vector<double>{0.5, 4.0}, stream);
  const auto rows   = mip::host_rows(problem, scale);
  EXPECT_EQ(rows.values, (std::vector<double>{2, 2, 250}));
  EXPECT_EQ(rows.row_lower, (std::vector<double>{-std::numeric_limits<double>::infinity(), 250}));
  EXPECT_EQ(rows.row_upper, (std::vector<double>{8, 750}));
  EXPECT_EQ(rows.is_integer, (std::vector<uint8_t>{1, 0}));
}

// x_0 + ... in a chain: x_k - x_(k+1) = 0 for k < n - 1, x_0 = b with b = 1 and x_(n-1) = z / n,
// with an integer z. Moving x_0 moves the whole chain, so the first small LP has no solution.
TEST(final_point_repair, grows_until_the_rows_can_be_met)
{
  const raft::handle_t handle{};
  constexpr int n = 40;
  mip::host_rows_t<int, double> problem;
  const auto add = [&](std::vector<std::pair<int, double>> row, double lower, double upper) {
    for (const auto& [j, a] : row) {
      problem.columns.push_back(j);
      problem.values.push_back(a);
    }
    problem.offsets.push_back(static_cast<int>(problem.columns.size()));
    problem.row_lower.push_back(lower);
    problem.row_upper.push_back(upper);
  };
  problem.offsets = {0};
  add({{0, 1.0}}, 1, 1);
  for (int k = 0; k + 1 < n; ++k) {
    add({{k, 1.0}, {k + 1, -1.0}}, 0, 0);
  }
  // The end of the chain is held by the integer column n, within a range
  add({{n - 1, 1.0}, {n, -1.0}}, -0.25, 0.25);
  problem.lower.assign(n + 1, 0.0);
  problem.upper.assign(n + 1, 10.0);
  problem.objective.assign(n + 1, 1.0);
  problem.is_integer.assign(n + 1, 0);
  problem.is_integer[n] = 1;

  std::vector<double> x(n + 1, 1.0 + 1e-3);
  x[n]              = 1.0 + 1e-7;
  const auto repair = [&] { return mip::repair_point(&handle, problem, x, 1e-6, 1e-12, 1e-5); };
  const auto fixed  = repair();
  ASSERT_TRUE(fixed.has_value());
  for (int k = 0; k < n; ++k) {
    EXPECT_NEAR((*fixed)[k], 1.0, 1e-5);
  }
  EXPECT_EQ((*fixed)[n], 1.0);

  // All LPs share one budget, and the caller can stop them
  const auto limited = [&](const int* interrupt, int iterations) {
    return mip::repair_point(&handle, problem, x, 1e-6, 1e-12, 1e-5, interrupt, iterations)
      .has_value();
  };
  int interrupt = 0;
  EXPECT_TRUE(limited(&interrupt, 100000));
  EXPECT_FALSE(limited(&interrupt, 1));
  interrupt = 1;
  EXPECT_FALSE(limited(&interrupt, 100000));

  // With the integer at 2 no choice of the others meets the rows
  x[n] = 2;
  EXPECT_FALSE(repair().has_value());
  // Not an integer point, not a number
  x[n] = 1.5;
  EXPECT_FALSE(repair().has_value());
  x[n] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(repair().has_value());
}

// The result has no point: a known point takes its place, and what it contradicts is not claimed
TEST_F(final_point_check, a_known_point_stands_in)
{
  const auto stream = handle.get_stream();
  mip::problem_t<int, double> full_problem(problem);
  full_problem.preprocess_problem();
  const auto is_accepted = [this](const rmm::device_uvector<double>& x, cuda::stream_ref stream) {
    return !mip::worst_point_violation(problem, no_scale, false, x, tolerances, stream)
              .exceeds_limit();
  };
  const auto stand_in = [&](mip_solution_t<int, double>& solution,
                            const std::vector<double>& x,
                            bool relaxation_unbounded = false) {
    return mip::use_original_space_solution_if_better(
      full_problem, x, false, 0.0, 0.0, relaxation_unbounded, is_accepted, solution);
  };
  constexpr double inf = std::numeric_limits<double>::infinity();

  // The point of the solver is lost with presolve, and a worse one is known
  solver_stats_t<int, double> stats;
  stats.set_solution_bound(0.5);
  const std::vector<double> lost{0, 0.5};
  mip_solution_t<int, double> solution(
    cuopt::device_copy(lost, stream), {}, 0.5, 0.0, k_optimal, 0.0, 0.0, 0.0, stats);
  EXPECT_FALSE(stand_in(solution, {0, 1}));
  mip::reject_point_beyond_limits(solution, problem, no_scale, false, tolerances);
  EXPECT_EQ(solution.get_termination_status(), k_error);
  EXPECT_FALSE(stand_in(solution, lost));
  EXPECT_TRUE(stand_in(solution, {0, 1}));
  EXPECT_EQ(solution.get_termination_status(), k_feasible);
  EXPECT_EQ(cuopt::host_copy(solution.get_solution(), stream), (std::vector<double>{0, 1}));
  EXPECT_DOUBLE_EQ(solution.get_objective_value(), 1.0);
  EXPECT_DOUBLE_EQ(solution.get_solution_bound(), 0.5);

  stats.set_solution_bound(inf);
  mip_solution_t<int, double> infeasible(mip_termination_status_t::Infeasible, stats, stream);
  EXPECT_FALSE(stand_in(infeasible, lost));
  EXPECT_EQ(infeasible.get_termination_status(), mip_termination_status_t::Infeasible);
  EXPECT_TRUE(stand_in(infeasible, {0, 1}));
  EXPECT_EQ(infeasible.get_termination_status(), k_feasible);
  EXPECT_EQ(infeasible.get_solution_bound(), -inf);

  stats.set_solution_bound(-inf);
  mip_solution_t<int, double> open(mip_termination_status_t::UnboundedOrInfeasible, stats, stream);
  EXPECT_TRUE(stand_in(open, {0, 1}, true));
  EXPECT_EQ(open.get_termination_status(), mip_termination_status_t::Unbounded);
  EXPECT_EQ(open.get_solution().size(), 2);
}

}  // namespace cuopt::mathematical_optimization::test
