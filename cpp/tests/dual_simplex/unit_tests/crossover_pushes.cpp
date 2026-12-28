/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The pushes of crossover: a stable pivot in their ratio test, and dual simplex from the basis of
// the dual push in place of the primal push.

#include <dual_simplex/crossover.hpp>
#include <dual_simplex/push_ratio_test.hpp>
#include <math_optimization/tic_toc.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

struct candidate_t {
  double room;
  double rate;
};

push_ratio_test_t<int, double> choose(const std::vector<candidate_t>& candidates, double tol)
{
  push_ratio_test_t<int, double> test(tol);
  for (const auto& c : candidates) {
    test.bound_step(c.room, c.rate);
  }
  for (int k = 0; k < static_cast<int>(candidates.size()); ++k) {
    test.choose(candidates[k].room, candidates[k].rate, k);
  }
  return test;
}

// Transportation LP in equality form: rows are supplies then demands, one slack fixed at zero for
// each row, one column for each pair. Unit costs of only two values give a large optimal face, so
// a point in its interior leaves many superbasic variables.
struct transport_t {
  lp_problem_t<int, double> lp;
  lp_solution_t<int, double> interior;
  double optimum;
};

transport_t transport(int sources, int sinks, double upper)
{
  const int m = sources + sinks;
  const int n = sources * sinks + m;
  transport_t t{lp_problem_t<int, double>(nullptr, m, n, 2 * sources * sinks + m),
                lp_solution_t<int, double>(m, n),
                0.0};
  auto& lp       = t.lp;
  int nz         = 0;
  int j          = 0;
  auto new_entry = [&](int row, double value) {
    lp.A.i[nz]   = row;
    lp.A.x[nz++] = value;
  };
  for (int a = 0; a < sources; ++a) {
    for (int b = 0; b < sinks; ++b, ++j) {
      lp.A.col_start[j] = nz;
      new_entry(a, 1.0);
      new_entry(sources + b, 1.0);
      // cheap pairs: same parity. Supplies and demands of each parity are in balance.
      const bool cheap = (a + b) % 2 == 0;
      lp.objective[j]  = cheap ? 1.0 : 3.0;
      lp.lower[j]      = 0.0;
      lp.upper[j]      = upper;
      t.interior.x[j]  = cheap ? 1.0 : 0.0;
      t.interior.z[j]  = cheap ? 0.0 : 2.0;
      t.optimum += t.interior.x[j];
    }
  }
  for (int i = 0; i < m; ++i, ++j) {
    lp.A.col_start[j] = nz;
    new_entry(i, 1.0);
    lp.objective[j] = 0.0;
    lp.lower[j]     = 0.0;
    lp.upper[j]     = 0.0;
    t.interior.x[j] = 0.0;
  }
  lp.A.col_start[n] = nz;
  // y = 1 for the sources and 0 for the sinks: z = c - A^T y
  for (int i = 0; i < m; ++i) {
    t.interior.y[i]                   = i < sources ? 1.0 : 0.0;
    t.interior.z[sources * sinks + i] = -t.interior.y[i];
    lp.rhs[i]                         = 0.0;
  }
  for (int k = 0; k < sources * sinks; ++k) {
    lp.rhs[k / sinks] += t.interior.x[k];
    lp.rhs[sources + k % sinks] += t.interior.x[k];
  }
  lp.obj_constant = 0.0;
  lp.obj_scale    = 1.0;
  return t;
}

struct outcome_t {
  crossover_status_t status;
  double objective;
  int basic;
  double worst_bound;
};

outcome_t run(const transport_t& t, int cleanup, int factor_backend)
{
  simplex_solver_settings_t<int, double> settings;
  settings.crossover_backend      = 0;
  settings.crossover_cleanup      = cleanup;
  settings.simplex_factor_backend = factor_backend;
  lp_solution_t<int, double> sol(t.lp.num_rows, t.lp.num_cols);
  std::vector<variable_status_t> vstatus(t.lp.num_cols);
  const auto status = crossover(t.lp, settings, t.interior, tic(), sol, vstatus);
  double worst      = 0.0;
  for (int j = 0; j < t.lp.num_cols; ++j) {
    worst = std::max({worst, t.lp.lower[j] - sol.x[j], sol.x[j] - t.lp.upper[j]});
  }
  const int basic =
    static_cast<int>(std::count(vstatus.begin(), vstatus.end(), variable_status_t::BASIC));
  return {status, sol.user_objective, basic, worst};
}

}  // namespace

// The smallest ratio is at a pivot of 1e-12; the next one, within the tolerance, is a good pivot
TEST(push_ratio_test, takes_the_largest_pivot_within_the_tolerance)
{
  const auto test = choose({{0.5e-12, -1e-10}, {2.0, 1.0}, {0.25, 0.5}, {0.0050000001, 1.0}}, 1e-6);
  EXPECT_EQ(test.blocking, 3);
  EXPECT_DOUBLE_EQ(test.pivot, 1.0);
  EXPECT_DOUBLE_EQ(test.step_length, 0.0050000001);
}

TEST(push_ratio_test, no_blocking_variable_is_a_full_step)
{
  const auto test = choose({{2.0, 1.0}, {5.0, -3.0}}, 1e-6);
  EXPECT_EQ(test.blocking, -1);
  EXPECT_DOUBLE_EQ(test.step_length, 1.0);
}

// A variable that is slightly past its bound blocks at once: the step is zero, never negative
TEST(push_ratio_test, no_negative_step)
{
  const auto test = choose({{-1e-8, 2.0}, {1.0, 1.0}}, 1e-6);
  EXPECT_EQ(test.blocking, 0);
  EXPECT_EQ(test.step_length, 0.0);
}

// The sparse and the dense dual push visit the candidates in a different order
TEST(push_ratio_test, equal_pivots_do_not_depend_on_the_order)
{
  push_ratio_test_t<int, double> test(1e-6);
  for (int k = 0; k < 3; ++k) {
    test.bound_step(0.0, 1.0);
  }
  for (const int k : {2, 0, 1}) {
    test.choose(0.0, k == 1 ? -1.0 : 1.0, k);
  }
  EXPECT_EQ(test.blocking, 0);
}

class crossover_pushes : public ::testing::TestWithParam<int> {};

// From the interior of a large optimal face to a vertex, with and without upper bounds
TEST_P(crossover_pushes, interior_of_the_optimal_face_reaches_a_vertex)
{
  for (const double upper : {inf, 4.0}) {
    const auto t = transport(12, 16, upper);
    for (const int cleanup : {0, 1}) {
      const auto r = run(t, cleanup, GetParam());
      EXPECT_EQ(r.status, crossover_status_t::OPTIMAL) << "upper " << upper << " " << cleanup;
      EXPECT_NEAR(r.objective, t.optimum, 1e-7);
      EXPECT_EQ(r.basic, t.lp.num_rows);
      EXPECT_LE(r.worst_bound, 1e-6);
    }
  }
}

// Duals that are far from feasible: the basis of the dual push is no start for dual simplex, and
// the primal push has to give the vertex
TEST_P(crossover_pushes, poor_duals_still_reach_a_vertex)
{
  auto t = transport(12, 16, inf);
  for (int i = 0; i < t.lp.num_rows; ++i) {
    t.interior.y[i] = (i % 3) * 5.0;
  }
  for (int j = 0; j < t.lp.num_cols; ++j) {
    double z = t.lp.objective[j];
    for (int p = t.lp.A.col_start[j]; p < t.lp.A.col_start[j + 1]; ++p) {
      z -= t.lp.A.x[p] * t.interior.y[t.lp.A.i[p]];
    }
    t.interior.z[j] = z;
  }
  const auto r = run(t, 1, GetParam());
  EXPECT_EQ(r.status, crossover_status_t::OPTIMAL);
  EXPECT_NEAR(r.objective, t.optimum, 1e-7);
}

// A time limit or a halt in dual phase 1 of the clean-up is reported as what it is
TEST_P(crossover_pushes, stop_in_dual_phase_1_is_no_numerical_issue)
{
  struct reset_t {
    ~reset_t() { forced_dual_phase1_status_for_tests.reset(); }
  } reset;
  // Negative costs, and a start point with every variable at zero: the crossover starts from the
  // basis of the slacks, neither primal nor dual feasible, so the clean-up needs dual phase 1.
  // All the supply is always shipped, so 5 less for each unit does not change the optimal vertices.
  constexpr int sources = 12;
  auto t                = transport(sources, 16, inf);
  for (int j = 0; j < t.lp.num_cols - t.lp.num_rows; ++j) {
    t.lp.objective[j] -= 5.0;
  }
  for (int i = 0; i < sources; ++i) {
    t.optimum -= 5.0 * t.lp.rhs[i];
  }
  std::fill(t.interior.x.begin(), t.interior.x.end(), 0.0);
  std::fill(t.interior.y.begin(), t.interior.y.end(), 0.0);
  t.interior.z     = t.lp.objective;
  const auto whole = run(t, 0, GetParam());
  EXPECT_EQ(whole.status, crossover_status_t::OPTIMAL);
  EXPECT_NEAR(whole.objective, t.optimum, 1e-7);
  for (const auto& [phase1, expected] :
       {std::pair{dual_status_t::TIME_LIMIT, crossover_status_t::TIME_LIMIT},
        std::pair{dual_status_t::CONCURRENT_LIMIT, crossover_status_t::CONCURRENT_LIMIT},
        std::pair{dual_status_t::NUMERICAL, crossover_status_t::NUMERICAL_ISSUES}}) {
    forced_dual_phase1_status_for_tests = phase1;
    EXPECT_EQ(run(t, 0, GetParam()).status, expected);
  }
}

// 0 native LU, 1 gtlu
INSTANTIATE_TEST_SUITE_P(factor_backends, crossover_pushes, ::testing::Values(0, 1));

}  // namespace cuopt::mathematical_optimization::simplex::test
