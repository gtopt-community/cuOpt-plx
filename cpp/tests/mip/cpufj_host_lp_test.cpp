/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Climbers made on the host (init_fj_cpu_from_host_lp and init_fj_cpu_from_host_model) had no
// relaxation (host_lp was null): the LP polish and the LP start returned at once without a word.
// They have it with mip_hyper_cpufj_lp_relaxation, which is off by default.

#include <dual_simplex/presolve.hpp>
#include <dual_simplex/simplex_solver_settings.hpp>
#include <mip_heuristics/feasibility_jump/cpu/climber.hpp>
#include <mip_heuristics/feasibility_jump/cpu/search/api.hpp>
#include <mip_heuristics/feasibility_jump/cpu/setup/lp.hpp>
#include <mip_heuristics/feasibility_jump/cpu/setup/structure.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <limits>
#include <memory>
#include <vector>

namespace cuopt::mathematical_optimization::test {

namespace {

constexpr double k_inf = std::numeric_limits<double>::infinity();

// min n + 2 y, n + y - s = 2.5, integer n in [0, 3], y in [0, 10], slack s >= 0
simplex::lp_problem_t<int, double> cover_lp()
{
  simplex::lp_problem_t<int, double> lp(nullptr, 1, 3, 3);
  lp.A.col_start  = {0, 1, 2, 3};
  lp.A.i          = {0, 0, 0};
  lp.A.x          = {1, 1, -1};
  lp.rhs          = {2.5};
  lp.objective    = {1, 2, 0};
  lp.lower        = {0, 0, 0};
  lp.upper        = {3, 10, k_inf};
  lp.obj_scale    = 1;
  lp.obj_constant = 0;
  return lp;
}

// With the slack as a column of the climber, and with the slack removed
class cpufj_host_lp : public testing::TestWithParam<int> {
 protected:
  std::unique_ptr<mip::fj_cpu_climber_t<int, double>> climber(const std::vector<double>& start,
                                                              bool lp_relaxation = true)
  {
    simplex::simplex_solver_settings_t<int, double> settings;
    if (lp_relaxation) { settings.submip_settings.cpufj_lp_relaxation = true; }
    return mip::init_fj_cpu_from_host_lp<int, double>(cover_lp(),
                                                      {simplex::variable_type_t::INTEGER,
                                                       simplex::variable_type_t::CONTINUOUS,
                                                       simplex::variable_type_t::CONTINUOUS},
                                                      GetParam(),
                                                      start,
                                                      settings,
                                                      preempted,
                                                      1);
  }
  std::atomic<bool> preempted{false};
};

}  // namespace

// n = 1 stays, and the LP moves y from 5 to its best value 1.5
TEST_P(cpufj_host_lp, polish_solves_the_lp_with_fixed_integers)
{
  auto fj = climber({1, 5, 3.5});
  mip::build_one_sided_rows(*fj);
  fj->h_best_objective = k_inf;
  fj->feasible_found   = true;
  ASSERT_TRUE(mip::apply_lp_polish(*fj, 10.0));
  EXPECT_NEAR(fj->h_best_assignment[0], 1.0, 1e-9);
  EXPECT_NEAR(fj->h_best_assignment[1], 1.5, 1e-6);
}

// The relaxation has n = 2.5 and y = 0: its rounding has n = 2 or 3 and not the start's 0
TEST_P(cpufj_host_lp, start_comes_from_the_relaxation)
{
  auto fj          = climber({0, 0, 0});
  fj->use_lp_start = true;
  mip::apply_lp_rounded_start(*fj, 1000.0);
  EXPECT_GE(fj->h_assignment[0], 2.0);
}

// Default: no relaxation, and the start and the polish leave the climber as it is
TEST_P(cpufj_host_lp, off_by_default)
{
  auto fj = climber({1, 5, 3.5}, false);
  EXPECT_EQ(fj->problem->host_lp, nullptr);
  mip::build_one_sided_rows(*fj);
  auto values = [&](const auto& v) {
    std::vector<double> out;
    for (int j = 0; j < fj->problem->n_variables; ++j) {
      out.push_back(v[j]);
    }
    return out;
  };
  const auto best  = values(fj->h_best_assignment);
  const auto point = values(fj->h_assignment);
  fj->use_lp_start = true;
  mip::apply_lp_rounded_start(*fj, 1000.0);
  fj->h_best_objective = k_inf;
  fj->feasible_found   = true;
  EXPECT_FALSE(mip::apply_lp_polish(*fj, 10.0));
  EXPECT_EQ(values(fj->h_assignment), point);
  EXPECT_EQ(values(fj->h_best_assignment), best);
}

// The early climbers are made from the user's model: a >= row, a <= row, a range and an equality.
// max -n - 2 y - z with integer n: n + y >= 2.5, y + z <= 9, 1 <= z <= 4 as a row, w = 7
TEST(cpufj_host_model_lp, polish_and_start_use_the_relaxation)
{
  std::atomic<bool> preempted{false};
  auto climber = [&](bool lp_relaxation = true) {
    mip::fj_settings_t settings;
    if (lp_relaxation) { settings.cpu_lp_relaxation = true; }
    return mip::init_fj_cpu_from_host_model<int, double>(
      4,
      4,
      6,
      true,
      1.0,
      0.0,
      {1, 1, 1, 1, 1, 1},
      {0, 1, 1, 2, 2, 3},
      {0, 2, 4, 5, 6},
      {-1, -2, -1, 0},
      {0, 0, 0, 0},
      {3, 10, 10, 10},
      {2.5, -k_inf, 1, 7},
      {k_inf, 9, 4, 7},
      {},
      {},
      {var_t::INTEGER, var_t::CONTINUOUS, var_t::CONTINUOUS, var_t::CONTINUOUS},
      {},
      preempted,
      settings);
  };
  EXPECT_EQ(climber(false)->problem->host_lp, nullptr);
  auto start          = climber();
  start->use_lp_start = true;
  mip::apply_lp_rounded_start(*start, 1000.0);
  EXPECT_GE(start->h_assignment[0], 2.0);
  EXPECT_NEAR(start->h_assignment[2], 1.0, 1e-6);
  EXPECT_NEAR(start->h_assignment[3], 7.0, 1e-6);

  auto polish          = climber();
  polish->h_assignment = std::vector<double>{1, 5, 3, 7};
  mip::recompute_lhs(*polish);
  polish->h_best_assignment = polish->h_assignment;
  mip::build_one_sided_rows(*polish);
  polish->h_best_objective = k_inf;
  polish->feasible_found   = true;
  ASSERT_TRUE(mip::apply_lp_polish(*polish, 10.0));
  EXPECT_NEAR(polish->h_best_assignment[0], 1.0, 1e-9);
  EXPECT_NEAR(polish->h_best_assignment[1], 1.5, 1e-6);
  EXPECT_NEAR(polish->h_best_assignment[2], 1.0, 1e-6);
}

INSTANTIATE_TEST_SUITE_P(structural_columns, cpufj_host_lp, testing::Values(2, 3));

}  // namespace cuopt::mathematical_optimization::test
