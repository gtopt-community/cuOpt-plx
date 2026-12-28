/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Host-only: the LP that barrier solves reports the objective of the user, dualized or not.

#include <dual_simplex/presolve.hpp>
#include <dual_simplex/simplex_solver_settings.hpp>
#include <dual_simplex/solve.hpp>
#include <dual_simplex/user_problem.hpp>

#include <gtest/gtest.h>

#include <limits>
#include <vector>

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// min  x + 2*y + 10  s.t.  x + y >= 1,  x, y >= 0  ->  11 at (1, 0)
// max -x - 2*y + 10  s.t.  x + y >= 1,  x, y >= 0  ->   9 at (1, 0)
user_problem_t<int, double> cover_problem(bool maximize)
{
  user_problem_t<int, double> problem(nullptr);
  problem.num_rows  = 1;
  problem.num_cols  = 2;
  problem.objective = {1.0, 2.0};
  problem.A.m       = 1;
  problem.A.n       = 2;
  problem.A.nz_max  = 2;
  problem.A.reallocate(2);
  problem.A.col_start    = {0, 1, 2};
  problem.A.i            = {0, 0};
  problem.A.x            = {1.0, 1.0};
  problem.rhs            = {1.0};
  problem.row_sense      = {'G'};
  problem.lower          = {0.0, 0.0};
  problem.upper          = {kInf, kInf};
  problem.num_range_rows = 0;
  problem.obj_constant   = maximize ? -10.0 : 10.0;
  problem.obj_scale      = maximize ? -1.0 : 1.0;
  problem.var_types.assign(2, variable_type_t::CONTINUOUS);
  return problem;
}

}  // namespace

TEST(dualize_objective, constant_and_sense_are_kept)
{
  for (const bool maximize : {false, true}) {
    for (const int dualize : {0, 1}) {
      const auto user_problem = cover_problem(maximize);
      simplex_solver_settings_t<int, double> settings;
      settings.barrier = true;  // dualization only applies to barrier solves
      settings.dualize = dualize;
      settings.log.log = false;
      lp_problem_t<int, double> lp(nullptr, 1, 1, 1);
      std::vector<int> new_slacks;
      dualize_info_t<int, double> dualize_info;
      convert_user_problem(user_problem, settings, lp, new_slacks, dualize_info);
      ASSERT_EQ(dualize_info.solving_dual, dualize == 1);
      // The optimum is 1 for the primal and minus that for the dual, also a minimization.
      const double optimum = dualize == 1 ? -1.0 : 1.0;
      EXPECT_DOUBLE_EQ(compute_user_objective(lp, optimum), maximize ? 9.0 : 11.0)
        << "maximize " << maximize << " dualize " << dualize;
    }
  }
}

}  // namespace cuopt::mathematical_optimization::simplex::test
