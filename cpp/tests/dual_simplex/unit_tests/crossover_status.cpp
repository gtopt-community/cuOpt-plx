/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// A barrier solve with crossover reports OPTIMAL only when crossover reached an optimal vertex.
// Before the fix the barrier status stayed OPTIMAL whatever crossover returned, so
// "Crossover status: 4" (NUMERICAL_ISSUES) on a 19k-row hydrothermal LP ended as an Optimal
// solve with the interior point, exit code 0.

#include <dual_simplex/crossover.hpp>
#include <dual_simplex/solve.hpp>

#include <gtest/gtest.h>

namespace cuopt::mathematical_optimization::simplex::test {

TEST(crossover_status, only_an_optimal_vertex_is_optimal)
{
  EXPECT_EQ(lp_status_after_crossover(crossover_status_t::OPTIMAL), lp_status_t::OPTIMAL);
  EXPECT_EQ(lp_status_after_crossover(crossover_status_t::NUMERICAL_ISSUES),
            lp_status_t::NUMERICAL_ISSUES);
  EXPECT_EQ(lp_status_after_crossover(crossover_status_t::PRIMAL_FEASIBLE),
            lp_status_t::NUMERICAL_ISSUES);
  EXPECT_EQ(lp_status_after_crossover(crossover_status_t::DUAL_FEASIBLE),
            lp_status_t::NUMERICAL_ISSUES);
  EXPECT_EQ(lp_status_after_crossover(crossover_status_t::TIME_LIMIT), lp_status_t::TIME_LIMIT);
  EXPECT_EQ(lp_status_after_crossover(crossover_status_t::CONCURRENT_LIMIT),
            lp_status_t::CONCURRENT_LIMIT);
}

}  // namespace cuopt::mathematical_optimization::simplex::test
