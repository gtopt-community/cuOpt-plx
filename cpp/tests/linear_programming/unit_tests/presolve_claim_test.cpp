/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Host-only tests of what a solve of the original LP says about the claim that there is no optimum

#include <pdlp/presolve_claim.hpp>

#include <gtest/gtest.h>

namespace cuopt::mathematical_optimization::test {

using status_t = pdlp_termination_status_t;

TEST(presolve_claim, an_answer_on_the_original_lp_decides)
{
  for (const auto claim : {status_t::PrimalInfeasible, status_t::DualInfeasible}) {
    for (const auto original : {status_t::Optimal,
                                status_t::PrimalInfeasible,
                                status_t::DualInfeasible,
                                status_t::UnboundedOrInfeasible}) {
      EXPECT_EQ(check_of_claim(claim, original), claim_check_t::Decided);
    }
  }
  EXPECT_EQ(check_of_claim(status_t::PrimalInfeasible, status_t::PrimalFeasible),
            claim_check_t::Decided);
}

TEST(presolve_claim, an_error_or_a_limit_decides_nothing)
{
  for (const auto original : {status_t::NumericalError,
                              status_t::IterationLimit,
                              status_t::TimeLimit,
                              status_t::NoTermination}) {
    EXPECT_EQ(check_of_claim(status_t::PrimalInfeasible, original), claim_check_t::Undecided);
  }
  EXPECT_EQ(check_of_claim(status_t::DualInfeasible, status_t::PrimalFeasible),
            claim_check_t::Undecided);
}

TEST(presolve_claim, a_stopped_solve_gets_no_second_try)
{
  EXPECT_EQ(check_of_claim(status_t::PrimalInfeasible, status_t::Interrupted),
            claim_check_t::Stopped);
  EXPECT_EQ(check_of_claim(status_t::PrimalInfeasible, status_t::ConcurrentLimit),
            claim_check_t::Stopped);
}

TEST(presolve_claim, the_second_method_differs_from_the_first)
{
  for (const auto method : {method_t::Concurrent,
                            method_t::PDLP,
                            method_t::DualSimplex,
                            method_t::Barrier,
                            method_t::PrimalSimplex}) {
    EXPECT_NE(second_method_for_claim(method), method);
  }
}

}  // namespace cuopt::mathematical_optimization::test
