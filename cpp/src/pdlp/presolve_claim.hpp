/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_solution.hpp>

namespace cuopt::mathematical_optimization {

// What a solve of the original LP says about the claim, by presolve or on the presolved LP, that
// there is no optimum
enum class claim_check_t {
  Decided,    // an optimum, a feasible point, or its own claim that there is no optimum
  Undecided,  // a numerical error or a limit: it neither confirms nor contradicts the claim
  Stopped     // the caller or another solver stopped the solve
};

inline claim_check_t check_of_claim(pdlp_termination_status_t claim,
                                    pdlp_termination_status_t original)
{
  switch (original) {
    case pdlp_termination_status_t::Optimal:
    case pdlp_termination_status_t::PrimalInfeasible:
    case pdlp_termination_status_t::DualInfeasible:
    case pdlp_termination_status_t::UnboundedOrInfeasible: return claim_check_t::Decided;
    case pdlp_termination_status_t::PrimalFeasible:
      // A feasible point does not contradict "unbounded"
      return claim == pdlp_termination_status_t::PrimalInfeasible ? claim_check_t::Decided
                                                                  : claim_check_t::Undecided;
    case pdlp_termination_status_t::Interrupted:
    case pdlp_termination_status_t::ConcurrentLimit: return claim_check_t::Stopped;
    default: return claim_check_t::Undecided;
  }
}

// The method for the second check: simplex finds out about an infeasible LP by other means than
// the methods that need an interior
inline method_t second_method_for_claim(method_t first)
{
  return first == method_t::DualSimplex ? method_t::Barrier : method_t::DualSimplex;
}

}  // namespace cuopt::mathematical_optimization
