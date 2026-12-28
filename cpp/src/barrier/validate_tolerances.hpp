/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

#include <barrier/adat_shift.hpp>
#include <barrier/stopping_criterion.hpp>

#include <cuopt/error.hpp>

namespace cuopt::mathematical_optimization::barrier {

// Rejects barrier tolerances out of range, also when they were set on the settings structure
// directly. Works on the LP and the MIP settings.
template <typename settings_t>
void validate_barrier_tolerances(const settings_t& settings)
{
  cuopt_expects(is_valid_stopping_tolerance(settings.barrier_feasibility_tolerance),
                error_type_t::ValidationError,
                "barrier_feasibility_tolerance must be in [%g, %g], got %g",
                min_stopping_tolerance,
                max_stopping_tolerance,
                static_cast<double>(settings.barrier_feasibility_tolerance));
  cuopt_expects(is_valid_stopping_tolerance(settings.barrier_complementarity_tolerance),
                error_type_t::ValidationError,
                "barrier_complementarity_tolerance must be in [%g, %g], got %g",
                min_stopping_tolerance,
                max_stopping_tolerance,
                static_cast<double>(settings.barrier_complementarity_tolerance));
  cuopt_expects(is_valid_objective_gap_tolerance(settings.barrier_objective_gap_tolerance),
                error_type_t::ValidationError,
                "barrier_objective_gap_tolerance must be -1 (not checked in a linear program), 0 "
                "(automatic) or in (0, %g], got %g",
                max_stopping_tolerance,
                static_cast<double>(settings.barrier_objective_gap_tolerance));
  cuopt_expects(is_valid_adat_shift(settings.barrier_adat_diagonal_shift),
                error_type_t::ValidationError,
                "barrier_adat_diagonal_shift must be -1 (automatic) or in [0, %g], got %g",
                max_adat_shift,
                static_cast<double>(settings.barrier_adat_diagonal_shift));
}

}  // namespace cuopt::mathematical_optimization::barrier
