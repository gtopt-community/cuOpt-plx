/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cuopt/mathematical_optimization/mip/solver_settings.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>

#include <dual_simplex/simplex_solver_settings.hpp>

namespace cuopt::mathematical_optimization::mip {

// Copies the user's crossover choices to the settings of a branch and bound, which runs crossover
// on the root LP solution of PDLP or barrier, or to those of an LP solve.
template <typename i_t, typename f_t, typename settings_t>
void copy_crossover_settings(const mip_solver_settings_t<i_t, f_t>& from, settings_t& to)
{
  to.crossover_cleanup       = from.crossover_cleanup;
  to.crossover_backend       = from.crossover_backend;
  to.crossover_highs_cleanup = from.crossover_highs_cleanup;
  to.crossover_highs_library = from.crossover_highs_library;
}

// Copies the user's barrier precision and diagonal shift to the settings of the root LP solve.
template <typename i_t, typename f_t>
void copy_barrier_tolerances(const mip_solver_settings_t<i_t, f_t>& from,
                             pdlp_solver_settings_t<i_t, f_t>& to)
{
  to.barrier_feasibility_tolerance     = from.barrier_feasibility_tolerance;
  to.barrier_complementarity_tolerance = from.barrier_complementarity_tolerance;
  to.barrier_objective_gap_tolerance   = from.barrier_objective_gap_tolerance;
  to.barrier_adat_diagonal_shift       = from.barrier_adat_diagonal_shift;
}

// Settings of the LP that is left when presolve removes every integer variable of a MIP: the
// answer of the LP is the answer of the MIP, so the tolerances and the user's choices are the
// same. The caller sets the time limit.
template <typename i_t, typename f_t>
pdlp_solver_settings_t<i_t, f_t> reduced_lp_settings(const mip_solver_settings_t<i_t, f_t>& from)
{
  pdlp_solver_settings_t<i_t, f_t> to{};
  to.method                               = method_t::Concurrent;
  to.dual_simplex_scale_rows              = false;  // rows already scaled by the MIP scaling
  to.large_nnz_threshold                  = from.large_nnz_threshold;
  to.presolver                            = presolver_t::None;
  to.per_constraint_residual              = true;
  to.tolerances.absolute_primal_tolerance = from.tolerances.absolute_tolerance;
  to.tolerances.relative_primal_tolerance = from.tolerances.relative_tolerance;
  copy_crossover_settings(from, to);
  copy_barrier_tolerances(from, to);
  return to;
}

}  // namespace cuopt::mathematical_optimization::mip
