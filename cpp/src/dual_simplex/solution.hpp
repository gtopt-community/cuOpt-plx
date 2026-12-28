/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cuopt/mathematical_optimization/constants.h>

#include <math_optimization/types.hpp>

#include <limits>
#include <utilities/omp_helpers.hpp>
#include <vector>

namespace cuopt::mathematical_optimization::simplex {

inline const char* stopping_criterion_name(int criterion)
{
  switch (criterion) {
    case CUOPT_LP_STOPPING_CRITERION_REQUESTED: return "requested precision";
    case CUOPT_LP_STOPPING_CRITERION_DEFAULT: return "default precision";
    case CUOPT_LP_STOPPING_CRITERION_RELAXED: return "relaxed tolerances only";
    case CUOPT_LP_STOPPING_CRITERION_VERTEX: return "optimal vertex";
    default: return "not reported";
  }
}

template <typename i_t, typename f_t>
class lp_solution_t {
 public:
  lp_solution_t(i_t m, i_t n)
    : x(n),
      y(m),
      z(n),
      objective(std::numeric_limits<f_t>::quiet_NaN()),
      user_objective(std::numeric_limits<f_t>::quiet_NaN()),
      iterations(0),
      l2_primal_residual(std::numeric_limits<f_t>::quiet_NaN()),
      l2_dual_residual(std::numeric_limits<f_t>::quiet_NaN())
  {
  }

  void resize(i_t m, i_t n)
  {
    x.resize(n);
    y.resize(m);
    z.resize(n);
  }

  // Primal solution vector
  std::vector<f_t> x;
  // Dual solution vector. Lagrange multipliers for equality constraints.
  std::vector<f_t> y;
  // Reduced costs
  std::vector<f_t> z;
  f_t objective;
  f_t user_objective;
  // Dual objective in the user's sense and with the constant. Only the barrier sets it (linear
  // programs); NaN means that it equals user_objective, as at the vertex of a simplex method.
  f_t user_dual_objective{std::numeric_limits<f_t>::quiet_NaN()};
  i_t iterations;
  f_t l2_primal_residual;
  f_t l2_dual_residual;
  // An interrupted barrier (lp_status_t::INTERRUPTED) left its current or best saved iterate,
  // accepted with the fallback tolerances, in x/y/z: it is unscaled and uncrushed like an optimal
  // one.
  bool has_interrupted_iterate{false};
  // Tolerances the point meets (CUOPT_LP_STOPPING_CRITERION_*), and the relative objective gap
  // the barrier judged it with (NaN when not measured).
  int stopping_criterion{CUOPT_LP_STOPPING_CRITERION_NOT_REPORTED};
  f_t relative_objective_gap{std::numeric_limits<f_t>::quiet_NaN()};
};

template <typename i_t, typename f_t>
class mip_solution_t {
 public:
  mip_solution_t(i_t n)
    : x(n),
      objective(std::numeric_limits<f_t>::quiet_NaN()),
      lower_bound(-inf),
      has_incumbent(false)
  {
  }

  void resize(i_t n) { x.resize(n); }

  void set_incumbent_solution(f_t primal_objective, const std::vector<f_t>& primal_solution)
  {
    x             = primal_solution;
    objective     = primal_objective;
    has_incumbent = true;
  }

  // Primal solution vector
  std::vector<f_t> x;
  f_t objective;
  f_t lower_bound;
  int64_t nodes_explored;
  int64_t simplex_iterations;
  omp_atomic_t<bool> has_incumbent;
};

}  // namespace cuopt::mathematical_optimization::simplex
