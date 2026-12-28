/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace cuopt::mathematical_optimization::simplex {

/**
 * Whether y and z belong together: z_j = c_j - a_j^T y in every column, up to rounding.
 *
 * `dual_tol` is the tolerance of the reduced-cost signs, which the caller tests. At its default
 * (1e-6) it also bounds `residual_norm`, the norm of the residual the caller computed. A smaller
 * `dual_tol` can be below the rounding of the residual itself, so each column gets a floor
 * proportional to its terms, never above the default:
 *
 *   |c_j - a_j^T y - z_j| <= max(dual_tol, min(1e-6, 1024 * eps * terms_j)),
 *   terms_j = |c_j| + |a_j|^T |y| + |z_j|
 */
template <typename i_t, typename f_t, typename csc_t>
bool dual_residual_within_tolerance(const csc_t& A,
                                    const std::vector<f_t>& objective,
                                    const std::vector<f_t>& y,
                                    const std::vector<f_t>& z,
                                    f_t residual_norm,
                                    f_t dual_tol)
{
  constexpr f_t default_tol = 1e-6;
  // Measured on vertices of HiGHS for four power-system LPs (up to 470,000 columns): the largest
  // residual above a dual_tol of 1e-9 was 1.5e-8 in a column with terms of 2.9e5, 239 eps times
  // the terms. 1024 leaves a factor of 4.
  constexpr f_t roundoff = 1024;
  constexpr f_t eps      = std::numeric_limits<f_t>::epsilon();
  if (residual_norm <= dual_tol) { return true; }
  if (dual_tol >= default_tol) { return false; }
  for (i_t j = 0; j < A.n; ++j) {
    f_t residual = objective[j] - z[j];
    f_t terms    = std::abs(objective[j]) + std::abs(z[j]);
    for (i_t p = A.col_start[j]; p < A.col_start[j + 1]; ++p) {
      const f_t a_y = A.x[p] * y[A.i[p]];
      residual -= a_y;
      terms += std::abs(a_y);
    }
    const f_t tolerance = std::max(dual_tol, std::min(default_tol, roundoff * eps * terms));
    if (!(std::abs(residual) <= tolerance)) { return false; }
  }
  return true;
}

}  // namespace cuopt::mathematical_optimization::simplex
