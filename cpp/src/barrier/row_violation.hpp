/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

#include <linear_algebra/sparse_matrix.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <vector>

namespace cuopt::mathematical_optimization::barrier {

template <typename f_t>
struct row_violation_t {
  f_t absolute{0};  // in the units of the row or bound
  f_t relative{0};  // to its own right-hand side
};

// Largest violation of one row or one bound by x: absolute, and with each one relative to its own
// right-hand side:
//   max( max_i |(A x - b)_i| / (1 + |b_i|),
//        max_j max(0, -x_j)                      for columns that are not free,
//        max_j max(0, x_j - u_j) / (1 + |u_j|)   for finite upper bounds ).
// The relative primal residual of the barrier divides by 1 + ||b||, so a row with a small
// right-hand side can be violated by much more than it shows; this measure cannot.
template <typename i_t, typename f_t>
row_violation_t<f_t> largest_row_violation(const csc_matrix_t<i_t, f_t>& A,
                                           std::span<const f_t> b,
                                           std::span<const f_t> upper,
                                           std::span<const i_t> is_free,
                                           std::span<const f_t> x)
{
  std::vector<f_t> r(b.size(), f_t(0));
  row_violation_t<f_t> worst;
  auto add = [&](f_t violation, f_t scale) {
    worst.absolute = std::max(worst.absolute, violation);
    worst.relative = std::max(worst.relative, violation / scale);
  };
  for (std::size_t j = 0; j < x.size(); ++j) {
    for (i_t p = A.col_start[j]; p < A.col_start[j + 1]; ++p) {
      r[A.i[p]] += A.x[p] * x[j];
    }
    if (is_free.empty() || is_free[j] == 0) { add(-x[j], f_t(1)); }
    if (j < upper.size() && std::isfinite(upper[j])) {
      add(x[j] - upper[j], 1 + std::abs(upper[j]));
    }
  }
  for (std::size_t i = 0; i < b.size(); ++i) {
    add(std::abs(r[i] - b[i]), 1 + std::abs(b[i]));
  }
  // NaN anywhere makes the point unusable
  for (f_t v : x) {
    if (v != v) {
      constexpr f_t inf = std::numeric_limits<f_t>::infinity();
      return {inf, inf};
    }
  }
  return worst;
}

template <typename i_t, typename f_t>
f_t max_relative_row_violation(const csc_matrix_t<i_t, f_t>& A,
                               std::span<const f_t> b,
                               std::span<const f_t> upper,
                               std::span<const i_t> is_free,
                               std::span<const f_t> x)
{
  return largest_row_violation<i_t, f_t>(A, b, upper, is_free, x).relative;
}

}  // namespace cuopt::mathematical_optimization::barrier
