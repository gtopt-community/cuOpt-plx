/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace cuopt::mathematical_optimization {

// Entries this many times below the largest one of their row are of the size of its rounding error
template <typename f_t>
inline constexpr f_t roundoff_coefficient_ratio = f_t(10) * std::numeric_limits<f_t>::epsilon();

// What the dropped entries of a row may add up to, as a fraction of the feasibility tolerance
inline constexpr double roundoff_activity_fraction = 1e-3;

template <typename f_t>
struct dropped_coefficients_t {
  std::size_t count{0};
  f_t largest{0};  // largest dropped absolute value
};

// Removes the entries of a CSR matrix that cannot change a row beyond rounding, in place.
//
// An entry a_ij goes only if |a_ij| is at the level of rounding of the largest entry of row i.
// When both bounds of x_j are finite, |a_ij| max(|l_j|, |u_j|), summed over the entries dropped
// from the row, must also stay far below the feasibility tolerance. Without finite bounds only
// the first test applies: no finite activity can be computed for such an entry anyway.
// Explicit zeros are kept: they are not coefficients to report. Empty bound vectors mean
// infinite bounds.
template <typename i_t, typename f_t>
dropped_coefficients_t<f_t> drop_roundoff_coefficients(std::vector<i_t>& offsets,
                                                       std::vector<i_t>& indices,
                                                       std::vector<f_t>& values,
                                                       const std::vector<f_t>& lower,
                                                       const std::vector<f_t>& upper,
                                                       f_t feasibility_tol)
{
  dropped_coefficients_t<f_t> dropped;
  const f_t budget = f_t(roundoff_activity_fraction) * feasibility_tol;
  i_t out          = 0;
  for (std::size_t i = 0; i + 1 < offsets.size(); ++i) {
    const i_t begin = offsets[i];
    const i_t end   = offsets[i + 1];
    f_t row_max     = 0;
    for (i_t p = begin; p < end; ++p) {
      row_max = std::max(row_max, std::abs(values[p]));
    }
    const f_t limit = roundoff_coefficient_ratio<f_t> * row_max;
    f_t used        = 0;
    offsets[i]      = out;
    for (i_t p = begin; p < end; ++p) {
      const f_t a = std::abs(values[p]);
      if (a > 0 && a <= limit) {
        const i_t j      = indices[p];
        const bool known = !lower.empty() && !upper.empty();
        const bool range = known && std::isfinite(lower[j]) && std::isfinite(upper[j]);
        const f_t change = range ? a * std::max(std::abs(lower[j]), std::abs(upper[j])) : f_t(0);
        if (used + change <= budget) {
          used += change;
          ++dropped.count;
          dropped.largest = std::max(dropped.largest, a);
          continue;
        }
      }
      indices[out] = indices[p];
      values[out]  = values[p];
      ++out;
    }
  }
  if (!offsets.empty()) { offsets.back() = out; }
  indices.resize(out);
  values.resize(out);
  return dropped;
}

}  // namespace cuopt::mathematical_optimization
