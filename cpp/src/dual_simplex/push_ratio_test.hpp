/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <algorithm>
#include <cmath>

namespace cuopt::mathematical_optimization::simplex {

// Ratio test of the pushes, in two passes (Harris). A candidate is a variable that moves by
// `rate` over the whole push and has `room` left before its bound. The first pass finds the
// longest step that passes no bound by more than tol; the second one takes, among the candidates
// that block within that step, the one with the largest |rate|, which is the pivot of the basis
// change. Taking the smallest ratio alone lets a pivot of 1e-12 in, and the next factorisation
// finds a singular basis.
template <typename i_t, typename f_t>
struct push_ratio_test_t {
  static constexpr f_t zero_rate = 1e-11;  // moves less than this over the whole push: no candidate

  explicit push_ratio_test_t(f_t tolerance) : tol(tolerance) {}

  void bound_step(f_t room, f_t rate)
  {
    max_step = std::min(max_step, (std::max(room, f_t(0)) + tol) / std::abs(rate));
  }

  // `position` breaks ties, so that the order of the candidates does not matter
  void choose(f_t room, f_t rate, i_t position)
  {
    if (max_step >= f_t(1)) { return; }
    const f_t size  = std::abs(rate);
    const f_t ratio = std::max(room, f_t(0)) / size;
    if (ratio > max_step) { return; }
    if (size > pivot || (size == pivot && position < blocking)) {
      pivot       = size;
      blocking    = position;
      step_length = ratio;
    }
  }

  f_t tol;
  f_t max_step{1};
  f_t pivot{0};
  f_t step_length{1};  // 1: the push reaches its end
  i_t blocking{-1};    // position of the variable that blocks, -1 for none
};

}  // namespace cuopt::mathematical_optimization::simplex
