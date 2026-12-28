/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <papilo/core/postsolve/PostsolveStorage.hpp>
#include <papilo/core/postsolve/ReductionType.hpp>

#include <cstddef>
#include <limits>

namespace cuopt::mathematical_optimization::mip {

/**
 * @brief Keeps the dual postsolve of Papilo from using a row that forced nothing
 *
 * When a column is at a bound that presolve changed and its reduced cost needs that bound, the
 * postsolve moves the reduced cost to the row saved before the change. FixContinuous sets both
 * bounds of a column to their middle when they are almost equal, and saves no row. The postsolve
 * then takes some other entry as the row. Without the column in it, it divides by 0 and an
 * unrelated dual value becomes infinite; with the column in it, two dual values are wrong.
 *
 * A column at a bound that hardly changed is at the old bound too, so its reduced cost can stay.
 * Such a change gets an infinite new bound here: no point is at that bound, and the postsolve uses
 * the new bound for nothing else.
 *
 * @return Number of changes that no longer move a reduced cost
 */
template <typename f_t>
std::size_t ignore_tiny_bound_changes(papilo::PostsolveStorage<f_t>& storage)
{
  const auto& num       = storage.getNum();
  std::size_t n_ignored = 0;
  for (std::size_t i = 0; i < storage.types.size(); ++i) {
    if (storage.types[i] != ReductionType::kVarBoundChange) { continue; }
    // indices: lower or upper bound, column, old bound is infinite; values: unused, new, old bound
    const int first     = storage.start[i];
    const bool infinite = storage.indices[first + 2] == 1;
    if (infinite || !num.isFeasEq(storage.values[first + 1], storage.values[first + 2])) {
      continue;
    }
    storage.values[first + 1] = std::numeric_limits<f_t>::infinity();
    ++n_ignored;
  }
  return n_ignored;
}

}  // namespace cuopt::mathematical_optimization::mip
