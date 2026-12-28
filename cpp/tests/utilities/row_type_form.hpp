/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>

#include <cmath>
#include <vector>

namespace cuopt::mathematical_optimization::test {

// The same model with every row given by a type and a right side, the second form that callers can
// use. The solver keeps the form of the caller, so code that reads the rows has to know both. A
// row with two different finite sides becomes two rows, and one without any is left out.
inline io::mps_data_model_t<int, double> with_row_types(
  const io::mps_data_model_t<int, double>& model)
{
  std::vector<double> values;
  std::vector<double> rhs;
  std::vector<int> indices;
  std::vector<int> offsets{0};
  std::vector<char> types;
  const auto add_row = [&](std::size_t i, char type, double side) {
    for (int p = model.get_constraint_matrix_offsets()[i];
         p < model.get_constraint_matrix_offsets()[i + 1];
         ++p) {
      values.push_back(model.get_constraint_matrix_values()[p]);
      indices.push_back(model.get_constraint_matrix_indices()[p]);
    }
    offsets.push_back(static_cast<int>(values.size()));
    types.push_back(type);
    rhs.push_back(side);
  };
  for (std::size_t i = 0; i < model.get_constraint_lower_bounds().size(); ++i) {
    const double lower = model.get_constraint_lower_bounds()[i];
    const double upper = model.get_constraint_upper_bounds()[i];
    if (lower == upper) {
      add_row(i, 'E', lower);
      continue;
    }
    if (std::isfinite(lower)) { add_row(i, 'G', lower); }
    if (std::isfinite(upper)) { add_row(i, 'L', upper); }
  }
  io::mps_data_model_t<int, double> result;
  result.set_maximize(model.get_sense());
  result.set_csr_constraint_matrix(values, indices, offsets);
  result.set_row_types(types);
  result.set_constraint_bounds(rhs);
  result.set_objective_coefficients(model.get_objective_coefficients());
  result.set_variable_lower_bounds(model.get_variable_lower_bounds());
  result.set_variable_upper_bounds(model.get_variable_upper_bounds());
  if (!model.get_variable_types().empty()) {
    result.set_variable_types(model.get_variable_types());
  }
  return result;
}

}  // namespace cuopt::mathematical_optimization::test
