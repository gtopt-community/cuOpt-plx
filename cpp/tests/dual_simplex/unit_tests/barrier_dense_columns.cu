/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// A dense column is taken out of A*A^T only when that makes it much smaller: every column taken
// out costs a solve per factorization and accuracy.

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

constexpr int n_rows = 600;
constexpr int width  = 10;

struct result_t {
  int status;
  double objective;
  std::string log;
  bool says(const std::string& text) const { return log.find(text) != std::string::npos; }
};

// min sum c_j x_j + C t  with  x_i + ... + x_(i + width) + [i in S] t >= d_i, x and t >= 0.
// A*A^T has about n_rows * (2 * width + 1) = 12600 nonzeros without t; t is in every step-th row
result_t solve_band(int step, bool eliminate = true)
{
  constexpr double inf = std::numeric_limits<double>::infinity();
  const int n          = n_rows + width + 1;
  std::vector<double> values, lower(n_rows), upper(n_rows, inf), cost(n);
  std::vector<int> columns, offsets{0};
  for (int i = 0; i < n_rows; ++i) {
    for (int j = i; j <= i + width; ++j) {
      columns.push_back(j);
      values.push_back(1 + 0.1 * ((7 * i + 3 * j) % 5));
    }
    if (i % step == 0) {
      columns.push_back(n - 1);
      values.push_back(1);
    }
    offsets.push_back(columns.size());
    lower[i] = 10 + (13 * i) % 17;
  }
  for (int j = 0; j < n - 1; ++j) {
    cost[j] = 1 + 0.01 * ((37 * j) % 101);
  }
  cost[n - 1] = 0.02 * (n_rows / step);

  io::mps_data_model_t<int, double> model;
  model.set_csr_constraint_matrix(values, columns, offsets);
  model.set_constraint_lower_bounds(lower);
  model.set_constraint_upper_bounds(upper);
  model.set_objective_coefficients(cost);
  model.set_variable_lower_bounds(std::vector<double>(n, 0.0));
  model.set_variable_upper_bounds(std::vector<double>(n, inf));

  const auto log = std::filesystem::temp_directory_path() /
                   ("cuopt_barrier_dense_columns_" + std::to_string(::getpid()) + ".log");
  const raft::handle_t handle{};
  auto settings                    = pdlp_solver_settings_t<int, double>{};
  settings.method                  = method_t::Barrier;
  settings.crossover               = false;
  settings.presolver               = presolver_t::None;
  settings.eliminate_dense_columns = eliminate;
  settings.log_to_console          = false;
  settings.log_file                = log.string();
  auto solution                    = solve_lp(&handle, model, settings);
  std::stringstream text;
  text << std::ifstream(log).rdbuf();
  std::filesystem::remove(log);
  return {static_cast<int>(solution.get_termination_status()),
          solution.get_objective_value(),
          text.str()};
}

}  // namespace

// In every 5th row: 120 nonzeros add about 14400 to A*A^T, which only doubles it
TEST(barrier_dense_columns, a_moderate_column_is_kept)
{
  const auto r = solve_band(5);
  ASSERT_EQ(r.status, CUOPT_TERMINATION_STATUS_OPTIMAL) << r.log;
  EXPECT_TRUE(r.says("Dense column candidates     : 1, kept")) << r.log;
  EXPECT_FALSE(r.says("Dense columns               :")) << r.log;
}

// In every row: A*A^T would be full
TEST(barrier_dense_columns, a_full_column_is_taken_out)
{
  const auto r = solve_band(1);
  ASSERT_EQ(r.status, CUOPT_TERMINATION_STATUS_OPTIMAL) << r.log;
  EXPECT_TRUE(r.says("Dense column candidates     : 1, taken out")) << r.log;
  EXPECT_TRUE(r.says("Dense columns               : 1")) << r.log;
  const auto kept = solve_band(1, false);
  ASSERT_EQ(kept.status, CUOPT_TERMINATION_STATUS_OPTIMAL) << kept.log;
  EXPECT_FALSE(kept.says("Dense columns               :")) << kept.log;
  EXPECT_NEAR(r.objective, kept.objective, 1e-5 * (1 + kept.objective));
}

}  // namespace cuopt::mathematical_optimization::simplex::test
