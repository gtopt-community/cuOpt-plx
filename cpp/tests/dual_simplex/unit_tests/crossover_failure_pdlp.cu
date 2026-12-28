/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// solve_lp with method PDLP and crossover on: a crossover that does not reach an optimal
// vertex must not come back as Optimal, nor with the NaN objective and partial x of the unfinished
// vertex (plp_2y phase 1 came back NumericalError with objective NaN). The failure is forced with a
// test hook, because real crossover failures depend on the GPU.

#include <utilities/common_utils.hpp>

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <dual_simplex/crossover.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <string>

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

constexpr double afiro_vertex = -464.75314285714285;

struct forced_crossover_status_t {
  explicit forced_crossover_status_t(crossover_status_t status)
  {
    forced_crossover_status_for_tests = status;
  }
  ~forced_crossover_status_t() { forced_crossover_status_for_tests.reset(); }
};

std::pair<int, double> solve_afiro(method_t method)
{
  const auto path =
    cuopt::test::get_rapids_dataset_root_dir() + "/linear_programming/afiro_original.mps";
  auto problem = io::read_mps<int, double>(path, true);
  const raft::handle_t handle{};
  auto settings      = pdlp_solver_settings_t<int, double>{};
  settings.method    = method;
  settings.crossover = true;
  settings.presolver = presolver_t::None;
  auto solution      = solve_lp(&handle, problem, settings);
  return {static_cast<int>(solution.get_termination_status()), solution.get_objective_value()};
}

// Sets an environment variable for a scope. The hooks were once environment variables, which let
// anything in the environment of a production solve inject a failure into it.
struct old_hook_env_t {
  const char* name;
  old_hook_env_t(const char* name_, const char* value) : name(name_) { setenv(name, value, 1); }
  ~old_hook_env_t() { unsetenv(name); }
};

}  // namespace

class crossover_failure_pdlp : public ::testing::TestWithParam<std::pair<crossover_status_t, int>> {
};

TEST_P(crossover_failure_pdlp, is_reported_not_optimal)
{
  const auto [forced, expected] = GetParam();
  const forced_crossover_status_t force(forced);
  const auto [status, objective] = solve_afiro(method_t::PDLP);
  EXPECT_NE(status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  EXPECT_EQ(status, expected);
  // the PDLP point stays: a finite objective close to (not claimed as) the vertex one
  EXPECT_TRUE(std::isfinite(objective));
  EXPECT_NEAR(objective, afiro_vertex, 1e-3 * std::abs(afiro_vertex));
}

INSTANTIATE_TEST_SUITE_P(
  forced,
  crossover_failure_pdlp,
  ::testing::Values(
    std::pair{crossover_status_t::NUMERICAL_ISSUES, CUOPT_TERMINATION_STATUS_NUMERICAL_ERROR},
    std::pair{crossover_status_t::PRIMAL_FEASIBLE, CUOPT_TERMINATION_STATUS_PRIMAL_FEASIBLE},
    std::pair{crossover_status_t::DUAL_FEASIBLE, CUOPT_TERMINATION_STATUS_NUMERICAL_ERROR},
    std::pair{crossover_status_t::TIME_LIMIT, CUOPT_TERMINATION_STATUS_TIME_LIMIT}));

TEST(crossover_failure_pdlp_control, unforced_crossover_is_optimal)
{
  const auto [status, objective] = solve_afiro(method_t::PDLP);
  EXPECT_EQ(status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  EXPECT_TRUE(std::isfinite(objective));
}

TEST(crossover_failure_pdlp_control, environment_cannot_force_a_status)
{
  const old_hook_env_t env("CUOPT_TEST_CROSSOVER_FORCE_STATUS", "4");
  const auto [status, objective] = solve_afiro(method_t::PDLP);
  EXPECT_EQ(status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  EXPECT_TRUE(std::isfinite(objective));
}

}  // namespace cuopt::mathematical_optimization::simplex::test
