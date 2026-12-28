/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// solve_lp with method Barrier and crossover on: a crossover that does not reach an optimal
// vertex must not come back as Optimal (it did: "Crossover status: 4" ended as an Optimal solve
// carrying the interior point). The failure is forced with a test
// hook, because real crossover failures depend on the GPU.

#include <utilities/common_utils.hpp>
#include <utilities/copy_helpers.hpp>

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

class crossover_failure_barrier
  : public ::testing::TestWithParam<std::pair<crossover_status_t, int>> {};

TEST_P(crossover_failure_barrier, is_reported_not_optimal)
{
  const auto [forced, expected] = GetParam();
  const forced_crossover_status_t force(forced);
  const auto [status, objective] = solve_afiro(method_t::Barrier);
  EXPECT_NE(status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  EXPECT_EQ(status, expected);
  // the barrier point stays: a finite objective close to (not claimed as) the vertex one
  EXPECT_TRUE(std::isfinite(objective));
  EXPECT_NEAR(objective, afiro_vertex, 1e-5 * std::abs(afiro_vertex));
}

INSTANTIATE_TEST_SUITE_P(
  forced,
  crossover_failure_barrier,
  ::testing::Values(
    std::pair{crossover_status_t::NUMERICAL_ISSUES, CUOPT_TERMINATION_STATUS_NUMERICAL_ERROR},
    std::pair{crossover_status_t::PRIMAL_FEASIBLE, CUOPT_TERMINATION_STATUS_NUMERICAL_ERROR},
    std::pair{crossover_status_t::DUAL_FEASIBLE, CUOPT_TERMINATION_STATUS_NUMERICAL_ERROR},
    std::pair{crossover_status_t::TIME_LIMIT, CUOPT_TERMINATION_STATUS_TIME_LIMIT}));

TEST(crossover_failure_barrier_control, unforced_crossover_is_optimal)
{
  const auto [status, objective] = solve_afiro(method_t::Barrier);
  EXPECT_EQ(status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  EXPECT_TRUE(std::isfinite(objective));
}

// The LP of cuopt issue #2477: right-hand sides of 1e10, for which the crossover did not reach a
// vertex and the solve still said Optimal, with y = 37.8. Optimal is right only with the vertex.
TEST(crossover_failure_barrier_control, issue_2477_optimal_only_with_a_vertex)
{
  const auto problem = io::read_lp_from_string<int, double>(R"(
Minimize
 obj: 1.1 x + 2.3 y + 1.7 z
Subject To
 c1: 0.3 x + 0.7 y + 1.1 z >= 12345678901.3
 c2: 1.3 x + 0.9 y >= 34567890123.7
 c3: 0.7 x + 1.9 z >= 23456789012.1
Bounds
 0 <= x
 0 <= y
 0 <= z
End
)");
  const raft::handle_t handle{};
  auto settings       = pdlp_solver_settings_t<int, double>{};
  settings.method     = method_t::Barrier;
  settings.crossover  = true;
  settings.presolver  = presolver_t::None;
  const auto solution = solve_lp(&handle, problem, settings);
  if (static_cast<int>(solution.get_termination_status()) == CUOPT_TERMINATION_STATUS_OPTIMAL) {
    const auto x = cuopt::host_copy(solution.get_primal_solution(), handle.get_stream());
    EXPECT_EQ(x[1], 0.0);
    EXPECT_NEAR(solution.get_objective_value(), 36001030390.53, 1.0);
  }
}

TEST(crossover_failure_barrier_control, environment_cannot_force_a_status)
{
  const old_hook_env_t env("CUOPT_TEST_CROSSOVER_FORCE_STATUS", "4");
  const auto [status, objective] = solve_afiro(method_t::Barrier);
  EXPECT_EQ(status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  EXPECT_TRUE(std::isfinite(objective));
}

}  // namespace cuopt::mathematical_optimization::simplex::test
