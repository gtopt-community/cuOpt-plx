/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// A barrier whose dual residual diverges must stop within a few iterations, not run into the
// time or iteration limit (a 168 h unit-commitment week LP: dual residual from 7e-8 to 5e129 in
// 700 iterations, 900 s). The divergence is injected with a test hook on afiro, because the real
// one needs a 1.1M-row LP.

#include <utilities/common_utils.hpp>

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <barrier/stopping_criterion.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

struct dual_residual_growth_t {
  dual_residual_growth_t(int iteration, double factor)
  {
    barrier::barrier_test_hooks.dual_residual_growth = {iteration, factor};
  }
  ~dual_residual_growth_t() { barrier::barrier_test_hooks.dual_residual_growth = {}; }
};

struct barrier_result_t {
  int status;
  int iterations;
  bool diverging;  // the log says "Dual residual diverging"
};

barrier_result_t solve_afiro_barrier()
{
  const auto path =
    cuopt::test::get_rapids_dataset_root_dir() + "/linear_programming/afiro_original.mps";
  const auto log = std::filesystem::temp_directory_path() /
                   ("cuopt_barrier_divergence_" + std::to_string(::getpid()) + ".log");
  auto problem = io::read_mps<int, double>(path, true);
  const raft::handle_t handle{};
  auto settings           = pdlp_solver_settings_t<int, double>{};
  settings.method         = method_t::Barrier;
  settings.crossover      = false;
  settings.presolver      = presolver_t::None;
  settings.log_to_console = false;
  settings.log_file       = log.string();
  auto solution           = solve_lp(&handle, problem, settings);
  std::stringstream text;
  text << std::ifstream(log).rdbuf();
  std::filesystem::remove(log);
  return {static_cast<int>(solution.get_termination_status()),
          static_cast<int>(solution.get_additional_termination_information().number_of_steps_taken),
          text.str().find("Dual residual diverging") != std::string::npos};
}

constexpr int growth_start = 3;
// residual_divergence_t::window: iterations above the threshold before the stop
constexpr int residual_window = 10;

// Sets an environment variable for a scope. The hooks were once environment variables, which let
// anything in the environment of a production solve inject a failure into it.
struct old_hook_env_t {
  const char* name;
  old_hook_env_t(const char* name_, const char* value) : name(name_) { setenv(name, value, 1); }
  ~old_hook_env_t() { unsetenv(name); }
};

}  // namespace

TEST(barrier_divergence, control_converges_after_the_injection_point)
{
  const auto r = solve_afiro_barrier();
  EXPECT_EQ(r.status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  EXPECT_FALSE(r.diverging);
  // the injected runs below stop before this: their stop is the guard, not convergence
  EXPECT_GT(r.iterations, growth_start + 4);
}

TEST(barrier_divergence, environment_cannot_inject_a_divergence)
{
  const old_hook_env_t env("CUOPT_TEST_BARRIER_DUAL_RESIDUAL_GROWTH", "3:1e20");
  const auto r = solve_afiro_barrier();
  EXPECT_EQ(r.status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  EXPECT_FALSE(r.diverging);
}

TEST(barrier_divergence, huge_growth_stops_at_once)
{
  // 1e20 per iteration: past the absolute limit within two iterations
  const dual_residual_growth_t growth(3, 1e20);
  const auto r = solve_afiro_barrier();
  // stopped by the divergence guard at once: without it the barrier runs hundreds of
  // iterations until the objective is no longer finite
  EXPECT_TRUE(r.diverging);
  EXPECT_EQ(r.status, CUOPT_TERMINATION_STATUS_NUMERICAL_ERROR);
  EXPECT_LE(r.iterations, growth_start + 2);
  EXPECT_GE(r.iterations, growth_start);  // the count is the real one
}

TEST(barrier_divergence, geometric_growth_stops_after_the_window)
{
  // 40 per iteration (the week LP grew about 1.6 per iteration; faster keeps afiro from
  // converging first): stops once 10 iterations are 1e6 above the best value
  const dual_residual_growth_t growth(3, 40);
  const auto r = solve_afiro_barrier();
  EXPECT_TRUE(r.diverging);
  EXPECT_EQ(r.status, CUOPT_TERMINATION_STATUS_NUMERICAL_ERROR);
  EXPECT_LE(r.iterations, growth_start + 20);
  // the window stops it, not the absolute limit
  EXPECT_GE(r.iterations, growth_start + residual_window);
}

}  // namespace cuopt::mathematical_optimization::simplex::test
