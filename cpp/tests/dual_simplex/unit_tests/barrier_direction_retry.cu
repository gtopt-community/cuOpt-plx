/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// A failed search direction on the normal equations is retried with a diagonal shift of
// A D A' before the barrier gives up (a 1.4M-row unit-commitment week LP: the corrector failed
// at iteration 133 with ||A D A' dy - h|| = 1.8e9, primal and dual objectives 2.6e-5 apart). The
// failure is injected with a test hook on afiro, because the real one
// needs the week LP.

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

struct direction_failure_t {
  direction_failure_t(int iteration,
                      int count,
                      bool every_iteration     = false,
                      bool shifted_factor_only = false)
  {
    barrier::barrier_test_hooks.direction_failure = {
      iteration, count, every_iteration, shifted_factor_only};
  }
  ~direction_failure_t() { barrier::barrier_test_hooks.direction_failure = {}; }
};

struct barrier_result_t {
  int status;
  int iterations;
  std::string log;
  bool says(const char* text) const { return log.find(text) != std::string::npos; }
  int count(const std::string& text) const
  {
    int n = 0;
    for (auto p = log.find(text); p != std::string::npos; p = log.find(text, p + text.size())) {
      ++n;
    }
    return n;
  }
};

constexpr double no_shift = 0;

// shift: barrier_adat_diagonal_shift, automatic by default
barrier_result_t solve_afiro_barrier(double shift = -1)
{
  const auto path =
    cuopt::test::get_rapids_dataset_root_dir() + "/linear_programming/afiro_original.mps";
  const auto log = std::filesystem::temp_directory_path() /
                   ("cuopt_barrier_direction_retry_" + std::to_string(::getpid()) + ".log");
  auto problem = io::read_mps<int, double>(path, true);
  const raft::handle_t handle{};
  auto settings                        = pdlp_solver_settings_t<int, double>{};
  settings.method                      = method_t::Barrier;
  settings.crossover                   = false;
  settings.barrier_adat_diagonal_shift = shift;
  settings.presolver                   = presolver_t::None;
  settings.log_to_console              = false;
  settings.log_file                    = log.string();
  auto solution                        = solve_lp(&handle, problem, settings);
  std::stringstream text;
  text << std::ifstream(log).rdbuf();
  std::filesystem::remove(log);
  return {static_cast<int>(solution.get_termination_status()),
          static_cast<int>(solution.get_additional_termination_information().number_of_steps_taken),
          text.str()};
}

// iteration of the injected failure: afiro is still far from its optimum there, so a failure
// that is not retried ends the solve without a solution
constexpr int failure_iteration = 4;

// Sets an environment variable for a scope. The hooks were once environment variables, which let
// anything in the environment of a production solve inject a failure into it.
struct old_hook_env_t {
  const char* name;
  old_hook_env_t(const char* name_, const char* value) : name(name_) { setenv(name, value, 1); }
  ~old_hook_env_t() { unsetenv(name); }
};

}  // namespace

TEST(barrier_direction_retry, control_has_no_retry)
{
  const auto r = solve_afiro_barrier();
  EXPECT_EQ(r.status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  EXPECT_TRUE(r.says("Linear system               : ADAT"));
  EXPECT_FALSE(r.says("Search direction failed"));
  EXPECT_GT(r.iterations, failure_iteration + 2);
}

TEST(barrier_direction_retry, environment_cannot_inject_a_failure)
{
  const old_hook_env_t env("CUOPT_TEST_BARRIER_FAIL_DIRECTION", "4:1");
  const auto r = solve_afiro_barrier();
  EXPECT_EQ(r.status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  EXPECT_FALSE(r.says("Search direction failed"));
  EXPECT_FALSE(r.says("injected"));
}

TEST(barrier_direction_retry, one_failure_is_retried_and_converges)
{
  const auto control = solve_afiro_barrier();
  const direction_failure_t failure(4, 1);
  const auto r = solve_afiro_barrier();
  EXPECT_TRUE(r.says("Corrector direction failure injected"));
  EXPECT_TRUE(r.says("Search direction failed (corrector step) in iteration 4"));
  EXPECT_TRUE(r.says("retry 1 of 3"));
  EXPECT_FALSE(r.says("retry 2 of 3"));
  EXPECT_FALSE(r.says("Search direction computation failed"));
  // the shift is removed after the retried iteration, not kept for the rest of the solve
  EXPECT_TRUE(r.says("Search direction recovered in iteration 4: ADAT diagonal shift"));
  // removed once: a kept shift would be "removed" again after every later iteration
  EXPECT_EQ(r.count("Search direction recovered"), 1);
  // converged, not accepted under the relaxed tolerances
  EXPECT_EQ(r.status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  EXPECT_FALSE(r.says("Suboptimal solution found"));
  // the retried iteration is not counted twice; the shift may cost an iteration or two
  EXPECT_GE(r.iterations, control.iterations - 1);
  EXPECT_LE(r.iterations, control.iterations + 3);
}

TEST(barrier_direction_retry, retries_are_bounded)
{
  // one failure more than the retries: the barrier gives up as before the retry existed
  const direction_failure_t failure(4, 4);
  const auto r = solve_afiro_barrier(no_shift);
  EXPECT_TRUE(r.says("retry 3 of 3"));
  EXPECT_FALSE(r.says("retry 4 of"));
  EXPECT_TRUE(r.says("Search direction computation failed (corrector step)"));
  EXPECT_EQ(r.status, CUOPT_TERMINATION_STATUS_NUMERICAL_ERROR);
}

TEST(barrier_direction_retry, a_failure_in_every_iteration_hits_the_consecutive_cap)
{
  // The shift is removed after each retried iteration, so the per-iteration bound alone would
  // retry a failure in every iteration until the time limit
  const direction_failure_t failure(1, 1, true);
  const auto r = solve_afiro_barrier(no_shift);
  for (int it = 1; it <= 5; ++it) {
    const auto failed = "Search direction failed (corrector step) in iteration " +
                        std::to_string(it) + ": refactoring ADAT";
    EXPECT_TRUE(r.says(failed.c_str())) << it;
  }
  EXPECT_EQ(r.count("refactoring ADAT with diagonal shift"), 5);
  EXPECT_TRUE(
    r.says("Search direction failed (corrector step) in iteration 6: no retry, limit of "
           "consecutive retried iterations reached (5 iterations in a row retried, 5 retries "
           "in this solve; limits 5 and 20)"));
  EXPECT_TRUE(r.says("Search direction computation failed (corrector step)"));
  // the solve ends at the refused retry, whatever exit the iterate there qualifies for
  EXPECT_FALSE(r.says("in iteration 7"));
  EXPECT_LE(r.iterations, 6);
}

TEST(barrier_direction_retry, a_shifted_solve_that_fails_is_repeated_without_the_shift)
{
  // fails for good with the shift, never without it
  const direction_failure_t failure(4, 4, false, true);
  const auto r = solve_afiro_barrier();
  EXPECT_EQ(r.count("solving once more without the shift"), 1);
  EXPECT_TRUE(r.says("Search direction computation failed (corrector step)"));
  EXPECT_EQ(r.status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  // the same solve as one that never had the shift
  const auto plain = solve_afiro_barrier(no_shift);
  EXPECT_EQ(plain.count("solving once more without the shift"), 0);
  EXPECT_EQ(r.iterations, plain.iterations);
}

TEST(barrier_direction_retry, a_solve_that_fails_both_ways_is_repeated_once)
{
  const direction_failure_t failure(4, 4);
  const auto r = solve_afiro_barrier();
  EXPECT_EQ(r.count("solving once more without the shift"), 1);
  EXPECT_EQ(r.status, CUOPT_TERMINATION_STATUS_NUMERICAL_ERROR);
}

TEST(barrier_direction_retry, retried_iterations_apart_do_not_hit_the_cap)
{
  // one failure, then clean iterations: the consecutive count starts over
  const direction_failure_t failure(3, 2);
  const auto r = solve_afiro_barrier();
  EXPECT_TRUE(r.says("retry 2 of 3"));
  EXPECT_FALSE(r.says("no retry, limit of"));
  EXPECT_EQ(r.status, CUOPT_TERMINATION_STATUS_OPTIMAL);
}

}  // namespace cuopt::mathematical_optimization::simplex::test
