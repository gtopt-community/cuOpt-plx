/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// With barrier_objective_gap_tolerance set, a linear program stops on the gap of its user
// objectives (offset included) relative to their magnitude, not relative to the smaller,
// presolved objective. Afiro (objective -464.75) gets an objective offset of 1e6: the user gap
// of 1e-5 is an absolute gap of about 10, which the presolved denominator (about 465) would
// read as 2e-2. The residual tolerances are loose so that the gap is what stops the barrier.

#include <utilities/common_utils.hpp>

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <barrier/stopping_criterion.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

constexpr double objective_offset   = 1e6;
constexpr double gap_tolerance      = 1e-5;
constexpr double residual_tolerance = 1e-4;

struct iteration_t {
  int iteration;
  double primal, dual;  // user objectives
  double primal_residual, dual_residual, complementarity;
};

struct barrier_result_t {
  int status;
  int iterations;
  std::vector<iteration_t> log;
  bool says(const std::string& text) const { return full_log.find(text) != std::string::npos; }
  std::string full_log;
  int criterion{0};  // CUOPT_LP_STOPPING_CRITERION_*
  double relative_gap{0};
};

barrier_result_t solve_afiro_with_offset(double residual = residual_tolerance,
                                         double gap      = gap_tolerance)
{
  const auto path =
    cuopt::test::get_rapids_dataset_root_dir() + "/linear_programming/afiro_original.mps";
  const auto log = std::filesystem::temp_directory_path() /
                   ("cuopt_barrier_objective_gap_" + std::to_string(::getpid()) + ".log");
  auto problem = io::read_mps<int, double>(path, true);
  problem.set_objective_offset(objective_offset);
  const raft::handle_t handle{};
  auto settings                              = pdlp_solver_settings_t<int, double>{};
  settings.method                            = method_t::Barrier;
  settings.crossover                         = false;
  settings.presolver                         = presolver_t::None;
  settings.log_to_console                    = false;
  settings.log_file                          = log.string();
  settings.barrier_feasibility_tolerance     = residual;
  settings.barrier_complementarity_tolerance = residual;
  settings.barrier_objective_gap_tolerance   = gap;
  auto solution                              = solve_lp(&handle, problem, settings);
  std::stringstream text;
  text << std::ifstream(log).rdbuf();
  std::filesystem::remove(log);
  barrier_result_t result{
    static_cast<int>(solution.get_termination_status()),
    static_cast<int>(solution.get_additional_termination_information().number_of_steps_taken),
    {},
    text.str(),
    solution.get_additional_termination_information().stopping_criterion,
    solution.get_additional_termination_information().relative_objective_gap};
  // iteration lines: "%3d   %+.12e %+.12e %.2e %.2e %.2e %.3f" after the "Iter" header
  std::istringstream lines(result.full_log);
  std::string line;
  bool in_table = false;
  while (std::getline(lines, line)) {
    if (line.rfind("Iter ", 0) == 0) {
      in_table = true;
      continue;
    }
    if (!in_table) { continue; }
    iteration_t it{};
    double elapsed = 0;
    if (std::sscanf(line.c_str(),
                    "%d %lf %lf %lf %lf %lf %lf",
                    &it.iteration,
                    &it.primal,
                    &it.dual,
                    &it.primal_residual,
                    &it.dual_residual,
                    &it.complementarity,
                    &elapsed) == 7) {
      result.log.push_back(it);
    } else if (!result.log.empty()) {
      in_table = false;
    }
  }
  return result;
}

double user_gap(const iteration_t& it)
{
  return std::abs(it.primal - it.dual) / (1.0 + std::max(std::abs(it.primal), std::abs(it.dual)));
}

// the gap compute_objective_gap reports: relative to the smaller, presolved objective
double presolved_gap(const iteration_t& it)
{
  return std::abs(it.primal - it.dual) / (1.0 + std::max(std::abs(it.primal - objective_offset),
                                                         std::abs(it.dual - objective_offset)));
}

bool residuals_met(const iteration_t& it)
{
  return it.primal_residual < residual_tolerance && it.dual_residual < residual_tolerance &&
         it.complementarity < residual_tolerance;
}

struct dual_residual_growth_t {
  dual_residual_growth_t(int iteration, double factor)
  {
    barrier::barrier_test_hooks.dual_residual_growth = {iteration, factor};
  }
  ~dual_residual_growth_t() { barrier::barrier_test_hooks.dual_residual_growth = {}; }
};

// value of "<label> %e" or "<label> %e/%e" (second number if any) after the first "after" line
bool read_after(const std::string& log,
                const std::string& after,
                const std::string& label,
                double& first,
                double& second)
{
  const auto start = log.find(after);
  if (start == std::string::npos) { return false; }
  const auto at = log.find(label, start);
  if (at == std::string::npos) { return false; }
  const auto values = log.substr(at + label.size(), 64);
  second            = -1;
  return std::sscanf(values.c_str(), " %lf/%lf", &first, &second) >= 1;
}

}  // namespace

// The suboptimal exit through the saved iterate logs the objective gap of the stopping criterion
// (user objectives), as the iteration it was saved at did, not the gap relative to the
// presolved objective (a week LP logged 1.35e-4 for a user gap of 1.85e-5)
TEST(barrier_objective_gap, saved_iterate_exit_logs_the_user_objective_gap)
{
  const auto control = solve_afiro_with_offset(1e-8, 1e-6);
  ASSERT_EQ(control.status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  ASSERT_GT(control.iterations, 4);
  // the dual residual grows without bound from the last iteration on: the current iterate is
  // not acceptable, the one saved an iteration earlier is
  const dual_residual_growth_t growth(control.iterations, 1e20);
  const auto r = solve_afiro_with_offset(1e-8, 1e-6);
  ASSERT_TRUE(r.says("Restoring previous solution")) << r.full_log;
  double objective = 0, unused = 0, absolute = 0, relative = 0;
  ASSERT_TRUE(read_after(r.full_log, "Suboptimal solution found", "Objective ", objective, unused))
    << r.full_log;
  ASSERT_TRUE(read_after(
    r.full_log, "Suboptimal solution found", "Objective gap        (abs/rel):", absolute, relative))
    << r.full_log;
  ASSERT_GT(absolute, 0.0);
  const double user_relative      = absolute / (1.0 + std::abs(objective));
  const double presolved_relative = absolute / (1.0 + std::abs(objective - objective_offset));
  EXPECT_NEAR(relative, user_relative, 0.05 * user_relative) << r.full_log;
  EXPECT_LT(relative, 0.1 * presolved_relative) << r.full_log;
}

// The barrier returns Optimal for an iterate that only meets the relaxed tolerances. The solution
// says so, with the gap reached: before, only the log did.
TEST(barrier_objective_gap, an_optimal_status_at_relaxed_tolerances_is_reported)
{
  const auto control = solve_afiro_with_offset(1e-8, 1e-6);
  ASSERT_EQ(control.status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  EXPECT_EQ(control.criterion, CUOPT_LP_STOPPING_CRITERION_REQUESTED);
  EXPECT_LT(control.relative_gap, 1e-6);
  // The solve breaks down ever earlier, until the best iterate it had was only a relaxed one
  bool relaxed_seen = false;
  for (int start = control.iterations; start > 1 && !relaxed_seen; --start) {
    const dual_residual_growth_t growth(start, 1e20);
    const auto r       = solve_afiro_with_offset(1e-8, 1e-6);
    const bool relaxed = r.says("Stopping criterion met: relaxed tolerances only");
    EXPECT_EQ(r.criterion == CUOPT_LP_STOPPING_CRITERION_RELAXED, relaxed) << r.full_log;
    if (!relaxed) { continue; }
    relaxed_seen = true;
    EXPECT_EQ(r.status, CUOPT_TERMINATION_STATUS_OPTIMAL);
    double absolute = 0, relative = -1;
    ASSERT_TRUE(read_after(r.full_log,
                           "Suboptimal solution found",
                           "Objective gap        (abs/rel):",
                           absolute,
                           relative))
      << r.full_log;
    EXPECT_NEAR(r.relative_gap, relative, 0.01 * relative) << r.full_log;
    EXPECT_GT(r.relative_gap, control.relative_gap);
  }
  EXPECT_TRUE(relaxed_seen);
}

TEST(barrier_objective_gap, lp_stops_on_the_user_objective_gap)
{
  const auto r = solve_afiro_with_offset();
  ASSERT_EQ(r.status, CUOPT_TERMINATION_STATUS_OPTIMAL);
  ASSERT_FALSE(r.log.empty());
  EXPECT_TRUE(r.says("Stopping criterion met: requested precision"));
  // the first logged iterate that meets every requested tolerance with the user gap
  const auto first = std::find_if(r.log.begin(), r.log.end(), [](const iteration_t& it) {
    return residuals_met(it) && user_gap(it) < gap_tolerance;
  });
  ASSERT_NE(first, r.log.end());
  // the barrier stops there
  EXPECT_EQ(r.log.back().iteration, first->iteration);
  EXPECT_EQ(r.iterations, first->iteration);
  // and the presolved-objective gap is still far above the tolerance there: a barrier that
  // used it would have gone on
  EXPECT_GT(presolved_gap(*first), 10 * gap_tolerance);
}

}  // namespace cuopt::mathematical_optimization::simplex::test
