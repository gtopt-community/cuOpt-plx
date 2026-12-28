/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// User tolerances of the barrier's own stopping criterion, on synthetic LPs.

#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>

#include <unistd.h>

namespace cuopt::mathematical_optimization::test {

namespace {

// Feasible transport LP with random costs
std::string transport_lp(int size, unsigned seed)
{
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> cost(1.0, 50.0);
  std::ostringstream lp;
  lp.precision(17);
  lp << "Minimize\n obj:";
  for (int i = 0; i < size; ++i) {
    for (int j = 0; j < size; ++j) {
      lp << " + " << cost(gen) << " x" << i << "_" << j << "\n";
    }
  }
  lp << "\nSubject To\n";
  for (int i = 0; i < size; ++i) {
    lp << " s" << i << ":";
    for (int j = 0; j < size; ++j) {
      lp << " + x" << i << "_" << j;
    }
    lp << " <= 10\n";
  }
  for (int j = 0; j < size; ++j) {
    lp << " d" << j << ":";
    for (int i = 0; i < size; ++i) {
      lp << " + x" << i << "_" << j;
    }
    lp << " >= 7.5\n";
  }
  lp << "Bounds\n";
  for (int i = 0; i < size; ++i) {
    for (int j = 0; j < size; ++j) {
      lp << " 0 <= x" << i << "_" << j << " <= 5\n";
    }
  }
  lp << "End\n";
  return lp.str();
}

struct run_t {
  pdlp_termination_status_t status;
  double objective;
  int iterations;
  std::string log;
  cuopt::error_type_t error;
  int criterion{0};  // CUOPT_LP_STOPPING_CRITERION_*
  double gap{0};
};

run_t solve(const std::string& lp,
            method_t method,
            double feasibility     = 1e-8,
            double complementarity = 1e-8,
            double gap             = 0.0,
            int iteration_limit    = 1000,
            double relative_gap    = -1)
{
  static const raft::handle_t handle{};
  const auto log = std::filesystem::temp_directory_path() /
                   ("cuopt_barrier_tolerances_" + std::to_string(::getpid()) + ".log");
  auto problem                               = io::read_lp_from_string<int, double>(lp);
  auto settings                              = pdlp_solver_settings_t<int, double>{};
  settings.method                            = method;
  settings.presolver                         = presolver_t::None;
  settings.crossover                         = false;
  settings.iteration_limit                   = iteration_limit;
  settings.time_limit                        = 120;
  settings.log_file                          = log.string();
  settings.barrier_feasibility_tolerance     = feasibility;
  settings.barrier_complementarity_tolerance = complementarity;
  settings.barrier_objective_gap_tolerance   = gap;
  if (relative_gap > 0) { settings.tolerances.relative_gap_tolerance = relative_gap; }
  auto solution = solve_lp(&handle, problem, settings);
  std::stringstream text;
  text << std::ifstream(log).rdbuf();
  std::filesystem::remove(log);
  run_t run{solution.get_termination_status(),
            solution.get_objective_value(),
            solution.get_additional_termination_information().number_of_steps_taken,
            text.str(),
            solution.get_error_status().get_error_type(),
            solution.get_additional_termination_information().stopping_criterion,
            solution.get_additional_termination_information().relative_objective_gap};
  return run;
}

bool has(const std::string& log, const std::string& text)
{
  return log.find(text) != std::string::npos;
}

}  // namespace

// The default values behave as no parameter at all, and the log says what was used
TEST(barrier_tolerances, defaults_are_unchanged)
{
  for (const unsigned seed : {1u, 2u, 3u}) {
    const auto lp       = transport_lp(15, seed);
    const auto implicit = [&] {
      static const raft::handle_t handle{};
      auto problem       = io::read_lp_from_string<int, double>(lp);
      auto settings      = pdlp_solver_settings_t<int, double>{};
      settings.method    = method_t::Barrier;
      settings.presolver = presolver_t::None;
      settings.crossover = false;
      auto solution      = solve_lp(&handle, problem, settings);
      return std::pair{solution.get_objective_value(),
                       solution.get_additional_termination_information().number_of_steps_taken};
    }();
    const auto run = solve(lp, method_t::Barrier);
    ASSERT_EQ(run.status, pdlp_termination_status_t::Optimal);
    EXPECT_EQ(run.objective, implicit.first) << "seed " << seed;
    EXPECT_EQ(run.iterations, implicit.second) << "seed " << seed;
    EXPECT_TRUE(has(run.log,
                    "Barrier tolerances          : primal 1.0e-08 dual 1.0e-08 complementarity "
                    "1.0e-08 objective gap 1.0e-04"))
      << run.log;
    EXPECT_TRUE(has(run.log, "Stopping criterion met: requested precision")) << run.log;
  }
}

// A tighter precision brings the barrier objective closer to the vertex of dual simplex
TEST(barrier_tolerances, tighter_value_gives_a_smaller_error)
{
  double error_default = 0, error_tight = 0;
  for (const unsigned seed : {1u, 2u, 3u, 4u}) {
    const auto lp       = transport_lp(15, seed);
    const auto exact    = solve(lp, method_t::DualSimplex);
    const auto standard = solve(lp, method_t::Barrier);
    const auto tight    = solve(lp, method_t::Barrier, 1e-11, 1e-11);
    ASSERT_EQ(exact.status, pdlp_termination_status_t::Optimal);
    ASSERT_EQ(standard.status, pdlp_termination_status_t::Optimal);
    ASSERT_EQ(tight.status, pdlp_termination_status_t::Optimal);
    const double scale = 1 + std::abs(exact.objective);
    const double e8    = std::abs(standard.objective - exact.objective) / scale;
    const double e11   = std::abs(tight.objective - exact.objective) / scale;
    EXPECT_GT(tight.iterations, standard.iterations) << "seed " << seed;
    EXPECT_LE(e11, e8 + 1e-14) << "seed " << seed;
    error_default += e8;
    error_tight += e11;
    EXPECT_TRUE(has(tight.log, "complementarity 1.0e-11")) << tight.log;
  }
  EXPECT_LT(error_tight, 0.1 * error_default)
    << "default " << error_default << " tight " << error_tight;
}

TEST(barrier_tolerances, objective_gap_on_request)
{
  const auto run = solve(transport_lp(15, 1), method_t::Barrier, 1e-8, 1e-8, 1e-12);
  ASSERT_EQ(run.status, pdlp_termination_status_t::Optimal);
  EXPECT_TRUE(has(run.log, "objective gap 1.0e-12")) << run.log;
}

// A linear program checks its objective gap by default, at the relative gap tolerance of the
// solve (gtopt passes 1e-6); -1 turns the check off, as before
TEST(barrier_tolerances, lp_objective_gap_default_is_the_relative_gap_tolerance)
{
  const auto lp      = transport_lp(15, 1);
  const auto checked = solve(lp, method_t::Barrier, 1e-8, 1e-8, 0.0, 1000, 1e-6);
  ASSERT_EQ(checked.status, pdlp_termination_status_t::Optimal);
  EXPECT_TRUE(has(checked.log, "complementarity 1.0e-08 objective gap 1.0e-06")) << checked.log;
  const auto off = solve(lp, method_t::Barrier, 1e-8, 1e-8, -1.0, 1000, 1e-6);
  ASSERT_EQ(off.status, pdlp_termination_status_t::Optimal);
  EXPECT_TRUE(has(off.log, "objective gap not checked")) << off.log;
  const auto exact = solve(lp, method_t::DualSimplex);
  ASSERT_EQ(exact.status, pdlp_termination_status_t::Optimal);
  EXPECT_NEAR(checked.objective, exact.objective, 1e-6 * (1 + std::abs(exact.objective)));
}

TEST(barrier_tolerances, invalid_values_are_rejected)
{
  const auto lp = transport_lp(5, 1);
  for (const auto& [feasibility, complementarity, gap] : {std::tuple{0.0, 1e-8, 0.0},
                                                          {1e-8, -1.0, 0.0},
                                                          {1e-8, 1e-8, -1e-9},
                                                          {1e-8, 1e-8, -0.5},
                                                          {NAN, 1e-8, 0.0},
                                                          {1e-8, 1e-8, 0.5}}) {
    const auto run = solve(lp, method_t::Barrier, feasibility, complementarity, gap);
    EXPECT_EQ(run.error, cuopt::error_type_t::ValidationError)
      << feasibility << " " << complementarity << " " << gap;
  }
}

// The precision cannot be reached: the solve ends Optimal with the best iterate of the default
// precision, says so, and never claims the requested precision
TEST(barrier_tolerances, unreachable_precision)
{
  const auto lp       = transport_lp(15, 2);
  const auto standard = solve(lp, method_t::Barrier);
  ASSERT_EQ(standard.status, pdlp_termination_status_t::Optimal);

  // At the iteration limit
  const auto limited = solve(lp, method_t::Barrier, 1e-16, 1e-16, 0.0, standard.iterations + 2);
  EXPECT_EQ(limited.status, pdlp_termination_status_t::Optimal);
  EXPECT_TRUE(has(limited.log, "Barrier iteration limit reached")) << limited.log;
  EXPECT_TRUE(has(limited.log, "Stopping criterion met: default precision")) << limited.log;
  EXPECT_FALSE(has(limited.log, "Stopping criterion met: requested precision")) << limited.log;
  EXPECT_EQ(limited.criterion, CUOPT_LP_STOPPING_CRITERION_DEFAULT);
  EXPECT_EQ(standard.criterion, CUOPT_LP_STOPPING_CRITERION_REQUESTED);
  EXPECT_NEAR(limited.objective, standard.objective, 1e-6 * (1 + std::abs(standard.objective)));

  // Without a limit it stops by itself, with the requested precision or the default one
  const auto free = solve(lp, method_t::Barrier, 1e-16, 1e-16, 1e-16);
  EXPECT_EQ(free.status, pdlp_termination_status_t::Optimal);
  EXPECT_LT(free.iterations, 200);
  const bool requested = has(free.log, "Stopping criterion met: requested precision");
  const bool fallback  = has(free.log, "Stopping criterion met: default precision");
  EXPECT_TRUE(requested != fallback) << free.log;
  if (fallback) { EXPECT_TRUE(has(free.log, "No progress toward the requested precision")); }
  EXPECT_NEAR(free.objective, standard.objective, 1e-6 * (1 + std::abs(standard.objective)));
}

// Concurrent hands the tolerances to its barrier
TEST(barrier_tolerances, concurrent)
{
  const auto run = solve(transport_lp(15, 1), method_t::Concurrent, 1e-11, 1e-11);
  EXPECT_EQ(run.status, pdlp_termination_status_t::Optimal);
  // The barrier's own log is off here: the result says which criterion it met
  if (has(run.log, "Solved with barrier")) {
    EXPECT_NE(run.criterion, CUOPT_LP_STOPPING_CRITERION_NOT_REPORTED);
    EXPECT_TRUE(has(run.log, "Stopping criterion: ")) << run.log;
  }
  const auto invalid = solve(transport_lp(5, 1), method_t::Concurrent, 0.0);
  EXPECT_EQ(invalid.error, cuopt::error_type_t::ValidationError);
}

}  // namespace cuopt::mathematical_optimization::test
