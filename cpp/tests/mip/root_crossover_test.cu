/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The crossover parameters of a MIP solve must reach branch and bound: its log
// names the backend of the root crossover.

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>
#include <cuopt/mathematical_optimization/solver_settings.hpp>
#include <utilities/common_utils.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

namespace cuopt::mathematical_optimization::test {

namespace {

// Solves a MIP, without presolve unless asked for, and returns its log
std::string solve_and_read_log(const io::mps_data_model_t<int, double>& model,
                               solver_settings_t<int, double>& settings,
                               mip_termination_status_t* status = nullptr,
                               presolver_t presolver            = presolver_t::None)
{
  const auto log = std::filesystem::temp_directory_path() /
                   ("cuopt_root_crossover_" + std::to_string(::getpid()) + ".log");
  const raft::handle_t handle{};
  auto& mip     = settings.get_mip_settings();
  mip.presolver = presolver;
  mip.log_file  = log.string();
  auto solution = solve_mip(&handle, model, mip);
  if (status != nullptr) { *status = solution.get_termination_status(); }
  std::stringstream text;
  text << std::ifstream(log).rdbuf();
  std::filesystem::remove(log);
  return text.str();
}

std::string line_with(const std::string& log, const std::string& key)
{
  const auto pos = log.find(key);
  return pos == std::string::npos ? "" : log.substr(pos, log.find('\n', pos) - pos);
}

// max c'x, Ax <= b, x integer in [0, 5], random and always feasible
io::mps_data_model_t<int, double> random_maximization(int rows, int cols)
{
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> value(1.0, 10.0);
  std::uniform_int_distribution<int> skip(1, 20);
  std::vector<double> a, b(rows, 0.5 * cols), c(cols);
  std::vector<int> index, start{0};
  for (int i = 0; i < rows; ++i) {
    for (int j = skip(rng) - 1; j < cols; j += skip(rng)) {
      index.push_back(j);
      a.push_back(value(rng));
    }
    start.push_back(static_cast<int>(index.size()));
  }
  const std::vector<double> b_low(rows, -std::numeric_limits<double>::infinity());
  for (auto& v : c) {
    v = value(rng);
  }
  const std::vector<double> lower(cols, 0.0), upper(cols, 5.0);
  const std::vector<char> types(cols, 'I');
  io::mps_data_model_t<int, double> model;
  model.set_csr_constraint_matrix(a, index, start);
  model.set_constraint_lower_bounds(b_low);
  model.set_constraint_upper_bounds(b);
  model.set_objective_coefficients(c);
  model.set_variable_lower_bounds(lower);
  model.set_variable_upper_bounds(upper);
  model.set_variable_types(types);
  model.set_maximize(true);
  return model;
}

// max c'x, A x <= b with coefficients of both signs, x integer in [0, 5]; x = 0 is feasible.
// Most rows bind at the LP optimum, so its duals are far from zero, and a random objective
// makes the optimum unique.
io::mps_data_model_t<int, double> mixed_sign_maximization(int rows, int cols)
{
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> value(-3.0, 10.0);
  std::uniform_real_distribution<double> cost(1.0, 10.0);
  std::uniform_int_distribution<int> skip(1, 20);
  std::vector<double> a, b(rows), c(cols);
  std::vector<int> index, start{0};
  for (int i = 0; i < rows; ++i) {
    for (int j = skip(rng) - 1; j < cols; j += skip(rng)) {
      index.push_back(j);
      a.push_back(value(rng));
    }
    start.push_back(static_cast<int>(index.size()));
    b[i] = 0.3 * cols;
  }
  const std::vector<double> b_low(rows, -std::numeric_limits<double>::infinity());
  for (auto& v : c) {
    v = cost(rng);
  }
  const std::vector<double> lower(cols, 0.0), upper(cols, 5.0);
  const std::vector<char> types(cols, 'I');
  io::mps_data_model_t<int, double> model;
  model.set_csr_constraint_matrix(a, index, start);
  model.set_constraint_lower_bounds(b_low);
  model.set_constraint_upper_bounds(b);
  model.set_objective_coefficients(c);
  model.set_variable_lower_bounds(lower);
  model.set_variable_upper_bounds(upper);
  model.set_variable_types(types);
  model.set_maximize(true);
  return model;
}

// min c'x, transport from size sources of capacity 10 to size sinks of demand 10 * load, x
// integer in [0, 5]. For load > 1 the LP relaxation is infeasible, though every row is feasible
// on its own, so no bound propagation sees it.
io::mps_data_model_t<int, double> overloaded_transport(int size, double load)
{
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> cost(1.0, 50.0);
  const int cols = size * size;
  std::vector<double> a, c(cols), b_low, b_up;
  std::vector<int> index, start{0};
  constexpr double inf = std::numeric_limits<double>::infinity();
  for (int i = 0; i < size; ++i) {
    for (int j = 0; j < size; ++j) {
      index.push_back(i * size + j);
      a.push_back(1.0);
    }
    start.push_back(static_cast<int>(index.size()));
    b_low.push_back(-inf);
    b_up.push_back(10.0);
  }
  for (int j = 0; j < size; ++j) {
    for (int i = 0; i < size; ++i) {
      index.push_back(i * size + j);
      a.push_back(1.0);
    }
    start.push_back(static_cast<int>(index.size()));
    b_low.push_back(10.0 * load);
    b_up.push_back(inf);
  }
  for (auto& v : c) {
    v = cost(rng);
  }
  const std::vector<double> lower(cols, 0.0), upper(cols, 5.0);
  const std::vector<char> types(cols, 'I');
  io::mps_data_model_t<int, double> model;
  model.set_csr_constraint_matrix(a, index, start);
  model.set_constraint_lower_bounds(b_low);
  model.set_constraint_upper_bounds(b_up);
  model.set_objective_coefficients(c);
  model.set_variable_lower_bounds(lower);
  model.set_variable_upper_bounds(upper);
  model.set_variable_types(types);
  model.set_maximize(false);
  return model;
}

// min cx x + cz z, x in [0, 1e6], z binary. x_i <= 0.9999 x_i+1 around a cycle leaves only x = 0,
// and propagation lowers the bounds of x a little in each round: it needs more than 1e4 rounds.
// The rows with z keep Papilo from removing the cycle.
io::mps_data_model_t<int, double> creeping_bounds()
{
  constexpr int n  = 5;
  const double inf = std::numeric_limits<double>::infinity();
  const auto next  = [](int i, int k) { return (i + k) % n; };
  std::vector<int> index, start{0};
  std::vector<double> a, b_low, b_up, c, upper;
  std::vector<char> types;
  const auto row = [&](std::vector<std::pair<int, double>> entries, double low, double up) {
    for (const auto& [col, value] : entries) {
      index.push_back(col);
      a.push_back(value);
    }
    start.push_back(static_cast<int>(index.size()));
    b_low.push_back(low);
    b_up.push_back(up);
  };
  for (int i = 0; i < n; ++i) {
    row({{i, 1.0}, {next(i, 1), -0.9999}}, -inf, 0.0);
    row({{i, 1.0}, {n + i, 1.0}, {n + next(i, 1), 3.0}}, -inf, 9e5 + i);
    row({{n + i, 1.0}, {n + next(i, 1), 1.0}, {n + next(i, 2), 1.0}}, 1.0, inf);
  }
  for (int j = 0; j < 2 * n; ++j) {
    c.push_back(j < n ? -(1.0 + j % 3) : 5.0 + (j - n));
    upper.push_back(j < n ? 1e6 : 1.0);
    types.push_back(j < n ? 'C' : 'I');
  }
  const std::vector<double> lower(2 * n, 0.0);
  io::mps_data_model_t<int, double> model;
  model.set_csr_constraint_matrix(a, index, start);
  model.set_constraint_lower_bounds(b_low);
  model.set_constraint_upper_bounds(b_up);
  model.set_objective_coefficients(c);
  model.set_variable_lower_bounds(lower);
  model.set_variable_upper_bounds(upper);
  model.set_variable_types(types);
  model.set_maximize(false);
  return model;
}

}  // namespace

// Bounds that creep must not use up a time limit in presolve: the rounds are capped
TEST(root_presolve, bounds_propagation_stops_at_the_round_limit)
{
  for (const int rounds : {200, 7}) {
    solver_settings_t<int, double> settings;
    auto& mip      = settings.get_mip_settings();
    mip.time_limit = 20;
    if (rounds != 200) { mip.heuristic_params.root_bounds_max_rounds = rounds; }
    mip_termination_status_t status;
    const auto log = solve_and_read_log(creeping_bounds(), settings, &status, presolver_t::Papilo);
    EXPECT_NE(line_with(log, "Bounds propagation: ")
                .find("Bounds propagation: " + std::to_string(rounds) + " rounds"),
              std::string::npos)
      << log;
    EXPECT_NE(log.find("(round limit)"), std::string::npos);
    EXPECT_EQ(status, mip_termination_status_t::Optimal);
  }
}

TEST(root_crossover, backend_parameter_reaches_branch_and_bound)
{
  if (std::getenv("CUOPT_CROSSOVER_BACKEND") != nullptr) {
    GTEST_SKIP() << "CUOPT_CROSSOVER_BACKEND overrides the parameter";
  }
  const auto model = io::read_mps<int, double>(
    cuopt::test::get_rapids_dataset_root_dir() + "/mip/neos5-free-bound.mps", false);
  solver_settings_t<int, double> settings;
  settings.set_parameter_from_string(CUOPT_CROSSOVER_BACKEND, "off");
  settings.get_mip_settings().time_limit = 5;
  const auto log                         = solve_and_read_log(model, settings);
  const auto line                        = line_with(log, "Root crossover: ");
  ASSERT_FALSE(line.empty()) << log;
  EXPECT_NE(line.find("backend=off"), std::string::npos) << line;
}

// The heuristics do not wait at all for the root LP: branch and bound must still get a
// converged root, from barrier or from its own dual simplex
TEST(root_crossover, branch_and_bound_gets_a_converged_root_after_the_cap)
{
  for (const auto method : {method_t::Concurrent, method_t::Barrier, method_t::PDLP}) {
    solver_settings_t<int, double> settings;
    auto& mip                             = settings.get_mip_settings();
    mip.time_limit                        = 20;
    mip.method                            = method;
    mip.heuristic_params.root_lp_max_time = 0;
    mip_termination_status_t status;
    const auto log = solve_and_read_log(random_maximization(100, 400), settings, &status);
    EXPECT_NE(log.find("Root relaxation solution found"), std::string::npos) << log;
    EXPECT_TRUE(status == mip_termination_status_t::Optimal ||
                status == mip_termination_status_t::FeasibleFound);
    for (std::size_t p = log.find("Root LP: "); p != std::string::npos;
         p             = log.find("Root LP: ", p + 1)) {
      const auto line = log.substr(p, log.find('\n', p) - p);
      if (line.find("(used)") != std::string::npos) {
        EXPECT_NE(line.find(" Optimal "), std::string::npos) << line;
      }
    }
  }
}

// The heuristics are held once and released once, whatever stops barrier
void expect_held_until_barrier_ends(const std::string& log)
{
  const auto count = [&](const std::string& text) {
    int n = 0;
    for (auto p = log.find(text); p != std::string::npos; p = log.find(text, p + 1)) {
      ++n;
    }
    return n;
  };
  EXPECT_EQ(count("heuristics start without it"), 0) << log;
  EXPECT_LE(count("GPU heuristics held"), 1) << log;
  EXPECT_EQ(count("GPU heuristics held"), count("GPU heuristics released")) << log;
}

// No value of the wait lets the heuristics on the GPU beside barrier
TEST(root_crossover, heuristics_never_run_beside_barrier)
{
  const auto model = mixed_sign_maximization(1500, 6000);
  int held         = 0;
  for (const double wait : {-1.0, -2.0, 0.0, 0.01}) {
    solver_settings_t<int, double> settings;
    auto& mip                             = settings.get_mip_settings();
    mip.time_limit                        = 30;
    mip.method                            = method_t::Barrier;
    mip.heuristic_params.root_lp_max_time = wait;
    const auto log                        = solve_and_read_log(model, settings);
    expect_held_until_barrier_ends(log);
    held += log.find("GPU heuristics held") != std::string::npos;
  }
  if (held == 0) { GTEST_SKIP() << "barrier ran in line"; }
}

// Barrier stopped by a time limit, by PDLP or dual simplex, and without branch and bound
TEST(root_crossover, heuristics_are_released_when_barrier_is_stopped)
{
  const auto model = mixed_sign_maximization(1500, 6000);
  for (const auto method : {method_t::Barrier, method_t::Concurrent}) {
    for (const double limit : {0.5, 1.0, 2.0, 30.0}) {
      for (const bool heuristics_only : {false, true}) {
        solver_settings_t<int, double> settings;
        auto& mip                             = settings.get_mip_settings();
        mip.time_limit                        = heuristics_only ? std::min(limit, 5.0) : limit;
        mip.method                            = method;
        mip.heuristics_only                   = heuristics_only;
        mip.heuristic_params.root_lp_max_time = 0;
        expect_held_until_barrier_ends(solve_and_read_log(model, settings));
      }
    }
  }
  // Dual simplex ends first on a small root
  for (int k = 0; k < 10; ++k) {
    solver_settings_t<int, double> settings;
    settings.get_mip_settings().time_limit = 10;
    settings.get_mip_settings().method     = method_t::Barrier;
    expect_held_until_barrier_ends(solve_and_read_log(random_maximization(20, 40), settings));
  }
}

// The root LP of a maximization comes back from the LP solves with the duals of the user's
// sign; branch and bound solves the minimization, so they must be negated before its
// crossover. A wrong sign gives A'y + z - c = -2c, a residual of at least 2. PDLP always runs
// in line; barrier runs in line or as a task of its own, depending on the threads.
TEST(root_crossover, starts_from_dual_feasible_duals_in_a_maximization)
{
  int checked = 0;
  for (const auto method : {method_t::PDLP, method_t::Barrier}) {
    solver_settings_t<int, double> settings;
    settings.get_mip_settings().time_limit = 30;
    settings.get_mip_settings().method     = method;
    const auto log  = solve_and_read_log(mixed_sign_maximization(1500, 6000), settings);
    const auto line = line_with(log, "start_dual_residual=");
    if (line.empty()) { continue; }  // dual simplex solved the root first
    ++checked;
    EXPECT_LT(std::stod(line.substr(line.find('=') + 1)), 1e-3)
      << (method == method_t::PDLP ? "PDLP: " : "Barrier: ") << line << "\n"
      << line_with(log, "Root LP: ");
  }
  if (checked == 0) { GTEST_SKIP() << "dual simplex solved the root first"; }
}

// Dual simplex proves the root infeasible at once: the heuristics must stop then, not at the
// time limit
TEST(root_crossover, heuristics_stop_when_the_root_is_infeasible)
{
  const auto model = io::read_mps<int, double>(
    cuopt::test::get_rapids_dataset_root_dir() + "/mip/presolve-infeasible.mps", false);
  solver_settings_t<int, double> settings;
  settings.get_mip_settings().time_limit = 60;
  mip_termination_status_t status;
  const auto start                            = std::chrono::steady_clock::now();
  const auto log                              = solve_and_read_log(model, settings, &status);
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  EXPECT_NE(log.find("The root LP relaxation is infeasible"), std::string::npos) << log;
  EXPECT_EQ(status, mip_termination_status_t::Infeasible);
  EXPECT_LT(elapsed.count(), 30.0) << log;
}

// The barrier precision of a MIP reaches its root LP: a tighter one takes more iterations
TEST(root_crossover, barrier_tolerances_reach_the_root_lp)
{
  const auto root_iterations = [](double tolerance) {
    solver_settings_t<int, double> settings;
    settings.set_parameter<double>(CUOPT_BARRIER_FEASIBILITY_TOLERANCE, tolerance);
    settings.set_parameter<double>(CUOPT_BARRIER_COMPLEMENTARITY_TOLERANCE, tolerance);
    settings.get_mip_settings().time_limit = 30;
    settings.get_mip_settings().method     = method_t::Barrier;
    const auto log  = solve_and_read_log(random_maximization(1500, 6000), settings);
    const auto line = line_with(log, "Root LP: Barrier Optimal");
    if (line.empty()) { return -1; }
    const auto end = line.find(" iterations");
    return std::stoi(line.substr(line.rfind(' ', end - 1) + 1));
  };
  const int standard = root_iterations(1e-8);
  const int tight    = root_iterations(1e-11);
  if (standard < 0 || tight < 0) { GTEST_SKIP() << "dual simplex solved the root first"; }
  EXPECT_GT(tight, standard);
}

// The barrier of the root LP of a MIP does not declare it infeasible: its point would be handed
// to the heuristics and to branch and bound, whose dual simplex proves the infeasibility.
TEST(root_crossover, barrier_root_lp_of_an_infeasible_mip_is_not_declared_infeasible)
{
  solver_settings_t<int, double> settings;
  settings.set_parameter<bool>(CUOPT_BARRIER_INFEASIBILITY_DETECTION, true);
  settings.get_mip_settings().time_limit = 60;
  settings.get_mip_settings().method     = method_t::Barrier;
  mip_termination_status_t status;
  const auto log = solve_and_read_log(overloaded_transport(12, 1.5), settings, &status);
  EXPECT_EQ(status, mip_termination_status_t::Infeasible);
  for (auto p = log.find("Root LP: Barrier"); p != std::string::npos;
       p      = log.find("Root LP: Barrier", p + 1)) {
    const auto line = log.substr(p, log.find('\n', p) - p);
    EXPECT_EQ(line.find("Infeasible"), std::string::npos) << line;
  }
  EXPECT_EQ(log.find("Problem is primal infeasible"), std::string::npos) << log;
}

}  // namespace cuopt::mathematical_optimization::test
