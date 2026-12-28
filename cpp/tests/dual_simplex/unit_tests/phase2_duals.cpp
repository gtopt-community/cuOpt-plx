/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Host-only tests of the dual simplex phase 2: the duals recomputed after a refactorization, and
// the optional rejection of leaving rows with a small pivot.

#include <dual_simplex/basis_updates.hpp>
#include <dual_simplex/phase2.hpp>
#include <dual_simplex/simplex_solver_settings.hpp>
#include <dual_simplex/solve.hpp>
#include <math_optimization/tic_toc.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

constexpr double k_inf = std::numeric_limits<double>::infinity();

std::string read_and_remove(const std::filesystem::path& path)
{
  std::stringstream text;
  text << std::ifstream(path).rdbuf();
  std::filesystem::remove(path);
  return text.str();
}

// Random feasible LP in equality form [A | I] x = b, with A entries of magnitudes 1e-4 .. 1e2:
// rows A x <= b with b = A x0 + 1 for a point x0 inside the bounds [0, 10] of the structurals.
lp_problem_t<int, double> random_badly_scaled_lp(int m, int k, unsigned seed)
{
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> exponent(-4.0, 2.0);
  std::uniform_int_distribution<int> per_column(2, 5);
  std::uniform_int_distribution<int> row(0, m - 1);
  const int n = k + m;
  std::vector<std::vector<std::pair<int, double>>> columns(k);
  for (auto& column : columns) {
    std::vector<char> used(m, 0);
    for (int t = per_column(gen); t > 0; --t) {
      const int r = row(gen);
      if (used[r]) { continue; }
      used[r] = 1;
      column.emplace_back(r, (unit(gen) < 0.3 ? -1.0 : 1.0) * std::pow(10.0, exponent(gen)));
    }
  }
  int nz = m;
  for (const auto& column : columns) {
    nz += static_cast<int>(column.size());
  }
  lp_problem_t<int, double> lp(nullptr, m, n, nz);
  lp.obj_scale    = 1.0;
  lp.obj_constant = 0.0;
  lp.rhs.assign(m, 1.0);
  int p             = 0;
  lp.A.col_start[0] = 0;
  for (int j = 0; j < k; ++j) {
    const double x0 = 10.0 * unit(gen);
    for (const auto& [r, v] : columns[j]) {
      lp.A.i[p]   = r;
      lp.A.x[p++] = v;
      lp.rhs[r] += v * x0;
    }
    lp.A.col_start[j + 1] = p;
    lp.lower[j]           = 0.0;
    lp.upper[j]           = 10.0;
    lp.objective[j]       = 2.0 * unit(gen) - 1.0;
  }
  for (int r = 0; r < m; ++r) {
    lp.A.i[p]                 = r;
    lp.A.x[p++]               = 1.0;
    lp.A.col_start[k + r + 1] = p;
    lp.lower[k + r]           = 0.0;
    lp.upper[k + r]           = k_inf;
    lp.objective[k + r]       = 0.0;
  }
  return lp;
}

struct phase2_run_t {
  lp_status_t status;
  double objective;
  std::string log;
};

phase2_run_t solve_with_dual_simplex(const lp_problem_t<int, double>& lp, double reject_tol)
{
  const auto log_path = std::filesystem::temp_directory_path() /
                        ("cuopt_phase2_duals_" + std::to_string(::getpid()) + ".log");
  simplex_solver_settings_t<int, double> settings;
  settings.dual_pivot_reject_tol   = reject_tol;
  settings.iteration_log_frequency = 1;
  settings.first_iteration_log     = 1000000;
  settings.log.log_to_console      = false;
  settings.log.set_log_file(log_path.string());
  lp_solution_t<int, double> solution(lp.num_rows, lp.num_cols);
  std::vector<variable_status_t> vstatus;
  std::vector<double> edge_norms;
  const auto status =
    solve_linear_program_advanced(lp, tic(), settings, solution, vstatus, edge_norms);
  settings.log.close_log_file();
  return {status, solution.objective, read_and_remove(log_path)};
}

}  // namespace

// The duals are recomputed from the fresh factors after a refactorization: stale y and z are
// replaced by y = B^{-T} c_B and z = c - A'y, a dual infeasible boxed variable moves to its
// other bound, and the cost of any other dual infeasible variable is shifted so that z_j = 0.
TEST(phase2_duals, refresh_after_refactor_replaces_drifted_duals)
{
  // Columns x0 in [0, 4], x1 >= 0, x2 free, x3 >= 0, slacks s0, s1 >= 0; rows A x = b.
  constexpr int m = 2;
  constexpr int n = 6;
  lp_problem_t<int, double> lp(nullptr, m, n, 8);
  lp.obj_scale    = 1.0;
  lp.obj_constant = 0.0;
  lp.rhs          = {4.0, 2.0};
  lp.objective    = {1.0, 1.0, 2.0, 1.0, 5.0, 3.0};
  lp.lower        = {0.0, 0.0, -k_inf, 0.0, 0.0, 0.0};
  lp.upper        = {4.0, k_inf, k_inf, k_inf, k_inf, k_inf};
  lp.A.col_start  = {0, 2, 3, 4, 6, 7, 8};
  lp.A.i          = {0, 1, 0, 1, 0, 1, 0, 1};
  lp.A.x          = {1.0, 1.0, 2.0, 1.0, 1.0, -1.0, 1.0, 1.0};

  simplex_solver_settings_t<int, double> settings;
  settings.log.log = false;
  // Basis {x3, s1}: B = [1 0; -1 1], so y = B^{-T} (1, 3) = (4, 3).
  std::vector<int> basic{3, 5};
  std::vector<int> nonbasic{0, 1, 2, 4};
  std::vector<variable_status_t> vstatus(n, variable_status_t::NONBASIC_LOWER);
  vstatus[2] = variable_status_t::NONBASIC_FREE;
  vstatus[3] = variable_status_t::BASIC;
  vstatus[5] = variable_status_t::BASIC;
  basis_update_mpf_t<int, double> ft(m, 100);
  int repaired = 0;
  ASSERT_EQ(
    ft.refactor_basis(lp.A, settings, lp.lower, lp.upper, 0.0, basic, nonbasic, vstatus, repaired),
    0);
  ASSERT_EQ(repaired, 0);

  // Drifted duals, as the incremental updates leave them on an ill-conditioned basis
  std::vector<double> y{100.0, -100.0};
  std::vector<double> z(n, 7.0);
  std::vector<double> cB(m, 0.0);
  std::vector<double> objective = lp.objective;
  double work                   = 0.0;
  const int flipped             = phase2::refresh_duals_after_refactor(
    lp, settings, ft, basic, nonbasic, vstatus, objective, cB, y, z, work);

  EXPECT_NEAR(y[0], 4.0, 1e-12);
  EXPECT_NEAR(y[1], 3.0, 1e-12);
  // x0: z = 1 - 7 = -6 at its lower bound, boxed: flipped to the upper bound
  EXPECT_EQ(flipped, 1);
  EXPECT_EQ(vstatus[0], variable_status_t::NONBASIC_UPPER);
  EXPECT_NEAR(z[0], -6.0, 1e-12);
  EXPECT_DOUBLE_EQ(objective[0], 1.0);
  // x1: z = 1 - 8 = -7 at its lower bound, no upper bound: cost shifted to 8, z = 0
  EXPECT_EQ(vstatus[1], variable_status_t::NONBASIC_LOWER);
  EXPECT_NEAR(objective[1], 8.0, 1e-12);
  EXPECT_DOUBLE_EQ(z[1], 0.0);
  // x2 free: z = 2 - 3 = -1, cost shifted to 3
  EXPECT_NEAR(objective[2], 3.0, 1e-12);
  EXPECT_DOUBLE_EQ(z[2], 0.0);
  // s0: z = 5 - 4 = 1 at its lower bound is dual feasible and stays as it is
  EXPECT_EQ(vstatus[4], variable_status_t::NONBASIC_LOWER);
  EXPECT_NEAR(z[4], 1.0, 1e-12);
  EXPECT_DOUBLE_EQ(objective[4], 5.0);
  // basic variables
  EXPECT_DOUBLE_EQ(z[3], 0.0);
  EXPECT_DOUBLE_EQ(z[5], 0.0);
}

// dual_pivot_reject_tol rejects leaving rows whose entering pivot is small relative to the pivot
// row, and the dual simplex still reaches the same optimum.
TEST(phase2_duals, small_pivot_rejection_keeps_the_optimum)
{
  const auto lp   = random_badly_scaled_lp(40, 80, 5);
  const auto base = solve_with_dual_simplex(lp, 0.0);
  const auto rej  = solve_with_dual_simplex(lp, 0.5);
  ASSERT_EQ(base.status, lp_status_t::OPTIMAL);
  ASSERT_EQ(rej.status, lp_status_t::OPTIMAL);
  EXPECT_NEAR(rej.objective, base.objective, 1e-7 * (1.0 + std::abs(base.objective)));
  EXPECT_EQ(base.log.find("leaving rows with small pivots"), std::string::npos) << base.log;
  EXPECT_NE(rej.log.find("leaving rows with small pivots"), std::string::npos) << rej.log;
}

}  // namespace cuopt::mathematical_optimization::simplex::test
