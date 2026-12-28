/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Host-only tests of the primal infeasibility certificate of the barrier.

#include <barrier/infeasibility_certificate.hpp>
#include <barrier/row_violation.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace cuopt::mathematical_optimization::barrier::test {

namespace {

constexpr double k_inf = std::numeric_limits<double>::infinity();

// Dense row-major m x n matrix to CSC.
csc_matrix_t<int, double> make_matrix(int m, int n, const std::vector<double>& dense)
{
  csc_matrix_t<int, double> A(m, n, m * n);
  int nz = 0;
  for (int j = 0; j < n; ++j) {
    A.col_start[j] = nz;
    for (int i = 0; i < m; ++i) {
      if (dense[i * n + j] != 0.0) {
        A.i[nz]   = i;
        A.x[nz++] = dense[i * n + j];
      }
    }
  }
  A.col_start[n] = nz;
  return A;
}

bool verified(const csc_matrix_t<int, double>& A,
              const std::vector<double>& b,
              const std::vector<double>& upper,
              const std::vector<int>& is_free,
              const std::vector<double>& x,
              const std::vector<double>& y)
{
  return check_primal_infeasibility_certificate<int, double>(A, b, upper, is_free, x, y, 1e-6)
    .valid;
}

bool verified_with_implied(const csc_matrix_t<int, double>& A,
                           const std::vector<double>& b,
                           const std::vector<double>& upper,
                           const std::vector<int>& is_free,
                           const std::vector<double>& x,
                           const std::vector<double>& y)
{
  const auto implied = implied_upper_bounds<int, double>(A, b, upper, is_free, 1e-6);
  return check_primal_infeasibility_certificate<int, double>(
           A, b, upper, is_free, x, y, 1e-6, infeasibility_certificate_box, implied)
    .valid;
}

}  // namespace

TEST(infeasibility_certificate, exact_ray_from_upper_bounds)
{
  // x1 + x2 = 5 with 0 <= x <= 1.
  const auto A = make_matrix(1, 2, {1, 1});
  EXPECT_TRUE(verified(A, {5}, {1, 1}, {0, 0}, {1, 1}, {1}));
  // The scale of the ray is irrelevant, its sign is not.
  EXPECT_TRUE(verified(A, {5}, {1, 1}, {0, 0}, {1, 1}, {1e14}));
  EXPECT_FALSE(verified(A, {5}, {1, 1}, {0, 0}, {1, 1}, {-1}));
  // The same row is feasible with larger bounds.
  EXPECT_FALSE(verified(A, {5}, {3, 3}, {0, 0}, {1, 1}, {1}));
  EXPECT_FALSE(verified(A, {5}, {k_inf, 1}, {0, 0}, {1, 1}, {1}));
}

TEST(infeasibility_certificate, nonnegativity)
{
  // x1 + x2 = -1 with x >= 0.
  const auto A = make_matrix(1, 2, {1, 1});
  EXPECT_TRUE(verified(A, {-1}, {k_inf, k_inf}, {0, 0}, {1, 1}, {-1}));
  // A free variable makes it feasible.
  EXPECT_FALSE(verified(A, {-1}, {k_inf, k_inf}, {1, 0}, {1, 1}, {-1}));
}

TEST(infeasibility_certificate, free_variable_must_cancel)
{
  // x1 = 1 and x1 = 2, x1 free: only y = (-1, 1) cancels the column.
  const auto A = make_matrix(2, 1, {1, 1});
  EXPECT_TRUE(verified(A, {1, 2}, {k_inf}, {1}, {0}, {-1, 1}));
  EXPECT_FALSE(verified(A, {1, 2}, {k_inf}, {1}, {0}, {-1, 1.1}));
}

TEST(infeasibility_certificate, inexact_ray_is_bounded_by_the_box)
{
  // Residual of the ray 1e-10 on an unbounded variable with x* = 0: at most
  // 1e-10 * 1e8 = 0.01 < 1 within the box. A residual 1e-7 excludes nothing.
  const auto A = make_matrix(2, 1, {1, 1});
  EXPECT_TRUE(verified(A, {1, 2}, {k_inf}, {0}, {0}, {-1, 1 + 1e-10}));
  EXPECT_FALSE(verified(A, {1, 2}, {k_inf}, {0}, {0}, {-1, 1 + 1e-7}));
  // The box follows the size of the iterate.
  EXPECT_FALSE(verified(A, {1, 2}, {k_inf}, {0}, {1e4}, {-1, 1 + 1e-10}));
}

TEST(infeasibility_certificate, violation_below_the_feasibility_tolerance)
{
  // x1 = 1 + d with x1 <= 1.
  const auto A = make_matrix(1, 1, {1});
  EXPECT_FALSE(verified(A, {1 + 1e-7}, {1}, {0}, {1}, {1}));
  EXPECT_TRUE(verified(A, {1 + 1e-3}, {1}, {0}, {1}, {1}));
}

TEST(infeasibility_certificate, rejects_useless_rays)
{
  const auto A     = make_matrix(1, 2, {1, 1});
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(verified(A, {5}, {1, 1}, {0, 0}, {1, 1}, {0}));
  EXPECT_FALSE(verified(A, {5}, {1, 1}, {0, 0}, {1, 1}, {nan}));
  EXPECT_FALSE(verified(A, {5}, {1, 1}, {0, 0}, {1, 1}, {k_inf}));
  EXPECT_FALSE(verified(A, {5}, {1, 1}, {0, 0}, {nan, 1}, {1}));
}

TEST(infeasibility_certificate, divergence_trigger)
{
  EXPECT_TRUE(dual_objective_diverges(1.0, 1e6));
  EXPECT_TRUE(dual_objective_diverges(-1e3, 1e6));
  EXPECT_FALSE(dual_objective_diverges(1e6, 1e6 + 1));
  EXPECT_FALSE(dual_objective_diverges(1e6, -1e9));
  EXPECT_FALSE(dual_objective_diverges(1.0, k_inf));
  EXPECT_FALSE(dual_objective_diverges(std::numeric_limits<double>::quiet_NaN(), 1e6));
}

TEST(infeasibility_certificate, implied_upper_bounds)
{
  // x1 + x2 = 2, x2 - x3 = 0, x3 <= 0.5, x4 free, x4 - x5 = 1
  const auto A = make_matrix(3, 5, {1, 1, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 0, 1, -1});
  const auto h =
    implied_upper_bounds<int, double>(A,
                                      std::vector<double>{2, 0, 1},
                                      std::vector<double>{k_inf, k_inf, 0.5, k_inf, k_inf},
                                      std::vector<int>{0, 0, 0, 1, 0},
                                      1e-6);
  EXPECT_NEAR(h[0], 2, 1e-5);
  EXPECT_NEAR(h[1], 0.5, 1e-5);   // through x3, in a second pass
  EXPECT_TRUE(std::isinf(h[2]));  // has its own bound
  EXPECT_TRUE(std::isinf(h[3]));  // free
  EXPECT_TRUE(std::isinf(h[4]));  // the row has a free column
  // Never below what the tolerance allows
  EXPECT_GE(h[0], 2 + 1e-6);
}

// The residual of an inexact ray on unbounded columns is bounded by the rows instead of the box
TEST(infeasibility_certificate, implied_bounds_tighten_the_box)
{
  // x1 + x2 = 1 and x1 + x2 = 2, x >= 0
  const auto A = make_matrix(2, 2, {1, 1, 1, 1});
  const std::vector<double> b{1, 2}, upper{k_inf, k_inf}, x{0.5, 0.5}, y{-1, 1 + 1e-6};
  EXPECT_FALSE(verified(A, b, upper, {0, 0}, x, y));
  EXPECT_TRUE(verified_with_implied(A, b, upper, {0, 0}, x, y));
  // A feasible right-hand side is never excluded
  EXPECT_FALSE(verified_with_implied(A, {1, 1}, upper, {0, 0}, x, y));
  EXPECT_FALSE(verified_with_implied(A, {1, 1 + 1e-7}, upper, {0, 0}, x, y));
}

// Random feasible LPs (b = A x0 with x0 within the bounds) and random rays: never verified
TEST(infeasibility_certificate, implied_bounds_never_exclude_a_feasible_lp)
{
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> value(-3, 3), unit(0, 1);
  int checked = 0;
  for (int trial = 0; trial < 300; ++trial) {
    const int m = 2 + trial % 5, n = 3 + trial % 7;
    std::vector<double> dense(m * n, 0.0), upper(n), x0(n), b(m, 0.0);
    std::vector<int> is_free(n, 0);
    for (auto& v : dense) {
      if (unit(rng) < 0.6) { v = std::round(value(rng) * 4) / 4; }
    }
    for (int j = 0; j < n; ++j) {
      const double r = unit(rng);
      is_free[j]     = r < 0.1;
      upper[j]       = r < 0.5 ? k_inf : 1 + 4 * unit(rng);
      x0[j] =
        is_free[j] ? value(rng) : (std::isinf(upper[j]) ? 5 * unit(rng) : upper[j] * unit(rng));
    }
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        b[i] += dense[i * n + j] * x0[j];
      }
    }
    const auto A = make_matrix(m, n, dense);
    for (int k = 0; k < 20; ++k) {
      std::vector<double> y(m);
      for (auto& v : y) {
        v = value(rng);
      }
      ASSERT_FALSE(verified_with_implied(A, b, upper, is_free, x0, y)) << trial << " " << k;
      ++checked;
    }
  }
  EXPECT_EQ(checked, 6000);
}

// x_k >= 100 x_{k-1} + 1 is feasible far away: a ray that leans on the box must not pass
TEST(infeasibility_certificate, box_independence)
{
  // x1 + x2 = 1 and x1 + x2 = 2: exact ray, the box plays no part
  const auto A = make_matrix(2, 2, {1, 1, 1, 1});
  auto c       = check_primal_infeasibility_certificate<int, double>(A,
                                                               std::vector<double>{1, 2},
                                                               std::vector<double>{k_inf, k_inf},
                                                               std::vector<int>{0, 0},
                                                               std::vector<double>{0.5, 0.5},
                                                               std::vector<double>{-1, 1},
                                                               1e-6);
  EXPECT_TRUE(holds_without_the_box(c));
  // Inexact ray, valid only through the box
  c = check_primal_infeasibility_certificate<int, double>(A,
                                                          std::vector<double>{1, 2},
                                                          std::vector<double>{k_inf, k_inf},
                                                          std::vector<int>{0, 0},
                                                          std::vector<double>{0, 0},
                                                          std::vector<double>{-1, 1 + 1e-10},
                                                          1e-6);
  EXPECT_TRUE(c.valid);
  EXPECT_GT(c.box_activity, 0);
  EXPECT_FALSE(holds_without_the_box(c));
  // The same ray with the bounds implied by the rows no longer needs the box
  const auto implied = implied_upper_bounds<int, double>(
    A, std::vector<double>{1, 2}, std::vector<double>{k_inf, k_inf}, std::vector<int>{0, 0}, 1e-6);
  c = check_primal_infeasibility_certificate<int, double>(A,
                                                          std::vector<double>{1, 2},
                                                          std::vector<double>{k_inf, k_inf},
                                                          std::vector<int>{0, 0},
                                                          std::vector<double>{0, 0},
                                                          std::vector<double>{-1, 1 + 1e-10},
                                                          1e-6,
                                                          infeasibility_certificate_box,
                                                          implied);
  EXPECT_TRUE(holds_without_the_box(c));
}

TEST(infeasibility_certificate, reports_the_largest_columns)
{
  const auto A = make_matrix(1, 3, {1, 2, 3});
  const auto c = check_primal_infeasibility_certificate<int, double>(A,
                                                                     std::vector<double>{100},
                                                                     std::vector<double>{1, 1, 1},
                                                                     std::vector<int>{0, 0, 0},
                                                                     std::vector<double>{1, 1, 1},
                                                                     std::vector<double>{1},
                                                                     1e-6);
  EXPECT_TRUE(c.valid);
  EXPECT_EQ(c.largest[0].first, 2);
  EXPECT_EQ(c.largest[1].first, 1);
  EXPECT_EQ(c.largest[2].first, 0);
  EXPECT_NEAR(c.largest[0].second, 3, 1e-12);
}

// B* is the box, as a multiple of 1 + |x|, at which the margin is used up
TEST(infeasibility_certificate, box_reach)
{
  infeasibility_certificate_t<double> c{
    .valid = true, .value = 1.0, .activity = 0.5, .threshold = 0.1, .box_activity = 0.2};
  // margin without the box 1 - 0.3 - 0.1 = 0.6, box share 0.2 at 1e8
  EXPECT_NEAR(box_reach(c), 3e8, 1);
  EXPECT_EQ(classify(c), infeasibility_evidence_t::box_dependent);
  c.box_activity = 0;
  c.activity     = 0.3;
  EXPECT_TRUE(std::isinf(box_reach(c)));
  EXPECT_EQ(classify(c), infeasibility_evidence_t::proven);
  c.valid = false;
  EXPECT_EQ(box_reach(c), 0);
  EXPECT_EQ(classify(c), infeasibility_evidence_t::none);
}

// Stops after `window` consecutive box-dependent checks without 10 % less primal residual
TEST(infeasibility_certificate, box_dependent_stall)
{
  using stall_t      = box_dependent_stall_t<double>;
  const auto box_dep = infeasibility_evidence_t::box_dependent;
  {
    stall_t stall;
    for (int k = 1; k < stall_t::window; ++k) {
      EXPECT_FALSE(stall.update(box_dep, 1e-3));
    }
    EXPECT_TRUE(stall.update(box_dep, 1e-3));
  }
  {  // a falling residual, as toward a remote solution, never stops it
    stall_t stall;
    double r = 1e-2;
    for (int k = 0; k < 100; ++k, r *= 0.98) {
      EXPECT_FALSE(stall.update(box_dep, r)) << k;
    }
  }
  {  // a check without the certificate, or one that did not run, starts the count again
    stall_t stall;
    for (int k = 0; k < 3 * stall_t::window; ++k) {
      if (k % stall_t::window == stall_t::window - 1) {
        if (k % 2) {
          stall.interrupt();
        } else {
          EXPECT_FALSE(stall.update(infeasibility_evidence_t::none, 1e-3));
        }
        continue;
      }
      EXPECT_FALSE(stall.update(box_dep, 1e-3)) << k;
    }
  }
  {  // a proven certificate is not the stall's business
    stall_t stall;
    for (int k = 0; k < 2 * stall_t::window; ++k) {
      EXPECT_FALSE(stall.update(infeasibility_evidence_t::proven, 1e-3));
    }
    EXPECT_EQ(stall.length(), 0);
  }
}

// Each row and bound relative to its own right-hand side, not to the norm of b
TEST(row_violation, each_row_on_its_own_scale)
{
  // x0 + x1 = 4e5, x0 - x1 = 1: a violation of 0.87 in the second row is 0.43 relative to it,
  // and 2e-6 relative to 1 + ||b||
  const auto A = make_matrix(2, 2, {1, 1, 1, -1});
  const std::vector<double> b{4e5, 1}, upper{k_inf, k_inf};
  const std::vector<double> x{2e5 + 0.5 + 0.435, 2e5 - 0.5 - 0.435};
  EXPECT_NEAR((max_relative_row_violation<int, double>(A, b, upper, {}, x)), 0.87 / 2, 1e-9);
  EXPECT_NEAR((largest_row_violation<int, double>(A, b, upper, {}, x).absolute), 0.87, 1e-9);
  const std::vector<double> exact{2e5 + 0.5, 2e5 - 0.5};
  EXPECT_LT((max_relative_row_violation<int, double>(A, b, upper, {}, exact)), 1e-15);
}

TEST(row_violation, bounds_and_free_columns)
{
  const auto A = make_matrix(1, 2, {1, 1});
  const std::vector<double> b{0}, upper{1, k_inf};
  // x0 above its upper bound by 1: (2 - 1) / (1 + 1); row 2 - 2 = 0
  EXPECT_NEAR(
    (max_relative_row_violation<int, double>(A, b, upper, {}, std::vector<double>{2, -2})),
    2.0,
    1e-12);  // x1 = -2 below 0 dominates
  const std::vector<int> free{0, 1};
  EXPECT_NEAR(
    (max_relative_row_violation<int, double>(A, b, upper, free, std::vector<double>{2, -2})),
    0.5,
    1e-12);
  EXPECT_TRUE(std::isinf(max_relative_row_violation<int, double>(
    A, b, upper, {}, std::vector<double>{std::nan(""), 0})));
}

}  // namespace cuopt::mathematical_optimization::barrier::test
