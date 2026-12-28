/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Relative shift of the diagonal of the factorized A D A' (barrier/adat_shift.hpp): its values,
// its parameter, and its arithmetic on a small matrix with the structure that needs it.

#include <barrier/adat_shift.hpp>
#include <mip_heuristics/crossover_settings.hpp>

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/solver_settings.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::barrier::test {

namespace {

using vector_t = std::vector<double>;

// Balances of one storage over n hours: row t has the volume at the end of hour t (+1), the
// volume at the end of hour t - 1 (-1) and a local flow. The volumes are far from their bounds,
// so their D is huge; the flows have an ordinary D. A D A' is a chain Laplacian plus a small
// diagonal: all pivots but the last are large, the last one is about the sum of the flows' D.
struct storage_chain_t {
  int n;
  double volume_d;

  double d_volume(int t) const { return volume_d * (1.0 + 0.37 * ((t * 7) % 5)); }
  double d_flow(int t) const { return 1.0 + 0.25 * (t % 4); }

  // y = A D A' x through the product with A, D and A', as the refinement computes it
  vector_t multiply(const vector_t& x) const
  {
    vector_t y(n, 0.0);
    for (int t = 0; t < n; ++t) {
      y[t] += d_flow(t) * x[t];
      if (t + 1 < n) {
        const double w = d_volume(t) * (x[t] - x[t + 1]);
        y[t] += w;
        y[t + 1] -= w;
      }
    }
    return y;
  }

  double diagonal(int t) const
  {
    return d_flow(t) + (t + 1 < n ? d_volume(t) : 0.0) + (t > 0 ? d_volume(t - 1) : 0.0);
  }

  // Pivots of the L D L' factorization of the matrix with a shifted diagonal
  vector_t pivots(double shift) const
  {
    vector_t p(n);
    for (int t = 0; t < n; ++t) {
      p[t] = shifted_adat_diagonal(diagonal(t), shift, 0.0);
      if (t > 0) { p[t] -= d_volume(t - 1) / p[t - 1] * d_volume(t - 1); }
    }
    return p;
  }

  vector_t factor_solve(const vector_t& p, vector_t x) const
  {
    for (int t = 1; t < n; ++t) {
      x[t] += d_volume(t - 1) / p[t - 1] * x[t - 1];
    }
    for (int t = n - 1; t >= 0; --t) {
      x[t] /= p[t];
      if (t + 1 < n) { x[t] += d_volume(t) / p[t] * x[t + 1]; }
    }
    return x;
  }

  // Exact last pivot in the limit of a rigid chain: the flows add up
  double flow_sum() const
  {
    double s = 0;
    for (int t = 0; t < n; ++t) {
      s += d_flow(t);
    }
    return s;
  }
};

double dot(const vector_t& a, const vector_t& b)
{
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    s += a[i] * b[i];
  }
  return s;
}

}  // namespace

TEST(barrier_adat_shift, automatic_value_is_a_multiple_of_the_unit_roundoff)
{
  const double shift = resolve_adat_shift(adat_shift_automatic);
  EXPECT_EQ(shift, adat_shift_eps_units * std::numeric_limits<double>::epsilon());
  EXPECT_GT(shift, 1e-14);
  EXPECT_LT(shift, 1e-13);
  EXPECT_EQ(resolve_adat_shift(0.0), 0.0);
  EXPECT_EQ(resolve_adat_shift(1e-12), 1e-12);
}

TEST(barrier_adat_shift, only_a_shifted_numerical_error_is_solved_again)
{
  const double shift = automatic_adat_shift<double>();
  EXPECT_TRUE(retry_without_adat_shift(true, false, false, shift));
  EXPECT_FALSE(retry_without_adat_shift(false, false, false, shift));
  EXPECT_FALSE(retry_without_adat_shift(true, true, false, shift));
  EXPECT_FALSE(retry_without_adat_shift(true, false, true, shift));
  // the solve without the shift is the last one
  EXPECT_FALSE(retry_without_adat_shift(true, false, false, adat_shift_off));
}

TEST(barrier_adat_shift, a_stalled_solve_ends)
{
  using stall_t = shifted_stall_t<double>;
  stall_t stall;
  // slow progress, 2 % per iteration, never stops
  double worst = 1e6;
  for (int k = 0; k < 500; ++k, worst *= 0.98) {
    ASSERT_FALSE(stall.update(worst)) << k;
  }
  // residuals that only move around their best value do
  int iterations = 1;
  while (!stall.update(worst * (1.0 + 0.1 * (iterations % 3))) && iterations < 1000) {
    ++iterations;
  }
  EXPECT_GE(iterations, stall_t::window - 6);
  EXPECT_LE(iterations, stall_t::window + 1);
}

TEST(barrier_adat_shift, shift_is_relative_to_each_entry)
{
  EXPECT_EQ(shifted_adat_diagonal(3.0, 0.0, 0.0), 3.0);
  EXPECT_DOUBLE_EQ(shifted_adat_diagonal(1e18, 1e-12, 0.0), 1e18 + 1e6);
  // a small row next to it moves by its own magnitude
  EXPECT_DOUBLE_EQ(shifted_adat_diagonal(1.0, 1e-12, 0.0), 1.0 + 1e-12);
  // the shift of a retried direction adds to it
  EXPECT_DOUBLE_EQ(shifted_adat_diagonal(8.0, 0.25, 2.0), 12.0);
}

TEST(barrier_adat_shift, parameter_range_and_default)
{
  solver_settings_t<int, double> settings;
  EXPECT_EQ(settings.get_pdlp_settings().barrier_adat_diagonal_shift, adat_shift_automatic);
  EXPECT_EQ(settings.get_mip_settings().barrier_adat_diagonal_shift, adat_shift_automatic);
  for (const std::string value : {"-2", "0.5", "nan"}) {
    EXPECT_THROW(settings.set_parameter_from_string(CUOPT_BARRIER_ADAT_DIAGONAL_SHIFT, value),
                 std::invalid_argument)
      << value;
  }
  for (const std::string value : {"-1", "0", "1e-12", "0.01"}) {
    EXPECT_NO_THROW(settings.set_parameter_from_string(CUOPT_BARRIER_ADAT_DIAGONAL_SHIFT, value));
  }
  EXPECT_TRUE(is_valid_adat_shift(-1.0));
  EXPECT_TRUE(is_valid_adat_shift(0.0));
  EXPECT_FALSE(is_valid_adat_shift(-1e-14));
  EXPECT_FALSE(is_valid_adat_shift(0.1));
  EXPECT_FALSE(is_valid_adat_shift(std::numeric_limits<double>::quiet_NaN()));
}

TEST(barrier_adat_shift, parameter_reaches_the_lp_and_the_mip_root)
{
  solver_settings_t<int, double> settings;
  settings.set_parameter_from_string(CUOPT_BARRIER_ADAT_DIAGONAL_SHIFT, "1e-12");
  EXPECT_EQ(settings.get_pdlp_settings().barrier_adat_diagonal_shift, 1e-12);
  pdlp_solver_settings_t<int, double> root;
  mip::copy_barrier_tolerances(settings.get_mip_settings(), root);
  EXPECT_EQ(root.barrier_adat_diagonal_shift, 1e-12);
}

TEST(barrier_adat_shift, pivot_of_a_storage_chain_is_lost_without_the_shift)
{
  const storage_chain_t chain{168, 1e18};
  // Without the shift the last pivot is noise: nowhere near the sum of the flows
  const double lost = chain.pivots(0.0).back();
  EXPECT_GT(std::abs(lost - chain.flow_sum()), 0.5 * chain.flow_sum());
  // With it every pivot stays positive and above the rounding of its diagonal
  const double shift = automatic_adat_shift<double>();
  const auto pivots  = chain.pivots(shift);
  for (int t = 0; t < chain.n; ++t) {
    EXPECT_GT(pivots[t], 0.9 * shift * chain.diagonal(t)) << t;
  }
}

TEST(barrier_adat_shift, refinement_with_the_shifted_factor_solves_the_exact_system)
{
  const storage_chain_t chain{168, 1e18};
  const auto pivots = chain.pivots(automatic_adat_shift<double>());
  // right-hand side of a rigid solution: every balance has the same dual value
  const vector_t x_exact(chain.n, 1.0);
  const auto rhs = chain.multiply(x_exact);

  // the factor alone solves the shifted system, whose solution is far away
  const auto direct = chain.factor_solve(pivots, rhs);
  EXPECT_LT(direct[0], 0.5);

  // conjugate gradients on the exact product, preconditioned with the shifted factor
  vector_t x(chain.n, 0.0), r = rhs;
  auto z    = chain.factor_solve(pivots, r);
  auto p    = z;
  double rz = dot(r, z);
  for (int k = 0; k < 8; ++k) {
    const auto ap      = chain.multiply(p);
    const double alpha = rz / dot(p, ap);
    for (int t = 0; t < chain.n; ++t) {
      x[t] += alpha * p[t];
      r[t] -= alpha * ap[t];
    }
    z                 = chain.factor_solve(pivots, r);
    const double next = dot(r, z);
    if (!(next > 0)) { break; }
    for (int t = 0; t < chain.n; ++t) {
      p[t] = z[t] + next / rz * p[t];
    }
    rz = next;
  }
  for (int t = 0; t < chain.n; ++t) {
    EXPECT_NEAR(x[t], 1.0, 1e-6) << t;
  }
}

}  // namespace cuopt::mathematical_optimization::barrier::test
