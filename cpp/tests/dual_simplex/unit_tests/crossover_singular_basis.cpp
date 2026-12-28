/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Crossover refactors of a singular basis: factorize_basis reports a singular B with -1 (not a
// rank). Every crossover refactor goes through basis_update_mpf_t::refactor_basis, which must
// repair the basis on -1 (slacks in for the deficient columns) and return 0, instead of passing
// the -1 up so that crossover gives up with NUMERICAL_ISSUES ("Crossover status: 4").

#include <dual_simplex/basis_solves.hpp>
#include <dual_simplex/basis_updates.hpp>
#include <dual_simplex/simplex_solver_settings.hpp>
#include <dual_simplex/solve.hpp>

#include <gtest/gtest.h>

#include <vector>

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

// 3 rows; structurals x0 = (1,1,0), x1 = (2,2,0) (parallel), x2 = (0,0,1); slacks s0..s2.
csc_matrix_t<int, double> parallel_columns_matrix()
{
  csc_matrix_t<int, double> A(3, 6, 8);
  A.col_start = {0, 2, 4, 5, 6, 7, 8};
  A.i         = {0, 1, 0, 1, 2, 0, 1, 2};
  A.x         = {1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0};
  A.nz_max    = 8;
  return A;
}

}  // namespace

TEST(crossover_singular_basis, factorize_reports_singular_as_minus_one)
{
  const auto A = parallel_columns_matrix();
  simplex_solver_settings_t<int, double> settings;
  std::vector<int> basic = {0, 1, 2};  // x0, x1 parallel: B singular
  csc_matrix_t<int, double> L(3, 3, 1), U(3, 3, 1);
  std::vector<int> p(3), pinv(3), q(3), deficient, slacks_needed;
  double work = 0.0;
  const int rank =
    factorize_basis(A, settings, basic, 0.0, L, U, p, pinv, q, deficient, slacks_needed, work);
  // -1, not the numerical rank: a caller that takes `rank < 0` as fatal never repairs
  EXPECT_EQ(rank, -1);
  EXPECT_EQ(deficient.size(), 1u);
  EXPECT_EQ(slacks_needed.size(), 1u);
}

class crossover_singular_basis_backend : public ::testing::TestWithParam<int> {};

TEST_P(crossover_singular_basis_backend, refactor_basis_repairs_the_basis)
{
  const auto A = parallel_columns_matrix();
  simplex_solver_settings_t<int, double> settings;
  settings.simplex_factor_backend = GetParam();
  const std::vector<double> lower(6, 0.0);
  const std::vector<double> upper(6, 10.0);
  std::vector<int> basic      = {0, 1, 2};
  std::vector<int> nonbasic   = {};
  std::vector<int> superbasic = {3, 4, 5};  // crossover keeps n - m columns in these two lists
  std::vector<variable_status_t> vstatus = {variable_status_t::BASIC,
                                            variable_status_t::BASIC,
                                            variable_status_t::BASIC,
                                            variable_status_t::SUPERBASIC,
                                            variable_status_t::SUPERBASIC,
                                            variable_status_t::SUPERBASIC};
  basis_update_mpf_t<int, double> ft(3, 100);
  int repaired     = 0;
  const int status = ft.refactor_basis(
    A, settings, lower, upper, 0.0, basic, nonbasic, vstatus, repaired, &superbasic);
  // a -1 here means no repair: stop before solving with a broken factor
  ASSERT_EQ(status, 0);
  ASSERT_EQ(repaired, 1);
  ASSERT_EQ(basic.size(), 3u);
  EXPECT_EQ(nonbasic.size() + superbasic.size(), 3u);
  int basic_slacks = 0;
  for (int j : basic) {
    basic_slacks += (j >= 3) ? 1 : 0;
    EXPECT_EQ(vstatus[j], variable_status_t::BASIC);
  }
  EXPECT_EQ(basic_slacks, 1);
  // the repaired basis solves: B x = B e_k gives e_k back for each basic position
  for (int k = 0; k < 3; ++k) {
    std::vector<double> rhs(3, 0.0);
    for (int p = A.col_start[basic[k]]; p < A.col_start[basic[k] + 1]; ++p) {
      rhs[A.i[p]] = A.x[p];
    }
    std::vector<double> x(3, 0.0);
    ft.b_solve(rhs, x);
    for (int r = 0; r < 3; ++r) {
      EXPECT_NEAR(x[r], r == k ? 1.0 : 0.0, 1e-12) << "basic position " << k;
    }
  }
}

// 0 native LU, 1 gtlu
INSTANTIATE_TEST_SUITE_P(factor_backends,
                         crossover_singular_basis_backend,
                         ::testing::Values(0, 1));

}  // namespace cuopt::mathematical_optimization::simplex::test
