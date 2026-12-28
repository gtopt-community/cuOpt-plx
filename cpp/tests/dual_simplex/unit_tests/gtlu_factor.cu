/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The gtlu basis factorisation (simplex_factor_backend = 1) against
// cuOpt's own LU: the solves and the Forrest-Tomlin updates of
// basis_update_mpf_t, and whole LP solves with each backend.

#include <utilities/common_utils.hpp>

#include <dual_simplex/basis_updates.hpp>
#include <dual_simplex/gtlu_basis_factor.hpp>
#include <dual_simplex/simplex_solver_settings.hpp>

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

// A sparse m x (k + m) matrix [S | I]: k random structural columns
// (2..4 entries) plus the slack identity, the layout of cuOpt's LP.
csc_matrix_t<int, double> random_lp_matrix(int m, int k, unsigned seed)
{
  std::mt19937 gen(seed);
  std::uniform_int_distribution<int> row(0, m - 1);
  std::uniform_int_distribution<int> cnt(2, 4);
  std::uniform_real_distribution<double> val(-4.0, 4.0);
  const int n = k + m;
  csc_matrix_t<int, double> A(m, n, 0);
  A.col_start.assign(n + 1, 0);
  A.i.clear();
  A.x.clear();
  for (int j = 0; j < k; ++j) {
    const int c = cnt(gen);
    std::vector<int> used;
    for (int t = 0; t < c; ++t) {
      int r = row(gen);
      bool dup = false;
      for (int u : used) { dup = dup || (u == r); }
      if (dup) { continue; }
      used.push_back(r);
      double v = val(gen);
      if (std::abs(v) < 0.5) { v += (v < 0 ? -1.0 : 1.0); }
      A.i.push_back(r);
      A.x.push_back(v);
    }
    A.col_start[j + 1] = static_cast<int>(A.i.size());
  }
  for (int r = 0; r < m; ++r) {
    A.i.push_back(r);
    A.x.push_back(1.0);
    A.col_start[k + r + 1] = static_cast<int>(A.i.size());
  }
  A.nz_max = static_cast<int>(A.i.size());
  return A;
}

struct backend_state_t {
  basis_update_mpf_t<int, double> ft;
  std::vector<int> basic;
  std::vector<int> nonbasic;
  std::vector<variable_status_t> vstatus;
  explicit backend_state_t(int m) : ft(m, 100) {}
};

void init_basis(const csc_matrix_t<int, double>& A, int k, backend_state_t& s)
{
  // the slack basis; the updates below bring structurals in
  const int m = A.m;
  const int n = A.n;
  s.vstatus.assign(n, variable_status_t::NONBASIC_LOWER);
  s.basic.clear();
  for (int r = 0; r < m; ++r) {
    s.basic.push_back(k + r);
    s.vstatus[k + r] = variable_status_t::BASIC;
  }
  s.nonbasic.clear();
  for (int j = 0; j < k; ++j) {
    s.nonbasic.push_back(j);
  }
}

// solution by variable: value[basic[k]] = x[k]
std::vector<double> by_variable(const std::vector<int>& basic, const std::vector<double>& x, int n)
{
  std::vector<double> v(n, 0.0);
  for (std::size_t k = 0; k < basic.size(); ++k) {
    v[basic[k]] = x[k];
  }
  return v;
}

double max_diff(const std::vector<double>& a, const std::vector<double>& b)
{
  double d = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    d = std::max(d, std::abs(a[i] - b[i]));
  }
  return d;
}

}  // namespace

TEST(gtlu_factor, solves_and_updates_match_native)
{
  if (!gtlu_factor_available()) { GTEST_SKIP() << "built without CUOPT_GTLU_FACTOR"; }
  const int m = 60;
  const int k = 90;
  const auto A = random_lp_matrix(m, k, 7);
  const int n  = A.n;
  std::vector<double> lower(n, 0.0);
  std::vector<double> upper(n, 10.0);

  simplex_solver_settings_t<int, double> native_settings;
  native_settings.simplex_factor_backend = 0;
  simplex_solver_settings_t<int, double> gtlu_settings;
  gtlu_settings.simplex_factor_backend = 1;

  backend_state_t nat(m);
  backend_state_t gtl(m);
  init_basis(A, k, nat);
  init_basis(A, k, gtl);

  int rep_n = 0;
  int rep_g = 0;
  ASSERT_EQ(nat.ft.refactor_basis(
              A, native_settings, lower, upper, 0.0, nat.basic, nat.nonbasic, nat.vstatus, rep_n),
            0);
  ASSERT_EQ(gtl.ft.refactor_basis(
              A, gtlu_settings, lower, upper, 0.0, gtl.basic, gtl.nonbasic, gtl.vstatus, rep_g),
            0);
  EXPECT_FALSE(nat.ft.gtlu_active());
  EXPECT_TRUE(gtl.ft.gtlu_active());

  std::mt19937 gen(3);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::vector<double> c(n);
  for (auto& v : c) {
    v = val(gen);
  }

  auto check_solves = [&](const char* when) {
    // FTRAN of a dense rhs, by variable
    std::vector<double> rhs(m);
    for (auto& v : rhs) {
      v = val(gen);
    }
    std::vector<double> xn(m), xg(m);
    nat.ft.b_solve(rhs, xn);
    gtl.ft.b_solve(rhs, xg);
    EXPECT_LT(max_diff(by_variable(nat.basic, xn, n), by_variable(gtl.basic, xg, n)), 1e-8)
      << when << " dense FTRAN";
    // FTRAN of a sparse column of A
    sparse_vector_t<int, double> a(A, 3), sxn(m, 0), sxg(m, 0);
    nat.ft.b_solve(a, sxn);
    gtl.ft.b_solve(a, sxg);
    std::vector<double> dxn, dxg;
    sxn.to_dense(dxn);
    sxg.to_dense(dxg);
    EXPECT_LT(max_diff(by_variable(nat.basic, dxn, n), by_variable(gtl.basic, dxg, n)), 1e-8)
      << when << " sparse FTRAN";
    // BTRAN of c_B (by position of each backend's basic list), y by row
    std::vector<double> cbn(m), cbg(m), yn(m), yg(m);
    for (int t = 0; t < m; ++t) {
      cbn[t] = c[nat.basic[t]];
      cbg[t] = c[gtl.basic[t]];
    }
    nat.ft.b_transpose_solve(cbn, yn);
    gtl.ft.b_transpose_solve(cbg, yg);
    EXPECT_LT(max_diff(yn, yg), 1e-8) << when << " dense BTRAN";
    sparse_vector_t<int, double> scbn(cbn), scbg(cbg), syn(m, 0), syg(m, 0);
    nat.ft.b_transpose_solve(scbn, syn);
    gtl.ft.b_transpose_solve(scbg, syg);
    std::vector<double> dyn, dyg;
    syn.to_dense(dyn);
    syg.to_dense(dyg);
    EXPECT_LT(max_diff(dyn, dyg), 1e-8) << when << " sparse BTRAN";
  };
  check_solves("after factor");

  // 30 basis changes: a nonbasic structural replaces the basic with the
  // largest |alpha| (stable pivots), updated in both backends
  int updates = 0;
  for (int it = 0; it < 40; ++it) {
    const int q = it;  // structural it, nonbasic so far
    sparse_vector_t<int, double> aq(A, q), wn(m, 0), wg(m, 0), utn(m, 0), utg(m, 0);
    nat.ft.b_solve(aq, wn, utn);
    gtl.ft.b_solve(aq, wg, utg);
    std::vector<double> dwn, dwg;
    wn.to_dense(dwn);
    wg.to_dense(dwg);
    // leaving variable: largest |alpha| among the native positions
    int pn       = 0;
    double best  = 0.0;
    for (int t = 0; t < m; ++t) {
      if (std::abs(dwn[t]) > best) {
        best = std::abs(dwn[t]);
        pn   = t;
      }
    }
    ASSERT_GT(best, 1e-6);
    const int leaving = nat.basic[pn];
    int pg            = -1;
    for (int t = 0; t < m; ++t) {
      if (gtl.basic[t] == leaving) { pg = t; }
    }
    ASSERT_GE(pg, 0);
    EXPECT_NEAR(dwn[pn], dwg[pg], 1e-8 * std::max(1.0, best));
    sparse_vector_t<int, double> en(m, 0), eg(m, 0);
    {
      // etilde of cuOpt's MPF update: U^T solve of e_p (native only)
      sparse_vector_t<int, double> ep(m, 1), yn2(m, 0);
      ep.i[0] = pn;
      ep.x[0] = 1.0;
      nat.ft.b_transpose_solve(ep, yn2, en);
    }
    if (it % 2 == 0) {
      // The leaving-row BTRAN of phase 2 (UTsol form): a solve
      // between the entering column and the update must not disturb the
      // saved spike; odd steps update without it. Both must keep the
      // solves equal to native.
      sparse_vector_t<int, double> ep(m, 1), yg2(m, 0);
      ep.i[0] = pg;
      ep.x[0] = 1.0;
      gtl.ft.b_transpose_solve(ep, yg2, eg);
      sparse_vector_t<int, double> yn3(m, 0), epn(m, 1);
      epn.i[0] = pn;
      epn.x[0] = 1.0;
      nat.ft.b_transpose_solve(epn, yn3);
      std::vector<double> dn(m, 0.0), dg(m, 0.0);
      yn3.to_dense(dn);
      yg2.to_dense(dg);
      for (int r = 0; r < m; ++r) {
        EXPECT_NEAR(dn[r], dg[r], 1e-8 * (1.0 + std::abs(dn[r]))) << "row " << r;
      }
    }
    const int rn = nat.ft.update(utn, en, pn);
    const int rg = gtl.ft.update(utg, eg, pg);
    nat.basic[pn] = q;
    gtl.basic[pg] = q;
    for (auto* s : {&nat, &gtl}) {
      s->vstatus[q]       = variable_status_t::BASIC;
      s->vstatus[leaving] = variable_status_t::NONBASIC_LOWER;
      for (auto& j : s->nonbasic) {
        if (j == q) { j = leaving; }
      }
    }
    if (rn != 0 || rg != 0) {
      ASSERT_EQ(nat.ft.refactor_basis(A,
                                      native_settings,
                                      lower,
                                      upper,
                                      0.0,
                                      nat.basic,
                                      nat.nonbasic,
                                      nat.vstatus,
                                      rep_n),
                0);
      ASSERT_EQ(gtl.ft.refactor_basis(
                  A, gtlu_settings, lower, upper, 0.0, gtl.basic, gtl.nonbasic, gtl.vstatus, rep_g),
                0);
    } else {
      ++updates;
    }
    check_solves("after update");
  }
  EXPECT_GT(updates, 10);
  EXPECT_TRUE(gtl.ft.gtlu_active());

  // a copy keeps its own gtlu factor
  basis_update_mpf_t<int, double> copy = gtl.ft;
  std::vector<double> rhs(m, 1.0), x1(m), x2(m);
  copy.b_solve(rhs, x1);
  gtl.ft.b_solve(rhs, x2);
  EXPECT_LT(max_diff(x1, x2), 1e-14);

  // cuOpt's L / U level methods are refused with gtlu factors
  std::vector<double> v(m, 1.0);
  EXPECT_THROW(gtl.ft.l_solve(v), std::logic_error);
  EXPECT_THROW((void)gtl.ft.row_permutation(), std::logic_error);
}

TEST(gtlu_factor, env_selects_backend)
{
  setenv("CUOPT_SIMPLEX_FACTOR_BACKEND", "native", 1);
  EXPECT_EQ(resolve_simplex_factor_backend(1), 0);
  setenv("CUOPT_SIMPLEX_FACTOR_BACKEND", "gtlu", 1);
  EXPECT_EQ(resolve_simplex_factor_backend(0), gtlu_factor_available() ? 1 : 0);
  unsetenv("CUOPT_SIMPLEX_FACTOR_BACKEND");
  EXPECT_EQ(resolve_simplex_factor_backend(0), 0);
  EXPECT_EQ(resolve_simplex_factor_backend(1), gtlu_factor_available() ? 1 : 0);
  setenv("CUOPT_GTLU_ROUNDOFF_DROP", "0", 1);
  EXPECT_EQ(resolve_gtlu_roundoff_drop(-1.0), 0.0);
  unsetenv("CUOPT_GTLU_ROUNDOFF_DROP");
  EXPECT_EQ(resolve_gtlu_roundoff_drop(-1.0), -1.0);
}

TEST(gtlu_factor, afiro_dual_simplex_both_backends)
{
  const raft::handle_t handle{};
  auto path = cuopt::test::get_rapids_dataset_root_dir() + "/linear_programming/afiro_original.mps";
  auto problem = cuopt::mathematical_optimization::io::read_mps<int, double>(path, true);
  double objective[2] = {0.0, 0.0};
  for (int backend = 0; backend < 2; ++backend) {
    pdlp_solver_settings_t<int, double> settings{};
    settings.method                 = method_t::DualSimplex;
    settings.presolver              = presolver_t::None;
    settings.simplex_factor_backend = backend;
    auto solution                   = solve_lp(&handle, problem, settings);
    ASSERT_EQ(static_cast<int>(solution.get_termination_status()),
              CUOPT_TERMINATION_STATUS_OPTIMAL)
      << "backend " << backend;
    objective[backend] = solution.get_additional_termination_information().primal_objective;
  }
  EXPECT_NEAR(objective[0], -464.7531, 1e-3);
  EXPECT_NEAR(objective[1], objective[0], 1e-7 * std::abs(objective[0]));
}

// A solve vector that is not of the basis dimension, or a sparse index outside it, is a caller
// bug: the adapter throws instead of returning the right-hand side unsolved or writing out of
// bounds, counts it, and a failed sparse load leaves the work vector clean for the next solve.
TEST(gtlu_factor, solve_vectors_of_the_wrong_size_are_refused)
{
  if (!gtlu_factor_available()) { GTEST_SKIP() << "built without CUOPT_GTLU_FACTOR"; }
  const int m  = 20;
  const int k  = 30;
  const auto A = random_lp_matrix(m, k, 11);
  gtlu_basis_factor_t g;
  g.setup(0.1, 1e-11, 100, -1.0);
  std::vector<int> basic(m);
  for (int r = 0; r < m; ++r) {
    basic[r] = k + r;
  }
  std::vector<int> deficient;
  std::vector<int> slacks_needed;
  ASSERT_EQ(
    g.factor(m, A.n, A.col_start.data(), A.i.data(), A.x.data(), basic, deficient, slacks_needed),
    0);

  std::vector<double> short_rhs(m - 1, 1.0);
  EXPECT_THROW(g.ftran_dense(short_rhs), std::logic_error);
  std::vector<double> long_rhs(m + 1, 1.0);
  EXPECT_THROW(g.btran_dense(long_rhs), std::logic_error);
  std::vector<int> out_index;
  std::vector<double> out_value;
  EXPECT_THROW(g.ftran_sparse({0, m}, {1.0, 1.0}, out_index, out_value, false), std::logic_error);
  EXPECT_THROW(g.btran_sparse({0, -1}, {1.0, 1.0}, out_index, out_value), std::logic_error);
  EXPECT_EQ(g.counters().size_mismatches, 4);

  // B is the slack identity: B x = 2 e_3 gives x = 2 e_3, with nothing left over from the
  // refused loads (which had put 1 at position 0 before reaching the bad index)
  g.ftran_sparse({3}, {2.0}, out_index, out_value, false);
  std::vector<double> x(m, 0.0);
  for (std::size_t p = 0; p < out_index.size(); ++p) {
    x[out_index[p]] += out_value[p];
  }
  for (int r = 0; r < m; ++r) {
    EXPECT_NEAR(x[r], r == 3 ? 2.0 : 0.0, 1e-14) << "row " << r;
  }
  std::vector<double> rhs(m, 0.0);
  rhs[5] = -1.0;
  g.btran_dense(rhs);
  for (int r = 0; r < m; ++r) {
    EXPECT_NEAR(rhs[r], r == 5 ? -1.0 : 0.0, 1e-14) << "row " << r;
  }
}

}  // namespace cuopt::mathematical_optimization::simplex::test
