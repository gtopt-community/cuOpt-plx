/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Host-only (CPU, no GPU / RMM pool required) tests of the pluggable basis
// LU (simplex_factor_backend) and crossover (crossover_backend) selectors,
// the HiGHS highs_xover_* dynamic loader and CSC marshalling, and the
// native crossover running on both LU backends.

#include <branch_and_bound/branch_and_bound.hpp>
#include <dual_simplex/crossover.hpp>
#include <dual_simplex/gtlu_basis_factor.hpp>
#include <dual_simplex/highs_crossover_backend.hpp>
#include <dual_simplex/primal.hpp>
#include <dual_simplex/simplex_solver_settings.hpp>
#include <math_optimization/tic_toc.hpp>
#include <mip_heuristics/crossover_settings.hpp>
#include <mip_heuristics/root_lp.hpp>

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/solver_settings.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#ifndef _WIN32
#include <dlfcn.h>
#endif

#ifndef CUOPT_MOCK_HIGHS_XOVER_PATH
#define CUOPT_MOCK_HIGHS_XOVER_PATH ""
#endif

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

constexpr double k_inf = std::numeric_limits<double>::infinity();

class env_guard_t {
 public:
  env_guard_t(const char* name, const char* value) : name_(name)
  {
    const char* old = std::getenv(name);
    if (old != nullptr) {
      old_     = old;
      had_old_ = true;
    }
    if (value != nullptr) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
  }
  ~env_guard_t()
  {
    if (had_old_) {
      setenv(name_.c_str(), old_.c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  std::string old_;
  bool had_old_ = false;
};

struct highs_reset_guard_t {
  highs_reset_guard_t() { reset_shared_highs_xover_loader_for_tests(); }
  ~highs_reset_guard_t() { reset_shared_highs_xover_loader_for_tests(); }
};

std::string mock_library_path() { return CUOPT_MOCK_HIGHS_XOVER_PATH; }

template <typename fn_t>
fn_t mock_symbol(const char* name)
{
#ifndef _WIN32
  static void* handle = [] {
    const std::string p = mock_library_path();
    return p.empty() ? nullptr : dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
  }();
  if (handle == nullptr) { return nullptr; }
  return reinterpret_cast<fn_t>(dlsym(handle, name));
#else
  return nullptr;
#endif
}

int mock_calls()
{
  auto fn = mock_symbol<int (*)()>("mock_highs_xover_call_count");
  return fn != nullptr ? fn() : -1;
}

int mock_last_sense()
{
  auto fn = mock_symbol<int (*)()>("mock_highs_xover_last_sense");
  return fn != nullptr ? fn() : 0;
}

// Builds cuOpt's ranged LP [A_user | -I] z = 0 with permuted rows and
// columns from a small user LP, plus a consistent approximate interior point.
//
// User LP (maximize 3*x0 + 2*x1 + x2 - 5*x3 + 10):
//   row 0 (eq):  x0 + x1 + x2      = 4
//   row 1 (ub):  x0      + 2*x2    <= 4
//   row 2 (lb):       x1 - x2      >= -2
//   bounds: x0 free, 0 <= x1 <= 4, 0 <= x2 < inf, x3 = 1 (fixed)
// Optimal vertex: x = (4, 0, 0, 1), objective 17 (degenerate: row 1 tight).
struct ranged_lp_t {
  lp_problem_t<int, double> lp{nullptr, 0, 0, 0};
  lp_solution_t<int, double> interior{0, 0};
  int col_perm[7] = {2, 5, 0, 6, 3, 1, 4};  // new position -> old column
  int row_perm[3] = {2, 0, 1};              // new position -> old row

  ranged_lp_t() : lp(nullptr, 3, 7, 9), interior(3, 7)
  {
    constexpr int m  = 3;
    constexpr int nu = 4;
    constexpr int n  = 7;
    // Old (unpermuted) [A_user | -I] in CSC
    std::vector<std::vector<std::pair<int, double>>> old_cols(n);
    old_cols[0] = {{0, 1.0}, {1, 1.0}};
    old_cols[1] = {{0, 1.0}, {2, 1.0}};
    old_cols[2] = {{0, 1.0}, {1, 2.0}};
    old_cols[3] = {};
    for (int i = 0; i < m; ++i) {
      old_cols[nu + i] = {{i, -1.0}};
    }
    // Slack bounds are the row bounds: s0 = x0+x1+x2 in [4, 4],
    // s1 = x0+2*x2 in [-inf, 4], s2 = x1-x2 in [-2, inf].
    const double old_lo[n]  = {-k_inf, 0.0, 0.0, 1.0, 4.0, -k_inf, -2.0};
    const double old_hi[n]  = {k_inf, 4.0, k_inf, 1.0, 4.0, 4.0, k_inf};
    const double user_c[nu] = {3.0, 2.0, 1.0, -5.0};
    const double old_x[n]   = {2.5, 1.0, 0.5, 1.0, 4.0, 3.5, 0.5};
    const double old_y[m]   = {0.1, -0.2, 0.05};

    lp.obj_scale    = -1.0;   // maximization
    lp.obj_constant = -10.0;  // convert_to_maximization_problem negates offset
    lp.rhs.assign(m, 0.0);
    lp.A.col_start[0] = 0;
    int nz            = 0;
    for (int j = 0; j < n; ++j) {
      const int oc    = col_perm[j];
      lp.lower[j]     = old_lo[oc];
      lp.upper[j]     = old_hi[oc];
      lp.objective[j] = oc < nu ? -user_c[oc] : 0.0;
      interior.x[j]   = old_x[oc];
      for (const auto& [orow, val] : old_cols[oc]) {
        int nr = 0;
        while (row_perm[nr] != orow) {
          ++nr;
        }
        lp.A.i[nz] = nr;
        lp.A.x[nz] = val;
        ++nz;
      }
      lp.A.col_start[j + 1] = nz;
    }
    for (int i = 0; i < m; ++i) {
      interior.y[i] = old_y[row_perm[i]];
    }
    interior.z = lp.objective;
    matrix_transpose_vector_multiply(lp.A, -1.0, interior.y, 1.0, interior.z);
  }
};

// Same LP as ranged_lp_t in convert_user_problem's standard equality form
// A z = rhs (barrier path): equality row without slack, <= row with +1 slack,
// >= row negated with +1 slack, plus a fixed [0,0] artificial column a0.
//   row 0:  x0 + x1 + x2 + a0 = 4
//   row 1:  x0 + 2*x2 + s1    = 4   (s1 >= 0)
//   row 2: -x1 + x2 + s2      = 2   (s2 >= 0, from x1 - x2 >= -2)
lp_problem_t<int, double> make_equality_form_lp()
{
  constexpr int m = 3;
  constexpr int n = 7;  // x0, x1, x2, x3, a0, s1, s2
  lp_problem_t<int, double> lp(nullptr, m, n, 9);
  lp.obj_scale    = -1.0;
  lp.obj_constant = -10.0;
  lp.rhs          = {4.0, 4.0, 2.0};
  lp.objective    = {-3.0, -2.0, -1.0, 5.0, 0.0, 0.0, 0.0};
  lp.lower        = {-k_inf, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
  lp.upper        = {k_inf, 4.0, k_inf, 1.0, 0.0, k_inf, k_inf};
  lp.A.col_start  = {0, 2, 4, 6, 6, 7, 8, 9};
  lp.A.i          = {0, 1, 0, 2, 0, 1, 0, 1, 2};
  lp.A.x          = {1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0};
  return lp;
}

int count_basic(const std::vector<variable_status_t>& vstatus)
{
  return static_cast<int>(std::count(vstatus.begin(), vstatus.end(), variable_status_t::BASIC));
}

// Balanced degenerate transportation LP in ranged form [A | -I]:
// supplies = demands (total supply == total demand), so the optimal basis is
// highly degenerate and exercises dual push / primal push / refactor.
lp_problem_t<int, double> make_degenerate_transportation(int supplies, int demands, unsigned seed)
{
  std::mt19937 gen(seed);
  std::uniform_int_distribution<int> amount(1, 30);
  std::uniform_real_distribution<double> cost_dist(0.0, 10.0);
  std::vector<double> supply(supplies), demand(demands, 0.0);
  double total = 0.0;
  for (auto& s : supply) {
    s = amount(gen);
    total += s;
  }
  double left = total;
  for (int j = 0; j < demands; ++j) {
    demand[j] = j + 1 < demands ? std::floor(total / demands) : left;
    left -= demand[j];
  }
  const int nu = supplies * demands;
  const int m  = supplies + demands;
  const int n  = nu + m;
  lp_problem_t<int, double> lp(nullptr, m, n, 2 * nu + m);
  lp.obj_scale    = 1.0;
  lp.obj_constant = 0.0;
  lp.rhs.assign(m, 0.0);
  lp.A.col_start[0] = 0;
  int nz            = 0;
  auto add          = [&](int row, double v) {
    lp.A.i[nz] = row;
    lp.A.x[nz] = v;
    ++nz;
  };
  for (int i = 0; i < supplies; ++i) {
    for (int j = 0; j < demands; ++j) {
      const int col     = i * demands + j;
      lp.objective[col] = std::round(cost_dist(gen) * 4.0) / 4.0;  // ties
      lp.lower[col]     = 0.0;
      lp.upper[col]     = k_inf;
      add(i, 1.0);
      add(supplies + j, 1.0);
      lp.A.col_start[col + 1] = nz;
    }
  }
  for (int i = 0; i < supplies; ++i) {
    lp.lower[nu + i]     = -k_inf;
    lp.upper[nu + i]     = supply[i];
    lp.objective[nu + i] = 0.0;
    add(i, -1.0);
    lp.A.col_start[nu + i + 1] = nz;
  }
  for (int j = 0; j < demands; ++j) {
    lp.lower[nu + supplies + j]     = demand[j];
    lp.upper[nu + supplies + j]     = k_inf;
    lp.objective[nu + supplies + j] = 0.0;
    add(supplies + j, -1.0);
    lp.A.col_start[nu + supplies + j + 1] = nz;
  }
  lp.A.nz_max = nz;
  lp.A.i.resize(nz);
  lp.A.x.resize(nz);
  return lp;
}

lp_solution_t<int, double> make_transportation_interior(const lp_problem_t<int, double>& lp,
                                                        int supplies,
                                                        int demands)
{
  lp_solution_t<int, double> sol(lp.num_rows, lp.num_cols);
  // Positive feasible flow proportional to supply * demand / total
  double total = 0.0;
  for (int i = 0; i < supplies; ++i) {
    total += lp.upper[lp.num_cols - lp.num_rows + i];
  }
  for (int i = 0; i < supplies; ++i) {
    const double s = lp.upper[lp.num_cols - lp.num_rows + i];
    for (int j = 0; j < demands; ++j) {
      const double d         = lp.lower[lp.num_cols - lp.num_rows + supplies + j];
      sol.x[i * demands + j] = s * d / total;
    }
  }
  for (int i = 0; i < lp.num_rows; ++i) {
    sol.x[lp.num_cols - lp.num_rows + i] = 0.0;
  }
  matrix_vector_multiply(lp.A, 1.0, sol.x, 0.0, sol.y);
  for (int i = 0; i < lp.num_rows; ++i) {
    sol.x[lp.num_cols - lp.num_rows + i] = -sol.y[i];
  }
  std::fill(sol.y.begin(), sol.y.end(), 0.0);
  sol.z = lp.objective;
  return sol;
}

// A/B of the crossover backends on saved PDLP points (CPU only). Each file
// is an "XOV1" instance (problem in ranged form + PDLP x, y, z), written by
// a cuOpt C API dumper; it is translated exactly as
// translate_to_crossover_problem does ([A | -I] z = 0, slack = A x projected
// on the row bounds, z_slack = y). Set CUOPT_XOVER_BENCH_FILES=a.xov:b.xov
// and CUOPT_XOVER_BENCH_HIGHS_LIBRARY=/path/libhighs.so; optional
// CUOPT_XOVER_BENCH_CONFIGS=native,gtlu,highs_none,highs_highs,highs_cuopt.
struct xov_instance_t {
  int n = 0, m = 0, nnz = 0, sense = 1;
  double offset = 0.0;
  std::vector<double> c, lb, ub, rl, ru, val, x, y, z;
  std::vector<int> cs, ri;
};

bool read_xov(const std::string& path, xov_instance_t& inst)
{
  FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) { return false; }
  bool ok   = true;
  auto read = [&](void* p, size_t sz, size_t k) {
    if (ok && std::fread(p, sz, k, f) != k) { ok = false; }
  };
  char magic[4];
  int32_t hdr[4];
  read(magic, 1, 4);
  read(hdr, 4, 4);
  if (!ok || std::string(magic, 4) != "XOV1") {
    std::fclose(f);
    return false;
  }
  inst.n     = hdr[0];
  inst.m     = hdr[1];
  inst.nnz   = hdr[2];
  inst.sense = hdr[3];
  read(&inst.offset, 8, 1);
  auto vd = [&](std::vector<double>& v, int k) {
    v.resize(k);
    read(v.data(), 8, k);
  };
  auto vi = [&](std::vector<int>& v, int k) {
    v.resize(k);
    read(v.data(), 4, k);
  };
  vd(inst.c, inst.n);
  vd(inst.lb, inst.n);
  vd(inst.ub, inst.n);
  vd(inst.rl, inst.m);
  vd(inst.ru, inst.m);
  vi(inst.cs, inst.n + 1);
  vi(inst.ri, inst.nnz);
  vd(inst.val, inst.nnz);
  vd(inst.x, inst.n);
  vd(inst.y, inst.m);
  vd(inst.z, inst.n);
  std::fclose(f);
  return ok;
}

void xov_to_crossover_problem(const xov_instance_t& inst,
                              lp_problem_t<int, double>& lp,
                              lp_solution_t<int, double>& sol)
{
  const int nu    = inst.n;
  const int m     = inst.m;
  const int n     = nu + m;
  lp              = lp_problem_t<int, double>(nullptr, m, n, inst.nnz + m);
  lp.obj_scale    = 1.0;
  lp.obj_constant = inst.offset;
  lp.rhs.assign(m, 0.0);
  int nz = 0;
  for (int j = 0; j < nu; ++j) {
    lp.A.col_start[j] = nz;
    for (int p = inst.cs[j]; p < inst.cs[j + 1]; ++p) {
      lp.A.i[nz] = inst.ri[p];
      lp.A.x[nz] = inst.val[p];
      ++nz;
    }
    lp.objective[j] = inst.c[j];
    lp.lower[j]     = inst.lb[j];
    lp.upper[j]     = inst.ub[j];
  }
  for (int i = 0; i < m; ++i) {
    lp.A.col_start[nu + i] = nz;
    lp.A.i[nz]             = i;
    lp.A.x[nz]             = -1.0;
    ++nz;
    lp.objective[nu + i] = 0.0;
    lp.lower[nu + i]     = inst.rl[i];
    lp.upper[nu + i]     = inst.ru[i];
  }
  lp.A.col_start[n] = nz;
  sol               = lp_solution_t<int, double>(m, n);
  std::vector<double> ax(m, 0.0);
  for (int j = 0; j < nu; ++j) {
    sol.x[j] = inst.x[j];
    sol.z[j] = inst.z[j];
    for (int p = inst.cs[j]; p < inst.cs[j + 1]; ++p) {
      ax[inst.ri[p]] += inst.val[p] * inst.x[j];
    }
  }
  for (int i = 0; i < m; ++i) {
    sol.x[nu + i] = std::min(std::max(ax[i], lp.lower[nu + i]), lp.upper[nu + i]);
    sol.y[i]      = inst.y[i];
    sol.z[nu + i] = inst.y[i];
  }
}

// KKT check of a basic solution against its vstatus: max primal violation
// (|A x - rhs|, bounds, nonbasic x off its bound) and max dual violation
// (|c - A^T y - z|, z of basic variables, sign of z of nonbasic ones).
std::pair<double, double> kkt_violations(const lp_problem_t<int, double>& lp,
                                         const lp_solution_t<int, double>& sol,
                                         const std::vector<variable_status_t>& vs)
{
  double pv       = 0.0;
  double dv       = 0.0;
  const bool dbg  = std::getenv("CUOPT_XOVER_BENCH_DEBUG") != nullptr;
  int worst_p     = -1;
  int worst_d     = -1;
  double worst_pv = 0.0;
  double worst_dv = 0.0;
  std::vector<double> r(lp.num_rows, 0.0);
  for (int j = 0; j < lp.num_cols; ++j) {
    if (dbg && pv > worst_pv) {
      worst_pv = pv;
      worst_p  = j - 1;
    }
    if (dbg && dv > worst_dv) {
      worst_dv = dv;
      worst_d  = j - 1;
    }
    double aty = 0.0;
    for (int p = lp.A.col_start[j]; p < lp.A.col_start[j + 1]; ++p) {
      r[lp.A.i[p]] += lp.A.x[p] * sol.x[j];
      aty += lp.A.x[p] * sol.y[lp.A.i[p]];
    }
    pv = std::max({pv, lp.lower[j] - sol.x[j], sol.x[j] - lp.upper[j]});
    dv = std::max(dv, std::abs(lp.objective[j] - aty - sol.z[j]));
    switch (vs[j]) {
      case variable_status_t::BASIC: dv = std::max(dv, std::abs(sol.z[j])); break;
      case variable_status_t::NONBASIC_LOWER:
        dv = std::max(dv, -sol.z[j]);
        pv = std::max(pv, std::abs(sol.x[j] - lp.lower[j]));
        break;
      case variable_status_t::NONBASIC_UPPER:
        dv = std::max(dv, sol.z[j]);
        pv = std::max(pv, std::abs(sol.x[j] - lp.upper[j]));
        break;
      case variable_status_t::NONBASIC_FREE: dv = std::max(dv, std::abs(sol.z[j])); break;
      default: break;
    }
  }
  for (int i = 0; i < lp.num_rows; ++i) {
    pv = std::max(pv, std::abs(r[i] - lp.rhs[i]));
  }
  if (dbg) {
    for (const int j : {worst_p, worst_d}) {
      if (j < 0) { continue; }
      int len = lp.A.col_start[j + 1] - lp.A.col_start[j];
      std::printf("KKT_DEBUG j=%d vstatus=%d x=%.10g lb=%.10g ub=%.10g z=%.6g c=%.6g len=%d\n",
                  j,
                  static_cast<int>(vs[j]),
                  sol.x[j],
                  lp.lower[j],
                  lp.upper[j],
                  sol.z[j],
                  lp.objective[j],
                  len);
    }
  }
  return {pv, dv};
}

std::vector<std::string> split_list(const std::string& s, char sep)
{
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, sep)) {
    if (!item.empty()) { out.push_back(item); }
  }
  return out;
}

}  // namespace

TEST(pluggable_backends, settings_accept_names_and_integers)
{
  solver_settings_t<int, double> settings;
  EXPECT_EQ(settings.get_parameter<int>(CUOPT_SIMPLEX_FACTOR_BACKEND), 0);
  EXPECT_EQ(settings.get_parameter<int>(CUOPT_CROSSOVER_BACKEND), 0);

  settings.set_parameter_from_string(CUOPT_SIMPLEX_FACTOR_BACKEND, "gtlu");
  EXPECT_EQ(settings.get_parameter<int>(CUOPT_SIMPLEX_FACTOR_BACKEND), 1);
  settings.set_parameter_from_string(CUOPT_SIMPLEX_FACTOR_BACKEND, "native");
  EXPECT_EQ(settings.get_parameter<int>(CUOPT_SIMPLEX_FACTOR_BACKEND), 0);
  settings.set_parameter_from_string(CUOPT_SIMPLEX_FACTOR_BACKEND, "1");
  EXPECT_EQ(settings.get_parameter<int>(CUOPT_SIMPLEX_FACTOR_BACKEND), 1);
  EXPECT_THROW(settings.set_parameter_from_string(CUOPT_SIMPLEX_FACTOR_BACKEND, "bogus"),
               std::invalid_argument);
  EXPECT_THROW(settings.set_parameter_from_string(CUOPT_SIMPLEX_FACTOR_BACKEND, "2"),
               std::invalid_argument);

  settings.set_parameter_from_string(CUOPT_CROSSOVER_BACKEND, "highs");
  EXPECT_EQ(settings.get_parameter<int>(CUOPT_CROSSOVER_BACKEND), 1);
  settings.set_parameter_from_string(CUOPT_CROSSOVER_BACKEND, "off");
  EXPECT_EQ(settings.get_parameter<int>(CUOPT_CROSSOVER_BACKEND), 2);
  settings.set_parameter_from_string(CUOPT_CROSSOVER_BACKEND, "native");
  EXPECT_EQ(settings.get_parameter<int>(CUOPT_CROSSOVER_BACKEND), 0);
  settings.set_parameter_from_string(CUOPT_CROSSOVER_BACKEND, "2");
  EXPECT_EQ(settings.get_parameter<int>(CUOPT_CROSSOVER_BACKEND), 2);
  EXPECT_THROW(settings.set_parameter_from_string(CUOPT_CROSSOVER_BACKEND, "bogus"),
               std::invalid_argument);
  EXPECT_THROW(settings.set_parameter_from_string(CUOPT_CROSSOVER_BACKEND, "3"),
               std::invalid_argument);

  EXPECT_EQ(settings.get_parameter<int>(CUOPT_CROSSOVER_HIGHS_CLEANUP), 1);
  settings.set_parameter_from_string(CUOPT_CROSSOVER_HIGHS_CLEANUP, "none");
  EXPECT_EQ(settings.get_parameter<int>(CUOPT_CROSSOVER_HIGHS_CLEANUP), 0);
  settings.set_parameter_from_string(CUOPT_CROSSOVER_HIGHS_CLEANUP, "cuopt");
  EXPECT_EQ(settings.get_parameter<int>(CUOPT_CROSSOVER_HIGHS_CLEANUP), 2);
  settings.set_parameter_from_string(CUOPT_CROSSOVER_HIGHS_CLEANUP, "highs");
  EXPECT_EQ(settings.get_parameter<int>(CUOPT_CROSSOVER_HIGHS_CLEANUP), 1);
  settings.set_parameter_from_string(CUOPT_CROSSOVER_HIGHS_CLEANUP, "0");
  EXPECT_EQ(settings.get_parameter<int>(CUOPT_CROSSOVER_HIGHS_CLEANUP), 0);
  EXPECT_THROW(settings.set_parameter_from_string(CUOPT_CROSSOVER_HIGHS_CLEANUP, "bogus"),
               std::invalid_argument);
  EXPECT_THROW(settings.set_parameter_from_string(CUOPT_CROSSOVER_HIGHS_CLEANUP, "3"),
               std::invalid_argument);

  const auto dir = std::filesystem::temp_directory_path() / "cuopt_pluggable_backends_test";
  std::filesystem::create_directories(dir);
  const auto prm = dir / "backends.prm";
  {
    std::ofstream out(prm);
    out << "simplex_factor_backend = gtlu\n"
        << "crossover_backend = highs\n"
        << "crossover_highs_cleanup = cuopt\n";
  }
  solver_settings_t<int, double> loaded;
  loaded.load_parameters_from_file(prm.string());
  EXPECT_EQ(loaded.get_parameter<int>(CUOPT_SIMPLEX_FACTOR_BACKEND), 1);
  EXPECT_EQ(loaded.get_parameter<int>(CUOPT_CROSSOVER_BACKEND), 1);
  EXPECT_EQ(loaded.get_parameter<int>(CUOPT_CROSSOVER_HIGHS_CLEANUP), 2);
  std::filesystem::remove_all(dir);
}

TEST(pluggable_backends, env_overrides_select_backends)
{
  {
    env_guard_t f("CUOPT_SIMPLEX_FACTOR_BACKEND", "native");
    EXPECT_EQ(resolve_simplex_factor_backend(1), 0);
    env_guard_t c("CUOPT_CROSSOVER_BACKEND", "off");
    EXPECT_EQ(resolve_crossover_backend(0), 2);
  }
  {
    env_guard_t c("CUOPT_CROSSOVER_BACKEND", "highs");
    EXPECT_EQ(resolve_crossover_backend(0), 1);
  }
  {
    env_guard_t c("CUOPT_CROSSOVER_BACKEND", "native");
    EXPECT_EQ(resolve_crossover_backend(2), 0);
  }
  {
    env_guard_t c("CUOPT_CROSSOVER_HIGHS_CLEANUP", "none");
    EXPECT_EQ(resolve_crossover_highs_cleanup(1), 0);
  }
  {
    env_guard_t c("CUOPT_CROSSOVER_HIGHS_CLEANUP", "cuopt");
    EXPECT_EQ(resolve_crossover_highs_cleanup(1), 2);
  }
  {
    env_guard_t c("CUOPT_CROSSOVER_HIGHS_CLEANUP", nullptr);
    EXPECT_EQ(resolve_crossover_highs_cleanup(0), 0);
    EXPECT_EQ(resolve_crossover_highs_cleanup(7), 1);
    EXPECT_STREQ(crossover_highs_cleanup_name(2), "cuopt");
  }
  if (gtlu_factor_available()) {
    env_guard_t f("CUOPT_SIMPLEX_FACTOR_BACKEND", "gtlu");
    EXPECT_EQ(resolve_simplex_factor_backend(0), 1);
  }
}

TEST(pluggable_backends, loader_reports_missing_symbols_and_abi_mismatch)
{
  highs_xover_loader_t missing;
  EXPECT_FALSE(missing.load("/nonexistent/path/libhighs_missing.so"));
  EXPECT_FALSE(missing.available());
  EXPECT_FALSE(missing.diagnostic().empty());

  highs_xover_loader_t no_symbols;
  void* libm = dlopen("libm.so.6", RTLD_NOW);
  ASSERT_NE(libm, nullptr);
  char libm_dir[4096] = {};
  ASSERT_EQ(dlinfo(libm, RTLD_DI_ORIGIN, libm_dir), 0);
  EXPECT_FALSE(no_symbols.load(std::string(libm_dir) + "/libm.so.6"));
  dlclose(libm);
  EXPECT_NE(no_symbols.diagnostic().find("not exported"), std::string::npos)
    << no_symbols.diagnostic();
  EXPECT_FALSE(no_symbols.available());

  const std::string mock = mock_library_path();
  if (mock.empty() || !std::filesystem::exists(mock)) { GTEST_SKIP() << "mock libhighs not built"; }
  {
    env_guard_t bad_abi("MOCK_HIGHS_XOVER_ABI_VERSION", "999");
    highs_xover_loader_t mismatch;
    EXPECT_FALSE(mismatch.load(mock));
    EXPECT_FALSE(mismatch.available());
    EXPECT_NE(mismatch.diagnostic().find("ABI version 999"), std::string::npos)
      << mismatch.diagnostic();
  }
  {
    env_guard_t good_abi("MOCK_HIGHS_XOVER_ABI_VERSION", "1");
    highs_xover_loader_t ok;
    ASSERT_TRUE(ok.load(mock)) << ok.diagnostic();
    EXPECT_TRUE(ok.available());
    EXPECT_EQ(ok.build_info(), "mock-highs-xover/1.0");
  }
}

// Only the configured file is loaded: not a bare name the dynamic linker would search for, not
// the symbols of a libhighs some other component loaded into the process, not an environment
// variable. The mock is all three here.
TEST(pluggable_backends, highs_library_is_not_searched_for)
{
  const std::string mock = mock_library_path();
  if (mock.empty()) { GTEST_SKIP() << "mock library not built"; }
  highs_reset_guard_t reset;
  env_guard_t env("CUOPT_HIGHS_XOVER_LIBRARY", mock.c_str());
  void* global = dlopen(mock.c_str(), RTLD_NOW | RTLD_GLOBAL);
  ASSERT_NE(global, nullptr);
  ASSERT_NE(dlsym(RTLD_DEFAULT, "highs_xover_compute"), nullptr);

  highs_xover_loader_t unset;
  const std::string built_in = default_highs_xover_library();
  if (built_in.empty()) {
    EXPECT_FALSE(unset.load());
    EXPECT_TRUE(unset.library_path().empty());
    EXPECT_NE(unset.diagnostic().find("crossover_highs_library"), std::string::npos);
    EXPECT_NE(unset.diagnostic().find("is not read any more"), std::string::npos);
    // The solve says so and uses the native crossover
    ranged_lp_t problem;
    simplex_solver_settings_t<int, double> settings;
    settings.crossover_backend = 1;
    lp_solution_t<int, double> sol(3, 7);
    std::vector<variable_status_t> vs(7);
    crossover_info_t info;
    EXPECT_EQ(crossover(problem.lp, settings, problem.interior, tic(), sol, vs, &info),
              crossover_status_t::OPTIMAL);
    EXPECT_EQ(info.backend, 0);
    EXPECT_EQ(info.fallback_reason, unset.diagnostic());
  } else {
    EXPECT_TRUE(unset.load()) << unset.diagnostic();
    EXPECT_NE(unset.build_info(), "mock-highs-xover/1.0");
  }

  // the name of a library that is already loaded: dlopen would find it
  highs_xover_loader_t by_name;
  EXPECT_FALSE(by_name.load(std::filesystem::path(mock).filename().string()));
  EXPECT_NE(by_name.diagnostic().find("absolute path"), std::string::npos) << by_name.diagnostic();

  highs_xover_loader_t by_path;
  ASSERT_TRUE(by_path.load(mock)) << by_path.diagnostic();
  EXPECT_EQ(by_path.library_path(), std::filesystem::canonical(mock).string());
  dlclose(global);
}

// Two solves with different libraries each get their own
TEST(pluggable_backends, highs_library_follows_the_setting)
{
  const std::string mock = mock_library_path();
  if (mock.empty()) { GTEST_SKIP() << "mock library not built"; }
  highs_reset_guard_t reset;
  EXPECT_FALSE(shared_highs_xover_loader("/nonexistent/libhighs.so").available());
  EXPECT_TRUE(shared_highs_xover_loader(mock).available());
  EXPECT_FALSE(shared_highs_xover_loader("/nonexistent/libhighs.so").available());
}

TEST(pluggable_backends, highs_mock_marshals_permuted_maximization_lp)
{
  const std::string mock = mock_library_path();
  if (mock.empty() || !std::filesystem::exists(mock)) { GTEST_SKIP() << "mock libhighs not built"; }
  highs_reset_guard_t reset;
  env_guard_t abi("MOCK_HIGHS_XOVER_ABI_VERSION", "1");
  env_guard_t fail("MOCK_HIGHS_XOVER_FAIL", "0");
  env_guard_t non_opt("MOCK_HIGHS_XOVER_NON_OPTIMAL", "0");

  ranged_lp_t problem;
  simplex_solver_settings_t<int, double> settings;
  settings.crossover_backend       = 1;
  settings.crossover_highs_library = mock_library_path();
  settings.primal_tol              = 1e-8;
  settings.dual_tol                = 1e-8;
  settings.log.log_to_console      = std::getenv("CUOPT_TEST_VERBOSE") != nullptr;

  const int calls_before = mock_calls();
  lp_solution_t<int, double> solution(3, 7);
  std::vector<variable_status_t> vstatus(7);
  const auto status = crossover(problem.lp, settings, problem.interior, tic(), solution, vstatus);

  ASSERT_EQ(status, crossover_status_t::OPTIMAL);
  EXPECT_EQ(mock_calls(), calls_before + 1);
  EXPECT_EQ(mock_last_sense(), -1);
  EXPECT_NEAR(solution.user_objective, 17.0, 1e-9);
  EXPECT_EQ(count_basic(vstatus), 3);
  EXPECT_LE(kkt_violations(problem.lp, solution, vstatus).first, 1e-8);

  // Unpermute and check the optimal primal values
  for (int j = 0; j < 7; ++j) {
    const int oc = problem.col_perm[j];
    if (oc == 0) { EXPECT_NEAR(solution.x[j], 4.0, 1e-8); }
    if (oc == 1 || oc == 2) { EXPECT_NEAR(solution.x[j], 0.0, 1e-8); }
    if (oc == 3) {
      EXPECT_NEAR(solution.x[j], 1.0, 1e-12);
      EXPECT_EQ(vstatus[j], variable_status_t::NONBASIC_FIXED);
    }
    if (oc == 4) {
      // Equality row 0 slack is fixed at 0
      EXPECT_EQ(vstatus[j], variable_status_t::NONBASIC_FIXED);
    }
  }
}

TEST(pluggable_backends, highs_mock_handles_standard_equality_form)
{
  const std::string mock = mock_library_path();
  if (mock.empty() || !std::filesystem::exists(mock)) { GTEST_SKIP() << "mock libhighs not built"; }
  highs_reset_guard_t reset;
  env_guard_t abi("MOCK_HIGHS_XOVER_ABI_VERSION", "1");
  env_guard_t fail("MOCK_HIGHS_XOVER_FAIL", "0");
  env_guard_t non_opt("MOCK_HIGHS_XOVER_NON_OPTIMAL", "0");

  const auto lp = make_equality_form_lp();
  lp_solution_t<int, double> interior(3, 7);
  interior.x = {2.5, 1.0, 0.5, 1.0, 0.0, 0.5, 2.5};
  interior.y = {-0.5, 0.1, 0.05};
  interior.z = lp.objective;
  matrix_transpose_vector_multiply(lp.A, -1.0, interior.y, 1.0, interior.z);

  simplex_solver_settings_t<int, double> settings;
  settings.crossover_backend       = 1;
  settings.crossover_highs_library = mock_library_path();
  settings.primal_tol              = 1e-8;
  settings.dual_tol                = 1e-8;
  lp_solution_t<int, double> sol(3, 7);
  std::vector<variable_status_t> vs(7);
  ASSERT_EQ(crossover(lp, settings, interior, tic(), sol, vs), crossover_status_t::OPTIMAL);
  EXPECT_NEAR(sol.user_objective, 17.0, 1e-8);
  EXPECT_NEAR(sol.x[0], 4.0, 1e-8);
  EXPECT_NEAR(sol.x[1], 0.0, 1e-8);
  EXPECT_NEAR(sol.x[2], 0.0, 1e-8);
  EXPECT_NEAR(sol.x[3], 1.0, 1e-12);
  EXPECT_NEAR(sol.x[4], 0.0, 1e-12);  // artificial stays 0
  EXPECT_NEAR(sol.x[5], 0.0, 1e-8);   // s1 = 4 - x0
  EXPECT_NEAR(sol.x[6], 2.0, 1e-8);   // s2 = 2 + x1 - x2
  EXPECT_EQ(vs[3], variable_status_t::NONBASIC_FIXED);
  EXPECT_EQ(vs[4], variable_status_t::NONBASIC_FIXED);
  // vstatus consistent with x: a nonbasic +1 slack sits on the bound its
  // status names (HiGHS row status LOWER means the slack is at its UPPER).
  EXPECT_LE(kkt_violations(lp, sol, vs).first, 1e-8);
  EXPECT_EQ(vs[5], variable_status_t::NONBASIC_LOWER);
  EXPECT_EQ(count_basic(vs), 3);
}

// With costs near 1e5 rounding alone leaves more than 1e-9 in c - A^T y - z. A dual tolerance of
// 1e-9 is for the signs of the reduced costs: it must not reject such a vertex, and it must still
// reject duals that are wrong by more than rounding.
TEST(pluggable_backends, small_dual_tolerance_accepts_rounding_and_rejects_wrong_duals)
{
  const std::string mock = mock_library_path();
  if (mock.empty() || !std::filesystem::exists(mock)) { GTEST_SKIP() << "mock libhighs not built"; }
  highs_reset_guard_t reset;
  env_guard_t abi("MOCK_HIGHS_XOVER_ABI_VERSION", "1");
  env_guard_t fail("MOCK_HIGHS_XOVER_FAIL", "0");
  env_guard_t non_opt("MOCK_HIGHS_XOVER_NON_OPTIMAL", "0");

  auto run = [&](double cost_scale, const char* dual_error, double dual_tol) {
    env_guard_t error("MOCK_HIGHS_XOVER_DUAL_ERROR", dual_error);
    auto lp = make_equality_form_lp();
    for (double& c : lp.objective) {
      c *= cost_scale;
    }
    lp_solution_t<int, double> interior(3, 7);
    interior.x = {2.5, 1.0, 0.5, 1.0, 0.0, 0.5, 2.5};
    interior.y = {0.0, 0.0, 0.0};
    interior.z = lp.objective;
    simplex_solver_settings_t<int, double> settings;
    settings.crossover_backend       = 1;
    settings.crossover_highs_library = mock;
    settings.dual_tol                = dual_tol;
    lp_solution_t<int, double> sol(3, 7);
    std::vector<variable_status_t> vs(7);
    return crossover(lp, settings, interior, tic(), sol, vs);
  };
  constexpr double large = 1e5;
  EXPECT_EQ(run(large, "0", 1e-9), crossover_status_t::OPTIMAL);
  EXPECT_EQ(run(large, "1e-8", 1e-9), crossover_status_t::OPTIMAL);  // about 200 eps of the terms
  EXPECT_NE(run(large, "5e-7", 1e-9), crossover_status_t::OPTIMAL);
  EXPECT_NE(run(large, "1", 1e-9), crossover_status_t::OPTIMAL);
  EXPECT_NE(run(1.0, "1e-8", 1e-9), crossover_status_t::OPTIMAL);  // not rounding with costs near 1
  // the default tolerance has no floor
  EXPECT_EQ(run(large, "4e-7", 1e-6), crossover_status_t::OPTIMAL);
  EXPECT_NE(run(large, "2e-6", 1e-6), crossover_status_t::OPTIMAL);
}

TEST(pluggable_backends, mip_settings_take_the_crossover_parameters)
{
  solver_settings_t<int, double> settings;
  settings.set_parameter_from_string(CUOPT_CROSSOVER_BACKEND, "highs");
  settings.set_parameter_from_string(CUOPT_CROSSOVER_HIGHS_CLEANUP, "cuopt");
  settings.set_parameter_from_string(CUOPT_CROSSOVER_CLEANUP, "0");
  settings.set_parameter_from_string(CUOPT_CROSSOVER_HIGHS_LIBRARY, "/opt/highs/libhighs.so.1");

  simplex_solver_settings_t<int, double> bb_settings;
  mip::copy_crossover_settings(settings.get_mip_settings(), bb_settings);
  EXPECT_EQ(bb_settings.crossover_backend, 1);
  EXPECT_EQ(bb_settings.crossover_highs_cleanup, 2);
  EXPECT_EQ(bb_settings.crossover_cleanup, 0);
  EXPECT_EQ(bb_settings.crossover_highs_library, "/opt/highs/libhighs.so.1");

  // The LP settings still get them, and the defaults agree
  EXPECT_EQ(settings.get_pdlp_settings().crossover_backend, 1);
  EXPECT_EQ(settings.get_pdlp_settings().crossover_highs_library, "/opt/highs/libhighs.so.1");
  const mip_solver_settings_t<int, double> mip_defaults;
  const pdlp_solver_settings_t<int, double> lp_defaults;
  EXPECT_EQ(mip_defaults.crossover_backend, lp_defaults.crossover_backend);
  EXPECT_EQ(mip_defaults.crossover_cleanup, lp_defaults.crossover_cleanup);
  EXPECT_EQ(mip_defaults.crossover_highs_cleanup, lp_defaults.crossover_highs_cleanup);
  EXPECT_TRUE(mip_defaults.crossover_highs_library.empty());
  EXPECT_TRUE(lp_defaults.crossover_highs_library.empty());
}

TEST(root_lp_result, says_method_status_time_and_residuals)
{
  mip::root_lp_result_t<int, double> result{.method         = method_t::Barrier,
                                            .status         = pdlp_termination_status_t::Optimal,
                                            .user_objective = 12.5,
                                            .iterations     = 73,
                                            .time           = 80.25,
                                            .l2_primal_residual = 1e-7,
                                            .l2_dual_residual   = 2e-6};
  EXPECT_EQ(result.to_string(),
            "Barrier Optimal in 80.25s, 73 iterations, objective +1.25000000e+01, "
            "L2 residuals: primal 1.0e-07 dual 2.0e-06");
  EXPECT_TRUE(result.converged());
  for (auto status : {pdlp_termination_status_t::TimeLimit,
                      pdlp_termination_status_t::ConcurrentLimit,
                      pdlp_termination_status_t::NumericalError,
                      pdlp_termination_status_t::PrimalInfeasible}) {
    result.status = status;
    EXPECT_FALSE(result.converged());
  }

  result.y = {1.0, -2.0};
  result.z = {3.0};
  result.negate_duals();
  EXPECT_EQ(result.y, (std::vector<double>{-1.0, 2.0}));
  EXPECT_EQ(result.z, (std::vector<double>{-3.0}));
}

TEST(root_lp_wait_limit, default_grows_with_the_model_and_user_values_hold)
{
  const mip_solver_settings_t<int, double> settings;
  const auto& hp = settings.heuristic_params;
  const auto cap = [&](double time_left, std::size_t nnz) {
    return mip::root_lp_wait_limit(hp.root_lp_max_time, hp.root_lp_time_ratio, time_left, nnz);
  };
  EXPECT_DOUBLE_EQ(cap(3600, 1'000), 15);
  EXPECT_DOUBLE_EQ(cap(3600, 3'000'000), 45);
  EXPECT_DOUBLE_EQ(cap(60, 3'000'000), 6);  // never more than the ratio of the time left

  EXPECT_DOUBLE_EQ(mip::root_lp_wait_limit(600.0, 0.5, 2700.0, 1'000), 600);
  EXPECT_DOUBLE_EQ(mip::root_lp_wait_limit(600.0, 0.1, 2700.0, 1'000), 270);
  EXPECT_DOUBLE_EQ(mip::root_lp_wait_limit(7.5, 0.5, 2700.0, 9'000'000), 7.5);
  EXPECT_DOUBLE_EQ(mip::root_lp_wait_limit(0.0, 0.5, 2700.0, 9'000'000), 0);
}

// The root barrier and the GPU heuristics never use the same GPU at the same time
TEST(root_barrier_gate, no_barrier_means_no_wait)
{
  mip::root_barrier_gate_t gate;
  EXPECT_TRUE(gate.wait_is_over(true));
  EXPECT_FALSE(gate.running());
}

TEST(root_barrier_gate, only_the_gpu_of_barrier_matters)
{
  EXPECT_TRUE(mip::root_barrier_shares_gpu(1, 0));
  EXPECT_TRUE(mip::root_barrier_shares_gpu(1, 3));
  EXPECT_FALSE(mip::root_barrier_shares_gpu(2, 0));
  EXPECT_TRUE(mip::root_barrier_shares_gpu(2, mip::second_gpu_of_a_solve));
}

// Optimal, a limit and a stop by another solver look the same from here: barrier returns. Until
// then the heuristics wait, needed or not.
TEST(root_barrier_gate, a_barrier_that_runs_is_always_waited_for)
{
  mip::root_barrier_gate_t gate;
  gate.queue();
  EXPECT_FALSE(gate.wait_is_over(true));
  {
    const mip::root_barrier_gate_t::turn_t turn(gate);
    ASSERT_TRUE(turn.granted());
    EXPECT_TRUE(gate.running());
    EXPECT_FALSE(gate.wait_is_over(true));
    EXPECT_FALSE(gate.wait_is_over(false));
  }
  EXPECT_FALSE(gate.running());
  EXPECT_TRUE(gate.wait_is_over(true));
  EXPECT_TRUE(gate.wait_is_over(false));
}

TEST(root_barrier_gate, an_exception_in_barrier_releases_the_heuristics)
{
  mip::root_barrier_gate_t gate;
  gate.queue();
  try {
    const mip::root_barrier_gate_t::turn_t turn(gate);
    throw std::runtime_error("barrier");
  } catch (const std::runtime_error&) {
  }
  EXPECT_TRUE(gate.wait_is_over(true));
}

TEST(root_barrier_gate, a_barrier_without_a_thread_is_withdrawn_when_nobody_needs_it)
{
  mip::root_barrier_gate_t gate;
  gate.queue();
  EXPECT_FALSE(gate.wait_is_over(true));
  EXPECT_TRUE(gate.wait_is_over(false));
  const mip::root_barrier_gate_t::turn_t late(gate);
  EXPECT_FALSE(late.granted());
  EXPECT_TRUE(gate.wait_is_over(true));

  gate.queue();  // the next solve starts afresh
  EXPECT_FALSE(gate.wait_is_over(true));
}

// Withdrawal and start at the same moment: one of them wins, never both
TEST(root_barrier_gate, start_and_withdrawal_exclude_each_other)
{
  int withdrawn = 0;
  for (int k = 0; k < 2000; ++k) {
    mip::root_barrier_gate_t gate;
    std::atomic<int> users{0};
    std::atomic<bool> overlap{false};
    std::atomic<bool> go{false};
    const auto use_gpu = [&]() {
      if (users.fetch_add(1) != 0) { overlap = true; }
      std::this_thread::yield();
      users.fetch_sub(1);
    };
    bool granted = false;
    gate.queue();
    std::thread barrier([&]() {
      while (!go) {}
      const mip::root_barrier_gate_t::turn_t turn(gate);
      granted = turn.granted();
      if (granted) { use_gpu(); }
    });
    go = true;
    while (!gate.wait_is_over(k % 2 == 0)) {
      std::this_thread::yield();
    }
    use_gpu();
    barrier.join();
    EXPECT_FALSE(overlap);
    if (k % 2 == 0) { EXPECT_TRUE(granted); }
    withdrawn += !granted;
  }
  RecordProperty("withdrawn", withdrawn);
}

TEST(root_lp_race, only_the_first_converged_solver_feeds_branch_and_bound)
{
  using mip::root_lp_action_t;
  mip::root_lp_race_t race(2);
  // PDLP runs into the time cap: branch and bound must wait for barrier, not get that point
  EXPECT_EQ(race.finish(false), root_lp_action_t::NONE);
  EXPECT_EQ(race.finish(true), root_lp_action_t::HAND_OVER);

  race.restart(2);
  EXPECT_EQ(race.finish(true), root_lp_action_t::HAND_OVER);
  EXPECT_EQ(race.finish(true), root_lp_action_t::NONE);

  race.restart(2);
  EXPECT_EQ(race.finish(true), root_lp_action_t::HAND_OVER);
  EXPECT_EQ(race.finish(false), root_lp_action_t::NONE);

  race.restart(2);
  EXPECT_EQ(race.finish(false), root_lp_action_t::NONE);
  EXPECT_EQ(race.finish(false), root_lp_action_t::GIVE_UP);

  race.restart(1);
  EXPECT_EQ(race.finish(false), root_lp_action_t::GIVE_UP);
}

// Branch and bound given the root LP solution of PDLP/barrier: the log names
// the crossover backend that ran on it.
TEST(pluggable_backends, branch_and_bound_logs_the_root_crossover)
{
  env_guard_t no_override("CUOPT_CROSSOVER_BACKEND", nullptr);
  const std::string mock = mock_library_path();
  const auto log         = std::filesystem::temp_directory_path() / "cuopt_root_crossover.log";

  // min -2 x0 - x1,  x0 + x1 <= 3,  x0 - x1 <= 1,  x in {0, 1, 2}^2: x = (2, 1)
  user_problem_t<int, double> problem(nullptr);
  problem.num_rows       = 2;
  problem.num_cols       = 2;
  problem.objective      = {-2.0, -1.0};
  problem.A              = csc_matrix_t<int, double>(2, 2, 4);
  problem.A.col_start    = {0, 2, 4};
  problem.A.i            = {0, 1, 0, 1};
  problem.A.x            = {1.0, 1.0, 1.0, -1.0};
  problem.rhs            = {3.0, 1.0};
  problem.row_sense      = {'L', 'L'};
  problem.lower          = {0.0, 0.0};
  problem.upper          = {2.0, 2.0};
  problem.num_range_rows = 0;
  problem.var_types      = {variable_type_t::INTEGER, variable_type_t::INTEGER};

  const auto root_line = [&](const char* backend, bool give_root_lp = true) {
    solver_settings_t<int, double> user_settings;
    user_settings.set_parameter_from_string(CUOPT_CROSSOVER_BACKEND, backend);
    user_settings.set_parameter_from_string(CUOPT_CROSSOVER_HIGHS_LIBRARY, mock);
    simplex_solver_settings_t<int, double> settings;
    mip::copy_crossover_settings(user_settings.get_mip_settings(), settings);
    settings.num_threads = 1;
    settings.time_limit  = 10;
    settings.log.set_log_file(log.string());

    mip::probing_implied_bound_t<int, double> empty_probing(problem.num_cols);
    mip::branch_and_bound_t<int, double> bb(problem, settings, tic(), empty_probing);
    bb.set_concurrent_lp_root_solve(true);
    if (give_root_lp) {
      bb.set_root_relaxation_solution(
        {2.0, 1.0}, {-1.5, -0.5}, {0.0, 0.0}, -5.0, -5.0, 1, method_t::PDLP);
    } else {
      bb.set_root_relaxation_unavailable();
    }
    mip_solution_t<int, double> solution(problem.num_cols);
    EXPECT_EQ(bb.solve(solution), mip::mip_status_t::OPTIMAL);
    EXPECT_NEAR(solution.objective, -5.0, 1e-9);
    settings.log.close_log_file();

    std::ifstream in(log);
    std::string line;
    while (std::getline(in, line)) {
      if (line.rfind("Root crossover: ", 0) == 0) { return line; }
    }
    return std::string{};
  };

  EXPECT_NE(root_line("native").find("backend=native"), std::string::npos);
  EXPECT_NE(root_line("native").find("start_dual_residual=0.0e+00"), std::string::npos);
  EXPECT_NE(root_line("off").find("backend=off"), std::string::npos);
  // Without a root LP solution the dual simplex must still solve the MIP
  EXPECT_NE(root_line("native", false).find("not run"), std::string::npos);
  if (!mock.empty() && std::filesystem::exists(mock)) {
    highs_reset_guard_t reset;
    EXPECT_NE(root_line("highs").find("backend=highs"), std::string::npos);
  }
  std::filesystem::remove(log);
}

// x0 + x1 >= 5 with x in {0, 1, 2}^2. An upper bound of the main solve belongs to a feasible point,
// which contradicts an infeasible root. That of a sub-MIP is the one of its parent.
TEST(branch_and_bound_root, infeasible_with_an_upper_bound)
{
  user_problem_t<int, double> problem(nullptr);
  problem.num_rows       = 1;
  problem.num_cols       = 2;
  problem.objective      = {1.0, 1.0};
  problem.A              = csc_matrix_t<int, double>(1, 2, 2);
  problem.A.col_start    = {0, 1, 2};
  problem.A.i            = {0, 0};
  problem.A.x            = {1.0, 1.0};
  problem.rhs            = {5.0};
  problem.row_sense      = {'G'};
  problem.lower          = {0.0, 0.0};
  problem.upper          = {2.0, 2.0};
  problem.num_range_rows = 0;
  problem.var_types      = {variable_type_t::INTEGER, variable_type_t::INTEGER};

  constexpr double inf = std::numeric_limits<double>::infinity();
  const auto status    = [&](int inside_submip, double upper_bound) {
    simplex_solver_settings_t<int, double> settings;
    settings.num_threads   = 1;
    settings.time_limit    = 10;
    settings.inside_submip = inside_submip;
    mip::probing_implied_bound_t<int, double> empty_probing(problem.num_cols);
    mip::branch_and_bound_t<int, double> bb(problem, settings, tic(), empty_probing);
    bb.set_initial_upper_bound(upper_bound);
    mip_solution_t<int, double> solution(problem.num_cols);
    return bb.solve(solution);
  };
  EXPECT_EQ(status(0, inf), mip::mip_status_t::INFEASIBLE);
  EXPECT_EQ(status(0, 10.0), mip::mip_status_t::NUMERICAL);
  EXPECT_EQ(status(1, inf), mip::mip_status_t::INFEASIBLE);
  EXPECT_EQ(status(1, 10.0), mip::mip_status_t::INFEASIBLE);
}

TEST(pluggable_backends, highs_failure_and_missing_library_fall_back_to_native)
{
  const std::string mock = mock_library_path();
  if (mock.empty() || !std::filesystem::exists(mock)) { GTEST_SKIP() << "mock libhighs not built"; }
  ranged_lp_t problem;
  simplex_solver_settings_t<int, double> native_settings;
  native_settings.crossover_backend = 0;
  lp_solution_t<int, double> ref_sol(3, 7);
  std::vector<variable_status_t> ref_vs(7);
  ASSERT_EQ(crossover(problem.lp, native_settings, problem.interior, tic(), ref_sol, ref_vs),
            crossover_status_t::OPTIMAL);

  {
    highs_reset_guard_t reset;
    env_guard_t fail("MOCK_HIGHS_XOVER_FAIL", "1");
    simplex_solver_settings_t<int, double> settings;
    settings.crossover_backend       = 1;
    settings.crossover_highs_library = mock_library_path();
    lp_solution_t<int, double> sol(3, 7);
    std::vector<variable_status_t> vs(7);
    crossover_info_t info;
    EXPECT_EQ(crossover(problem.lp, settings, problem.interior, tic(), sol, vs, &info),
              crossover_status_t::OPTIMAL);
    EXPECT_EQ(info.backend, 0);
    EXPECT_FALSE(info.fallback_reason.empty());
    EXPECT_NEAR(sol.user_objective, ref_sol.user_objective, 1e-9);
  }
  {
    highs_reset_guard_t reset;
    simplex_solver_settings_t<int, double> settings;
    settings.crossover_backend       = 1;
    settings.crossover_highs_library = "/nonexistent/libhighs.so";
    lp_solution_t<int, double> sol(3, 7);
    std::vector<variable_status_t> vs(7);
    EXPECT_EQ(crossover(problem.lp, settings, problem.interior, tic(), sol, vs),
              crossover_status_t::OPTIMAL);
    EXPECT_NEAR(sol.user_objective, ref_sol.user_objective, 1e-9);
  }
}

TEST(pluggable_backends, crossover_off_returns_interior_point_for_diagnostics)
{
  highs_reset_guard_t reset;
  ranged_lp_t problem;
  simplex_solver_settings_t<int, double> settings;
  settings.crossover_backend       = 2;
  settings.crossover_highs_library = mock_library_path();
  const int calls_before           = mock_calls();
  lp_solution_t<int, double> sol(3, 7);
  std::vector<variable_status_t> vs(7);
  const auto status = crossover(problem.lp, settings, problem.interior, tic(), sol, vs);
  EXPECT_NE(status, crossover_status_t::OPTIMAL);
  EXPECT_EQ(sol.x, problem.interior.x);
  EXPECT_EQ(mock_calls(), calls_before);
}

TEST(pluggable_backends, native_crossover_lu_backends_match_on_degenerate_lp)
{
  for (unsigned seed : {11u, 23u}) {
    auto lp             = make_degenerate_transportation(6, 7, seed);
    const auto interior = make_transportation_interior(lp, 6, 7);
    simplex_solver_settings_t<int, double> native_settings;
    native_settings.crossover_backend      = 0;
    native_settings.simplex_factor_backend = 0;
    native_settings.primal_tol             = 1e-7;
    native_settings.dual_tol               = 1e-7;

    lp_solution_t<int, double> ref_sol(lp.num_rows, lp.num_cols);
    std::vector<variable_status_t> ref_vs(lp.num_cols);
    ASSERT_EQ(crossover(lp, native_settings, interior, tic(), ref_sol, ref_vs),
              crossover_status_t::OPTIMAL)
      << "seed " << seed;

    simplex_solver_settings_t<int, double> gtlu_settings = native_settings;
    gtlu_settings.simplex_factor_backend                 = 1;
    lp_solution_t<int, double> gtlu_sol(lp.num_rows, lp.num_cols);
    std::vector<variable_status_t> gtlu_vs(lp.num_cols);
    const auto gtlu_status = crossover(lp, gtlu_settings, interior, tic(), gtlu_sol, gtlu_vs);
    if (!gtlu_factor_available()) {
      EXPECT_EQ(gtlu_status, crossover_status_t::OPTIMAL);
    } else {
      ASSERT_EQ(gtlu_status, crossover_status_t::OPTIMAL) << "seed " << seed;
      EXPECT_NEAR(gtlu_sol.user_objective, ref_sol.user_objective, 1e-7);
      EXPECT_LE(count_basic(gtlu_vs), lp.num_rows);
      EXPECT_EQ(count_basic(gtlu_vs), lp.num_rows);
    }
  }
}

int mock_v2_calls()
{
  auto fn = mock_symbol<int (*)()>("mock_highs_xover_v2_call_count");
  return fn != nullptr ? fn() : -1;
}

// A primal-feasible but non-optimal HiGHS vertex (mock: worst feasible
// basis, status 1) is returned as is with clean-up none, and turned optimal
// by the HiGHS clean-up (revision 2) or by cuOpt's primal simplex.
TEST(pluggable_backends, highs_cleanup_turns_non_optimal_vertex_optimal)
{
  const std::string mock = mock_library_path();
  if (mock.empty()) { GTEST_SKIP() << "mock library not built"; }
  highs_reset_guard_t reset;
  env_guard_t abi("MOCK_HIGHS_XOVER_ABI_VERSION", "1");
  env_guard_t fail("MOCK_HIGHS_XOVER_FAIL", "0");
  env_guard_t non_opt("MOCK_HIGHS_XOVER_NON_OPTIMAL", "2");
  env_guard_t cleanup_env("CUOPT_CROSSOVER_HIGHS_CLEANUP", nullptr);

  auto run = [&](int cleanup, double& obj, int& basic) {
    ranged_lp_t problem;
    simplex_solver_settings_t<int, double> settings;
    settings.crossover_backend       = 1;
    settings.crossover_highs_library = mock_library_path();
    settings.crossover_highs_cleanup = cleanup;
    settings.primal_tol              = 1e-8;
    settings.dual_tol                = 1e-8;
    settings.log.log_to_console      = std::getenv("CUOPT_TEST_VERBOSE") != nullptr;
    lp_solution_t<int, double> sol(3, 7);
    std::vector<variable_status_t> vs(7);
    const auto status = crossover(problem.lp, settings, problem.interior, tic(), sol, vs);
    obj               = sol.user_objective;
    basic             = count_basic(vs);
    return status;
  };

  {
    env_guard_t rev("MOCK_HIGHS_XOVER_REVISION", "2");
    reset_shared_highs_xover_loader_for_tests();
    double obj          = 0.0;
    int basic           = 0;
    const int v2_before = mock_v2_calls();
    EXPECT_EQ(run(0, obj, basic), crossover_status_t::PRIMAL_FEASIBLE);
    EXPECT_LT(obj, 17.0 - 1e-6);  // maximization: worse than the optimum
    EXPECT_EQ(basic, 3);
    EXPECT_EQ(mock_v2_calls(), v2_before + 1);

    EXPECT_EQ(run(1, obj, basic), crossover_status_t::OPTIMAL);
    EXPECT_NEAR(obj, 17.0, 1e-8);
    EXPECT_EQ(basic, 3);
    EXPECT_EQ(mock_v2_calls(), v2_before + 2);

    EXPECT_EQ(run(2, obj, basic), crossover_status_t::OPTIMAL);
    EXPECT_NEAR(obj, 17.0, 1e-8);
    EXPECT_EQ(basic, 3);
  }
  {
    // Revision-1 libhighs: the HiGHS clean-up is unavailable, cuOpt's
    // primal simplex cleans up instead and compute_v2 is never called.
    env_guard_t rev("MOCK_HIGHS_XOVER_REVISION", "1");
    reset_shared_highs_xover_loader_for_tests();
    double obj          = 0.0;
    int basic           = 0;
    const int v2_before = mock_v2_calls();
    EXPECT_EQ(run(1, obj, basic), crossover_status_t::OPTIMAL);
    EXPECT_NEAR(obj, 17.0, 1e-8);
    EXPECT_EQ(basic, 3);
    EXPECT_EQ(mock_v2_calls(), v2_before);
  }
}

TEST(pluggable_backends, highs_basis_status_keeps_basic_fixed_columns)
{
  // A basic column with equal bounds (degenerate slack of an equality row)
  // must stay basic, or cuOpt's basis has fewer than m basic variables.
  EXPECT_EQ(from_highs_basis_status(HIGHS_XOVER_BASIS_BASIC, 4.0, 4.0, 1e-10),
            variable_status_t::BASIC);
  EXPECT_EQ(from_highs_basis_status(HIGHS_XOVER_BASIS_LOWER, 4.0, 4.0, 1e-10),
            variable_status_t::NONBASIC_FIXED);
  EXPECT_EQ(from_highs_basis_status(HIGHS_XOVER_BASIS_UPPER, 4.0, 4.0, 1e-10),
            variable_status_t::NONBASIC_FIXED);
  EXPECT_EQ(from_highs_basis_status(HIGHS_XOVER_BASIS_BASIC, 0.0, 1.0, 1e-10),
            variable_status_t::BASIC);
  EXPECT_EQ(from_highs_basis_status(HIGHS_XOVER_BASIS_LOWER, 0.0, 1.0, 1e-10),
            variable_status_t::NONBASIC_LOWER);
  EXPECT_EQ(from_highs_basis_status(HIGHS_XOVER_BASIS_UPPER, 0.0, 1.0, 1e-10),
            variable_status_t::NONBASIC_UPPER);
  EXPECT_EQ(from_highs_basis_status(HIGHS_XOVER_BASIS_ZERO, -k_inf, k_inf, 1e-10),
            variable_status_t::NONBASIC_FREE);
}

TEST(pluggable_backends, loader_reads_abi_revision)
{
  const std::string mock = mock_library_path();
  if (mock.empty()) { GTEST_SKIP() << "mock library not built"; }
  env_guard_t abi("MOCK_HIGHS_XOVER_ABI_VERSION", "1");
  {
    env_guard_t rev("MOCK_HIGHS_XOVER_REVISION", "2");
    highs_xover_loader_t loader;
    ASSERT_TRUE(loader.load(mock)) << loader.diagnostic();
    EXPECT_EQ(loader.revision(), 2u);
    EXPECT_NE(loader.compute_v2(), nullptr);
  }
  {
    env_guard_t rev("MOCK_HIGHS_XOVER_REVISION", "1");
    highs_xover_loader_t loader;
    ASSERT_TRUE(loader.load(mock)) << loader.diagnostic();
    EXPECT_EQ(loader.revision(), 1u);
    EXPECT_EQ(loader.compute_v2(), nullptr);
    EXPECT_NE(loader.compute(), nullptr);
  }
}

int mock_v3_calls()
{
  auto fn = mock_symbol<int (*)()>("mock_highs_xover_v3_call_count");
  return fn != nullptr ? fn() : -1;
}

struct stop_run_t {
  crossover_status_t status;
  crossover_info_t info;
};

// crossover of ranged_lp_t with the highs backend (mock) under the given settings
stop_run_t run_ranged_highs(simplex_solver_settings_t<int, double> settings)
{
  ranged_lp_t problem;
  settings.crossover_backend       = 1;
  settings.crossover_highs_library = mock_library_path();
  settings.primal_tol              = 1e-8;
  settings.dual_tol                = 1e-8;
  lp_solution_t<int, double> sol(3, 7);
  std::vector<variable_status_t> vs(7);
  stop_run_t run;
  run.status = crossover(problem.lp, settings, problem.interior, tic(), sol, vs, &run.info);
  return run;
}

// A HiGHS crossover in progress stops when another solver of a concurrent solve finishes or the
// user interrupts, and the native crossover does not start over. The mock never ends by itself.
TEST(pluggable_backends, highs_crossover_stops_on_halt_and_interrupt)
{
  const std::string mock = mock_library_path();
  if (mock.empty()) { GTEST_SKIP() << "mock library not built"; }
  highs_reset_guard_t reset;
  env_guard_t rev("MOCK_HIGHS_XOVER_REVISION", "3");
  env_guard_t wait("MOCK_HIGHS_XOVER_WAIT", "1");

  for (const bool interrupt : {false, true}) {
    std::atomic<int> halt{0};
    int user_flag = 0;
    simplex_solver_settings_t<int, double> settings;
    settings.concurrent_halt = &halt;
    settings.user_interrupt  = &user_flag;
    const int calls          = mock_v3_calls();
    std::atomic<bool> stopped_in_highs{false};
    std::thread stopper([&] {
      // only once HiGHS runs, so that the check before the call cannot be what stops it
      const auto t0 = std::chrono::steady_clock::now();
      while (mock_v3_calls() == calls &&
             std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      stopped_in_highs = mock_v3_calls() == calls + 1;
      if (interrupt) {
        __atomic_store_n(&user_flag, 1, __ATOMIC_RELAXED);
      } else {
        halt = 1;
      }
    });
    const auto run = run_ranged_highs(settings);
    stopper.join();
    EXPECT_TRUE(stopped_in_highs) << "interrupt " << interrupt;
    EXPECT_EQ(run.status, crossover_status_t::CONCURRENT_LIMIT) << "interrupt " << interrupt;
    EXPECT_EQ(run.info.backend, 1) << run.info.fallback_reason;
    EXPECT_TRUE(run.info.fallback_reason.empty()) << run.info.fallback_reason;
  }
}

TEST(pluggable_backends, highs_crossover_time_limit_is_a_time_limit)
{
  const std::string mock = mock_library_path();
  if (mock.empty()) { GTEST_SKIP() << "mock library not built"; }
  highs_reset_guard_t reset;
  simplex_solver_settings_t<int, double> settings;
  settings.time_limit = 0.1;
  {
    // Revision 3 says so itself
    env_guard_t rev("MOCK_HIGHS_XOVER_REVISION", "3");
    env_guard_t wait("MOCK_HIGHS_XOVER_WAIT", "1");
    const auto run = run_ranged_highs(settings);
    EXPECT_EQ(run.status, crossover_status_t::TIME_LIMIT);
    EXPECT_EQ(run.info.backend, 1) << run.info.fallback_reason;
  }
  // Revision 2: a non-optimal vertex or a failure once the time is over
  env_guard_t rev("MOCK_HIGHS_XOVER_REVISION", "2");
  env_guard_t sleep("MOCK_HIGHS_XOVER_SLEEP_MS", "150");
  settings.crossover_highs_cleanup = 0;
  reset_shared_highs_xover_loader_for_tests();
  {
    env_guard_t non_opt("MOCK_HIGHS_XOVER_NON_OPTIMAL", "2");
    const auto run = run_ranged_highs(settings);
    EXPECT_EQ(run.status, crossover_status_t::TIME_LIMIT);
    EXPECT_EQ(run.info.backend, 1) << run.info.fallback_reason;
  }
  {
    env_guard_t fail("MOCK_HIGHS_XOVER_FAIL", "1");
    const auto run = run_ranged_highs(settings);
    EXPECT_EQ(run.status, crossover_status_t::TIME_LIMIT);
    EXPECT_EQ(run.info.backend, 1) << run.info.fallback_reason;
  }
  // The same vertex within the time limit is what it was: primal feasible
  settings.time_limit = 1e3;
  env_guard_t non_opt("MOCK_HIGHS_XOVER_NON_OPTIMAL", "2");
  const auto run = run_ranged_highs(settings);
  EXPECT_EQ(run.status, crossover_status_t::PRIMAL_FEASIBLE);
  // What a caller with the log off can say about a vertex that is not optimal
  EXPECT_NE(run.info.detail.find("primal_violation="), std::string::npos) << run.info.detail;
}

// Revision 3 is used when libhighs has it, revision 2 otherwise, with the same result
TEST(pluggable_backends, highs_crossover_picks_the_newest_entry_point)
{
  const std::string mock = mock_library_path();
  if (mock.empty()) { GTEST_SKIP() << "mock library not built"; }
  highs_reset_guard_t reset;
  for (const char* revision : {"2", "3"}) {
    env_guard_t rev("MOCK_HIGHS_XOVER_REVISION", revision);
    reset_shared_highs_xover_loader_for_tests();
    const bool v3  = std::string(revision) == "3";
    const int v2_n = mock_v2_calls();
    const int v3_n = mock_v3_calls();
    EXPECT_EQ(run_ranged_highs({}).status, crossover_status_t::OPTIMAL) << revision;
    EXPECT_EQ(mock_v2_calls(), v2_n + (v3 ? 0 : 1)) << revision;
    EXPECT_EQ(mock_v3_calls(), v3_n + (v3 ? 1 : 0)) << revision;
  }
}

int mock_last_num_col()
{
  auto fn = mock_symbol<int (*)()>("mock_highs_xover_last_num_col");
  return fn != nullptr ? fn() : -1;
}

// The LP of ranged_lp_t as convert_user_problem writes it: a slack per inequality row and a fixed
// [0, 0] artificial (coefficient sign) on every row.
//   row 0:  x0 + x1 + x2           +- a0 = 4
//   row 1:  x0      + 2*x2 + s1    +- a1 = 4
//   row 2:      -x1 + x2      + s2 +- a2 = 2
lp_problem_t<int, double> make_lp_with_artificial_per_row(double sign)
{
  constexpr int m = 3;
  constexpr int n = 9;  // x0, x1, x2, x3, s1, s2, a0, a1, a2
  lp_problem_t<int, double> lp(nullptr, m, n, 12);
  lp.obj_scale    = -1.0;
  lp.obj_constant = -10.0;
  lp.rhs          = {4.0, 4.0, 2.0};
  lp.objective    = {-3.0, -2.0, -1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  lp.lower        = {-k_inf, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  lp.upper        = {k_inf, 4.0, k_inf, 1.0, k_inf, k_inf, 0.0, 0.0, 0.0};
  lp.A.col_start  = {0, 2, 4, 7, 7, 8, 9, 10, 11, 12};
  lp.A.i          = {0, 1, 0, 2, 0, 1, 2, 1, 2, 0, 1, 2};
  lp.A.x          = {1.0, 1.0, 1.0, -1.0, 1.0, 2.0, 1.0, 1.0, 1.0, sign, sign, sign};
  return lp;
}

// HiGHS gets the structural columns only: the artificials of the inequality rows are not sent, and
// come back nonbasic at 0 with their reduced cost and with a basis of m columns.
TEST(pluggable_backends, highs_crossover_does_not_send_fixed_artificials)
{
  const std::string mock = mock_library_path();
  if (mock.empty()) { GTEST_SKIP() << "mock library not built"; }
  highs_reset_guard_t reset;
  for (const double sign : {1.0, -1.0}) {
    const auto lp = make_lp_with_artificial_per_row(sign);
    lp_solution_t<int, double> interior(3, 9);
    interior.x = {2.5, 1.0, 0.5, 1.0, 0.5, 2.5, 0.0, 0.0, 0.0};
    interior.y = {-0.5, 0.1, 0.05};
    interior.z = lp.objective;
    matrix_transpose_vector_multiply(lp.A, -1.0, interior.y, 1.0, interior.z);

    simplex_solver_settings_t<int, double> settings;
    settings.crossover_backend       = 1;
    settings.crossover_highs_library = mock_library_path();
    settings.primal_tol              = 1e-8;
    settings.dual_tol                = 1e-8;
    lp_solution_t<int, double> sol(3, 9);
    std::vector<variable_status_t> vs(9);
    ASSERT_EQ(crossover(lp, settings, interior, tic(), sol, vs), crossover_status_t::OPTIMAL);
    EXPECT_EQ(mock_last_num_col(), 4) << "sign " << sign;
    EXPECT_NEAR(sol.user_objective, 17.0, 1e-8);
    EXPECT_EQ(count_basic(vs), 3);
    const auto [primal, dual] = kkt_violations(lp, sol, vs);
    EXPECT_LE(primal, 1e-8) << "sign " << sign;
    EXPECT_LE(dual, 1e-8) << "sign " << sign;
    for (int j = 6; j < 9; ++j) {
      EXPECT_EQ(vs[j], variable_status_t::NONBASIC_FIXED) << j;
      EXPECT_EQ(sol.x[j], 0.0) << j;
      EXPECT_NEAR(sol.z[j], -sign * sol.y[j - 6], 1e-12) << j;
    }
  }
}

// The same backend tests on a real libhighs: CUOPT_TEST_REAL_HIGHS_LIBRARY=<path>, else the path of
// the build (CMake CUOPT_TEST_HIGHS_LIBRARY). The mock enumerates the bases of tiny LPs; it says
// nothing of what HiGHS does with cuOpt's LPs, or whether HiGHS honours a stop.
std::string real_highs_library()
{
  if (const char* env = std::getenv("CUOPT_TEST_REAL_HIGHS_LIBRARY");
      env != nullptr && env[0] != '\0') {
    return env;
  }
  return CUOPT_TEST_HIGHS_LIBRARY;
}

class real_highs : public ::testing::Test {
 protected:
  void SetUp() override
  {
    library_ = real_highs_library();
    if (library_.empty()) {
      GTEST_SKIP() << "no real libhighs: configure with -DCUOPT_TEST_HIGHS_LIBRARY=<path> or set "
                      "CUOPT_TEST_REAL_HIGHS_LIBRARY";
    }
    ASSERT_TRUE(loader_.load(library_)) << loader_.diagnostic();
    ASSERT_NE(loader_.build_info(), "mock-highs-xover/1.0");
    RecordProperty("highs", loader_.build_info() + " " + loader_.library_path());
    settings_.crossover_backend       = 1;
    settings_.crossover_highs_library = library_;
    settings_.primal_tol              = 1e-7;
    settings_.dual_tol                = 1e-7;
  }

  // crossover by HiGHS itself, not by the native fallback, to an optimal vertex with m basic
  // columns that satisfies the KKT conditions of cuOpt's LP
  void expect_highs_optimal(const lp_problem_t<int, double>& lp,
                            const lp_solution_t<int, double>& interior,
                            double& objective)
  {
    lp_solution_t<int, double> sol(lp.num_rows, lp.num_cols);
    std::vector<variable_status_t> vs(lp.num_cols);
    crossover_info_t info;
    ASSERT_EQ(crossover(lp, settings_, interior, tic(), sol, vs, &info),
              crossover_status_t::OPTIMAL);
    EXPECT_EQ(info.backend, 1) << info.fallback_reason;
    EXPECT_EQ(count_basic(vs), lp.num_rows);
    const auto [primal, dual] = kkt_violations(lp, sol, vs);
    EXPECT_LE(primal, 1e-6);
    EXPECT_LE(dual, 1e-6);
    objective = sol.user_objective;
  }

  std::string library_;
  highs_xover_loader_t loader_;
  simplex_solver_settings_t<int, double> settings_;
};

TEST_F(real_highs, ranged_maximization_with_free_and_fixed_columns)
{
  ranged_lp_t problem;
  double objective = 0;
  expect_highs_optimal(problem.lp, problem.interior, objective);
  EXPECT_NEAR(objective, 17.0, 1e-7);
}

TEST_F(real_highs, equality_form_with_an_artificial_per_row)
{
  for (const double sign : {1.0, -1.0}) {
    const auto lp = make_lp_with_artificial_per_row(sign);
    lp_solution_t<int, double> interior(3, 9);
    interior.x = {2.5, 1.0, 0.5, 1.0, 0.5, 2.5, 0.0, 0.0, 0.0};
    interior.y = {-0.5, 0.1, 0.05};
    interior.z = lp.objective;
    matrix_transpose_vector_multiply(lp.A, -1.0, interior.y, 1.0, interior.z);
    double objective = 0;
    expect_highs_optimal(lp, interior, objective);
    EXPECT_NEAR(objective, 17.0, 1e-7) << "sign " << sign;
  }
}

TEST_F(real_highs, degenerate_lps_match_the_native_crossover)
{
  for (const auto& [supplies, demands, seed] :
       {std::tuple{6, 7, 11u}, std::tuple{6, 7, 23u}, std::tuple{20, 30, 5u}}) {
    const auto lp            = make_degenerate_transportation(supplies, demands, seed);
    const auto interior      = make_transportation_interior(lp, supplies, demands);
    auto native              = settings_;
    native.crossover_backend = 0;
    lp_solution_t<int, double> ref(lp.num_rows, lp.num_cols);
    std::vector<variable_status_t> vs(lp.num_cols);
    ASSERT_EQ(crossover(lp, native, interior, tic(), ref, vs), crossover_status_t::OPTIMAL);
    double objective = 0;
    expect_highs_optimal(lp, interior, objective);
    EXPECT_NEAR(objective, ref.user_objective, 1e-6 * (1 + std::abs(ref.user_objective)))
      << "seed " << seed;
  }
}

// HiGHS warns about matrix entries below its small_matrix_value (1e-9); before revision 3 the C
// ABI took the warning for a rejection of the LP
TEST_F(real_highs, tiny_matrix_entries)
{
  auto lp   = make_lp_with_artificial_per_row(1.0);
  lp.A.x[1] = 1e-10;  // x0 in row 1
  lp_solution_t<int, double> interior(3, 9);
  interior.x = {2.5, 1.0, 0.5, 1.0, 3.0, 2.5, 0.0, 0.0, 0.0};
  interior.y = {-0.5, 0.1, 0.05};
  interior.z = lp.objective;
  matrix_transpose_vector_multiply(lp.A, -1.0, interior.y, 1.0, interior.z);
  lp_solution_t<int, double> sol(3, 9);
  std::vector<variable_status_t> vs(9);
  crossover_info_t info;
  // whichever backend answers, the vertex is optimal for the LP with the entry
  ASSERT_EQ(crossover(lp, settings_, interior, tic(), sol, vs, &info), crossover_status_t::OPTIMAL);
  EXPECT_NEAR(sol.user_objective, 17.0, 1e-7);
  if (loader_.compute_v3() != nullptr) {
    EXPECT_EQ(info.backend, 1) << info.fallback_reason;
  } else {
    EXPECT_NE(info.fallback_reason.find("rejected the LP"), std::string::npos)
      << info.fallback_reason;
  }
}

struct stop_after_t {
  int polls = 0;
  int limit = 0;
  static int32_t poll(void* self)
  {
    auto* s = static_cast<stop_after_t*>(self);
    return ++s->polls >= s->limit ? 1 : 0;
  }
};

// HiGHS polls the callback while it works, stops when told to, and cuOpt reads no solution
TEST_F(real_highs, stops_in_the_middle)
{
  if (loader_.compute_v3() == nullptr) {
    GTEST_SKIP() << loader_.library_path() << " has no highs_xover_compute_v3";
  }
  const auto lp       = make_degenerate_transportation(40, 50, 3u);
  const auto interior = make_transportation_interior(lp, 40, 50);
  const int n         = lp.num_cols - lp.num_rows;
  const int m         = lp.num_rows;
  highs_xover_problem_view_t prob{};
  prob.num_col   = n;
  prob.num_row   = m;
  prob.col_cost  = lp.objective.data();
  prob.col_lower = lp.lower.data();
  prob.col_upper = lp.upper.data();
  prob.row_lower = lp.lower.data() + n;
  prob.row_upper = lp.upper.data() + n;
  prob.a_start   = lp.A.col_start.data();
  prob.a_index   = lp.A.i.data();
  prob.a_value   = lp.A.x.data();
  highs_xover_point_view_t pt{};
  pt.primal       = interior.x.data();
  pt.dual         = interior.y.data();
  pt.reduced_cost = interior.z.data();
  highs_xover_options_view_t opts{};
  opts.cleanup = HIGHS_XOVER_CLEANUP_SIMPLEX;

  stop_after_t never{0, std::numeric_limits<int>::max()};
  const auto full =
    compute_highs_xover_v3(loader_.compute_v3(), prob, pt, opts, &stop_after_t::poll, &never);
  EXPECT_EQ(full.status, HIGHS_XOVER_STATUS_OPTIMAL) << full.error;
  ASSERT_GT(never.polls, 10);
  for (const int limit : {1, 2, never.polls / 2}) {
    stop_after_t stop{0, limit};
    const auto res =
      compute_highs_xover_v3(loader_.compute_v3(), prob, pt, opts, &stop_after_t::poll, &stop);
    EXPECT_EQ(res.status, HIGHS_XOVER_STATUS_STOPPED) << limit << ": " << res.error;
    EXPECT_FALSE(res.error.empty()) << limit;
    EXPECT_EQ(stop.polls, limit);
  }
  opts.time_limit = 1e-9;
  const auto late =
    compute_highs_xover_v3(loader_.compute_v3(), prob, pt, opts, &stop_after_t::poll, &never);
  EXPECT_EQ(late.status, HIGHS_XOVER_STATUS_TIME_LIMIT) << late.error;
}

// The same through crossover(): the user interrupt set while HiGHS runs, and the time limit
TEST_F(real_highs, interrupt_and_time_limit_end_the_crossover)
{
  if (loader_.compute_v3() == nullptr) {
    GTEST_SKIP() << loader_.library_path() << " has no highs_xover_compute_v3";
  }
  const auto lp       = make_degenerate_transportation(150, 200, 3u);
  const auto interior = make_transportation_interior(lp, 150, 200);
  auto run            = [&](const simplex_solver_settings_t<int, double>& settings, double& secs) {
    lp_solution_t<int, double> sol(lp.num_rows, lp.num_cols);
    std::vector<variable_status_t> vs(lp.num_cols);
    crossover_info_t info;
    const double t0   = tic();
    const auto status = crossover(lp, settings, interior, t0, sol, vs, &info);
    secs              = toc(t0);
    EXPECT_EQ(info.backend, 1) << info.fallback_reason;
    return status;
  };
  double full = 0, cut = 0;
  ASSERT_EQ(run(settings_, full), crossover_status_t::OPTIMAL);

  auto limited       = settings_;
  limited.time_limit = full / 10;
  EXPECT_EQ(run(limited, cut), crossover_status_t::TIME_LIMIT);

  int flag                   = 0;
  auto interrupted           = settings_;
  interrupted.user_interrupt = &flag;
  std::thread user([&] {
    std::this_thread::sleep_for(std::chrono::duration<double>(full / 10));
    __atomic_store_n(&flag, 1, __ATOMIC_RELAXED);
  });
  EXPECT_EQ(run(interrupted, cut), crossover_status_t::CONCURRENT_LIMIT);
  user.join();
  RecordProperty("full_ms", static_cast<int>(1000 * full));
  RecordProperty("interrupted_ms", static_cast<int>(1000 * cut));
}

TEST(pluggable_backends, xover_bench_saved_pdlp_points)
{
  const char* files = std::getenv("CUOPT_XOVER_BENCH_FILES");
  if (files == nullptr || files[0] == '\0') {
    GTEST_SKIP()
      << "set CUOPT_XOVER_BENCH_FILES=a.xov[:b.xov] (and CUOPT_XOVER_BENCH_HIGHS_LIBRARY)";
  }
  const char* cfg_env = std::getenv("CUOPT_XOVER_BENCH_CONFIGS");
  const auto configs  = split_list(
    cfg_env != nullptr ? cfg_env : "native,gtlu,highs_none,highs_highs,highs_cuopt", ',');
  const double tol = [] {
    const char* t = std::getenv("CUOPT_XOVER_BENCH_TOL");
    return t != nullptr ? std::atof(t) : 0.0;
  }();
  for (const auto& file : split_list(files, ':')) {
    xov_instance_t inst;
    ASSERT_TRUE(read_xov(file, inst)) << file;
    ASSERT_EQ(inst.sense, 1) << "bench supports minimization instances only";
    lp_problem_t<int, double> lp(nullptr, 1, 1, 1);
    lp_solution_t<int, double> start(1, 1);
    xov_to_crossover_problem(inst, lp, start);
    for (const auto& cfg : configs) {
      simplex_solver_settings_t<int, double> settings;
      if (tol > 0.0) {
        settings.primal_tol = tol;
        settings.dual_tol   = tol;
      }
      settings.simplex_factor_backend  = cfg == "gtlu" ? 1 : 0;
      settings.crossover_backend       = cfg.rfind("highs", 0) == 0 ? 1 : 0;
      settings.crossover_highs_cleanup = cfg == "highs_none" ? 0 : cfg == "highs_cuopt" ? 2 : 1;
      if (const char* lib = std::getenv("CUOPT_XOVER_BENCH_HIGHS_LIBRARY")) {
        settings.crossover_highs_library = lib;
      }
      lp_solution_t<int, double> sol(lp.num_rows, lp.num_cols);
      std::vector<variable_status_t> vs(lp.num_cols);
      const double t0     = tic();
      const auto status   = crossover(lp, settings, start, t0, sol, vs);
      const double secs   = toc(t0);
      const auto [pv, dv] = kkt_violations(lp, sol, vs);
      std::printf(
        "XOVER_BENCH file=%s config=%s status=%d obj=%.10f primal_viol=%.3e "
        "dual_viol=%.3e basic=%d m=%d time_s=%.4f\n",
        file.c_str(),
        cfg.c_str(),
        static_cast<int>(status),
        sol.user_objective,
        pv,
        dv,
        count_basic(vs),
        lp.num_rows,
        secs);
      std::fflush(stdout);
    }
  }
}

}  // namespace cuopt::mathematical_optimization::simplex::test
