/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Mock libhighs for CPU unit tests of cuOpt's pluggable crossover.
// Exports the highs_xover_* C ABI v1 (+ revision 2: highs_xover_compute_v2
// with clean-up, MOCK_HIGHS_XOVER_REVISION selects the advertised revision,
// default 3; + revision 3: highs_xover_compute_v3 with a stop callback) and solves small LPs
// exactly by enumerating the bases of the ranged system [A | -I] z = 0, so a test verifies both the
// dynamic loading and the CSC / bounds / sense marshalling against an independent reference
// solution.

#include <dual_simplex/highs_xover_abi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr double k_inf = std::numeric_limits<double>::infinity();

int g_calls        = 0;
int g_last_sense   = 0;
int g_last_num_col = 0;
int g_last_num_row = 0;

bool solve_linear(int m, std::vector<double> a, std::vector<double> b, std::vector<double>& x)
{
  for (int k = 0; k < m; ++k) {
    int piv = k;
    for (int i = k + 1; i < m; ++i) {
      if (std::abs(a[i * m + k]) > std::abs(a[piv * m + k])) { piv = i; }
    }
    if (std::abs(a[piv * m + k]) < 1e-11) { return false; }
    if (piv != k) {
      for (int j = k; j < m; ++j) {
        std::swap(a[k * m + j], a[piv * m + j]);
      }
      std::swap(b[k], b[piv]);
    }
    for (int i = k + 1; i < m; ++i) {
      const double f = a[i * m + k] / a[k * m + k];
      for (int j = k; j < m; ++j) {
        a[i * m + j] -= f * a[k * m + j];
      }
      b[i] -= f * b[k];
    }
  }
  x.assign(m, 0.0);
  for (int i = m - 1; i >= 0; --i) {
    double s = b[i];
    for (int j = i + 1; j < m; ++j) {
      s -= a[i * m + j] * x[j];
    }
    x[i] = s / a[i * m + i];
  }
  return true;
}

double dot_col(const HighsXoverProblem& p, int col, const std::vector<double>& y)
{
  if (col >= p.num_col) { return -y[col - p.num_col]; }
  double s = 0.0;
  for (int32_t k = p.a_start[col]; k < p.a_start[col + 1]; ++k) {
    s += p.a_value[k] * y[p.a_index[k]];
  }
  return s;
}

void set_error(char* err_buf, int32_t err_buf_size, const char* msg)
{
  if (err_buf == nullptr || err_buf_size <= 0) { return; }
  const std::string s(msg);
  const size_t n = std::min(s.size(), static_cast<size_t>(err_buf_size) - 1);
  std::copy_n(s.data(), n, err_buf);
  err_buf[n] = '\0';
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) int mock_highs_xover_call_count() { return g_calls; }
__attribute__((visibility("default"))) int mock_highs_xover_last_sense() { return g_last_sense; }
__attribute__((visibility("default"))) int mock_highs_xover_last_num_col()
{
  return g_last_num_col;
}
__attribute__((visibility("default"))) int mock_highs_xover_last_num_row()
{
  return g_last_num_row;
}

__attribute__((visibility("default"))) uint32_t highs_xover_abi_version(void)
{
  if (const char* env = std::getenv("MOCK_HIGHS_XOVER_ABI_VERSION")) {
    return static_cast<uint32_t>(std::atoi(env));
  }
  return HIGHS_XOVER_ABI_VERSION;
}

__attribute__((visibility("default"))) const char* highs_xover_build_info(void)
{
  return "mock-highs-xover/1.0";
}

}  // extern "C"

namespace {

int g_v2_calls = 0;
int g_v3_calls = 0;

// non_opt_mode: 0 exact optimum; 1 the optimal vertex labelled non-optimal
// without a basis (MOCK_HIGHS_XOVER_NON_OPTIMAL=1); 2 the worst primal-
// feasible basis with status 1 (MOCK_HIGHS_XOVER_NON_OPTIMAL=2).
int32_t mock_compute(const HighsXoverProblem* prob,
                     const HighsXoverPoint* pt,
                     HighsXoverResult* out,
                     char* err_buf,
                     int32_t err_buf_size,
                     int non_opt_mode)
{
  ++g_calls;
  if (err_buf != nullptr && err_buf_size > 0) { err_buf[0] = '\0'; }
  if (prob == nullptr || pt == nullptr || out == nullptr) {
    set_error(err_buf, err_buf_size, "null argument");
    return HIGHS_XOVER_STATUS_FAILURE;
  }
  g_last_sense   = prob->sense;
  g_last_num_col = prob->num_col;
  g_last_num_row = prob->num_row;

  if (const char* env = std::getenv("MOCK_HIGHS_XOVER_FAIL")) {
    if (std::atoi(env) != 0) {
      out->status = HIGHS_XOVER_STATUS_FAILURE;
      set_error(err_buf, err_buf_size, "mock forced failure");
      return HIGHS_XOVER_STATUS_FAILURE;
    }
  }

  const int n = prob->num_col;
  const int m = prob->num_row;
  if (n <= 0 || m < 0 || m > 6 || n + m > 14 || prob->a_start == nullptr || pt->primal == nullptr ||
      out->primal == nullptr || out->col_status == nullptr) {
    out->status = HIGHS_XOVER_STATUS_FAILURE;
    set_error(err_buf, err_buf_size, "unsupported mock dimensions or null pointer");
    return HIGHS_XOVER_STATUS_FAILURE;
  }

  const int N      = n + m;
  const double tol = pt->primal_tol > 0.0 ? pt->primal_tol : 1e-7;
  std::vector<double> lo(N), hi(N), c(N, 0.0), z(N, 0.0), best_x(N, 0.0), best_y(m, 0.0);
  for (int j = 0; j < n; ++j) {
    lo[j]     = prob->col_lower[j];
    hi[j]     = prob->col_upper[j];
    c[j]      = static_cast<double>(prob->sense) * prob->col_cost[j];
    z[j]      = pt->primal[j];
    best_x[j] = pt->primal[j];
  }
  for (int i = 0; i < m; ++i) {
    lo[n + i]     = prob->row_lower[i];
    hi[n + i]     = prob->row_upper[i];
    z[n + i]      = 0.0;
    best_x[n + i] = 0.0;
  }

  double best_obj       = k_inf;
  double best_feas_obj  = k_inf;
  double worst_feas_obj = -k_inf;
  std::vector<double> worst_x(N, 0.0);
  std::vector<char> worst_is_basic(N, 0);
  bool found_opt  = false;
  bool found_feas = false;
  std::vector<char> best_is_basic(N, 0);
  std::vector<int> basis(m);
  std::iota(basis.begin(), basis.end(), 0);

  auto evaluate = [&](const std::vector<int>& B, unsigned bound_mask) {
    std::vector<double> rhs(m, 0.0);
    std::vector<char> is_basic(N, 0);
    for (int k = 0; k < m; ++k) {
      is_basic[B[k]] = 1;
    }
    unsigned bit = 0;
    for (int j = 0; j < N; ++j) {
      if (is_basic[j]) { continue; }
      double v = 0.0;
      if (std::isfinite(lo[j]) && std::isfinite(hi[j])) {
        v = ((bound_mask >> bit) & 1u) != 0u ? hi[j] : lo[j];
        ++bit;
      } else if (std::isfinite(lo[j])) {
        v = lo[j];
      } else if (std::isfinite(hi[j])) {
        v = hi[j];
      }
      z[j] = v;
      if (j < n) {
        for (int32_t p = prob->a_start[j]; p < prob->a_start[j + 1]; ++p) {
          rhs[prob->a_index[p]] -= prob->a_value[p] * v;
        }
      } else {
        rhs[j - n] += v;  // slack column -e_i times v
      }
    }
    std::vector<double> mat(static_cast<size_t>(m) * m, 0.0);
    for (int k = 0; k < m; ++k) {
      const int col = B[k];
      if (col < n) {
        for (int32_t p = prob->a_start[col]; p < prob->a_start[col + 1]; ++p) {
          mat[prob->a_index[p] * m + k] = prob->a_value[p];
        }
      } else {
        mat[(col - n) * m + k] = -1.0;
      }
    }
    std::vector<double> xb;
    if (!solve_linear(m, mat, rhs, xb)) { return; }
    double max_pv = 0.0;
    double obj    = prob->offset;
    for (int k = 0; k < m; ++k) {
      z[B[k]] = std::abs(xb[k]) < 1e-13 ? 0.0 : xb[k];
    }
    for (int j = 0; j < N; ++j) {
      if (std::isfinite(lo[j])) { max_pv = std::max(max_pv, lo[j] - z[j]); }
      if (std::isfinite(hi[j])) { max_pv = std::max(max_pv, z[j] - hi[j]); }
      obj += c[j] * z[j];
    }
    if (max_pv > tol) { return; }
    if (obj > worst_feas_obj + 1e-10) {
      worst_feas_obj = obj;
      worst_x        = z;
      worst_is_basic = is_basic;
    }
    if (!found_feas || obj < best_feas_obj - 1e-10) {
      found_feas    = true;
      best_feas_obj = obj;
      best_x        = z;
      if (!found_opt) { best_is_basic = is_basic; }
    }
    // Duals: A_B^T y = c_B
    std::vector<double> cb(m, 0.0), atb(static_cast<size_t>(m) * m, 0.0);
    for (int k = 0; k < m; ++k) {
      const int col = B[k];
      cb[k]         = c[col];
      if (col < n) {
        for (int32_t p = prob->a_start[col]; p < prob->a_start[col + 1]; ++p) {
          atb[k * m + prob->a_index[p]] = prob->a_value[p];
        }
      } else {
        atb[k * m + (col - n)] = -1.0;
      }
    }
    std::vector<double> y;
    if (!solve_linear(m, atb, cb, y)) { return; }
    double max_dv = 0.0;
    for (int j = 0; j < N; ++j) {
      if (is_basic[j]) { continue; }
      const double r = c[j] - dot_col(*prob, j, y);
      if (std::abs(hi[j] - lo[j]) < 1e-12) { continue; }
      if (lo[j] > -k_inf && hi[j] < k_inf) {
        const double mid = 0.5 * (lo[j] + hi[j]);
        max_dv           = std::max(max_dv, z[j] <= mid ? -r : r);
      } else if (lo[j] > -k_inf) {
        max_dv = std::max(max_dv, -r);
      } else if (hi[j] < k_inf) {
        max_dv = std::max(max_dv, r);
      } else {
        max_dv = std::max(max_dv, std::abs(r));
      }
    }
    if (max_dv <= tol && (!found_opt || obj < best_obj - 1e-10)) {
      found_opt     = true;
      best_obj      = obj;
      best_x        = z;
      best_y        = y;
      best_is_basic = is_basic;
    }
  };

  if (m == 0) {
    found_feas    = true;
    found_opt     = true;
    best_obj      = prob->offset;
    best_feas_obj = prob->offset;
    for (int j = 0; j < n; ++j) {
      best_x[j] =
        c[j] >= 0.0 ? (std::isfinite(lo[j]) ? lo[j] : 0.0) : (std::isfinite(hi[j]) ? hi[j] : 0.0);
      best_obj += c[j] * best_x[j];
    }
    best_feas_obj = best_obj;
  } else {
    std::vector<int> comb(m);
    std::iota(comb.begin(), comb.end(), 0);
    while (true) {
      int boxed_nonbasic = 0;
      for (int j = 0; j < N; ++j) {
        if (std::find(comb.begin(), comb.end(), j) == comb.end() && std::isfinite(lo[j]) &&
            std::isfinite(hi[j])) {
          ++boxed_nonbasic;
        }
      }
      const unsigned masks = boxed_nonbasic <= 6 ? (1u << boxed_nonbasic) : 1u;
      for (unsigned mask = 0; mask < masks; ++mask) {
        evaluate(comb, mask);
      }
      int i = m - 1;
      while (i >= 0 && comb[i] == N - m + i) {
        --i;
      }
      if (i < 0) { break; }
      ++comb[i];
      for (int j = i + 1; j < m; ++j) {
        comb[j] = comb[j - 1] + 1;
      }
    }
  }

  if (!found_feas) {
    out->status = HIGHS_XOVER_STATUS_FAILURE;
    set_error(err_buf, err_buf_size, "mock found no primal-feasible basis");
    return HIGHS_XOVER_STATUS_FAILURE;
  }

  const bool force_non_opt             = non_opt_mode != 0;
  const bool use_worst                 = non_opt_mode == 2 && m > 0 && worst_feas_obj > -k_inf;
  const bool use_opt                   = found_opt && !force_non_opt;
  const std::vector<double>& sol       = use_worst ? worst_x : best_x;
  const std::vector<char>& basic_flags = use_worst ? worst_is_basic : best_is_basic;
  const bool has_basis                 = use_opt || use_worst;
  double out_obj                       = prob->offset;
  for (int j = 0; j < n; ++j) {
    out->primal[j] = sol[j];
    out_obj += prob->col_cost[j] * sol[j];
    if (has_basis && basic_flags[j]) {
      out->col_status[j] = HIGHS_XOVER_BASIS_BASIC;
    } else {
      const double dl    = std::isfinite(lo[j]) ? std::abs(sol[j] - lo[j]) : k_inf;
      const double du    = std::isfinite(hi[j]) ? std::abs(sol[j] - hi[j]) : k_inf;
      out->col_status[j] = du < dl ? HIGHS_XOVER_BASIS_UPPER : HIGHS_XOVER_BASIS_LOWER;
    }
  }
  std::vector<double> y(m, 0.0);
  if (m > 0 && use_opt) { y = best_y; }
  // HiGHS HighsSolution exposes duals in the model's sense (sense * min dual)
  const double sense = static_cast<double>(prob->sense);
  std::vector<double> act(m, 0.0);
  for (int j = 0; j < n; ++j) {
    for (int32_t p = prob->a_start[j]; p < prob->a_start[j + 1]; ++p) {
      act[prob->a_index[p]] += prob->a_value[p] * sol[j];
    }
  }
  for (int i = 0; i < m; ++i) {
    if (out->dual != nullptr) { out->dual[i] = sense * y[i]; }
    if (out->row_status != nullptr) {
      if (has_basis && basic_flags[n + i]) {
        out->row_status[i] = HIGHS_XOVER_BASIS_BASIC;
      } else {
        const double rl = prob->row_lower[i], ru = prob->row_upper[i];
        const double dl    = std::isfinite(rl) ? std::abs(act[i] - rl) : k_inf;
        const double du    = std::isfinite(ru) ? std::abs(act[i] - ru) : k_inf;
        out->row_status[i] = du < dl ? HIGHS_XOVER_BASIS_UPPER : HIGHS_XOVER_BASIS_LOWER;
      }
    }
  }
  if (out->reduced_cost != nullptr) {
    for (int j = 0; j < n; ++j) {
      out->reduced_cost[j] = sense * (c[j] - dot_col(*prob, j, y));
    }
  }
  // MOCK_HIGHS_XOVER_DUAL_ERROR: an error in the first row dual that the reduced costs do not have
  if (const char* env = std::getenv("MOCK_HIGHS_XOVER_DUAL_ERROR")) {
    if (out->dual != nullptr && m > 0) { out->dual[0] += std::atof(env); }
  }
  out->objective            = out_obj;
  out->max_primal_violation = 0.0;
  out->max_dual_violation   = 0.0;
  out->num_pushes           = 1;
  out->num_iterations       = 2;
  out->status               = (found_opt && !force_non_opt) ? HIGHS_XOVER_STATUS_OPTIMAL
                                                            : HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL;
  return out->status;
}

int env_non_opt_mode()
{
  const char* env = std::getenv("MOCK_HIGHS_XOVER_NON_OPTIMAL");
  return env != nullptr ? std::atoi(env) : 0;
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) int mock_highs_xover_v2_call_count() { return g_v2_calls; }

__attribute__((visibility("default"))) int32_t highs_xover_compute(const HighsXoverProblem* prob,
                                                                   const HighsXoverPoint* pt,
                                                                   HighsXoverResult* out,
                                                                   char* err_buf,
                                                                   int32_t err_buf_size)
{
  return mock_compute(prob, pt, out, err_buf, err_buf_size, env_non_opt_mode());
}

__attribute__((visibility("default"))) uint32_t highs_xover_abi_revision(void)
{
  if (const char* env = std::getenv("MOCK_HIGHS_XOVER_REVISION")) {
    return static_cast<uint32_t>(std::atoi(env));
  }
  return HIGHS_XOVER_ABI_REVISION;
}

// Revision 2: the "clean-up" of a non-optimal mock vertex re-solves exactly.
__attribute__((visibility("default"))) int32_t highs_xover_compute_v2(const HighsXoverProblem* prob,
                                                                      const HighsXoverPoint* pt,
                                                                      const HighsXoverOptions* opts,
                                                                      HighsXoverResult* out,
                                                                      HighsXoverStats* stats,
                                                                      char* err_buf,
                                                                      int32_t err_buf_size)
{
  ++g_v2_calls;
  // A slow crossover that does not know why it ends (revision 2 has no time-limit status)
  if (const char* ms = std::getenv("MOCK_HIGHS_XOVER_SLEEP_MS")) {
    std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(ms)));
  }
  if (stats != nullptr) {
    *stats                  = HighsXoverStats{};
    stats->cleanup_strategy = -1;
  }
  const int mode = env_non_opt_mode();
  int32_t rc     = mock_compute(prob, pt, out, err_buf, err_buf_size, mode);
  if (stats != nullptr) {
    stats->crossover_status               = rc;
    stats->crossover_objective            = out != nullptr ? out->objective : 0.0;
    stats->crossover_max_primal_violation = 0.0;
    stats->crossover_max_dual_violation   = rc == HIGHS_XOVER_STATUS_OPTIMAL ? 0.0 : 1.0;
    stats->crossover_time                 = 1e-6;
  }
  if (opts != nullptr && opts->cleanup == HIGHS_XOVER_CLEANUP_SIMPLEX &&
      rc == HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL) {
    rc = mock_compute(prob, pt, out, err_buf, err_buf_size, 0);
    if (stats != nullptr) {
      stats->cleanup_run        = 1;
      stats->cleanup_strategy   = opts->simplex_strategy < 0 ? 4 : opts->simplex_strategy;
      stats->cleanup_iterations = 3;
      stats->cleanup_time       = 1e-6;
    }
  }
  return rc;
}

__attribute__((visibility("default"))) int mock_highs_xover_v3_call_count() { return g_v3_calls; }

// Revision 3. MOCK_HIGHS_XOVER_WAIT=1: a crossover that never ends by itself, only through
// should_stop or the time limit (a hung test, not a pass, if neither is honoured).
__attribute__((visibility("default"))) int32_t
highs_xover_compute_v3(const HighsXoverProblem* prob,
                       const HighsXoverPoint* pt,
                       const HighsXoverOptions* opts,
                       HighsXoverShouldStop should_stop,
                       void* user_data,
                       HighsXoverResult* out,
                       HighsXoverStats* stats,
                       char* err_buf,
                       int32_t err_buf_size)
{
  ++g_v3_calls;
  const char* wait = std::getenv("MOCK_HIGHS_XOVER_WAIT");
  if (wait != nullptr && std::atoi(wait) != 0) {
    if (err_buf != nullptr && err_buf_size > 0) { err_buf[0] = '\0'; }
    const auto t0 = std::chrono::steady_clock::now();
    while (true) {
      if (should_stop != nullptr && should_stop(user_data) != 0) {
        out->status = HIGHS_XOVER_STATUS_STOPPED;
        return HIGHS_XOVER_STATUS_STOPPED;
      }
      const std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;
      if (opts != nullptr && opts->time_limit > 0.0 && dt.count() > opts->time_limit) {
        out->status = HIGHS_XOVER_STATUS_TIME_LIMIT;
        return HIGHS_XOVER_STATUS_TIME_LIMIT;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  const int v2_calls = g_v2_calls;
  const int32_t rc   = highs_xover_compute_v2(prob, pt, opts, out, stats, err_buf, err_buf_size);
  g_v2_calls         = v2_calls;  // counts the calls cuOpt made, not this one
  return rc;
}

}  // extern "C"
