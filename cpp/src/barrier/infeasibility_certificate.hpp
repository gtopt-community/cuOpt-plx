/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

#include <linear_algebra/sparse_matrix.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace cuopt::mathematical_optimization::barrier {

// Relative guard against cancellation when the certificate is evaluated.
inline constexpr double infeasibility_certificate_tol = 1e-6;
// Each variable may move this many times the size of the current iterate. A small
// box is not enough: while the primal is still far from a remote solution, y
// already excludes every point near the iterate. LPs with solutions 1e6 .. 1e12
// times larger than the first iterates were excluded with 1e3 and 1e7.
inline constexpr double infeasibility_certificate_box = 1e8;
// A certificate that does not depend on the box: it still holds with a box this many times
// larger. The barrier requires it: its primal iterate may still be many orders of magnitude below
// a remote solution (x_k >= 300 x_{k-1} + 1 has a solution near 1e12 while the iterate is near
// 1), and a ray that only excludes the box around the iterate proves nothing about the LP.
// Upper bounds implied by the rows keep most columns out of the box.
inline constexpr double infeasibility_box_independence = 1e8;

// The certificate is only looked for when the dual objective is above the
// primal one by this many times (1 + |primal objective|).
inline constexpr double infeasibility_divergence_factor = 10.0;

// True when the objectives look like those of a primal infeasible LP. This only
// triggers the search for a certificate, it proves nothing.
template <typename f_t>
bool dual_objective_diverges(f_t primal_objective, f_t dual_objective)
{
  return std::isfinite(primal_objective) && std::isfinite(dual_objective) &&
         dual_objective - primal_objective >
           f_t(infeasibility_divergence_factor) * (f_t(1) + std::abs(primal_objective));
}

template <typename f_t>
struct infeasibility_certificate_t {
  bool valid{false};
  f_t value{0};      // b'y, with ||y||_inf = 1
  f_t activity{0};   // largest (A'y)'x over the bounds and the box
  f_t threshold{0};  // value - activity must exceed this
  // Part of the activity from columns bounded only by the box
  f_t box_activity{0};
  // Columns with the largest share of the activity: (column, share)
  std::array<std::pair<long long, f_t>, 3> largest{};
};

template <typename f_t>
bool holds_without_the_box(const infeasibility_certificate_t<f_t>& c)
{
  return c.valid &&
         f_t(infeasibility_box_independence) * c.box_activity < c.value - c.activity - c.threshold;
}

// Upper bounds implied by the rows, for the columns without a finite one.
//
// Every x with  |A x - b|_inf <= feasibility_tol, 0 <= x <= upper (free columns unbounded)
// satisfies x_j <= implied[j]: each row bounds a column by the rest of the row at its extreme,
// repeated while bounds keep appearing. A margin covers the rounding of the sums. Entries stay
// infinite where no row gives a bound; free columns and columns with a finite upper bound are
// left alone.
template <typename i_t, typename f_t>
std::vector<f_t> implied_upper_bounds(const csc_matrix_t<i_t, f_t>& A,
                                      std::span<const f_t> b,
                                      std::span<const f_t> upper,
                                      std::span<const i_t> is_free,
                                      f_t feasibility_tol,
                                      int max_passes = 20)
{
  constexpr f_t inf      = std::numeric_limits<f_t>::infinity();
  const i_t m            = A.m;
  const i_t n            = A.n;
  const auto is_col_free = [&](i_t j) { return !is_free.empty() && is_free[j] != 0; };
  std::vector<f_t> hi(n);
  for (i_t j = 0; j < n; ++j) {
    hi[j] = is_col_free(j) ? inf : (std::isfinite(upper[j]) ? upper[j] : inf);
  }
  std::vector<f_t> min_sum(m), max_sum(m), magnitude(m);
  std::vector<i_t> min_inf(m), max_inf(m);
  for (int pass = 0; pass < max_passes; ++pass) {
    std::fill(min_sum.begin(), min_sum.end(), f_t(0));
    std::fill(max_sum.begin(), max_sum.end(), f_t(0));
    std::fill(magnitude.begin(), magnitude.end(), f_t(0));
    std::fill(min_inf.begin(), min_inf.end(), 0);
    std::fill(max_inf.begin(), max_inf.end(), 0);
    // Extremes of a_ij x_j over lo_j <= x_j <= hi_j, lo_j = 0 or -inf when free
    const auto extremes = [&](i_t j, f_t a) {
      const f_t lo = is_col_free(j) ? -inf : f_t(0);
      const f_t p  = a * (a > 0 ? lo : hi[j]);
      const f_t q  = a * (a > 0 ? hi[j] : lo);
      return std::pair{std::isnan(p) ? f_t(0) : p, std::isnan(q) ? f_t(0) : q};
    };
    for (i_t j = 0; j < n; ++j) {
      for (i_t p = A.col_start[j]; p < A.col_start[j + 1]; ++p) {
        const auto [lo_term, hi_term] = extremes(j, A.x[p]);
        const i_t i                   = A.i[p];
        if (std::isinf(lo_term)) {
          ++min_inf[i];
        } else {
          min_sum[i] += lo_term;
          magnitude[i] += std::abs(lo_term);
        }
        if (std::isinf(hi_term)) {
          ++max_inf[i];
        } else {
          max_sum[i] += hi_term;
          magnitude[i] += std::abs(hi_term);
        }
      }
    }
    i_t changed = 0;
    for (i_t j = 0; j < n; ++j) {
      if (is_col_free(j) || std::isfinite(upper[j])) { continue; }
      f_t best = hi[j];
      for (i_t p = A.col_start[j]; p < A.col_start[j + 1]; ++p) {
        const f_t a                   = A.x[p];
        const i_t i                   = A.i[p];
        const auto [lo_term, hi_term] = extremes(j, a);
        const f_t margin = feasibility_tol + f_t(1e-9) * (magnitude[i] + std::abs(b[i]));
        f_t bound        = inf;
        if (a > 0) {
          // a x_j <= b_i + margin - (minimum of the rest of the row)
          const i_t others = min_inf[i] - (std::isinf(lo_term) ? 1 : 0);
          if (others == 0) {
            const f_t rest = min_sum[i] - (std::isinf(lo_term) ? f_t(0) : lo_term);
            bound          = (b[i] + margin - rest) / a;
          }
        } else if (a < 0) {
          // a x_j >= b_i - margin - (maximum of the rest of the row)
          const i_t others = max_inf[i] - (std::isinf(hi_term) ? 1 : 0);
          if (others == 0) {
            const f_t rest = max_sum[i] - (std::isinf(hi_term) ? f_t(0) : hi_term);
            bound          = (b[i] - margin - rest) / a;
          }
        }
        if (std::isfinite(bound)) { best = std::min(best, std::max(bound, f_t(0))); }
      }
      // Only new bounds or a clear improvement: avoids creeping by rounding
      if (best < hi[j] && (std::isinf(hi[j]) || best < f_t(0.5) * hi[j])) {
        hi[j] = best;
        ++changed;
      }
    }
    if (changed == 0) { break; }
  }
  for (i_t j = 0; j < n; ++j) {
    if (is_col_free(j) || std::isfinite(upper[j])) { hi[j] = inf; }
  }
  return hi;
}

// Checks numerically that  A x = b, 0 <= x <= u  (x_j free if is_free[j]) has no
// solution, using y as a candidate dual ray (its scale is irrelevant).
//
// Any solution satisfies  b'y = (A'y)'x.  With s_j = box * (1 + |x*_j|), where
// x* is the current iterate, any solution with |x_j| <= s_j also satisfies
//   (A'y)'x <= h = sum_j max over [0, min(u_j, s_j)] (or [-s_j, s_j]) of (A'y)_j x_j
// so b'y > h proves that there is no solution in that box.  A finite upper bound
// below s_j is used as such, thus the box only matters for the residual of the
// ray on unbounded variables; costs and reduced costs do not enter at all.
// implied_upper (optional, from implied_upper_bounds with the same tolerance) bounds
// columns without a finite upper bound: any solution within the tolerance satisfies it.
// The threshold covers a violation feasibility_tol of every row and bound, the
// cancellation in both sums, and the rounding error of A'y.
template <typename i_t, typename f_t>
infeasibility_certificate_t<f_t> check_primal_infeasibility_certificate(
  const csc_matrix_t<i_t, f_t>& A,
  std::span<const f_t> b,
  std::span<const f_t> upper,
  std::span<const i_t> is_free,
  std::span<const f_t> x,
  std::span<const f_t> y,
  f_t feasibility_tol,
  f_t box                            = f_t(infeasibility_certificate_box),
  std::span<const f_t> implied_upper = {})
{
  infeasibility_certificate_t<f_t> result;

  f_t y_norm = 0;
  for (const f_t v : y) {
    if (!std::isfinite(v)) { return result; }
    y_norm = std::max(y_norm, std::abs(v));
  }
  if (!(y_norm > 0) || !std::isfinite(y_norm)) { return result; }

  f_t value = 0;
  f_t scale = 0;
  f_t slack = 0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    const f_t yi   = y[i] / y_norm;
    const f_t term = yi * b[i];
    value += term;
    scale += std::abs(term);
    slack += std::abs(yi) * feasibility_tol;
  }
  result.value = value;
  if (!(value > 0)) { return result; }

  constexpr f_t eps = std::numeric_limits<f_t>::epsilon();
  f_t activity      = 0;
  f_t rounding      = 0;
  for (i_t j = 0; j < A.n; ++j) {
    f_t w     = 0;
    f_t w_abs = 0;
    for (i_t p = A.col_start[j]; p < A.col_start[j + 1]; ++p) {
      const f_t term = A.x[p] * (y[A.i[p]] / y_norm);
      w += term;
      w_abs += std::abs(term);
    }
    if (w_abs == 0) { continue; }
    if (!std::isfinite(x[j])) { return result; }
    const f_t size  = box * (f_t(1) + std::abs(x[j]));
    const bool free = !is_free.empty() && is_free[j] != 0;
    f_t x_max       = free ? size : std::min(upper[j], size);
    if (!free && !implied_upper.empty()) { x_max = std::min(x_max, implied_upper[j]); }
    const bool by_box = x_max == size;
    const f_t length  = A.col_start[j + 1] - A.col_start[j] + 1;
    rounding += length * eps * w_abs * x_max;
    slack += std::abs(w) * feasibility_tol;
    if (w > 0 || free) {
      const f_t term = std::abs(w) * x_max;
      activity += term;
      scale += term;
      if (by_box) { result.box_activity += term; }
      // Keep the three largest terms, sorted
      if (term > result.largest[2].second) {
        result.largest[2] = {static_cast<long long>(j), term};
        std::sort(result.largest.begin(), result.largest.end(), [](const auto& l, const auto& r) {
          return l.second > r.second;
        });
      }
    }
  }
  result.activity  = activity;
  result.threshold = slack + rounding + f_t(infeasibility_certificate_tol) * scale;
  result.valid     = std::isfinite(activity) && std::isfinite(result.threshold) &&
                 value - activity > result.threshold;
  return result;
}

// Box size, as a multiple of 1 + |x_j| like infeasibility_certificate_box, up to which a valid
// certificate holds: no solution has x_j within B* (1 + |x_j|) of the iterate on the columns
// bounded only by the box. Infinite when the box adds nothing, 0 when the certificate fails.
template <typename f_t>
f_t box_reach(const infeasibility_certificate_t<f_t>& c)
{
  const f_t margin = c.value - (c.activity - c.box_activity) - c.threshold;
  if (!c.valid || margin <= 0) { return 0; }
  if (c.box_activity <= 0) { return std::numeric_limits<f_t>::infinity(); }
  return f_t(infeasibility_certificate_box) * margin / c.box_activity;
}

// What a check of the certificate shows
enum class infeasibility_evidence_t { none, box_dependent, proven };

template <typename f_t>
infeasibility_evidence_t classify(const infeasibility_certificate_t<f_t>& c)
{
  if (holds_without_the_box(c)) { return infeasibility_evidence_t::proven; }
  return c.valid ? infeasibility_evidence_t::box_dependent : infeasibility_evidence_t::none;
}

// A certificate that depends on the box proves nothing: the LP may have a solution beyond it.
// The barrier stops early on it all the same, with a status that is neither optimal nor
// infeasible, when it holds at consecutive checks while the primal residual stalls: an
// infeasible LP cannot reduce it, a remote solution is approached with a falling one.
template <typename f_t>
class box_dependent_stall_t {
 public:
  // Consecutive box-dependent checks looked at, and the reduction of the primal residual over
  // them that counts as progress
  static constexpr int window             = 10;
  static constexpr double progress_factor = 0.9;

  // One check; returns true when the barrier should stop
  bool update(infeasibility_evidence_t evidence, f_t relative_primal_residual)
  {
    if (evidence != infeasibility_evidence_t::box_dependent) {
      residuals_.clear();
      return false;
    }
    residuals_.push_back(relative_primal_residual);
    if (static_cast<int>(residuals_.size()) > window) { residuals_.erase(residuals_.begin()); }
    if (static_cast<int>(residuals_.size()) < window) { return false; }
    const f_t best = *std::min_element(residuals_.begin() + 1, residuals_.end());
    return best > f_t(progress_factor) * residuals_.front();
  }
  // A check that did not run (the dual objective stopped diverging) breaks the run
  void interrupt() { residuals_.clear(); }
  int length() const { return static_cast<int>(residuals_.size()); }

 private:
  std::vector<f_t> residuals_;
};

}  // namespace cuopt::mathematical_optimization::barrier
