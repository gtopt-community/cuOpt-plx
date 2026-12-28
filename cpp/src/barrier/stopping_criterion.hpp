/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

#include <barrier/saved_iterate.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace cuopt::mathematical_optimization::barrier {

// Range of the tolerances a user may ask for. The residuals are relative, so nothing below the
// unit roundoff of a double can be measured.
inline constexpr double min_stopping_tolerance = 1e-16;
inline constexpr double max_stopping_tolerance = 1e-1;

// Default precision of the barrier.
template <typename f_t>
constexpr iterate_residuals_t<f_t> default_stopping_tolerances()
{
  return {f_t(1e-8), f_t(1e-8), f_t(1e-8), f_t(1e-6)};
}

template <typename f_t>
bool is_valid_stopping_tolerance(f_t tolerance)
{
  return tolerance >= f_t(min_stopping_tolerance) && tolerance <= f_t(max_stopping_tolerance);
}

// Floor of the relative objective gap with which a linear program's iterate is accepted under
// the relaxed tolerances (failed solve, current or saved iterate). For an LP the gap only has to
// tell a solution from an infeasible LP whose dual objective diverges (relative gap about 1);
// callers often pass a tight relative_gap_tolerance (1e-6), which refused good saved iterates
// (relative gap 5e-5, every row within 2e-6).
inline constexpr double lp_relaxed_objective_gap_floor = 1e-4;

// Relative objective gap an iterate must stay below to be accepted under the relaxed
// tolerances: the relaxed gap, with the floor above for a linear program. A quadratic
// objective or cones keep the relaxed gap as given.
template <typename f_t>
f_t relaxed_objective_gap_tolerance(f_t relaxed_gap, bool linear_program)
{
  return linear_program ? std::max(relaxed_gap, f_t(lp_relaxed_objective_gap_floor)) : relaxed_gap;
}

// Denominator of the relative complementarity residual: 1 + the magnitude of the user primal
// objective (scale and offset included) for a linear program; 1 + the smaller of the user and
// the presolved objective for a quadratic objective or cones. The smaller one overstates an LP's
// complementarity when presolve moves most of the cost into the objective offset (a week LP:
// presolved objective 1.3e5 against a user objective of 9.6e5, 7.3 times too large).
template <typename f_t>
f_t relative_complementarity_denominator(f_t user_primal, f_t primal, bool linear_program)
{
  return f_t(1) + (linear_program ? std::abs(user_primal)
                                  : std::min(std::abs(user_primal), std::abs(primal)));
}

// Relative objective gap with which the barrier judges an iterate (stopping criterion when the
// gap is checked, relaxed acceptance), from its presolved
// primal and dual objectives and the objective scale and offset (user objective =
// obj_scale * (objective + obj_constant)). A linear program divides the gap of the user
// objectives by 1 + the larger of their magnitudes, as other LP solvers do. compute_objective_gap
// divides by the smaller of the user and the presolved
// objective: when presolve moves most of the cost into the offset (fixed variables), that
// overstates the gap of an LP (a week LP: primal 960705.9 and dual 960681.0, 2.6e-5 apart,
// reported 1.9e-4 against a presolved objective of 1.3e5, and refused). A quadratic objective
// or cones keep compute_objective_gap's definition.
template <typename f_t>
f_t barrier_relative_objective_gap(
  f_t primal, f_t dual, f_t obj_scale, f_t obj_constant, bool linear_program)
{
  const f_t user_primal = obj_scale * (primal + obj_constant);
  const f_t user_dual   = obj_scale * (dual + obj_constant);
  if (linear_program) {
    return std::abs(user_primal - user_dual) /
           (f_t(1) + std::max(std::abs(user_primal), std::abs(user_dual)));
  }
  const f_t denominator = f_t(1) + std::max(std::min(std::abs(user_primal), std::abs(primal)),
                                            std::min(std::abs(user_dual), std::abs(dual)));
  return std::abs(primal - dual) / denominator;
}

// An iterate is accepted under the relaxed tolerances when its relative objective gap is below
// gap_tolerance and no row or bound is violated beyond primal_tolerance relative to its own
// right-hand side (both conditions; the residual norms are checked by the caller).
template <typename f_t>
bool relaxed_iterate_acceptable(f_t relative_gap,
                                f_t worst_row_violation,
                                f_t gap_tolerance,
                                f_t primal_tolerance)
{
  return relative_gap < gap_tolerance && worst_row_violation <= primal_tolerance;
}

// Proximal term rho/2 ||x - x_k||^2 of a linear program's search direction on the normal
// equations: D = 1 / (z/x + v/w + rho) <= 1/rho. Near the optimum D of a basic column grows
// without limit. From about 1e14 the sums in A D A' lose the terms of the other columns (a double
// has 16 digits), and dx = D (A' dy - r) multiplies the rounding of A' dy by D: the primal
// residual then grew from 1e-12 to 1e-4 and the barrier stopped short of the solution.
//
// The direction misses the dual equation by rho dx. Later steps remove that error, since every
// residual and stopping test is that of the LP itself, and it goes to 0 with dx. rho has the unit
// of c / x, so
//   rho = relative x (typical |c_j|) / (typical size of |b_i| and of the finite bounds u_j)
// follows the units of the objective and of the right-hand side. The bounds count like the
// right-hand side: x_j <= u_j is a row as well, and presolve turns such rows into bounds.
// A column can still have to grow far beyond that size: limited_proximal_term.
//
// Typical is the 90 % quantile of the nonzero entries of the scaled LP. The infinity norm depends
// on one entry: a single column with a large penalty cost made rho 1e4 times larger, and the
// barrier stopped progressing; a single loose row with a large right-hand side switched the term
// off.
inline constexpr double proximal_scale_quantile = 0.9;

// The quantile above of the finite nonzero absolute values of both ranges, rounded up (the largest
// one of up to ten). Values that are only the rounding of the largest one do not count: a shift by
// a bound leaves such a right-hand side where the exact one is 0. 1 without any value: an LP with
// no cost, or with neither a right-hand side nor a bound, has no size of its own.
template <typename f_t>
f_t typical_magnitude(std::span<const f_t> first, std::span<const f_t> second = {})
{
  std::vector<f_t> magnitudes;
  magnitudes.reserve(first.size() + second.size());
  for (const auto values : {first, second}) {
    for (const f_t value : values) {
      if (value != f_t(0) && std::isfinite(value)) { magnitudes.push_back(std::abs(value)); }
    }
  }
  if (magnitudes.empty()) { return f_t(1); }
  const f_t rounding =
    64 * std::numeric_limits<f_t>::epsilon() * *std::ranges::max_element(magnitudes);
  std::erase_if(magnitudes, [rounding](f_t value) { return value < rounding; });
  const auto k =
    magnitudes.begin() +
    static_cast<std::ptrdiff_t>(std::ceil(proximal_scale_quantile * (magnitudes.size() - 1)));
  std::nth_element(magnitudes.begin(), k, magnitudes.end());
  return *k;
}

// 0 (no term) when it is turned off or the quotient is no finite number
template <typename f_t>
f_t lp_primal_proximal_term(f_t relative,
                            std::span<const f_t> b,
                            std::span<const f_t> upper,
                            std::span<const f_t> c)
{
  if (!(relative > f_t(0))) { return f_t(0); }
  const f_t rho = relative * (typical_magnitude(c) / typical_magnitude(b, upper));
  return std::isfinite(rho) ? rho : f_t(0);
}

// The term for the next iteration, given |dx|_inf of the last one: its error rho |dx| in the dual
// equation stays below a tenth of the dual residual there is, or that is allowed. With a constant
// rho a column that must become much larger than the right-hand side moved by only c / rho per
// iteration, and the barrier did not end.
template <typename f_t>
f_t limited_proximal_term(f_t rho, f_t dual_residual, f_t allowed_dual_residual, f_t dx_norm)
{
  const f_t error = f_t(0.1) * std::max(dual_residual, allowed_dual_residual);
  return rho * dx_norm > error ? error / dx_norm : rho;
}

// Retries of a failed search direction on the normal equations (A D A' dy = h): A D A' + delta I
// is refactored, delta = adat_retry_shift(k) x max |A D A'| at retry k. Near the optimum D spans
// many orders of magnitude and the Cholesky factor of A D A' loses its accuracy (a 1.4M-row week
// LP: ||A D A' dy - h|| from 1.5 to 1.8e9 in two iterations, the corrector failed); the normal
// equations had no regularization. The iterative refinement still solves the unshifted system,
// so the shift only improves the factor used as its preconditioner. The shift is removed once an
// iteration's direction succeeds.
inline constexpr int max_direction_retries = 3;
inline constexpr double adat_retry_shift(int retry)
{
  double shift = 1e-10;
  for (int k = 0; k < retry; ++k) {
    shift *= 100;
  }
  return shift;
}

// Retries over the whole solve. The shift is removed after every successful direction, so the
// per-iteration bound max_direction_retries never runs out when the direction fails once in every
// iteration (a 1.4M-row week LP: 327 failures, one per iteration from iteration 134, the dual
// residual from 9e-9 to 4e-2, no convergence after 1147 s). A retry is refused once
// max_consecutive_retried_iterations iterations in a row each needed one, or once the solve has
// made max_total_direction_retries retries; the barrier then takes the exit of a failed direction.
inline constexpr int max_consecutive_retried_iterations = 5;
inline constexpr int max_total_direction_retries        = 20;

enum class direction_retry_limit_t { none, consecutive_iterations, total_retries };

inline const char* to_string(direction_retry_limit_t limit)
{
  switch (limit) {
    case direction_retry_limit_t::consecutive_iterations: return "consecutive retried iterations";
    case direction_retry_limit_t::total_retries: return "total retries";
    default: return "none";
  }
}

struct direction_retry_budget_t {
  int consecutive_iterations{0};  // finished iterations in a row that needed a retry
  int total_retries{0};
  bool current_iteration_retried{false};

  // Limit that refuses the next retry, none if it may be made
  direction_retry_limit_t limit() const
  {
    if (total_retries >= max_total_direction_retries) {
      return direction_retry_limit_t::total_retries;
    }
    if (consecutive_iterations >= max_consecutive_retried_iterations) {
      return direction_retry_limit_t::consecutive_iterations;
    }
    return direction_retry_limit_t::none;
  }
  void retried()
  {
    ++total_retries;
    current_iteration_retried = true;
  }
  // The direction of the current iteration succeeded and the iterate moved
  void iteration_done()
  {
    consecutive_iterations    = current_iteration_retried ? consecutive_iterations + 1 : 0;
    current_iteration_retried = false;
  }
};

// Test hook, default off: the corrector direction fails count times at iteration (counted as the
// iteration log does), so the retry of a failed direction is testable on a small LP; with
// every_iteration it fails count times in every iteration from iteration on.
struct direction_failure_hook_t {
  int iteration{-1};
  int count{0};
  bool every_iteration{false};
  bool shifted_factor_only{false};  // not in a solve without the ADAT diagonal shift
  bool active() const { return iteration >= 0 && count > 0; }
  bool fails_in(int iter) const
  {
    return active() && (every_iteration ? iter >= iteration : iter == iteration);
  }
};

// Watches one relative residual of the barrier (primal or dual) for divergence: the search
// directions stopped being accurate (the normal equations solve fails) and every step moves the
// iterate further away. The residual is diverging when it is not finite, exceeds absolute_limit,
// or stays above max(1, growth_factor x its best value) for window consecutive iterations. A
// residual that was once small and now exceeds 1 by orders of magnitude is never progress, and
// the barrier would only run into the time or iteration limit (a dual residual that grows about
// 8 orders of magnitude every 40 iterations, 7e-8 to 5e129 in 700 iterations).
template <typename f_t>
class residual_divergence_t {
 public:
  static constexpr double growth_factor  = 1e6;
  static constexpr double absolute_limit = 1e30;
  static constexpr int window            = 10;

  // One iteration; returns true when the barrier should stop
  bool update(f_t relative_residual)
  {
    if (!std::isfinite(relative_residual) || relative_residual > f_t(absolute_limit)) {
      return true;
    }
    best_ = std::min(best_, relative_residual);
    if (relative_residual > std::max(f_t(1), f_t(growth_factor) * best_)) {
      ++above_;
    } else {
      above_ = 0;
    }
    return above_ >= window;
  }
  f_t best() const { return best_; }
  int iterations_above() const { return above_; }

 private:
  f_t best_{std::numeric_limits<f_t>::infinity()};
  int above_{0};
};

// Test hook, default off: the stopping rules see the relative dual residual times
// factor^(k - iteration + 1) at every iteration k >= iteration, so the handling of a diverging
// dual residual is testable on a small LP (the real divergence needs a 1.1M-row LP and the GPU).
struct dual_residual_growth_hook_t {
  int iteration{-1};
  double factor{1};
  bool active() const { return iteration >= 0 && factor > 1; }
  template <typename f_t>
  f_t apply(int k, f_t relative_dual_residual) const
  {
    if (!active() || k < iteration) { return relative_dual_residual; }
    return relative_dual_residual * f_t(std::pow(factor, k - iteration + 1));
  }
};

// The hooks of every barrier solve in this process. Hidden: only a program that links cuOpt
// statically (the unit tests) can set them. The shared library does not export them and reads no
// environment variable for them, so nothing outside can inject a failure into a solve.
struct barrier_test_hooks_t {
  direction_failure_hook_t direction_failure;
  dual_residual_growth_hook_t dual_residual_growth;
};

__attribute__((visibility("hidden"))) inline barrier_test_hooks_t barrier_test_hooks;

// 0 stands for automatic
// barrier_objective_gap_tolerance: a value > 0 is the relative objective gap at which the barrier
// stops. 0 (automatic) checks a linear program at the relative gap tolerance of the solve
// (tolerances.relative_gap_tolerance) and keeps the default 1e-6 of a quadratic objective or
// cones. objective_gap_not_checked (-1) leaves the gap of a linear program unchecked, as before
// the automatic check; a quadratic objective or cones keep their default. The automatic check
// exists because the primal and dual residuals of an LP can be small while the objectives are
// apart: a 1.4M-row week LP stopped "Optimal" with primal and dual objectives 5.6e-5 apart, and
// a 1500-row LP with them 4.4e-5 apart, after a last primal step that moved the objective.
inline constexpr double objective_gap_not_checked = -1;

template <typename f_t>
bool is_valid_objective_gap_tolerance(f_t tolerance)
{
  return tolerance == f_t(objective_gap_not_checked) ||
         (tolerance >= f_t(0) && tolerance <= f_t(max_stopping_tolerance));
}

// Objective gap tolerance the barrier is asked to check, 0 for none (the default of a quadratic
// objective or cones then applies). The root LP of a MIP keeps the earlier automatic behaviour.
template <typename f_t>
f_t requested_objective_gap_tolerance(f_t barrier_objective_gap_tolerance,
                                      f_t relative_gap_tolerance,
                                      bool linear_program,
                                      bool root_of_mip)
{
  if (barrier_objective_gap_tolerance > f_t(0)) { return barrier_objective_gap_tolerance; }
  if (barrier_objective_gap_tolerance < f_t(0) || !linear_program || root_of_mip) { return f_t(0); }
  return relative_gap_tolerance;
}

template <typename f_t>
bool satisfies(const iterate_residuals_t<f_t>& residuals,
               const iterate_residuals_t<f_t>& tolerance,
               bool check_objective_gap)
{
  return residuals.primal < tolerance.primal && residuals.dual < tolerance.dual &&
         residuals.complementarity < tolerance.complementarity &&
         (!check_objective_gap || residuals.objective_gap < tolerance.objective_gap);
}

// Decides when the barrier has the requested precision, and when it has to give up on a precision
// beyond the default one. With the default tolerances, meeting the default precision and
// converging are the same event, so nothing here ever stops the solve early.
template <typename f_t>
class stopping_criterion_t {
 public:
  // Iterations without progress, once the default precision is met, before giving up
  static constexpr int max_iterations_without_progress = 10;
  // Progress is a reduction of the worst residual, relative to its tolerance, by this factor
  static constexpr double progress_factor = 0.9;

  // needs_gap: the default precision includes the objective gap (quadratic objective or cones).
  // gap_requested: the user asked for a gap, so it is checked in linear programs too.
  stopping_criterion_t(const iterate_residuals_t<f_t>& requested,
                       bool needs_gap,
                       bool gap_requested)
    : requested_(requested), needs_gap_(needs_gap), checks_gap_(needs_gap || gap_requested)
  {
    const auto standard = default_stopping_tolerances<f_t>();
    beyond_default_ =
      requested.primal < standard.primal || requested.dual < standard.dual ||
      requested.complementarity < standard.complementarity ||
      (checks_gap_ && (!needs_gap_ || requested.objective_gap < standard.objective_gap));
  }

  const iterate_residuals_t<f_t>& requested() const { return requested_; }
  bool checks_objective_gap() const { return checks_gap_; }

  bool converged(const iterate_residuals_t<f_t>& residuals) const
  {
    return satisfies(residuals, requested_, checks_gap_);
  }

  bool meets_default(const iterate_residuals_t<f_t>& residuals) const
  {
    return satisfies(residuals, default_stopping_tolerances<f_t>(), needs_gap_);
  }

  // Tolerances an iterate must satisfy to be kept, and returned if the solve fails. Usually the
  // relaxed ones; an iterate of the default precision qualifies whatever the relaxed ones are.
  iterate_residuals_t<f_t> fallback(const iterate_residuals_t<f_t>& relaxed) const
  {
    if (!beyond_default_) { return relaxed; }
    const auto standard = default_stopping_tolerances<f_t>();
    return {std::max(relaxed.primal, standard.primal),
            std::max(relaxed.dual, standard.dual),
            std::max(relaxed.complementarity, standard.complementarity),
            std::max(relaxed.objective_gap, standard.objective_gap)};
  }

  // Largest residual relative to its requested tolerance
  f_t worst_ratio(const iterate_residuals_t<f_t>& residuals) const
  {
    const f_t ratio = std::max({residuals.primal / requested_.primal,
                                residuals.dual / requested_.dual,
                                residuals.complementarity / requested_.complementarity});
    return checks_gap_ ? std::max(ratio, residuals.objective_gap / requested_.objective_gap)
                       : ratio;
  }

  // Whether to return candidate rather than other when the solve ends without converging: an
  // iterate of the default precision comes first, then the smaller worst residual relative to its
  // tolerance.
  bool is_better(const iterate_residuals_t<f_t>& candidate,
                 const iterate_residuals_t<f_t>& other) const
  {
    const bool candidate_default = meets_default(candidate);
    if (candidate_default != meets_default(other)) { return candidate_default; }
    return worst_ratio(candidate) < worst_ratio(other);
  }

  // Records an iterate that did not converge
  void update(const iterate_residuals_t<f_t>& residuals)
  {
    if (!beyond_default_) { return; }
    default_met_ = default_met_ || meets_default(residuals);
    if (!default_met_) { return; }
    const f_t merit = worst_ratio(residuals);
    if (merit < f_t(progress_factor) * best_merit_) {
      best_merit_       = merit;
      without_progress_ = 0;
    } else {
      ++without_progress_;
    }
  }

  // Some iterate had the default precision: the solve can end with the best one.
  bool default_met() const { return default_met_; }

  bool stagnated() const
  {
    return default_met_ && without_progress_ >= max_iterations_without_progress;
  }

 private:
  iterate_residuals_t<f_t> requested_;
  bool needs_gap_;
  bool checks_gap_;
  bool beyond_default_;
  bool default_met_{false};
  int without_progress_{0};
  f_t best_merit_{std::numeric_limits<f_t>::infinity()};
};

}  // namespace cuopt::mathematical_optimization::barrier
