/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Stopping criterion of the barrier and its user parameters.

#include <barrier/stopping_criterion.hpp>
#include <mip_heuristics/crossover_settings.hpp>

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/solver_settings.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::barrier::test {

namespace {

using residuals_t = iterate_residuals_t<double>;

// The convergence test of the barrier before the parameters existed
bool old_converged(const residuals_t& r, bool needs_gap)
{
  return r.primal < 1e-8 && r.dual < 1e-8 && r.complementarity < 1e-8 &&
         (!needs_gap || r.objective_gap < 1e-6);
}

residuals_t random_residuals(std::mt19937& rng)
{
  std::uniform_real_distribution<double> exponent(-12.0, -2.0);
  return {std::pow(10.0, exponent(rng)),
          std::pow(10.0, exponent(rng)),
          std::pow(10.0, exponent(rng)),
          std::pow(10.0, exponent(rng))};
}

const residuals_t relaxed{1e-4, 1e-4, 1e-4, 1e-4};

}  // namespace

// With the default parameters every decision of the barrier is the one it made before: same
// convergence test, same tolerances for the saved iterate, and never an early stop.
TEST(barrier_stopping, defaults_decide_as_before)
{
  const pdlp_solver_settings_t<int, double> lp;
  const residuals_t requested{lp.barrier_feasibility_tolerance,
                              lp.barrier_feasibility_tolerance,
                              lp.barrier_complementarity_tolerance,
                              1e-6};
  EXPECT_EQ(lp.barrier_objective_gap_tolerance, 0.0);
  std::mt19937 rng(3);
  for (const bool needs_gap : {false, true}) {
    stopping_criterion_t<double> criterion(requested, needs_gap, false);
    const auto fallback = criterion.fallback(relaxed);
    EXPECT_EQ(fallback.primal, relaxed.primal);
    EXPECT_EQ(fallback.dual, relaxed.dual);
    EXPECT_EQ(fallback.complementarity, relaxed.complementarity);
    EXPECT_EQ(fallback.objective_gap, relaxed.objective_gap);
    for (int k = 0; k < 20000; ++k) {
      const auto r = random_residuals(rng);
      ASSERT_EQ(criterion.converged(r), old_converged(r, needs_gap));
      if (!criterion.converged(r)) { criterion.update(r); }
      ASSERT_FALSE(criterion.default_met());
      ASSERT_FALSE(criterion.stagnated());
    }
  }
}

TEST(barrier_stopping, tighter_tolerances_need_smaller_residuals)
{
  stopping_criterion_t<double> criterion({1e-10, 1e-10, 1e-11, 1e-6}, false, false);
  EXPECT_FALSE(criterion.converged({5e-9, 5e-11, 5e-12, 1.0}));
  EXPECT_FALSE(criterion.converged({5e-11, 5e-11, 5e-11, 1.0}));
  EXPECT_TRUE(criterion.converged({5e-11, 5e-11, 5e-12, 1.0}));  // gap not checked in an LP
  EXPECT_TRUE(criterion.meets_default({5e-9, 5e-9, 5e-9, 1.0}));
}

TEST(barrier_stopping, objective_gap_only_when_asked_in_a_linear_program)
{
  stopping_criterion_t<double> lp({1e-8, 1e-8, 1e-8, 1e-6}, false, false);
  EXPECT_FALSE(lp.checks_objective_gap());
  EXPECT_TRUE(lp.converged({1e-9, 1e-9, 1e-9, 0.5}));

  stopping_criterion_t<double> asked({1e-8, 1e-8, 1e-8, 1e-9}, false, true);
  EXPECT_TRUE(asked.checks_objective_gap());
  EXPECT_FALSE(asked.converged({1e-9, 1e-9, 1e-9, 1e-8}));
  EXPECT_TRUE(asked.converged({1e-9, 1e-9, 1e-9, 1e-10}));
  // The default precision of a linear program still ignores the gap
  EXPECT_TRUE(asked.meets_default({1e-9, 1e-9, 1e-9, 0.5}));
}

// The requested precision cannot be reached: once the default precision is met the solve stops
// after a fixed number of iterations without progress, never before.
TEST(barrier_stopping, gives_up_on_an_unreachable_precision)
{
  stopping_criterion_t<double> criterion({1e-16, 1e-16, 1e-16, 1e-6}, false, false);
  // Far from the default precision: no stop, however long
  for (int k = 0; k < 100; ++k) {
    criterion.update({1e-5, 1e-5, 1e-5, 1.0});
  }
  EXPECT_FALSE(criterion.default_met());
  EXPECT_FALSE(criterion.stagnated());
  // Progress keeps it going
  double r = 5e-9;
  for (int k = 0; k < 30; ++k, r *= 0.5) {
    criterion.update({r, r, r, 1.0});
    ASSERT_FALSE(criterion.stagnated()) << k;
  }
  EXPECT_TRUE(criterion.default_met());
  // Stagnation stops it: the last residual again and again
  const double last = 2 * r;
  int iterations    = 0;
  while (!criterion.stagnated() && iterations < 100) {
    criterion.update({last, last, last, 1.0});
    ++iterations;
  }
  EXPECT_EQ(iterations, stopping_criterion_t<double>::max_iterations_without_progress);
}

// The best iterate of the default precision is returned even if the relaxed tolerances are
// tighter than the default ones
TEST(barrier_stopping, fallback_accepts_the_default_precision)
{
  stopping_criterion_t<double> criterion({1e-12, 1e-12, 1e-12, 1e-6}, false, false);
  const auto fallback = criterion.fallback({1e-9, 1e-4, 1e-10, 1e-4});
  EXPECT_EQ(fallback.primal, 1e-8);
  EXPECT_EQ(fallback.dual, 1e-4);
  EXPECT_EQ(fallback.complementarity, 1e-8);
}

// The iterate to return when the solve fails: the residuals count relative to their tolerances,
// the objective gap too.
TEST(barrier_stopping, a_better_iterate_is_not_replaced_by_a_worse_one)
{
  const residuals_t requested{1e-8, 1e-8, 1e-8, 1e-6};
  const stopping_criterion_t<double> criterion(requested, false, true);
  // smaller residuals, but the objective gap went from 2e-6 to 9e-5
  const residuals_t near_solution{1e-12, 2e-8, 3e-8, 2e-6};
  const residuals_t moved_away{1e-12, 1e-8, 1e-8, 9e-5};
  EXPECT_TRUE(criterion.is_better(near_solution, moved_away));
  EXPECT_FALSE(criterion.is_better(moved_away, near_solution));
  EXPECT_FALSE(criterion.is_better(near_solution, near_solution));

  // An iterate of the default precision stays, whatever precision was asked
  const residuals_t tight{1e-12, 1e-8, 1e-8, 1e-6};
  const stopping_criterion_t<double> tighter(tight, false, true);
  const residuals_t default_precision{9e-9, 1e-12, 1e-12, 1e-9};
  const residuals_t not_default{1e-12, 5e-7, 1e-12, 1e-9};
  EXPECT_TRUE(tighter.is_better(default_precision, not_default));
  EXPECT_FALSE(tighter.is_better(not_default, default_precision));

  // Any iterate is better than none
  const double inf = std::numeric_limits<double>::infinity();
  EXPECT_TRUE(criterion.is_better(moved_away, {inf, inf, inf, inf}));
}

TEST(barrier_stopping, parameters_reject_out_of_range_values)
{
  solver_settings_t<int, double> settings;
  for (const std::string name :
       {CUOPT_BARRIER_FEASIBILITY_TOLERANCE, CUOPT_BARRIER_COMPLEMENTARITY_TOLERANCE}) {
    for (const std::string value : {"0", "-1e-8", "1e-17", "0.5", "nan", "inf"}) {
      EXPECT_THROW(settings.set_parameter_from_string(name, value), std::invalid_argument)
        << name << " " << value;
    }
    EXPECT_THROW(settings.set_parameter<double>(name, std::numeric_limits<double>::quiet_NaN()),
                 std::invalid_argument);
    EXPECT_NO_THROW(settings.set_parameter_from_string(name, "1e-10"));
  }
  for (const std::string value : {"-2", "0.5", "nan"}) {
    EXPECT_THROW(settings.set_parameter_from_string(CUOPT_BARRIER_OBJECTIVE_GAP_TOLERANCE, value),
                 std::invalid_argument)
      << value;
  }
  EXPECT_NO_THROW(settings.set_parameter_from_string(CUOPT_BARRIER_OBJECTIVE_GAP_TOLERANCE, "0"));
  EXPECT_NO_THROW(settings.set_parameter_from_string(CUOPT_BARRIER_OBJECTIVE_GAP_TOLERANCE, "-1"));
  EXPECT_FALSE(is_valid_stopping_tolerance(0.0));
  EXPECT_TRUE(is_valid_stopping_tolerance(1e-16));
  EXPECT_FALSE(is_valid_objective_gap_tolerance(std::numeric_limits<double>::quiet_NaN()));
  // -1 turns the check of a linear program off; other negative values are rejected by the solve
  EXPECT_TRUE(is_valid_objective_gap_tolerance(-1.0));
  EXPECT_FALSE(is_valid_objective_gap_tolerance(-1e-8));
  EXPECT_FALSE(is_valid_objective_gap_tolerance(-0.5));
  EXPECT_TRUE(is_valid_objective_gap_tolerance(0.0));
}

// The objective gap of a linear program is checked by default, at the relative gap tolerance
TEST(barrier_stopping, lp_objective_gap_is_checked_by_default)
{
  // automatic (0): a linear program at the relative gap tolerance
  EXPECT_EQ(requested_objective_gap_tolerance(0.0, 1e-6, true, false), 1e-6);
  EXPECT_EQ(requested_objective_gap_tolerance(0.0, 1e-4, true, false), 1e-4);
  // a quadratic objective or cones keep their own default (nothing requested)
  EXPECT_EQ(requested_objective_gap_tolerance(0.0, 1e-6, false, false), 0.0);
  // the root LP of a MIP is unchanged
  EXPECT_EQ(requested_objective_gap_tolerance(0.0, 1e-6, true, true), 0.0);
  // an explicit value wins everywhere
  EXPECT_EQ(requested_objective_gap_tolerance(1e-9, 1e-6, true, false), 1e-9);
  EXPECT_EQ(requested_objective_gap_tolerance(1e-9, 1e-6, false, true), 1e-9);
  // -1: not checked in a linear program, as before
  EXPECT_EQ(requested_objective_gap_tolerance(objective_gap_not_checked, 1e-6, true, false), 0.0);
  EXPECT_EQ(requested_objective_gap_tolerance(objective_gap_not_checked, 1e-6, false, false), 0.0);
  EXPECT_EQ(objective_gap_not_checked, -1.0);
  const pdlp_solver_settings_t<int, double> lp;
  EXPECT_EQ(lp.barrier_objective_gap_tolerance, 0.0);  // the default is the automatic check
}

TEST(barrier_stopping, parameters_reach_the_lp_and_the_mip_root)
{
  solver_settings_t<int, double> settings;
  settings.set_parameter_from_string(CUOPT_BARRIER_FEASIBILITY_TOLERANCE, "1e-10");
  settings.set_parameter_from_string(CUOPT_BARRIER_COMPLEMENTARITY_TOLERANCE, "1e-11");
  settings.set_parameter_from_string(CUOPT_BARRIER_OBJECTIVE_GAP_TOLERANCE, "1e-9");
  EXPECT_EQ(settings.get_pdlp_settings().barrier_feasibility_tolerance, 1e-10);
  EXPECT_EQ(settings.get_pdlp_settings().barrier_complementarity_tolerance, 1e-11);
  EXPECT_EQ(settings.get_pdlp_settings().barrier_objective_gap_tolerance, 1e-9);

  pdlp_solver_settings_t<int, double> root;
  mip::copy_barrier_tolerances(settings.get_mip_settings(), root);
  EXPECT_EQ(root.barrier_feasibility_tolerance, 1e-10);
  EXPECT_EQ(root.barrier_complementarity_tolerance, 1e-11);
  EXPECT_EQ(root.barrier_objective_gap_tolerance, 1e-9);

  const mip_solver_settings_t<int, double> mip_defaults;
  const pdlp_solver_settings_t<int, double> lp_defaults;
  EXPECT_EQ(mip_defaults.barrier_feasibility_tolerance, lp_defaults.barrier_feasibility_tolerance);
  EXPECT_EQ(mip_defaults.barrier_complementarity_tolerance,
            lp_defaults.barrier_complementarity_tolerance);
  EXPECT_EQ(mip_defaults.barrier_objective_gap_tolerance,
            lp_defaults.barrier_objective_gap_tolerance);
}

TEST(barrier_stopping, parameters_reach_the_lp_left_by_a_mip_presolve)
{
  solver_settings_t<int, double> settings;
  settings.set_parameter_from_string(CUOPT_BARRIER_FEASIBILITY_TOLERANCE, "1e-10");
  settings.set_parameter_from_string(CUOPT_BARRIER_COMPLEMENTARITY_TOLERANCE, "1e-11");
  settings.set_parameter_from_string(CUOPT_BARRIER_OBJECTIVE_GAP_TOLERANCE, "1e-9");
  settings.set_parameter_from_string(CUOPT_BARRIER_ADAT_DIAGONAL_SHIFT, "0");
  auto& user                         = settings.get_mip_settings();
  user.crossover_cleanup             = 0;
  user.crossover_backend             = 1;
  user.crossover_highs_cleanup       = 2;
  user.crossover_highs_library       = "libhighs.so";
  user.tolerances.absolute_tolerance = 3e-7;
  user.tolerances.relative_tolerance = 4e-9;

  const auto lp = mip::reduced_lp_settings(user);
  EXPECT_EQ(lp.method, method_t::Concurrent);
  EXPECT_FALSE(lp.dual_simplex_scale_rows);
  EXPECT_EQ(lp.tolerances.absolute_primal_tolerance, 3e-7);
  EXPECT_EQ(lp.tolerances.relative_primal_tolerance, 4e-9);
  EXPECT_EQ(lp.barrier_feasibility_tolerance, 1e-10);
  EXPECT_EQ(lp.barrier_complementarity_tolerance, 1e-11);
  EXPECT_EQ(lp.barrier_objective_gap_tolerance, 1e-9);
  EXPECT_EQ(lp.barrier_adat_diagonal_shift, 0.0);
  EXPECT_EQ(lp.crossover_cleanup, 0);
  EXPECT_EQ(lp.crossover_backend, 1);
  EXPECT_EQ(lp.crossover_highs_cleanup, 2);
  EXPECT_EQ(lp.crossover_highs_library, "libhighs.so");
}

// Relaxed acceptance of an LP iterate after a failed solve. The gap tolerance is the relaxed
// relative gap with a floor of 1e-4: a caller's tight relative_gap_tolerance (1e-6) refused a
// good saved iterate (gap 5.7e-5, worst row 2.2e-6) and the solve ended in NumericalError.
TEST(barrier_relaxed_acceptance, lp_gap_tolerance_has_a_floor)
{
  EXPECT_DOUBLE_EQ(relaxed_objective_gap_tolerance(1e-6, true), 1e-4);
  EXPECT_DOUBLE_EQ(relaxed_objective_gap_tolerance(1e-4, true), 1e-4);
  // a looser user value wins
  EXPECT_DOUBLE_EQ(relaxed_objective_gap_tolerance(1e-3, true), 1e-3);
  // a quadratic objective or cones keep the relaxed gap as given
  EXPECT_DOUBLE_EQ(relaxed_objective_gap_tolerance(1e-6, false), 1e-6);
}

TEST(barrier_relaxed_acceptance, saved_iterate_with_a_small_gap_and_fine_rows_is_accepted)
{
  const double relaxed_gap    = 1e-6;  // relative_gap_tolerance passed by the caller
  const double relaxed_primal = 1e-4;
  const double gap_tol        = relaxed_objective_gap_tolerance(relaxed_gap, true);
  // saved iterate: gap 5.7e-5, every row within 2.2e-6 -> accepted
  EXPECT_TRUE(relaxed_iterate_acceptable(5.7e-5, 2.2e-6, gap_tol, relaxed_primal));
  // current iterate of the same solve: a row violated by 7.1e-4 -> refused on the row
  EXPECT_FALSE(relaxed_iterate_acceptable(1.4e-5, 7.1e-4, gap_tol, relaxed_primal));
  // infeasible LP whose dual diverges: gap 1 with fine rows -> still refused on the gap
  EXPECT_FALSE(relaxed_iterate_acceptable(1.0, 2.2e-6, gap_tol, relaxed_primal));
  // just above the floor -> refused
  EXPECT_FALSE(relaxed_iterate_acceptable(1.1e-4, 2.2e-6, gap_tol, relaxed_primal));
}

TEST(barrier_relaxed_acceptance, lp_gap_is_relative_to_the_user_objective)
{
  // A week LP whose presolve moved most of its cost into the objective offset: user objectives
  // 960705.9 (primal) and 960681.0 (dual), presolved objectives about 1.31e5
  const double obj_constant = 829705.9;
  const double primal       = 131000.0;
  const double dual         = 130975.1;
  const double lp_gap       = barrier_relative_objective_gap(primal, dual, 1.0, obj_constant, true);
  EXPECT_NEAR(lp_gap, 24.9 / (1.0 + 960705.9), 1e-9);  // 2.6e-5
  // accepted with the default relaxed tolerances (gap floor 1e-4, worst row 2.9e-6)
  const double gap_tol = relaxed_objective_gap_tolerance(1e-6, true);
  EXPECT_TRUE(relaxed_iterate_acceptable(lp_gap, 2.9e-6, gap_tol, 1e-4));
  // the convergence criterion's denominator (the smaller, presolved objective) gave 1.9e-4,
  // which the same tolerances refuse; a quadratic program or cones keep it
  const double qp_gap = barrier_relative_objective_gap(primal, dual, 1.0, obj_constant, false);
  EXPECT_NEAR(qp_gap, 24.9 / (1.0 + 130975.1 + 24.9), 1e-9);
  EXPECT_GT(qp_gap, gap_tol);
  // a maximization (obj_scale -1) gives the same relative gap
  EXPECT_NEAR(
    barrier_relative_objective_gap(primal, dual, -1.0, obj_constant, true), lp_gap, 1e-15);
  // without an offset both definitions agree
  EXPECT_NEAR(barrier_relative_objective_gap(primal, dual, 1.0, 0.0, true),
              barrier_relative_objective_gap(primal, dual, 1.0, 0.0, false),
              1e-15);
}

TEST(barrier_stopping, lp_complementarity_is_relative_to_the_user_objective)
{
  // presolved objective 131000, user objective 960705.9 (offset 829705.9)
  const double user_primal = 960705.9;
  const double primal      = 131000.0;
  EXPECT_DOUBLE_EQ(relative_complementarity_denominator(user_primal, primal, true), 960706.9);
  // a complementarity of 50 meets the relaxed 1e-4 against the user objective (5.2e-5); the
  // smaller, presolved objective gave 3.8e-4, which a quadratic program or cones keep
  const double complementarity = 50.0;
  EXPECT_LT(complementarity / relative_complementarity_denominator(user_primal, primal, true),
            1e-4);
  EXPECT_DOUBLE_EQ(relative_complementarity_denominator(user_primal, primal, false), 131001.0);
  EXPECT_GT(complementarity / relative_complementarity_denominator(user_primal, primal, false),
            1e-4);
  // a maximization: the magnitude of the user objective
  EXPECT_DOUBLE_EQ(relative_complementarity_denominator(-user_primal, primal, true), 960706.9);
}

TEST(barrier_stopping, lp_gap_check_uses_the_user_objective)
{
  // barrier_objective_gap_tolerance 1e-4 on the week LP's last iterate: user objectives 2.6e-5
  // apart converge; the presolved-objective denominator (1.9e-4) did not
  const stopping_criterion_t<double> criterion({1e-8, 1e-8, 1e-8, 1e-4}, false, true);
  ASSERT_TRUE(criterion.checks_objective_gap());
  const double gap = barrier_relative_objective_gap(131000.0, 130975.1, 1.0, 829705.9, true);
  EXPECT_TRUE(criterion.converged({1e-12, 1e-9, 8e-9, gap}));
  const double min_gap = barrier_relative_objective_gap(131000.0, 130975.1, 1.0, 829705.9, false);
  EXPECT_FALSE(criterion.converged({1e-12, 1e-9, 8e-9, min_gap}));
}

// The term follows the units of the objective and of the right-hand side, not a single entry
TEST(barrier_primal_proximal, term_scales_with_the_lp)
{
  std::vector<double> b(200), c(300);
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = i % 2 == 0 ? 0.0 : 1.0 + i;
  }
  for (std::size_t j = 0; j < c.size(); ++j) {
    c[j] = j % 3 == 0 ? 0.0 : -0.01 * j;
  }
  const std::vector<double> none;
  const auto term = [&](const std::vector<double>& rhs, const std::vector<double>& cost) {
    return lp_primal_proximal_term<double>(1e-10, rhs, none, cost);
  };
  const auto scaled = [](std::vector<double> values, double factor) {
    for (double& value : values) {
      value *= factor;
    }
    return values;
  };
  const double rho = term(b, c);
  EXPECT_GT(rho, 0.0);
  EXPECT_NEAR(term(b, scaled(c, 1e3)) / rho, 1e3, 1e-6);
  EXPECT_NEAR(term(scaled(b, 1e3), c) / rho, 1e-3, 1e-12);

  auto loose_row = b;
  loose_row.push_back(1e12);
  auto penalty_column = c;
  penalty_column.push_back(1e8);
  EXPECT_NEAR(term(loose_row, c) / rho, 1.0, 0.05);
  EXPECT_NEAR(term(b, penalty_column) / rho, 1.0, 0.05);
}

// The same limits, as rows or as bounds, give the same term
TEST(barrier_primal_proximal, bounds_count_like_rows)
{
  const double inf = std::numeric_limits<double>::infinity();
  const std::vector<double> cost{1, 2, 3};
  const std::vector<double> rows{5, 40, 7, 300};
  const std::vector<double> half_rows{0, 40, 300};
  const std::vector<double> half_bounds{5, inf, 7};
  const double as_rows = lp_primal_proximal_term<double>(1e-10, rows, {}, cost);
  EXPECT_EQ(lp_primal_proximal_term<double>(1e-10, half_rows, half_bounds, cost), as_rows);
  EXPECT_EQ(lp_primal_proximal_term<double>(1e-10, {}, rows, cost), as_rows);
}

// A shift by a bound leaves rounding where the exact right-hand side is 0. Read as the size of the
// LP it made the term 1e15 times too large.
TEST(barrier_primal_proximal, rounding_has_no_size)
{
  const std::vector<double> cost{1};
  const auto term = [&](const std::vector<double>& b) {
    return lp_primal_proximal_term<double>(1e-10, b, {}, cost);
  };
  const double rho = term({2e6});
  EXPECT_NEAR(rho, 5e-17, 1e-29);
  EXPECT_EQ(term({2.3e-10, 2e6}), rho);
  std::vector<double> mostly_rounding(100, 2.3e-10);
  mostly_rounding.push_back(2e6);
  EXPECT_EQ(term(mostly_rounding), rho);
  EXPECT_EQ(term({1, 2e6}), rho);  // of few values the largest counts
}

TEST(barrier_primal_proximal, lps_without_a_scale)
{
  const double inf = std::numeric_limits<double>::infinity();
  const std::vector<double> zeros(5, 0.0), free(5, inf), one_entry{0, 0, -8, 0}, tiny{1e-300},
    huge{1e300};
  const auto term = [](const auto& b, const auto& upper, const auto& c) {
    return lp_primal_proximal_term<double>(1e-10, b, upper, c);
  };
  EXPECT_DOUBLE_EQ(term(zeros, free, zeros), 1e-10);           // nothing to measure
  EXPECT_DOUBLE_EQ(term(one_entry, free, zeros), 1e-10 / 8);   // no cost
  EXPECT_DOUBLE_EQ(term(zeros, one_entry, one_entry), 1e-10);  // bounds only
  EXPECT_DOUBLE_EQ(term(zeros, free, one_entry), 8e-10);       // neither side nor bound
  EXPECT_EQ(term(tiny, free, huge), 0.0);                      // overflow: no term
  EXPECT_EQ(term(huge, free, tiny), 0.0);                      // underflow
  EXPECT_EQ(lp_primal_proximal_term<double>(0.0, one_entry, free, one_entry), 0.0);
}

// A tenth of the dual residual, or of the allowed one, limits the error rho |dx| of the term
TEST(barrier_primal_proximal, term_yields_to_long_steps)
{
  EXPECT_EQ(limited_proximal_term(1e-6, 1e-3, 1e-8, 10.0), 1e-6);
  EXPECT_DOUBLE_EQ(limited_proximal_term(1e-6, 1e-3, 1e-8, 1e3), 1e-7);
  EXPECT_DOUBLE_EQ(limited_proximal_term(1e-6, 1e-15, 1e-8, 1.0), 1e-9);
  EXPECT_EQ(limited_proximal_term(1e-6, 1e-15, 1e-8, 0.0), 1e-6);  // no step, no error
  EXPECT_EQ(limited_proximal_term(0.0, 1e-3, 1e-8, 1e9), 0.0);
}

TEST(barrier_direction_retry, shifts_grow_by_two_orders)
{
  EXPECT_EQ(max_direction_retries, 3);
  EXPECT_DOUBLE_EQ(adat_retry_shift(0), 1e-10);
  EXPECT_NEAR(adat_retry_shift(1), 1e-8, 1e-22);
  EXPECT_NEAR(adat_retry_shift(2), 1e-6, 1e-20);
}

TEST(barrier_direction_retry, test_hook_is_off_unless_set)
{
  EXPECT_FALSE(barrier_test_hooks.direction_failure.active());
  const direction_failure_hook_t hook{133, 2};
  EXPECT_TRUE(hook.active());
  EXPECT_TRUE(hook.fails_in(133));
  EXPECT_FALSE(hook.fails_in(134));
  const direction_failure_hook_t every{5, 1, true};
  EXPECT_TRUE(every.active());
  EXPECT_FALSE(every.fails_in(4));
  EXPECT_TRUE(every.fails_in(5));
  EXPECT_TRUE(every.fails_in(500));
}

TEST(barrier_direction_retry, consecutive_retried_iterations_are_capped)
{
  EXPECT_EQ(max_consecutive_retried_iterations, 5);
  direction_retry_budget_t b;
  for (int it = 0; it < 5; ++it) {
    EXPECT_EQ(b.limit(), direction_retry_limit_t::none) << it;
    b.retried();
    b.iteration_done();
  }
  EXPECT_EQ(b.limit(), direction_retry_limit_t::consecutive_iterations);
  EXPECT_STREQ(to_string(b.limit()), "consecutive retried iterations");
}

TEST(barrier_direction_retry, a_clean_iteration_resets_the_consecutive_count)
{
  direction_retry_budget_t b;
  for (int it = 0; it < 4; ++it) {
    b.retried();
    b.iteration_done();
  }
  b.iteration_done();  // no retry
  EXPECT_EQ(b.consecutive_iterations, 0);
  EXPECT_EQ(b.total_retries, 4);
  for (int it = 0; it < 4; ++it) {
    b.retried();
    b.iteration_done();
  }
  EXPECT_EQ(b.limit(), direction_retry_limit_t::none);
}

TEST(barrier_direction_retry, total_retries_of_the_solve_are_capped)
{
  EXPECT_EQ(max_total_direction_retries, 20);
  direction_retry_budget_t b;
  // retried iterations apart: the consecutive cap never fires, the total one does
  for (int k = 0; k < 20; ++k) {
    EXPECT_EQ(b.limit(), direction_retry_limit_t::none) << k;
    b.retried();
    b.iteration_done();
    b.iteration_done();
  }
  EXPECT_EQ(b.limit(), direction_retry_limit_t::total_retries);
  EXPECT_STREQ(to_string(b.limit()), "total retries");
}

TEST(barrier_direction_retry, several_retries_in_one_iteration_count_once_as_retried)
{
  direction_retry_budget_t b;
  b.retried();
  b.retried();
  b.retried();
  b.iteration_done();
  EXPECT_EQ(b.consecutive_iterations, 1);
  EXPECT_EQ(b.total_retries, 3);
}

TEST(barrier_divergence, geometric_dual_residual_growth_stops_the_barrier)
{
  // Relative dual residual of the 168 h week LP that ran into the time limit: 6.9e-8 until
  // iteration 46, then about 8 orders of magnitude every 40 iterations (5e129 at iteration 719)
  residual_divergence_t<double> d;
  for (double r : {1.0, 3e-2, 1e-4, 2e-6, 6.9e-8}) {
    EXPECT_FALSE(d.update(r));
  }
  EXPECT_FALSE(d.update(7.1e-5));
  EXPECT_FALSE(d.update(2.4e-2));
  EXPECT_FALSE(d.update(0.94));  // not above max(1, 1e6 x 6.9e-8) yet
  int stop_at = -1;
  double r    = 0.94;
  for (int k = 1; k <= 100; ++k) {
    r *= 1.6;  // ~8 orders of magnitude in 40 iterations
    if (d.update(r)) {
      stop_at = k;
      break;
    }
  }
  // the first iteration above 1 counts: window iterations later it stops
  EXPECT_EQ(stop_at, residual_divergence_t<double>::window);
  EXPECT_DOUBLE_EQ(d.best(), 6.9e-8);
}

TEST(barrier_divergence, non_finite_or_huge_residual_stops_at_once)
{
  residual_divergence_t<double> a;
  EXPECT_TRUE(a.update(std::numeric_limits<double>::quiet_NaN()));
  residual_divergence_t<double> b;
  EXPECT_TRUE(b.update(std::numeric_limits<double>::infinity()));
  residual_divergence_t<double> c;
  EXPECT_FALSE(c.update(1e-3));
  EXPECT_TRUE(c.update(1e31));
}

TEST(barrier_divergence, converging_and_bumpy_residuals_never_stop)
{
  // A feasible LP: the residual starts above 1 and falls, with bumps of a few orders of
  // magnitude on the way (a short-step iteration, a refactorization)
  residual_divergence_t<double> d;
  double r = 50.0;
  for (int k = 0; k < 200; ++k) {
    const double bump = (k % 17 == 5) ? 1e3 : 1.0;
    EXPECT_FALSE(d.update(r * bump)) << "iteration " << k;
    r = std::max(r * 0.7, 1e-12);
  }
  // A residual stuck near its starting value (no progress, not divergence) is left to the
  // other stopping rules
  residual_divergence_t<double> s;
  for (int k = 0; k < 100; ++k) {
    EXPECT_FALSE(s.update(5.0));
  }
  // Below 1 nothing counts, even a million times above the best value
  residual_divergence_t<double> m;
  EXPECT_FALSE(m.update(1e-12));
  for (int k = 0; k < 100; ++k) {
    EXPECT_FALSE(m.update(0.5));
  }
}

TEST(barrier_divergence, a_recovery_restarts_the_window)
{
  residual_divergence_t<double> d;
  EXPECT_FALSE(d.update(1e-8));
  for (int k = 0; k < residual_divergence_t<double>::window - 1; ++k) {
    EXPECT_FALSE(d.update(10.0));
  }
  EXPECT_FALSE(d.update(1e-3));  // back down: the count restarts
  EXPECT_EQ(d.iterations_above(), 0);
  for (int k = 0; k < residual_divergence_t<double>::window - 1; ++k) {
    EXPECT_FALSE(d.update(10.0));
  }
  EXPECT_TRUE(d.update(10.0));
}

TEST(barrier_divergence, test_hook_is_off_unless_set)
{
  EXPECT_FALSE(barrier_test_hooks.dual_residual_growth.active());
  EXPECT_DOUBLE_EQ(barrier_test_hooks.dual_residual_growth.apply(7, 0.25), 0.25);
  const dual_residual_growth_hook_t h{3, 1e10};
  ASSERT_TRUE(h.active());
  EXPECT_DOUBLE_EQ(h.apply(2, 0.5), 0.5);
  EXPECT_DOUBLE_EQ(h.apply(3, 0.5), 0.5e10);
  EXPECT_DOUBLE_EQ(h.apply(4, 0.5), 0.5e20);
}

}  // namespace cuopt::mathematical_optimization::barrier::test
