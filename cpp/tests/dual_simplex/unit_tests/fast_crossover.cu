/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Crossover clean-up modes and the hypersparse dual push: both clean-up
// modes (crossover_cleanup 0 legacy, 1 scale-aware) must reach the same
// optimum as dual simplex, after barrier and after PDLP, including on a
// degenerate LP whose costs span 1e-7 .. 1e7.

#include <utilities/common_utils.hpp>
#include <utilities/copy_helpers.hpp>

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <span>
#include <vector>

namespace cuopt::mathematical_optimization::test {
namespace {

using model_t = io::mps_data_model_t<int, double>;

// Balanced transportation LP (total supply = total demand, so degenerate)
// with log-uniform costs in [1e-7, 1e7].
model_t scaled_transportation(int supplies, int demands, unsigned seed)
{
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> log_cost(-7.0, 7.0);
  std::uniform_int_distribution<int> amount(1, 100);
  std::vector<double> supply(supplies), demand(demands, 0.0);
  double total = 0.0;
  for (auto& s : supply) {
    s = amount(gen);
    total += s;
  }
  // Spread the same total over the demands
  double left = total;
  for (int j = 0; j < demands; ++j) {
    demand[j] = j + 1 < demands ? std::floor(total / demands) : left;
    left -= demand[j];
  }
  const int n = supplies * demands;
  const int m = supplies + demands;
  std::vector<double> cost(n);
  for (auto& c : cost) {
    c = std::pow(10.0, log_cost(gen));
  }
  // CSR: supply rows i, then demand rows j; variable k = i * demands + j
  std::vector<double> values;
  std::vector<int> indices;
  std::vector<int> offsets{0};
  for (int i = 0; i < supplies; ++i) {
    for (int j = 0; j < demands; ++j) {
      values.push_back(1.0);
      indices.push_back(i * demands + j);
    }
    offsets.push_back(static_cast<int>(indices.size()));
  }
  for (int j = 0; j < demands; ++j) {
    for (int i = 0; i < supplies; ++i) {
      values.push_back(1.0);
      indices.push_back(i * demands + j);
    }
    offsets.push_back(static_cast<int>(indices.size()));
  }
  constexpr double inf = std::numeric_limits<double>::infinity();
  std::vector<double> row_lower(m), row_upper(m);
  for (int i = 0; i < supplies; ++i) {
    row_lower[i] = -inf;
    row_upper[i] = supply[i];
  }
  for (int j = 0; j < demands; ++j) {
    row_lower[supplies + j] = demand[j];
    row_upper[supplies + j] = inf;
  }
  std::vector<double> lower(n, 0.0), upper(n, inf);
  model_t model;
  model.set_csr_constraint_matrix(
    std::span<const double>(values), std::span<const int>(indices), std::span<const int>(offsets));
  model.set_constraint_lower_bounds(std::span<const double>(row_lower));
  model.set_constraint_upper_bounds(std::span<const double>(row_upper));
  model.set_objective_coefficients(std::span<const double>(cost));
  model.set_variable_lower_bounds(std::span<const double>(lower));
  model.set_variable_upper_bounds(std::span<const double>(upper));
  return model;
}

struct run_t {
  int status;
  double objective;    // as reported by the solver
  double x_objective;  // c^T x of the returned primal solution
};

run_t run(const model_t& model,
          method_t method,
          bool crossover,
          int cleanup,
          double absolute_dual_tolerance = 1e-4)
{
  const raft::handle_t handle{};
  pdlp_solver_settings_t<int, double> settings{};
  settings.method                             = method;
  settings.presolver                          = presolver_t::None;
  settings.crossover                          = crossover;
  settings.crossover_cleanup                  = cleanup;
  settings.tolerances.absolute_dual_tolerance = absolute_dual_tolerance;
  auto solution                               = solve_lp(&handle, model, settings);
  const auto x  = cuopt::host_copy(solution.get_primal_solution(), handle.get_stream());
  const auto& c = model.get_objective_coefficients();
  double cx     = 0.0;
  for (std::size_t j = 0; j < c.size() && j < x.size(); ++j) {
    cx += c[j] * x[j];
  }
  return {static_cast<int>(solution.get_termination_status()),
          solution.get_additional_termination_information().primal_objective,
          cx};
}

}  // namespace

TEST(fast_crossover, afiro_both_cleanup_modes)
{
  auto path = cuopt::test::get_rapids_dataset_root_dir() + "/linear_programming/afiro_original.mps";
  auto model = io::read_mps<int, double>(path, true);
  for (const method_t method : {method_t::Barrier, method_t::PDLP}) {
    for (int cleanup = 0; cleanup < 2; ++cleanup) {
      const auto r = run(model, method, true, cleanup);
      ASSERT_EQ(r.status, CUOPT_TERMINATION_STATUS_OPTIMAL)
        << "method " << static_cast<int>(method) << " cleanup " << cleanup;
      EXPECT_NEAR(r.objective, -464.7531, 1e-3)
        << "method " << static_cast<int>(method) << " cleanup " << cleanup;
    }
  }
}

// Optima of scaled_transportation(30, 50, seed) for seeds 1, 2 and 3, computed outside cuOpt by a
// network simplex in integer arithmetic: the amounts are integers and the costs, times 2^90, too.
constexpr double exact_optimum[] = {
  0.0032147804087933243, 0.0033501921180406568, 0.0021335510461650727};

struct variant_t {
  const char* name;
  method_t method;
  bool crossover;
  int cleanup;
};

constexpr variant_t variants[] = {
  {"dual simplex", method_t::DualSimplex, false, 1},
  {"barrier, crossover, cleanup 0", method_t::Barrier, true, 0},
  {"barrier, crossover, cleanup 1", method_t::Barrier, true, 1},
  {"PDLP, crossover, cleanup 0", method_t::PDLP, true, 0},
  {"PDLP, crossover, cleanup 1", method_t::PDLP, true, 1},
};

// The costs in the optimal solutions are between 1e-7 and 7e-5, so the simplex tolerance has to be
// well below its default of 1e-6 for the vertex to be the optimum.
TEST(fast_crossover, cost_scaled_degenerate_lp_reaches_the_exact_optimum)
{
  for (unsigned seed : {1u, 2u, 3u}) {
    const auto model     = scaled_transportation(30, 50, seed);
    const double optimum = exact_optimum[seed - 1];
    for (const auto& v : variants) {
      const auto r = run(model, v.method, v.crossover, v.cleanup, 1e-9);
      // cleanup 0 may end without an optimal basis, but then it must say so
      if (v.cleanup == 1) {
        EXPECT_EQ(r.status, CUOPT_TERMINATION_STATUS_OPTIMAL) << "seed " << seed << " " << v.name;
      }
      if (r.status == CUOPT_TERMINATION_STATUS_OPTIMAL) {
        EXPECT_NEAR(r.x_objective, optimum, 1e-9 * (1.0 + optimum))
          << "seed " << seed << " " << v.name;
      }
    }
  }
}

// With the default tolerance an Optimal vertex may be off by up to 1e-6 per unit shipped. Prints
// what each method reaches.
TEST(fast_crossover, cost_scaled_degenerate_lp_default_tolerance)
{
  for (unsigned seed : {1u, 2u, 3u}) {
    const auto model     = scaled_transportation(30, 50, seed);
    const double optimum = exact_optimum[seed - 1];
    double shipped       = 0.0;
    for (const double upper : model.get_constraint_upper_bounds()) {
      if (std::isfinite(upper)) { shipped += upper; }
    }
    for (const auto& v : variants) {
      const auto r = run(model, v.method, v.crossover, v.cleanup);
      std::printf("seed %u, %s: objective %.10e, %+.3e relative to the exact optimum\n",
                  seed,
                  v.name,
                  r.x_objective,
                  (r.x_objective - optimum) / optimum);
      if (v.cleanup == 1) {
        EXPECT_EQ(r.status, CUOPT_TERMINATION_STATUS_OPTIMAL) << "seed " << seed << " " << v.name;
      }
      if (r.status == CUOPT_TERMINATION_STATUS_OPTIMAL) {
        EXPECT_NEAR(r.x_objective, optimum, 1e-6 * shipped) << "seed " << seed << " " << v.name;
      }
    }
  }
}

}  // namespace cuopt::mathematical_optimization::test
