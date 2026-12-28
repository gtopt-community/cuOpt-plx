/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <dual_simplex/crossover.hpp>
#include <utilities/user_interrupt.hpp>

#include <dual_simplex/basis_solves.hpp>
#include <dual_simplex/basis_updates.hpp>
#include <dual_simplex/dual_residual_tolerance.hpp>
#include <dual_simplex/highs_crossover_backend.hpp>
#include <dual_simplex/initial_basis.hpp>
#include <dual_simplex/phase2.hpp>
#include <dual_simplex/primal.hpp>
#include <dual_simplex/push_ratio_test.hpp>
#include <dual_simplex/solve.hpp>
#include <math_optimization/tic_toc.hpp>

#include <raft/core/nvtx.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

namespace cuopt::mathematical_optimization::simplex {

namespace {

crossover_status_t return_to_status(int status)
{
  if (status == TIME_LIMIT_RETURN) {
    return crossover_status_t::TIME_LIMIT;
  } else if (status == CONCURRENT_HALT_RETURN) {
    return crossover_status_t::CONCURRENT_LIMIT;
  } else {
    return crossover_status_t::NUMERICAL_ISSUES;
  }
}

template <typename i_t, typename f_t>
void verify_basis(i_t m, i_t n, const std::vector<variable_status_t>& vstatus)
{
  i_t num_basic      = 0;
  i_t num_nonbasic   = 0;
  i_t num_superbasic = 0;
  {
    for (i_t j = 0; j < n; ++j) {
      if (vstatus[j] == variable_status_t::BASIC) {
        num_basic++;
      } else if (vstatus[j] == variable_status_t::NONBASIC_LOWER ||
                 vstatus[j] == variable_status_t::NONBASIC_UPPER ||
                 vstatus[j] == variable_status_t::NONBASIC_FREE ||
                 vstatus[j] == variable_status_t::NONBASIC_FIXED) {
        num_nonbasic++;
      } else {
        num_superbasic++;
      }
    }
  }
  assert(num_nonbasic == n - m);
  assert(num_basic == m);
  assert(num_superbasic == 0);
}

template <typename i_t, typename f_t>
void compare_vstatus_with_lists(i_t m,
                                i_t n,
                                const std::vector<i_t>& basic_list,
                                const std::vector<i_t>& nonbasic_list,
                                const std::vector<variable_status_t>& vstatus)
{
  for (i_t k = 0; k < m; ++k) {
    const i_t j = basic_list[k];
    assert(vstatus[j] == variable_status_t::BASIC);
  }
  for (i_t k = 0; k < std::min(static_cast<i_t>(nonbasic_list.size()), n - m); ++k) {
    const i_t j = nonbasic_list[k];
    assert(vstatus[j] == variable_status_t::NONBASIC_LOWER ||
           vstatus[j] == variable_status_t::NONBASIC_UPPER ||
           vstatus[j] == variable_status_t::NONBASIC_FREE ||
           vstatus[j] == variable_status_t::NONBASIC_FIXED);
  }
}

template <typename i_t, typename f_t>
f_t dual_infeasibility(const lp_problem_t<i_t, f_t>& lp,
                       const simplex_solver_settings_t<i_t, f_t>& settings,
                       const std::vector<variable_status_t>& vstatus,
                       const std::vector<f_t>& z)
{
  raft::common::nvtx::range scope("DualSimplex::dual_infeasibility");
  const i_t n             = lp.num_cols;
  const i_t m             = lp.num_rows;
  i_t num_infeasible      = 0;
  f_t sum_infeasible      = 0.0;
  const f_t tight_tol     = settings.dual_tol;
  i_t lower_bound_inf     = 0;
  i_t upper_bound_inf     = 0;
  i_t free_inf            = 0;
  i_t non_basic_lower_inf = 0;
  i_t non_basic_upper_inf = 0;

  for (i_t j = 0; j < n; ++j) {
    if (vstatus[j] == variable_status_t::NONBASIC_FIXED) {
      continue;  // Is it correct to ignore fixed variables?
    }
    if (lp.upper[j] == inf && lp.lower[j] > -inf && z[j] < -tight_tol) {
      // -inf < l_j <= x_j < inf, so need z_j > 0 to be feasible
      num_infeasible++;
      sum_infeasible += std::abs(z[j]);
      settings.log.debug("lower bound infeasible %d z %e lower %e upper %e vstatus %d\n",
                         j,
                         z[j],
                         lp.lower[j],
                         lp.upper[j],
                         static_cast<int>(vstatus[j]));
      lower_bound_inf++;
    } else if (lp.lower[j] == -inf && lp.upper[j] < inf && z[j] > tight_tol) {
      // -inf < x_j <= u_j < inf, so need z_j < 0 to be feasible
      num_infeasible++;
      sum_infeasible += std::abs(z[j]);
      settings.log.debug("upper bound infeasible %d z %e lower %e upper %e vstatus %d\n",
                         j,
                         z[j],
                         lp.lower[j],
                         lp.upper[j],
                         static_cast<int>(vstatus[j]));
      upper_bound_inf++;
    } else if (lp.lower[j] == -inf && lp.upper[j] == inf && z[j] > tight_tol) {
      // -inf < x_j < inf, so need z_j = 0 to be feasible
      num_infeasible++;
      sum_infeasible += std::abs(z[j]);
      free_inf++;
    } else if (lp.lower[j] == -inf && lp.upper[j] == inf && z[j] < -tight_tol) {
      // -inf < x_j < inf, so need z_j = 0 to be feasible
      num_infeasible++;
      sum_infeasible += std::abs(z[j]);
      free_inf++;
    } else if (vstatus[j] == variable_status_t::NONBASIC_LOWER && z[j] < -tight_tol) {
      num_infeasible++;
      sum_infeasible += std::abs(z[j]);
      non_basic_lower_inf++;
      settings.log.debug(
        "nonbasic lower infeasible %d z %e lower %e upper %e\n", j, z[j], lp.lower[j], lp.upper[j]);
    } else if (vstatus[j] == variable_status_t::NONBASIC_UPPER && z[j] > tight_tol) {
      num_infeasible++;
      sum_infeasible += std::abs(z[j]);
      non_basic_upper_inf++;
    }
  }
  settings.log.debug(
    "num infeasible %d lower_bound_inf %d upper_bound_inf %d free_inf %d non_basic_lower_inf %d "
    "non_basic_upper_inf %d\n",
    num_infeasible,
    lower_bound_inf,
    upper_bound_inf,
    free_inf,
    non_basic_lower_inf,
    non_basic_upper_inf);

  return sum_infeasible;
}

template <typename i_t, typename f_t>
f_t primal_infeasibility(const lp_problem_t<i_t, f_t>& lp,
                         const simplex_solver_settings_t<i_t, f_t>& settings,
                         const std::vector<variable_status_t>& vstatus,
                         const std::vector<f_t>& x)
{
  const i_t n              = lp.num_cols;
  f_t primal_inf           = 0;
  constexpr bool verbose   = false;
  constexpr f_t infeas_tol = 1e-3;
  const f_t primal_tol     = settings.primal_tol;
  for (i_t j = 0; j < n; ++j) {
    if (x[j] < lp.lower[j] - primal_tol) {
      // x_j < l_j - tol => violation exceeds per-variable threshold
      const f_t infeas = -x[j] + lp.lower[j];
      primal_inf += infeas;
      if (verbose && infeas > infeas_tol) {
        settings.log.debug("x %d infeas %e lo %e val %e up %e vstatus %hhd\n",
                           j,
                           infeas,
                           lp.lower[j],
                           x[j],
                           lp.upper[j],
                           vstatus[j]);
      }
    }
    if (x[j] > lp.upper[j] + primal_tol) {
      // x_j > u_j + tol => violation exceeds per-variable threshold
      const f_t infeas = x[j] - lp.upper[j];
      primal_inf += infeas;
      if (verbose && infeas > infeas_tol) {
        settings.log.debug("x %d infeas %e lo %e val %e up %e vstatus %hhd\n",
                           j,
                           infeas,
                           lp.lower[j],
                           x[j],
                           lp.upper[j],
                           vstatus[j]);
      }
    }
  }
  return primal_inf;
}

template <typename i_t, typename f_t>
f_t dual_residual(const lp_problem_t<i_t, f_t>& lp, const lp_solution_t<i_t, f_t>& solution)
{
  std::vector<f_t> dual_residual = solution.z;
  const i_t n                    = lp.num_cols;
  // dual_residual <- z - c
  for (i_t j = 0; j < n; j++) {
    dual_residual[j] -= lp.objective[j];
  }
  // dual_residual <- 1.0*A'*y + 1.0*(z - c)
  matrix_transpose_vector_multiply(lp.A, 1.0, solution.y, 1.0, dual_residual);
  return vector_norm_inf<i_t, f_t>(dual_residual);
}

template <typename i_t, typename f_t>
bool dual_residual_ok(const lp_problem_t<i_t, f_t>& lp,
                      const simplex_solver_settings_t<i_t, f_t>& settings,
                      const lp_solution_t<i_t, f_t>& solution)
{
  return dual_residual_within_tolerance<i_t, f_t>(
    lp.A, lp.objective, solution.y, solution.z, dual_residual(lp, solution), settings.dual_tol);
}

template <typename i_t, typename f_t>
f_t max_reduced_cost_violation(const lp_problem_t<i_t, f_t>& lp,
                               const simplex_solver_settings_t<i_t, f_t>& settings,
                               const lp_solution_t<i_t, f_t>& solution)
{
  f_t max_viol = 0.0;
  const i_t n  = lp.num_cols;
  for (i_t j = 0; j < n; ++j) {
    const bool has_lower = lp.lower[j] > -inf;
    const bool has_upper = lp.upper[j] < inf;
    if (has_lower && has_upper) {
      if (std::abs(lp.upper[j] - lp.lower[j]) <= settings.fixed_tol) { continue; }
      const f_t mid = 0.5 * (lp.lower[j] + lp.upper[j]);
      max_viol      = solution.x[j] <= mid ? std::max(max_viol, -solution.z[j])
                                           : std::max(max_viol, solution.z[j]);
    } else if (has_lower) {
      max_viol = std::max(max_viol, -solution.z[j]);
    } else if (has_upper) {
      max_viol = std::max(max_viol, solution.z[j]);
    } else {
      max_viol = std::max(max_viol, std::abs(solution.z[j]));
    }
  }
  return std::max(max_viol, f_t(0.0));
}

template <typename i_t, typename f_t>
f_t max_dual_violation(const lp_problem_t<i_t, f_t>& lp,
                       const simplex_solver_settings_t<i_t, f_t>& settings,
                       const lp_solution_t<i_t, f_t>& solution)
{
  return std::max(dual_residual(lp, solution), max_reduced_cost_violation(lp, settings, solution));
}

template <typename i_t, typename f_t>
bool is_dual_feasible(const lp_problem_t<i_t, f_t>& lp,
                      const simplex_solver_settings_t<i_t, f_t>& settings,
                      const lp_solution_t<i_t, f_t>& solution)
{
  return max_reduced_cost_violation(lp, settings, solution) <= settings.dual_tol &&
         dual_residual_ok(lp, settings, solution);
}

// Room of the reduced cost zj of a nonbasic variable that moves by dz, or nothing when it can not
// block
template <typename f_t>
std::optional<f_t> dual_push_room(variable_status_t status, f_t zj, f_t dz)
{
  if (std::abs(dz) <= push_ratio_test_t<int, f_t>::zero_rate) { return std::nullopt; }
  switch (status) {
    case variable_status_t::NONBASIC_LOWER: return dz < 0 ? std::optional<f_t>(zj) : std::nullopt;
    case variable_status_t::NONBASIC_UPPER: return dz > 0 ? std::optional<f_t>(-zj) : std::nullopt;
    case variable_status_t::NONBASIC_FREE: return dz > 0 ? -zj : zj;
    default: return std::nullopt;
  }
}

template <typename i_t, typename f_t>
void compute_dual_solution_from_basis(const lp_problem_t<i_t, f_t>& lp,
                                      basis_update_mpf_t<i_t, f_t>& ft,
                                      const std::vector<i_t>& basic_list,
                                      const std::vector<i_t>& nonbasic_list,
                                      std::vector<f_t>& y,
                                      std::vector<f_t>& z)
{
  const i_t m = lp.num_rows;
  const i_t n = lp.num_cols;

  std::vector<f_t> cB(m);
  for (i_t k = 0; k < m; ++k) {
    const i_t j = basic_list[k];
    cB[k]       = lp.objective[j];
  }
  sparse_vector_t<i_t, f_t> cB_sparse(cB);
  sparse_vector_t<i_t, f_t> y_sparse(m, 1);
  ft.b_transpose_solve(cB_sparse, y_sparse);
  y_sparse.to_dense(y);

  // We want A'y + z = c
  // A = [ B N ]
  // B' y = c_B, z_B = 0
  // N' y + z_N = c_N
  z.resize(n);
  // zN = cN - N'*y
  for (i_t k = 0; k < n - m; k++) {
    const i_t j = nonbasic_list[k];
    // z_j <- c_j
    z[j] = lp.objective[j];

    // z_j <- z_j - A(:, j)'*y
    const i_t col_start = lp.A.col_start[j];
    const i_t col_end   = lp.A.col_start[j + 1];
    f_t dot             = 0.0;
    for (i_t p = col_start; p < col_end; ++p) {
      dot += lp.A.x[p] * y[lp.A.i[p]];
    }
    z[j] -= dot;
  }
  // zB = 0
  for (i_t k = 0; k < m; ++k) {
    z[basic_list[k]] = 0.0;
  }
}

template <typename i_t, typename f_t>
i_t dual_push(const lp_problem_t<i_t, f_t>& lp,
              const csr_matrix_t<i_t, f_t>& Arow,
              const simplex_solver_settings_t<i_t, f_t>& settings,
              f_t start_time,
              lp_solution_t<i_t, f_t>& solution,
              basis_update_mpf_t<i_t, f_t>& ft,
              std::vector<i_t>& basic_list,
              std::vector<i_t>& nonbasic_list,
              std::vector<i_t>& superbasic_list,
              std::vector<variable_status_t>& vstatus,
              i_t* out_pushes = nullptr)
{
  const i_t m = lp.num_rows;
  const i_t n = lp.num_cols;

  superbasic_list.clear();
  std::vector<i_t> superbasic_list_index;
  for (i_t k = 0; k < m; ++k) {
    const i_t j       = basic_list[k];
    const f_t zj      = solution.z[j];
    constexpr f_t tol = 1e-6;
    if (std::abs(zj) > tol) {
      superbasic_list.push_back(j);
      superbasic_list_index.push_back(k);
    }
  }

  for (i_t k = 0; k < n - m; ++k) {
    const i_t j       = nonbasic_list[k];
    const f_t zj      = solution.z[j];
    constexpr f_t tol = 1e-3;
    if (vstatus[j] == variable_status_t::NONBASIC_LOWER && zj < -tol) {
      settings.log.debug("infeasible z %d on lower. zj %e xj %e lo %e up %e\n",
                         j,
                         zj,
                         solution.x[j],
                         lp.lower[j],
                         lp.upper[j]);
    } else if (vstatus[j] == variable_status_t::NONBASIC_UPPER && zj > tol) {
      settings.log.debug("infeasible z %d on upper. zj %e xj %e lo %e up %e\n",
                         j,
                         zj,
                         solution.x[j],
                         lp.lower[j],
                         lp.upper[j]);
    } else if (vstatus[j] == variable_status_t::NONBASIC_FREE && std::abs(zj) > tol) {
      settings.log.debug("infeasible z %d free. zj %e\n", j, zj);
    }
  }

  i_t total_superbasics = superbasic_list.size();
  settings.log.debug("Dual push: superbasics %ld\n", total_superbasics);
  verify_basis<i_t, f_t>(m, n, vstatus);
  compare_vstatus_with_lists<i_t, f_t>(m, n, basic_list, nonbasic_list, vstatus);

  std::vector<f_t>& z       = solution.z;
  std::vector<f_t>& y       = solution.y;
  const std::vector<f_t>& x = solution.x;
  i_t num_pushes            = 0;
  std::vector<f_t> delta_zN(n - m);
  std::vector<f_t> delta_expanded(n, 0.0);  // sparse path: A^T delta_y, zero between pushes
  std::vector<f_t> delta_y_dense;        // workspace for dense path (delta_y is not sparse enough)
  std::vector<i_t> touched;              // sparse path: columns of A^T delta_y
  std::vector<char> touched_mark(n, 0);  // sparse path: column listed in touched
  // nonbasic_position[j] = k when nonbasic_list[k] = j, else -1
  std::vector<i_t> nonbasic_position(n, -1);
  auto rebuild_nonbasic_position = [&]() {
    std::fill(nonbasic_position.begin(), nonbasic_position.end(), -1);
    for (i_t k = 0; k < n - m; ++k) {
      nonbasic_position[nonbasic_list[k]] = k;
    }
  };
  rebuild_nonbasic_position();
  while (superbasic_list.size() > 0) {
    const i_t s                   = superbasic_list.back();
    const i_t basic_leaving_index = superbasic_list_index.back();

    // Remove superbasic variable
    superbasic_list.pop_back();
    superbasic_list_index.pop_back();

    f_t delta_zs = -z[s];
    sparse_vector_t<i_t, f_t> es_sparse(m, 1);
    es_sparse.i[0] = basic_leaving_index;
    es_sparse.x[0] = -delta_zs;

    // B^T delta_y = -delta_zs*es
    sparse_vector_t<i_t, f_t> delta_y_sparse(m, 1);
    sparse_vector_t<i_t, f_t> UTsol_sparse(m, 1);
    ft.b_transpose_solve(es_sparse, delta_y_sparse, UTsol_sparse);

    // We solved B^T delta_y = -delta_zs*es, but for the update we need
    // U^T*etilde = es.
    // We have that B^T = U^T*L^T so B^T delta_y = U^T*etilde = -delta_zs*es
    // So we need to divide by -delta_zs
    for (i_t k = 0; k < UTsol_sparse.i.size(); ++k) {
      UTsol_sparse.x[k] /= -delta_zs;
    }

    // delta_zN = -N^T delta_y
    // Choose sparse vs dense method by delta_y sparsity (match dual simplex: sparse if <= 30% nnz)
    const bool use_sparse = (delta_y_sparse.i.size() * 1.0 / m) <= 0.3;

    if (use_sparse) {
      // Hypersparse push: only the columns that the rows of delta_y touch
      // have dz_j != 0, so the product, the ratio test and the z update
      // run over that pattern (O(touched)) instead of over all n - m
      // nonbasics. Same choices as the dense path.
      touched.clear();
      for (i_t nnz_idx = 0; nnz_idx < static_cast<i_t>(delta_y_sparse.i.size()); ++nnz_idx) {
        const i_t row       = delta_y_sparse.i[nnz_idx];
        const f_t val       = delta_y_sparse.x[nnz_idx];
        const i_t row_start = Arow.row_start[row];
        const i_t row_end   = Arow.row_start[row + 1];
        for (i_t p = row_start; p < row_end; ++p) {
          const i_t col = Arow.j[p];
          if (!touched_mark[col]) {
            touched_mark[col] = 1;
            touched.push_back(col);
          }
          delta_expanded[col] += Arow.x[p] * val;
        }
      }
    } else {
      delta_y_sparse.to_dense(delta_y_dense);
      for (i_t k = 0; k < n - m; ++k) {
        const i_t j       = nonbasic_list[k];
        f_t dot           = 0.0;
        const i_t c_start = lp.A.col_start[j];
        const i_t c_end   = lp.A.col_start[j + 1];
        for (i_t p = c_start; p < c_end; ++p) {
          dot += lp.A.x[p] * delta_y_dense[lp.A.i[p]];
        }
        delta_zN[k] = -dot;
      }
    }
    auto for_each_dz = [&](auto&& visit) {
      if (use_sparse) {
        for (const i_t j : touched) {
          if (nonbasic_position[j] >= 0) { visit(nonbasic_position[j], -delta_expanded[j]); }
        }
      } else {
        for (i_t k = 0; k < n - m; ++k) {
          visit(k, delta_zN[k]);
        }
      }
    };
    push_ratio_test_t<i_t, f_t> ratio_test(settings.dual_tol);
    for_each_dz([&](i_t k, f_t dz) {
      const i_t j = nonbasic_list[k];
      if (const auto room = dual_push_room(vstatus[j], z[j], dz)) {
        ratio_test.bound_step(*room, dz);
      }
    });
    for_each_dz([&](i_t k, f_t dz) {
      const i_t j = nonbasic_list[k];
      if (const auto room = dual_push_room(vstatus[j], z[j], dz)) {
        ratio_test.choose(*room, dz, k);
      }
    });
    const f_t step_length             = ratio_test.step_length;
    const i_t nonbasic_entering_index = ratio_test.blocking;
    const i_t entering_index =
      nonbasic_entering_index == -1 ? -1 : nonbasic_list[nonbasic_entering_index];
    assert(step_length >= 0);

    // y <- y + step_length * delta_y
    // Optimized: Only update non-zero elements from sparse representation
    for (i_t nnz_idx = 0; nnz_idx < static_cast<i_t>(delta_y_sparse.i.size()); ++nnz_idx) {
      const i_t i = delta_y_sparse.i[nnz_idx];
      y[i] += step_length * delta_y_sparse.x[nnz_idx];
    }

    // z <- z + step_length * delta z
    if (use_sparse) {
      for (const i_t j : touched) {
        if (nonbasic_position[j] >= 0) { z[j] += step_length * (-delta_expanded[j]); }
        delta_expanded[j] = 0.0;
        touched_mark[j]   = 0;
      }
    } else {
      for (i_t k = 0; k < n - m; ++k) {
        const i_t j = nonbasic_list[k];
        z[j] += step_length * delta_zN[k];
      }
    }
    z[s] += step_length * delta_zs;

    if (entering_index != -1) {
      // Update the basis
      assert(std::abs(z[entering_index]) < 1e-4);
      z[entering_index] = 0.0;
      assert(basic_list[basic_leaving_index] == s);
      basic_list[basic_leaving_index]        = entering_index;
      nonbasic_list[nonbasic_entering_index] = s;
      nonbasic_position[entering_index]      = -1;
      nonbasic_position[s]                   = nonbasic_entering_index;
      // Set vstatus
      vstatus[entering_index] = variable_status_t::BASIC;
      const f_t lower_slack   = x[s] - lp.lower[s];
      const f_t upper_slack   = lp.upper[s] - x[s];
      constexpr f_t tol       = 1e-6;
      const f_t fixed_tol     = settings.fixed_tol;
      if (std::abs(lp.lower[s] - lp.upper[s]) < fixed_tol) {
        vstatus[s] = variable_status_t::NONBASIC_FIXED;
      } else if (lower_slack < tol && lp.lower[s] > -inf) {
        vstatus[s] = variable_status_t::NONBASIC_LOWER;
      } else if (upper_slack < tol && lp.upper[s] < inf) {
        vstatus[s] = variable_status_t::NONBASIC_UPPER;
      } else if (upper_slack < lower_slack) {
        vstatus[s] = variable_status_t::NONBASIC_UPPER;
      } else {
        vstatus[s] = variable_status_t::NONBASIC_LOWER;
      }
#ifdef PARANOID
      printf(
        "Set superbasic %d to nonbasic with status %d. lower %e x %e upper %e gap %e zj %e infeas "
        "%d\n",
        s,
        vstatus[s],
        lp.lower[s],
        x[s],
        lp.upper[s],
        lp.upper[s] - lp.lower[s],
        z[s],
        vstatus[s] == variable_status_t::NONBASIC_LOWER
          ? z[s] < -1e-6
          : (vstatus[s] == variable_status_t::NONBASIC_UPPER ? z[s] > 1e-6 : 0));
#endif
      // Refactor or Update
      bool should_refactor = ft.gtlu_active()
                               ? (ft.gtlu_refactor_due(settings.gtlu_refactor_growth) ||
                                  ft.num_updates() > 10 * settings.refactor_frequency)
                               : (ft.num_updates() > settings.refactor_frequency);
      if (!should_refactor) {
        sparse_vector_t<i_t, f_t> abar_sparse(lp.A, entering_index);
        sparse_vector_t<i_t, f_t> utilde_sparse(m, 1);
        ft.l_solve_for_update(abar_sparse, utilde_sparse);
        i_t recommend_refactor = ft.update(utilde_sparse, UTsol_sparse, basic_leaving_index);
        should_refactor        = recommend_refactor == 1;
      }

      if (should_refactor) {
        i_t deficient_repaired = 0;
        const i_t rank         = ft.refactor_basis(lp.A,
                                           settings,
                                           lp.lower,
                                           lp.upper,
                                           start_time,
                                           basic_list,
                                           nonbasic_list,
                                           vstatus,
                                           deficient_repaired,
                                           &superbasic_list);
        if (rank < 0) { return rank; }
        if (rank > 0) {
          settings.log.printf("Failed to factorize basis. rank %d m %d\n", rank, m);
          return -1;
        }
        rebuild_nonbasic_position();  // basis_repair swapped nonbasics
        // Reordering the basic list (native) or repairing it invalidates
        // the superbasic list index, so we need to update it
        superbasic_list.clear();
        superbasic_list_index.clear();
        for (i_t k = 0; k < m; ++k) {
          const i_t j       = basic_list[k];
          const f_t zj      = solution.z[j];
          constexpr f_t tol = 1e-6;
          if (std::abs(zj) > tol) {
            superbasic_list.push_back(j);
            superbasic_list_index.push_back(k);
          }
        }
      }

    } else {
      // Basis remains unchanged
    }

    num_pushes++;
    if (num_pushes % settings.iteration_log_frequency == 0 || superbasic_list.size() == 0) {
      settings.log.printf(
        "%d of %d dual pushes in %.2fs\n", num_pushes, total_superbasics, toc(start_time));
    }
    if (toc(start_time) > settings.time_limit) {
      settings.log.printf("Crossover time exceeded\n");
      return TIME_LIMIT_RETURN;
    }
    if (cuopt::halt_requested(settings)) {
      if (!settings.inside_mip) { settings.log.printf("Concurrent halt\n"); }
      return CONCURRENT_HALT_RETURN;
    }
  }

  verify_basis<i_t, f_t>(m, n, vstatus);

  std::vector<f_t> y_test;
  std::vector<f_t> z_test;
  compute_dual_solution_from_basis(lp, ft, basic_list, nonbasic_list, y_test, z_test);

  solution.y = y_test;
  solution.z = z_test;
  solution.iterations += num_pushes;
  if (out_pushes != nullptr) { *out_pushes = num_pushes; }

  return 0;
}

template <typename i_t, typename f_t>
f_t primal_residual(const lp_problem_t<i_t, f_t>& lp, const lp_solution_t<i_t, f_t>& solution)
{
  std::vector<f_t> primal_residual = lp.rhs;
  matrix_vector_multiply(lp.A, 1.0, solution.x, -1.0, primal_residual);
  return vector_norm_inf<i_t, f_t>(primal_residual);
}

template <typename i_t, typename f_t>
f_t max_primal_violation(const lp_problem_t<i_t, f_t>& lp, const lp_solution_t<i_t, f_t>& solution)
{
  f_t max_viol = primal_residual(lp, solution);
  const i_t n  = lp.num_cols;
  for (i_t j = 0; j < n; ++j) {
    if (lp.lower[j] > -inf) { max_viol = std::max(max_viol, lp.lower[j] - solution.x[j]); }
    if (lp.upper[j] < inf) { max_viol = std::max(max_viol, solution.x[j] - lp.upper[j]); }
  }
  return std::max(max_viol, f_t(0.0));
}

template <typename i_t, typename f_t>
void find_primal_superbasic_variables(const lp_problem_t<i_t, f_t>& lp,
                                      const simplex_solver_settings_t<i_t, f_t>& settings,
                                      const lp_solution_t<i_t, f_t>& initial_solution,
                                      lp_solution_t<i_t, f_t>& solution,
                                      std::vector<variable_status_t>& vstatus,
                                      std::vector<i_t>& nonbasic_list,
                                      std::vector<i_t>& superbasic_list)
{
  const i_t n                   = lp.num_cols;
  const f_t fixed_tolerance     = settings.fixed_tol;
  constexpr f_t basis_threshold = 1e-6;
  nonbasic_list.clear();
  superbasic_list.clear();

  for (i_t j = 0; j < n; ++j) {
    if (vstatus[j] != variable_status_t::BASIC) {
      const f_t lower_infeas      = lp.lower[j] - initial_solution.x[j];
      const f_t lower_bound_slack = initial_solution.x[j] - lp.lower[j];
      const f_t upper_infeas      = initial_solution.x[j] - lp.upper[j];
      const f_t upper_bound_slack = lp.upper[j] - initial_solution.x[j];
      if (std::abs(lp.lower[j] - lp.upper[j]) < fixed_tolerance) {
        vstatus[j]    = variable_status_t::NONBASIC_FIXED;
        solution.x[j] = lp.lower[j];
        nonbasic_list.push_back(j);
      } else if (lower_infeas > 0 && lp.lower[j] > -inf) {
        vstatus[j]    = variable_status_t::NONBASIC_LOWER;
        solution.x[j] = lp.lower[j];
        nonbasic_list.push_back(j);
      } else if (upper_infeas > 0 && lp.upper[j] < inf) {
        vstatus[j]    = variable_status_t::NONBASIC_UPPER;
        solution.x[j] = lp.upper[j];
        nonbasic_list.push_back(j);
      } else if (lower_bound_slack < basis_threshold && lp.lower[j] > -inf) {
        // a nonbasic variable sits on its bound: a basic solution, not the barrier value up to
        // basis_threshold away from it (that leaves x off the vertex and the objective off by
        // up to |c_j| * basis_threshold)
        vstatus[j]    = variable_status_t::NONBASIC_LOWER;
        solution.x[j] = lp.lower[j];
        nonbasic_list.push_back(j);
      } else if (upper_bound_slack < basis_threshold && lp.upper[j] < inf) {
        vstatus[j]    = variable_status_t::NONBASIC_UPPER;
        solution.x[j] = lp.upper[j];
        nonbasic_list.push_back(j);
      } else if (lp.lower[j] == -inf && lp.upper[j] == inf) {
        vstatus[j] = variable_status_t::NONBASIC_FREE;
        nonbasic_list.push_back(j);
      } else {
        vstatus[j] = variable_status_t::SUPERBASIC;
        superbasic_list.push_back(j);
      }
    }
  }
}

template <typename i_t, typename f_t>
f_t primal_ratio_test(const lp_problem_t<i_t, f_t>& lp,
                      const simplex_solver_settings_t<i_t, f_t>& settings,
                      const std::vector<i_t>& basic_list,
                      const std::vector<f_t>& x,
                      const sparse_vector_t<i_t, f_t>& delta_xB,
                      i_t& leaving_index,
                      i_t& basic_leaving_index,
                      i_t& bound)
{
  // Room of the basic variable in position k of delta_xB, or nothing when it can not block. A
  // variable that is already past the bound it moves to has no room.
  auto room = [&](i_t k) -> std::optional<f_t> {
    const f_t dx = delta_xB.x[k];
    if (std::abs(dx) <= push_ratio_test_t<i_t, f_t>::zero_rate) { return std::nullopt; }
    const i_t j = basic_list[delta_xB.i[k]];
    if (dx > 0) {
      return lp.upper[j] < inf ? std::optional<f_t>(lp.upper[j] - x[j]) : std::nullopt;
    }
    return lp.lower[j] > -inf ? std::optional<f_t>(x[j] - lp.lower[j]) : std::nullopt;
  };
  push_ratio_test_t<i_t, f_t> ratio_test(settings.primal_tol);
  const i_t nz = delta_xB.i.size();
  for (i_t k = 0; k < nz; ++k) {
    if (const auto r = room(k)) { ratio_test.bound_step(*r, delta_xB.x[k]); }
  }
  for (i_t k = 0; k < nz; ++k) {
    if (const auto r = room(k)) { ratio_test.choose(*r, delta_xB.x[k], k); }
  }
  if (ratio_test.blocking != -1) {
    basic_leaving_index = delta_xB.i[ratio_test.blocking];
    leaving_index       = basic_list[basic_leaving_index];
    bound               = delta_xB.x[ratio_test.blocking] > 0 ? 1 : -1;
  }
  return ratio_test.step_length;
}

// x_B such that B*x_B = b - N*x_N: the basic solution of the current basis for the nonbasic
// values in x
template <typename i_t, typename f_t>
void compute_basic_primal_from_nonbasic(const lp_problem_t<i_t, f_t>& lp,
                                        const basis_update_mpf_t<i_t, f_t>& ft,
                                        const std::vector<i_t>& basic_list,
                                        const std::vector<i_t>& nonbasic_list,
                                        std::vector<f_t>& x)
{
  const i_t m          = lp.num_rows;
  std::vector<f_t> rhs = lp.rhs;
  for (const i_t j : nonbasic_list) {
    const i_t col_start = lp.A.col_start[j];
    const i_t col_end   = lp.A.col_start[j + 1];
    for (i_t p = col_start; p < col_end; ++p) {
      rhs[lp.A.i[p]] -= lp.A.x[p] * x[j];
    }
  }
  std::vector<f_t> xB(m);
  ft.b_solve(rhs, xB);
  for (i_t k = 0; k < m; ++k) {
    x[basic_list[k]] = xB[k];
  }
}

template <typename i_t, typename f_t>
i_t primal_push(const lp_problem_t<i_t, f_t>& lp,
                const simplex_solver_settings_t<i_t, f_t>& settings,
                f_t start_time,
                lp_solution_t<i_t, f_t>& solution,
                basis_update_mpf_t<i_t, f_t>& ft,
                std::vector<i_t>& basic_list,
                std::vector<i_t>& nonbasic_list,
                std::vector<i_t>& superbasic_list,
                std::vector<variable_status_t>& vstatus,
                i_t* out_pushes = nullptr)
{
  const i_t m = lp.num_rows;
  const i_t n = lp.num_cols;
  settings.log.debug("Primal push: superbasic %ld\n", superbasic_list.size());

  std::vector<f_t>& x = solution.x;
  std::vector<f_t>& y = solution.y;
  std::vector<f_t>& z = solution.z;

  f_t last_print_time         = tic();
  const i_t total_superbasics = superbasic_list.size();
  i_t num_pushes              = 0;
  while (superbasic_list.size() > 0) {
    const i_t s = superbasic_list.back();

    // Load A(:, s) into As
    sparse_vector_t<i_t, f_t> As_sparse(lp.A, s);
    sparse_vector_t<i_t, f_t> w_sparse(m, 0);
    sparse_vector_t<i_t, f_t> utilde_sparse(m, 0);
    // Solve B*w = As, w = -delta_xB/delta_xs
    ft.b_solve(As_sparse, w_sparse, utilde_sparse);
#ifdef CHECK_RESIDUAL
    {
      std::vector<f_t> w(m);
      w_sparse.to_dense(w);
      std::vector<f_t> r(m);
      b_multiply(lp, basic_list, w, r);
      std::vector<f_t> As(m);
      lp.A.load_a_column(s, As);
      for (i_t i = 0; i < m; ++i) {
        r[i] -= As[i];
      }
      printf("|| B*w - As || %e\n", vector_norm_inf<i_t, f_t>(r));
    }
#endif

    // Perform two ratio tests
    std::array<sparse_vector_t<i_t, f_t>, 2> delta_xB_trials;
    std::array<f_t, 2> delta_xs_trials;
    std::array<f_t, 2> step_length_trials;
    std::array<i_t, 2> leaving_index_trials;
    std::array<i_t, 2> basic_leaving_index_trials;
    std::array<i_t, 2> bound_trials;
    i_t best = -1;
    for (i_t push = 0; push < 2; ++push) {
      if (push == 0 && lp.lower[s] == -inf) {
        best = 1;
        continue;
      }
      if (push == 1 && lp.upper[s] == inf) {
        // We can't do this push
        best = 0;
        continue;
      }
      delta_xs_trials[push] = push == 0 ? lp.lower[s] - x[s] : lp.upper[s] - x[s];
      const f_t delta_xs    = delta_xs_trials[push];
      // Compute delta_xB_trial = -delta_xs * w
      sparse_vector_t<i_t, f_t>& delta_xB_trial = delta_xB_trials[push];
      delta_xB_trial                            = w_sparse;
      for (i_t k = 0; k < w_sparse.i.size(); ++k) {
        delta_xB_trial.x[k] = -w_sparse.x[k] * delta_xs;
      }
      leaving_index_trials[push]       = -1;
      basic_leaving_index_trials[push] = -1;
      bound_trials[push]               = 0;
      step_length_trials[push]         = primal_ratio_test(lp,
                                                   settings,
                                                   basic_list,
                                                   x,
                                                   delta_xB_trial,
                                                   leaving_index_trials[push],
                                                   basic_leaving_index_trials[push],
                                                   bound_trials[push]);
    }

    if (best == -1) {
      if (std::abs(z[s]) > settings.dual_tol) {
        // the bound that the reduced cost asks for: the other one makes the objective worse
        best = z[s] > 0 ? 0 : 1;
      } else if (step_length_trials[0] != step_length_trials[1]) {
        best = step_length_trials[0] > step_length_trials[1] ? 0 : 1;
      } else {
        best = std::abs(delta_xs_trials[0]) <= std::abs(delta_xs_trials[1]) ? 0 : 1;
      }
    }
    assert(best != -1);

    f_t delta_xs                        = delta_xs_trials[best];
    sparse_vector_t<i_t, f_t>& delta_xB = delta_xB_trials[best];
    i_t leaving_index                   = leaving_index_trials[best];
    i_t basic_leaving_index             = basic_leaving_index_trials[best];
    f_t step_length                     = step_length_trials[best];
    i_t bound                           = bound_trials[best];

#ifdef CHECK_DIRECTION
    {
      std::vector<f_t> delta_x(n, 0.0);
      for (Int k = 0; k < m; ++k) {
        const Int j = basic_list[k];
        delta_x[j]  = delta_xB[k];
      }
      delta_x[s] = delta_xs;
      std::vector<f_t> nullspace(m);
      matrix_vector_multiply(lp.A, 1.0, delta_x, 0.0, nullspace);
      printf("|| A * dx || %e\n", vector_norm_inf(nullspace));
    }
#endif

    // xB <- xB + step_length * delta_xB
    for (i_t k = 0; k < delta_xB.i.size(); ++k) {
      const i_t j = basic_list[delta_xB.i[k]];
      x[j] += step_length * delta_xB.x[k];
    }
    // x_s <- x_s + step_length * delta_xs
    x[s] += step_length * delta_xs;

#ifdef COMPUTE_RESIDUAL
    // Compute r = b - A*x
    std::vector<f_t> residual = lp.rhs;
    matrix_vector_multiply(lp.A, -1.0, x, 1.0, residual);
    f_t primal_residual = vector_norm_inf<i_t, f_t>(residual);
#endif

    if (leaving_index != -1) {
      // Move superbasic variable into the basis
      vstatus[s]          = variable_status_t::BASIC;
      const f_t fixed_tol = settings.fixed_tol;
      if (std::abs(lp.lower[leaving_index] - lp.upper[leaving_index]) > fixed_tol) {
        vstatus[leaving_index] =
          bound == -1 ? variable_status_t::NONBASIC_LOWER : variable_status_t::NONBASIC_UPPER;
      } else {
        vstatus[leaving_index] = variable_status_t::NONBASIC_FIXED;
      }

      if (std::abs(z[s]) > 1e-6 ||
          (vstatus[leaving_index] == variable_status_t::NONBASIC_LOWER && z[leaving_index] < 0) ||
          (vstatus[leaving_index] == variable_status_t::NONBASIC_UPPER && z[leaving_index] > 0)) {
        settings.log.debug("Variable %d now basic with z %e. Variable %d now %d with z %e\n",
                           s,
                           z[s],
                           leaving_index,
                           static_cast<int>(vstatus[leaving_index]),
                           z[leaving_index]);
      }
      basic_list[basic_leaving_index] = s;
      nonbasic_list.push_back(leaving_index);
      superbasic_list.pop_back();  // Remove superbasic variable

      // Refactor or Update
      bool should_refactor = ft.gtlu_active()
                               ? (ft.gtlu_refactor_due(settings.gtlu_refactor_growth) ||
                                  ft.num_updates() > 10 * settings.refactor_frequency)
                               : (ft.num_updates() > 100);
      if (!should_refactor) {
        sparse_vector_t<i_t, f_t> es_sparse(m, 1);
        es_sparse.i[0] = basic_leaving_index;
        es_sparse.x[0] = 1.0;
        sparse_vector_t<i_t, f_t> UTsol_sparse(m, 1);
        sparse_vector_t<i_t, f_t> solution_sparse(m, 1);
        ft.b_transpose_solve(es_sparse, solution_sparse, UTsol_sparse);
        i_t recommend_refactor = ft.update(utilde_sparse, UTsol_sparse, basic_leaving_index);
        should_refactor        = recommend_refactor == 1;
      }

      if (should_refactor) {
        i_t deficient_repaired = 0;
        const i_t rank         = ft.refactor_basis(lp.A,
                                           settings,
                                           lp.lower,
                                           lp.upper,
                                           start_time,
                                           basic_list,
                                           nonbasic_list,
                                           vstatus,
                                           deficient_repaired,
                                           &superbasic_list);
        if (rank < 0) { return rank; }
        if (rank > 0) {
          settings.log.printf("Failed to factorize basis. rank %d m %d\n", rank, m);
          return -1;
        }
        if (deficient_repaired > 0) {
          // We need to be careful. As basis_repair may have changed the superbasic list
          find_primal_superbasic_variables(
            lp, settings, solution, solution, vstatus, nonbasic_list, superbasic_list);
        }
      }
    } else {
      // Move superbasic variable into the nonbasic variables
      if (best == 0) {
        vstatus[s] = variable_status_t::NONBASIC_LOWER;
        nonbasic_list.push_back(s);
      } else {
        vstatus[s] = variable_status_t::NONBASIC_UPPER;
        nonbasic_list.push_back(s);
      }
      superbasic_list.pop_back();  // Remove superbasic variable
    }

    num_pushes++;
    if (num_pushes % settings.iteration_log_frequency == 0 || toc(last_print_time) > 10.0 ||
        superbasic_list.size() == 0) {
      settings.log.printf(
        "%d of %d primal pushes in %.2f seconds\n", num_pushes, total_superbasics, toc(start_time));
      last_print_time = tic();
    }

    if (toc(start_time) > settings.time_limit) {
      settings.log.printf("Crossover time limit exceeded\n");
      return TIME_LIMIT_RETURN;
    }
    if (cuopt::halt_requested(settings)) {
      if (!settings.inside_mip) { settings.log.printf("Concurrent halt\n"); }
      return CONCURRENT_HALT_RETURN;
    }
  }

  verify_basis<i_t, f_t>(m, n, vstatus);

  settings.log.debug("n %d m %d basic %ld nonbasic %ld n-m %d\n",
                     n,
                     m,
                     basic_list.size(),
                     nonbasic_list.size(),
                     n - m);
  compute_basic_primal_from_nonbasic(lp, ft, basic_list, nonbasic_list, solution.x);
  solution.iterations += num_pushes;
  if (out_pushes != nullptr) { *out_pushes = num_pushes; }

  return 0;
}

template <typename i_t, typename f_t>
i_t find_candidate_columns(const lp_problem_t<i_t, f_t>& lp,
                           const simplex_solver_settings_t<i_t, f_t>& settings,
                           const lp_solution_t<i_t, f_t>& solution,
                           std::vector<variable_status_t>& vstatus,
                           std::vector<i_t>& candidate_columns,
                           std::vector<bool>& column_included)
{
  const i_t n         = lp.num_cols;
  const i_t m         = lp.num_rows;
  f_t basis_threshold = 1e-10;
  while (candidate_columns.size() < m && basis_threshold < 1.0) {
    basis_threshold *= 10.0;
    for (i_t j = 0; j < n; ++j) {
      const f_t lower_bound_slack = solution.x[j] - lp.lower[j];
      const f_t upper_bound_slack = lp.upper[j] - solution.x[j];
      if (lower_bound_slack < basis_threshold && lp.lower[j] > -inf) {
        vstatus[j] = variable_status_t::NONBASIC_LOWER;
      } else if (upper_bound_slack < basis_threshold && lp.upper[j] < inf) {
        vstatus[j] = variable_status_t::NONBASIC_UPPER;
      } else if (solution.z[j] > basis_threshold && lp.lower[j] > -inf) {
        vstatus[j] = variable_status_t::NONBASIC_LOWER;
      } else if (solution.z[j] < -basis_threshold && lp.upper[j] < inf) {
        vstatus[j] = variable_status_t::NONBASIC_UPPER;
      } else if (std::abs(lp.lower[j] - lp.upper[j]) < 1e-7) {
        vstatus[j] = variable_status_t::NONBASIC_FIXED;
      } else {
        if (!column_included[j]) {
          candidate_columns.push_back(j);
          column_included[j] = true;
          vstatus[j]         = variable_status_t::SUPERBASIC;
        }
      }
    }
    settings.log.debug("basis threshold %e candidate columns %ld m %d\n",
                       basis_threshold,
                       candidate_columns.size(),
                       m);
  }
  return 0;
}

template <typename i_t, typename f_t>
i_t add_slacks_to_basis(const lp_problem_t<i_t, f_t>& lp,
                        const std::vector<i_t>& dependent_rows,
                        std::vector<variable_status_t>& vstatus)
{
  const i_t n   = lp.num_cols;
  const i_t m   = lp.num_rows;
  i_t num_basic = 0;

  // O(m) work to create the slack_map
  // slack_map[i] = j when j is the slack variable for row i
  std::vector<i_t> slack_map(m, -1);
  for (i_t j = n - 1; j >= n - m; --j) {
    const i_t col_start = lp.A.col_start[j];
    const i_t col_end   = lp.A.col_start[j + 1];
    const i_t nz        = col_end - col_start;
    if (nz == 1) {
      const i_t i  = lp.A.i[col_start];
      slack_map[i] = j;
    }
  }

  // Add a slack to the basis for each dependent row
  // O( | dependent_rows | )
  for (i_t i : dependent_rows) {
    const i_t j = slack_map[i];
    if (j >= 0) {
      vstatus[j] = variable_status_t::BASIC;
      num_basic++;
    }
  }

  // Total work is O(m + | dependent_rows |) = O(m)
  return num_basic;
}

template <typename i_t, typename f_t>
void set_primal_variables_on_bounds(const lp_problem_t<i_t, f_t>& lp,
                                    const simplex_solver_settings_t<i_t, f_t>& settings,
                                    const std::vector<f_t>& z,
                                    std::vector<variable_status_t>& vstatus,
                                    std::vector<f_t>& x)
{
  const i_t n = lp.num_cols;
  for (i_t j = 0; j < n; ++j) {
    // We set z_j = 0 for basic variables
    // But we explicitally skip setting basic variables here
    if (vstatus[j] == variable_status_t::BASIC) { continue; }
    // We will flip the status of variables between nonbasic lower and nonbasic
    // upper here to improve dual feasibility
    const f_t fixed_tolerance = settings.fixed_tol;
    if (std::abs(lp.lower[j] - lp.upper[j]) < fixed_tolerance) {
      x[j] = lp.lower[j];
      if (vstatus[j] != variable_status_t::NONBASIC_FIXED) {
        settings.log.debug("Setting fixed variable %d to %e. vstatus %d\n",
                           j,
                           lp.lower[j],
                           static_cast<int>(vstatus[j]));
      }
      vstatus[j] = variable_status_t::NONBASIC_FIXED;
    } else if (z[j] >= 0 && lp.lower[j] > -inf) {
      x[j] = lp.lower[j];
      if (vstatus[j] != variable_status_t::NONBASIC_LOWER) {
        settings.log.debug("Setting nonbasic lower variable %d to %e. vstatus %d\n",
                           j,
                           lp.lower[j],
                           static_cast<int>(vstatus[j]));
      }
      vstatus[j] = variable_status_t::NONBASIC_LOWER;
    } else if (z[j] <= 0 && lp.upper[j] < inf) {
      x[j] = lp.upper[j];
      if (vstatus[j] != variable_status_t::NONBASIC_UPPER) {
        settings.log.debug("Setting nonbasic upper variable %d to %e. vstatus %d\n",
                           j,
                           lp.upper[j],
                           static_cast<int>(vstatus[j]));
      }
      vstatus[j] = variable_status_t::NONBASIC_UPPER;
    } else if (lp.upper[j] == inf && lp.lower[j] > -inf && z[j] < 0) {
      // dual infeasible
      x[j] = lp.lower[j];
      if (vstatus[j] != variable_status_t::NONBASIC_LOWER) {
        settings.log.debug("Setting nonbasic lower variable %d to %e. vstatus %d\n",
                           j,
                           lp.lower[j],
                           static_cast<int>(vstatus[j]));
      }
      vstatus[j] = variable_status_t::NONBASIC_LOWER;
    } else if (lp.lower[j] == -inf && lp.upper[j] < inf && z[j] > 0) {
      // dual infeasible
      x[j] = lp.upper[j];
      if (vstatus[j] != variable_status_t::NONBASIC_UPPER) {
        settings.log.debug("Setting nonbasic upper variable %d to %e. vstatus %d\n",
                           j,
                           lp.upper[j],
                           static_cast<int>(vstatus[j]));
      }
      vstatus[j] = variable_status_t::NONBASIC_UPPER;
    } else if (lp.lower[j] == -inf && lp.upper[j] == inf) {
      x[j] = 0;  // Set nonbasic free variables to 0 this overwrites previous lines
      if (vstatus[j] != variable_status_t::NONBASIC_FREE) {
        settings.log.debug(
          "Setting free variable %d to %e. vstatus %d\n", j, 0, static_cast<int>(vstatus[j]));
      }
      vstatus[j] = variable_status_t::NONBASIC_FREE;
      settings.log.debug("Setting free variable %d as nonbasic at 0\n", j);
    } else {
      assert(1 == 0);
    }
  }
}

template <typename i_t, typename f_t>
void print_crossover_info(const lp_problem_t<i_t, f_t>& lp,
                          const simplex_solver_settings_t<i_t, f_t>& settings,
                          const std::vector<variable_status_t>& vstatus,
                          const lp_solution_t<i_t, f_t>& solution,
                          const std::string& prefix)
{
  const f_t primal_res    = primal_residual(lp, solution);
  const f_t dual_res      = dual_residual(lp, solution);
  const f_t primal_infeas = primal_infeasibility(lp, settings, vstatus, solution.x);
  const f_t dual_infeas   = dual_infeasibility(lp, settings, vstatus, solution.z);
  const f_t obj           = compute_objective(lp, solution.x);
  const f_t user_obj      = compute_user_objective(lp, obj);
  settings.log.printf("\n");
  settings.log.printf("%20s. Primal residual (abs): %.2e Primal infeasibility (abs): %.2e\n",
                      prefix.c_str(),
                      primal_res,
                      primal_infeas);
  settings.log.printf("%20s. Dual   residual (abs): %.2e Dual   infeasibility (abs): %.2e\n",
                      prefix.c_str(),
                      dual_res,
                      dual_infeas);
  settings.log.printf("%20s. Objective %+.8e\n", prefix.c_str(), user_obj);
  settings.log.printf("\n");
}

}  // namespace

// Takes the basis of the pushes to an optimal one with primal or dual simplex, if it is not
// optimal already.
template <typename i_t, typename f_t>
crossover_status_t clean_up_basis(const lp_problem_t<i_t, f_t>& lp,
                                  const simplex_solver_settings_t<i_t, f_t>& settings,
                                  f_t start_time,
                                  basis_update_mpf_t<i_t, f_t>& ft,
                                  std::vector<i_t>& basic_list,
                                  std::vector<i_t>& nonbasic_list,
                                  std::vector<i_t>& superbasic_list,
                                  std::vector<variable_status_t>& vstatus,
                                  lp_solution_t<i_t, f_t>& solution)
{
  const i_t m = lp.num_rows;
  const i_t n = lp.num_cols;

  f_t primal_infeas = primal_infeasibility(lp, settings, vstatus, solution.x);
  f_t dual_infeas   = dual_infeasibility(lp, settings, vstatus, solution.z);
  f_t primal_res    = primal_residual(lp, solution);

  const f_t primal_tol = settings.primal_tol;
  const f_t dual_tol   = settings.dual_tol;

  bool primal_feasible = primal_infeas <= primal_tol && primal_res <= primal_tol;
  bool dual_feasible   = dual_infeas <= dual_tol && dual_residual_ok(lp, settings, solution);

  // Scale-aware clean-up (crossover_cleanup = 1): a basis whose primal
  // infeasibility is small relative to the size of x (an IPM or PDLP point
  // pushed to a vertex typically leaves ~1e-5 absolute on x ~ 1e6) is
  // repaired by primal simplex from that basis, keeping its dual progress,
  // instead of dual phase 1 from scratch and a perturbed dual phase 2.
  if (settings.crossover_cleanup == 1 && !primal_feasible && !dual_feasible) {
    f_t max_abs_x = 0.0;
    for (i_t j = 0; j < n; ++j) {
      max_abs_x = std::max(max_abs_x, std::abs(solution.x[j]));
    }
    const f_t primal_rel    = std::max(primal_infeas, primal_res) / (1.0 + max_abs_x);
    constexpr f_t rel_bound = 1e-6;
    if (primal_rel <= rel_bound) {
      settings.log.printf(
        "Clean up: basis primal feasible to relative %.2e, using primal simplex\n", primal_rel);
      i_t primal_iter                                     = 0;
      simplex_solver_settings_t<i_t, f_t> primal_settings = settings;
      primal_settings.iteration_limit                     = std::numeric_limits<i_t>::max();
      std::vector<variable_status_t> save_vstatus         = vstatus;
      lp_solution_t<i_t, f_t> save_solution               = solution;
      primal_status_t primal_status =
        primal_phase2(2, start_time, lp, primal_settings, vstatus, solution, primal_iter);
      if (toc(start_time) > settings.time_limit) {
        settings.log.printf("Time limit exceeded\n");
        return crossover_status_t::TIME_LIMIT;
      }
      if (cuopt::halt_requested(settings)) {
        if (!settings.inside_mip) { settings.log.printf("Concurrent halt\n"); }
        return crossover_status_t::CONCURRENT_LIMIT;
      }
      solution.iterations += primal_iter;
      if (primal_status == primal_status_t::OPTIMAL) {
        primal_infeas   = primal_infeasibility(lp, settings, vstatus, solution.x);
        dual_infeas     = dual_infeasibility(lp, settings, vstatus, solution.z);
        primal_res      = primal_residual(lp, solution);
        primal_feasible = primal_infeas <= primal_tol && primal_res <= primal_tol;
        dual_feasible   = dual_infeas <= dual_tol && dual_residual_ok(lp, settings, solution);
      }
      if (!(primal_feasible && dual_feasible)) {
        // Primal simplex did not finish: fall back to the legacy clean-up
        // from the crossover basis.
        settings.log.printf("Primal clean up status %d, falling back to dual clean up\n",
                            static_cast<int>(primal_status));
        const i_t iterations = solution.iterations;
        vstatus              = save_vstatus;
        solution             = save_solution;
        solution.iterations  = iterations;
      }
    }
  }

  if (primal_feasible && dual_feasible) {
    solution.objective      = compute_objective(lp, solution.x);
    solution.user_objective = compute_user_objective(lp, solution.objective);
    settings.log.printf("Skipping clean up phase\n");
  } else if (dual_feasible && !primal_feasible) {
    i_t dual_iter = 0;
    std::vector<f_t> edge_norms;
    f_t work_estimate                                 = 0.0;
    simplex_solver_settings_t<i_t, f_t> dual_settings = settings;
    dual_settings.iteration_limit                     = std::numeric_limits<i_t>::max();
    dual_settings.relative_cost_perturbation          = settings.crossover_cleanup == 1;
    dual_status_t status                              = dual_phase2(
      2, 0, start_time, lp, dual_settings, vstatus, solution, dual_iter, edge_norms, work_estimate);
    if (toc(start_time) > settings.time_limit) {
      settings.log.printf("Time limit exceeded\n");
      return crossover_status_t::TIME_LIMIT;
    }
    if (cuopt::halt_requested(settings)) {
      if (!settings.inside_mip) { settings.log.printf("Concurrent halt\n"); }
      return crossover_status_t::CONCURRENT_LIMIT;
    }
    primal_infeas = primal_infeasibility(lp, settings, vstatus, solution.x);
    dual_infeas   = dual_infeasibility(lp, settings, vstatus, solution.z);
    primal_res    = primal_residual(lp, solution);
    if (status != dual_status_t::OPTIMAL) {
      print_crossover_info(lp, settings, vstatus, solution, "Dual phase 2 complete");
    }
    solution.iterations += dual_iter;
    primal_feasible = primal_infeas <= primal_tol && primal_res <= primal_tol;
    dual_feasible   = dual_infeas <= dual_tol && dual_residual_ok(lp, settings, solution);
  } else if (primal_feasible && !dual_feasible) {
    i_t primal_iter                                     = 0;
    simplex_solver_settings_t<i_t, f_t> primal_settings = settings;
    primal_settings.iteration_limit                     = std::numeric_limits<i_t>::max();
    primal_status_t primal_status =
      primal_phase2(2, start_time, lp, primal_settings, vstatus, solution, primal_iter);
    if (toc(start_time) > settings.time_limit) {
      settings.log.printf("Time limit exceeded\n");
      return crossover_status_t::TIME_LIMIT;
    }
    if (cuopt::halt_requested(settings)) {
      if (!settings.inside_mip) { settings.log.printf("Concurrent halt\n"); }
      return crossover_status_t::CONCURRENT_LIMIT;
    }
    primal_infeas = primal_infeasibility(lp, settings, vstatus, solution.x);
    dual_infeas   = dual_infeasibility(lp, settings, vstatus, solution.z);
    primal_res    = primal_residual(lp, solution);
    if (primal_status != primal_status_t::OPTIMAL) {
      print_crossover_info(lp, settings, vstatus, solution, "Primal phase 2 complete");
    }
    solution.iterations += primal_iter;
    primal_feasible = primal_infeas <= primal_tol && primal_res <= primal_tol;
    dual_feasible   = dual_infeas <= dual_tol && dual_residual_ok(lp, settings, solution);
  } else {
    simplex_solver_settings_t<i_t, f_t> dual_settings = settings;
    dual_settings.iteration_limit                     = std::numeric_limits<i_t>::max();
    dual_settings.relative_cost_perturbation          = settings.crossover_cleanup == 1;
    lp_problem_t<i_t, f_t> phase1_problem(lp.handle_ptr, 1, 1, 1);
    create_phase1_problem(lp, phase1_problem);
    std::vector<variable_status_t> phase1_vstatus(n);
    i_t num_basic_phase1    = 0;
    i_t num_nonbasic_phase1 = 0;
    for (i_t j = 0; j < n; ++j) {
      if (lp.lower[j] > -inf && lp.upper[j] < inf && vstatus[j] != variable_status_t::BASIC) {
        phase1_vstatus[j] = variable_status_t::NONBASIC_FIXED;
      } else {
        phase1_vstatus[j] = vstatus[j];
      }
      if (phase1_vstatus[j] == variable_status_t::BASIC) {
        num_basic_phase1++;
      } else {
        num_nonbasic_phase1++;
      }
    }
    settings.log.debug("num basic phase 1 %d (m %d) num nonbasic phase 1 %d (n - m %d)\n",
                       num_basic_phase1,
                       m,
                       num_nonbasic_phase1,
                       n - m);
    i_t iter = 0;
    lp_solution_t<i_t, f_t> phase1_solution(phase1_problem.num_rows, phase1_problem.num_cols);
    std::vector<f_t> junk;
    f_t phase1_work_estimate    = 0.0;
    dual_status_t phase1_status = dual_phase2(1,
                                              1,
                                              start_time,
                                              phase1_problem,
                                              dual_settings,
                                              phase1_vstatus,
                                              phase1_solution,
                                              iter,
                                              junk,
                                              phase1_work_estimate);
    if (forced_dual_phase1_status_for_tests.has_value()) {
      phase1_status = *forced_dual_phase1_status_for_tests;
    }
    if (phase1_status == dual_status_t::TIME_LIMIT) {
      settings.log.printf("Time limit exceeded\n");
      return crossover_status_t::TIME_LIMIT;
    }
    if (phase1_status == dual_status_t::CONCURRENT_LIMIT) {
      if (!settings.inside_mip) { settings.log.printf("Concurrent halt\n"); }
      return crossover_status_t::CONCURRENT_LIMIT;
    }
    if (phase1_status == dual_status_t::NUMERICAL ||
        phase1_status == dual_status_t::DUAL_UNBOUNDED) {
      settings.log.printf("Failed in Phase 1\n");
      phase1_solution.objective = -std::numeric_limits<f_t>::infinity();
    }
    f_t phase1_obj = phase1_solution.objective;
    if (phase1_obj > -1e-3) {
      const f_t dual_tol           = settings.dual_tol;
      i_t num_changes_from_phase_1 = 0;
      for (i_t j = 0; j < n; ++j) {
        if (lp.lower[j] > -inf && lp.upper[j] < inf &&
            phase1_vstatus[j] != variable_status_t::BASIC) {
          // set vstatus from z value in phase 1
          if (std::abs(lp.upper[j] - lp.lower[j]) < settings.tight_tol) {
            vstatus[j] = variable_status_t::NONBASIC_FIXED;
          } else if (phase1_solution.z[j] >= dual_tol) {
            vstatus[j] = variable_status_t::NONBASIC_LOWER;
            num_changes_from_phase_1++;
          } else if (phase1_solution.z[j] <= -dual_tol) {
            vstatus[j] = variable_status_t::NONBASIC_UPPER;
            num_changes_from_phase_1++;
          } else {
            // -epsilon <= z[j] <= epsilon
            // We want to choose based on xl
            const f_t lower_slack = phase1_solution.x[j] - lp.lower[j];
            const f_t upper_slack = lp.upper[j] - phase1_solution.x[j];
            if (upper_slack < lower_slack) {
              vstatus[j] = variable_status_t::NONBASIC_UPPER;
              num_changes_from_phase_1++;
            } else {
              vstatus[j] = variable_status_t::NONBASIC_LOWER;
              num_changes_from_phase_1++;
            }
          }
        } else {
          // vstatus from phase 1
          vstatus[j] = phase1_vstatus[j];
        }
      }
      settings.log.debug("num changes from phase 1 %d\n", num_changes_from_phase_1);
      nonbasic_list.clear();
      superbasic_list.clear();
      get_basis_from_vstatus(m, vstatus, basic_list, nonbasic_list, superbasic_list);
      i_t deficient_repaired = 0;
      const i_t rank         = ft.refactor_basis(lp.A,
                                         settings,
                                         lp.lower,
                                         lp.upper,
                                         start_time,
                                         basic_list,
                                         nonbasic_list,
                                         vstatus,
                                         deficient_repaired,
                                         &superbasic_list);
      if (rank < 0) {
        settings.log.printf("Failed to factorize basis after repair. rank %d m %d\n", rank, m);
        return return_to_status(rank);
      }
      if (rank > 0) {
        settings.log.printf("Failed to factorize basis after repair. rank %d m %d\n", rank, m);
        return crossover_status_t::NUMERICAL_ISSUES;
      }

      solution      = phase1_solution;
      i_t num_flips = 0;
      for (i_t j = 0; j < n; ++j) {
        if (vstatus[j] == variable_status_t::BASIC) { continue; }
        if (lp.lower[j] > -inf && lp.upper[j] < inf) {
          if (vstatus[j] == variable_status_t::NONBASIC_LOWER &&
              solution.z[j] < -settings.dual_tol) {
            vstatus[j] = variable_status_t::NONBASIC_UPPER;
            num_flips++;
          } else if (vstatus[j] == variable_status_t::NONBASIC_UPPER &&
                     solution.z[j] > settings.dual_tol) {
            vstatus[j] = variable_status_t::NONBASIC_LOWER;
            num_flips++;
          }
        }
      }
      settings.log.debug("Num flips %d\n", num_flips);
      print_crossover_info(lp, settings, vstatus, solution, "Dual phase 1 complete");
      dual_infeas          = dual_infeasibility(lp, settings, vstatus, solution.z);
      dual_status_t status = dual_status_t::NUMERICAL;
      if (dual_infeas <= settings.dual_tol) {
        std::vector<f_t> edge_norms;
        f_t phase2_work_estimate = 0.0;
        status                   = dual_phase2(2,
                             iter == 0 ? 1 : 0,
                             start_time,
                             lp,
                             dual_settings,
                             vstatus,
                             solution,
                             iter,
                             edge_norms,
                             phase2_work_estimate);
        if (toc(start_time) > settings.time_limit) {
          settings.log.printf("Time limit exceeded\n");
          return crossover_status_t::TIME_LIMIT;
        }
        if (cuopt::halt_requested(settings)) {
          if (!settings.inside_mip) { settings.log.printf("Concurrent halt\n"); }
          return crossover_status_t::CONCURRENT_LIMIT;
        }
        solution.iterations += iter;
      }
      primal_infeas = primal_infeasibility(lp, settings, vstatus, solution.x);
      dual_infeas   = dual_infeasibility(lp, settings, vstatus, solution.z);
      primal_res    = primal_residual(lp, solution);
      if (status != dual_status_t::OPTIMAL) {
        print_crossover_info(lp, settings, vstatus, solution, "Dual phase 2 complete");
      }
      primal_feasible = primal_infeas <= primal_tol && primal_res <= primal_tol;
      dual_feasible   = dual_infeas <= dual_tol && dual_residual_ok(lp, settings, solution);
    } else {
      settings.log.printf("Unable to find feasible solution in Phase 1\n");
    }
  }

  if (primal_feasible && dual_feasible) { return crossover_status_t::OPTIMAL; }
  if (primal_feasible) { return crossover_status_t::PRIMAL_FEASIBLE; }
  if (dual_feasible) { return crossover_status_t::DUAL_FEASIBLE; }
  return crossover_status_t::NUMERICAL_ISSUES;
}

// Puts every nonbasic and superbasic variable at the bound that its reduced cost asks for (the
// nearer one when the reduced cost is zero) and computes the basic variables: the basic solution
// of the basis of the dual push. Returns the sum of the dual infeasibilities that are left, those
// of variables without the bound that their reduced cost asks for.
template <typename i_t, typename f_t>
f_t put_nonbasics_at_bounds(const lp_problem_t<i_t, f_t>& lp,
                            const simplex_solver_settings_t<i_t, f_t>& settings,
                            const std::vector<f_t>& interior_x,
                            const basis_update_mpf_t<i_t, f_t>& ft,
                            const std::vector<i_t>& basic_list,
                            std::vector<i_t>& nonbasic_list,
                            std::vector<i_t>& superbasic_list,
                            std::vector<variable_status_t>& vstatus,
                            lp_solution_t<i_t, f_t>& solution)
{
  nonbasic_list.clear();
  superbasic_list.clear();
  for (i_t j = 0; j < lp.num_cols; ++j) {
    if (vstatus[j] == variable_status_t::BASIC) { continue; }
    nonbasic_list.push_back(j);
    const bool has_lower = lp.lower[j] > -inf;
    const bool has_upper = lp.upper[j] < inf;
    if (std::abs(lp.lower[j] - lp.upper[j]) < settings.fixed_tol) {
      vstatus[j]    = variable_status_t::NONBASIC_FIXED;
      solution.x[j] = lp.lower[j];
    } else if (!has_lower && !has_upper) {
      vstatus[j]    = variable_status_t::NONBASIC_FREE;
      solution.x[j] = 0.0;
    } else {
      const f_t zj = solution.z[j];
      bool upper   = !has_lower;
      if (has_lower && has_upper) {
        upper = std::abs(zj) > settings.dual_tol
                  ? zj < 0
                  : lp.upper[j] - interior_x[j] < interior_x[j] - lp.lower[j];
      }
      vstatus[j]    = upper ? variable_status_t::NONBASIC_UPPER : variable_status_t::NONBASIC_LOWER;
      solution.x[j] = upper ? lp.upper[j] : lp.lower[j];
    }
  }
  compute_basic_primal_from_nonbasic(lp, ft, basic_list, nonbasic_list, solution.x);
  return dual_infeasibility(lp, settings, vstatus, solution.z);
}

template <typename i_t, typename f_t>
crossover_status_t native_crossover(const lp_problem_t<i_t, f_t>& lp,
                                    const simplex_solver_settings_t<i_t, f_t>& settings,
                                    const lp_solution_t<i_t, f_t>& initial_solution,
                                    f_t start_time,
                                    lp_solution_t<i_t, f_t>& solution,
                                    std::vector<variable_status_t>& vstatus)
{
  raft::common::nvtx::range scope("Barrier::crossover");
  const i_t m         = lp.num_rows;
  const i_t n         = lp.num_cols;
  f_t crossover_start = tic();
  f_t basis_select_s  = 0.0;
  f_t factor_s        = 0.0;
  f_t dual_push_s     = 0.0;
  f_t primal_push_s   = 0.0;
  f_t cleanup_s       = 0.0;

  csr_matrix_t<i_t, f_t> Arow(m, n, 1);
  lp.A.to_compressed_row(Arow);

  settings.log.printf("\n");
  settings.log.printf("Starting crossover\n");

  vstatus.resize(n, variable_status_t::SUPERBASIC);
  std::vector<i_t> candidate_columns;
  candidate_columns.reserve(n);
  std::vector<bool> column_included(n, false);

  find_candidate_columns(
    lp, settings, initial_solution, vstatus, candidate_columns, column_included);

  std::vector<i_t> dependent_rows;
  std::vector<variable_status_t> vstatus_for_candidates(candidate_columns.size());
  settings.log.debug("m %d candidate columns %ld\n", m, candidate_columns.size());
  const f_t basis_t0 = tic();
  i_t rank           = initial_basis_selection(
    lp, settings, candidate_columns, start_time, vstatus_for_candidates, dependent_rows);
  basis_select_s = toc(basis_t0);
  if (rank < 0) {
    settings.log.printf("Aborting: initial basis selection\n");
    return return_to_status(rank);
  }

  i_t num_basic = 0;
  if (rank < m) {
    num_basic = add_slacks_to_basis(lp, dependent_rows, vstatus);
    settings.log.debug("num basic %d from slacks\n", num_basic);
  }
  if (num_basic + rank != m) {
    settings.log.printf("Error: could not find a full-rank initial basis\n");
    return crossover_status_t::NUMERICAL_ISSUES;
  }

  for (i_t k = 0; k < candidate_columns.size(); k++) {
    const i_t j = candidate_columns[k];
    vstatus[j]  = vstatus_for_candidates[k];
    if (vstatus[j] == variable_status_t::BASIC) { num_basic++; }
  }
  assert(num_basic == m);

  assert(initial_solution.x.size() == solution.x.size());
  assert(initial_solution.y.size() == solution.y.size());
  assert(initial_solution.z.size() == solution.z.size());

  solution.x          = initial_solution.x;
  solution.y          = initial_solution.y;
  solution.z          = initial_solution.z;
  solution.iterations = initial_solution.iterations;

  const f_t fixed_tolerance     = settings.fixed_tol;
  constexpr f_t basis_threshold = 1e-6;
  for (i_t j = 0; j < n; ++j) {
    if (vstatus[j] != variable_status_t::BASIC) {
      const f_t lower_bound_slack = initial_solution.x[j] - lp.lower[j];
      const f_t upper_bound_slack = lp.upper[j] - initial_solution.x[j];
      if (std::abs(lp.lower[j] - lp.upper[j]) < fixed_tolerance) {
        vstatus[j] = variable_status_t::NONBASIC_FIXED;
      } else if (solution.z[j] > -basis_threshold && lp.lower[j] > -inf) {
        vstatus[j] = variable_status_t::NONBASIC_LOWER;
      } else if (solution.z[j] < basis_threshold && lp.upper[j] < inf) {
        vstatus[j] = variable_status_t::NONBASIC_UPPER;
      }
    }
  }

  print_crossover_info(lp, settings, vstatus, solution, "Crossover start");

  std::vector<i_t> basic_list(m);
  std::vector<i_t> nonbasic_list;
  std::vector<i_t> superbasic_list;

  get_basis_from_vstatus(m, vstatus, basic_list, nonbasic_list, superbasic_list);
  verify_basis<i_t, f_t>(m, n, vstatus);
  compare_vstatus_with_lists<i_t, f_t>(m, n, basic_list, nonbasic_list, vstatus);
  settings.log.debug("basic list size %ld m %d\n", basic_list.size(), m);
  settings.log.debug("nonbasic list size %ld n - m %d\n", nonbasic_list.size(), n - m);
  settings.log.debug("superbasic list size %ld\n", superbasic_list.size());
  // Factorize the basis matrix B = A(:, basis_list) with the selected
  // backend (cuOpt's own LU reorders basic_list; gtlu keeps slot order).
  basis_update_mpf_t<i_t, f_t> ft(m, settings.refactor_frequency);
  i_t deficient_repaired = 0;
  const f_t factor_t0    = tic();
  rank                   = ft.refactor_basis(lp.A,
                           settings,
                           lp.lower,
                           lp.upper,
                           start_time,
                           basic_list,
                           nonbasic_list,
                           vstatus,
                           deficient_repaired,
                           &superbasic_list);
  factor_s               = toc(factor_t0);
  if (rank < 0) {
    settings.log.printf("Failed to factorize basis. rank %d m %d\n", rank, m);
    return return_to_status(rank);
  }
  if (rank > 0) {
    settings.log.printf("Failed to factorize basis after repair. rank %d m %d\n", rank, m);
    return crossover_status_t::NUMERICAL_ISSUES;
  }

  if (toc(start_time) > settings.time_limit) {
    settings.log.printf("Time limit exceeded\n");
    return crossover_status_t::TIME_LIMIT;
  }
  if (cuopt::halt_requested(settings)) {
    if (!settings.inside_mip) { settings.log.printf("Concurrent halt\n"); }
    return crossover_status_t::CONCURRENT_LIMIT;
  }

  verify_basis<i_t, f_t>(m, n, vstatus);
  compare_vstatus_with_lists<i_t, f_t>(m, n, basic_list, nonbasic_list, vstatus);
  i_t dual_pushes        = 0;
  i_t primal_pushes      = 0;
  const f_t dual_push_t0 = tic();
  i_t dual_push_status   = dual_push(lp,
                                   Arow,
                                   settings,
                                   start_time,
                                   solution,
                                   ft,
                                   basic_list,
                                   nonbasic_list,
                                   superbasic_list,
                                   vstatus,
                                   &dual_pushes);
  dual_push_s            = toc(dual_push_t0);
  if (dual_push_status < 0) { return return_to_status(dual_push_status); }
  settings.log.debug("basic list size %ld m %d\n", basic_list.size(), m);
  settings.log.debug("nonbasic list size %ld n - m %d\n", nonbasic_list.size(), n - m);
  print_crossover_info(lp, settings, vstatus, solution, "Dual push complete");

  find_primal_superbasic_variables(
    lp, settings, initial_solution, solution, vstatus, nonbasic_list, superbasic_list);

  auto clean_up = [&]() {
    const f_t cleanup_t0 = tic();
    const auto status    = clean_up_basis(
      lp, settings, start_time, ft, basic_list, nonbasic_list, superbasic_list, vstatus, solution);
    cleanup_s += toc(cleanup_t0);
    return status;
  };
  auto stopped = [](crossover_status_t status) {
    return status == crossover_status_t::TIME_LIMIT ||
           status == crossover_status_t::CONCURRENT_LIMIT;
  };

  crossover_status_t status = crossover_status_t::NUMERICAL_ISSUES;
  bool push_primal          = superbasic_list.size() > 0;
  if (push_primal && settings.crossover_cleanup == 1) {
    // The basis of the dual push is dual feasible, up to rounding, once the nonbasic variables are
    // at the bounds that their reduced costs ask for. Dual simplex from it replaces the primal
    // push, one solve for each superbasic variable, whose basis is neither primal nor dual
    // feasible. The rule looks at the basis only; the primal push is there for a start point whose
    // duals are too poor and for a dual simplex that ends without an optimal basis.
    constexpr f_t rel_bound    = 1e-6;
    const auto save_solution   = solution;
    const auto save_vstatus    = vstatus;
    const auto save_basic      = basic_list;
    const auto save_nonbasic   = nonbasic_list;
    const auto save_superbasic = superbasic_list;
    const f_t dual_infeas      = put_nonbasics_at_bounds(lp,
                                                    settings,
                                                    initial_solution.x,
                                                    ft,
                                                    basic_list,
                                                    nonbasic_list,
                                                    superbasic_list,
                                                    vstatus,
                                                    solution);
    const f_t dual_rel         = dual_infeas / (1.0 + vector_norm_inf<i_t, f_t>(lp.objective));
    if (dual_rel <= rel_bound) {
      settings.log.printf(
        "Clean up: %ld superbasic variables, basis dual feasible to relative %.2e, using dual "
        "simplex\n",
        save_superbasic.size(),
        dual_rel);
      status = clean_up();
      if (stopped(status)) { return status; }
      push_primal = status != crossover_status_t::OPTIMAL;
      if (push_primal) {
        settings.log.printf("Dual simplex ended with status %s, pushing the primal variables\n",
                            crossover_status_name(status));
      }
    }
    if (push_primal) {
      const i_t iterations = std::max(solution.iterations, save_solution.iterations);
      solution             = save_solution;
      solution.iterations  = iterations;
      vstatus              = save_vstatus;
      basic_list           = save_basic;
      nonbasic_list        = save_nonbasic;
      superbasic_list      = save_superbasic;
      deficient_repaired   = 0;
      rank                 = ft.refactor_basis(lp.A,
                               settings,
                               lp.lower,
                               lp.upper,
                               start_time,
                               basic_list,
                               nonbasic_list,
                               vstatus,
                               deficient_repaired,
                               &superbasic_list);
      if (rank != 0) {
        settings.log.printf("Failed to factorize basis. rank %d m %d\n", rank, m);
        return rank < 0 ? return_to_status(rank) : crossover_status_t::NUMERICAL_ISSUES;
      }
    }
  }

  if (push_primal) {
    const f_t primal_push_t0 = tic();
    i_t primal_push_status   = primal_push(lp,
                                         settings,
                                         start_time,
                                         solution,
                                         ft,
                                         basic_list,
                                         nonbasic_list,
                                         superbasic_list,
                                         vstatus,
                                         &primal_pushes);
    primal_push_s            = toc(primal_push_t0);
    if (primal_push_status < 0) { return return_to_status(primal_push_status); }
    compute_dual_solution_from_basis(lp, ft, basic_list, nonbasic_list, solution.y, solution.z);
    print_crossover_info(lp, settings, vstatus, solution, "Primal push complete");
    status = clean_up();
  } else if (status != crossover_status_t::OPTIMAL) {
    settings.log.printf("No primal push needed. No superbasic variables\n");
    // the nonbasic values were snapped to their bounds: x_B of the basis
    compute_basic_primal_from_nonbasic(lp, ft, basic_list, nonbasic_list, solution.x);
    // The dual push leaves basic variables with |z| <= 1e-6 alone. A tighter tolerance needs the
    // reduced costs of the basis itself, as after a primal push.
    if (settings.dual_tol < f_t(1e-6)) {
      compute_dual_solution_from_basis(lp, ft, basic_list, nonbasic_list, solution.y, solution.z);
    }
    status = clean_up();
  }
  if (stopped(status)) { return status; }

  solution.objective      = compute_objective(lp, solution.x);
  solution.user_objective = compute_user_objective(lp, solution.objective);
  const f_t p_viol        = max_primal_violation(lp, solution);
  const f_t d_viol        = max_dual_violation(lp, settings, solution);
  const f_t crossover_s   = toc(crossover_start);

  settings.log.printf("Crossover time %.2f seconds\n", crossover_s);
  settings.log.printf("Total time %.2f seconds\n", toc(start_time));

  if (status == crossover_status_t::OPTIMAL && settings.concurrent_halt != nullptr) {
    *settings.concurrent_halt = 1;
  }

  const lu_factor_metrics_t lu = ft.lu_metrics();
  settings.log.printf(
    "Crossover summary: crossover_backend=native lu_backend=%s status=%d obj=%+.8e "
    "primal_viol=%.3e dual_viol=%.3e dual_pushes=%d primal_pushes=%d "
    "lu_factors=%lld lu_updates=%lld lu_nnz=%lld "
    "lu_factor_s=%.4f lu_ftran_s=%.4f lu_btran_s=%.4f lu_update_s=%.4f lu_growth=%.3f "
    "stage_s[basis=%.4f factor=%.4f dual_push=%.4f primal_push=%.4f cleanup=%.4f] "
    "crossover_s=%.4f\n",
    ft.gtlu_active() ? "gtlu" : "native",
    static_cast<int>(status),
    solution.user_objective,
    p_viol,
    d_viol,
    static_cast<int>(dual_pushes),
    static_cast<int>(primal_pushes),
    static_cast<long long>(lu.factors),
    static_cast<long long>(lu.updates),
    static_cast<long long>(lu.lu_nnz),
    lu.factor_time,
    lu.ftran_time,
    lu.btran_time,
    lu.update_time,
    lu.growth,
    basis_select_s,
    factor_s,
    dual_push_s,
    primal_push_s,
    cleanup_s,
    crossover_s);
  if (ft.gtlu_active()) { settings.log.printf("%s\n", ft.gtlu_stats().c_str()); }
  return status;
}

template <typename i_t, typename f_t>
crossover_status_t off_crossover(const lp_problem_t<i_t, f_t>& lp,
                                 const simplex_solver_settings_t<i_t, f_t>& settings,
                                 const lp_solution_t<i_t, f_t>& initial_solution,
                                 lp_solution_t<i_t, f_t>& solution)
{
  solution                = initial_solution;
  solution.objective      = compute_objective(lp, solution.x);
  solution.user_objective = compute_user_objective(lp, solution.objective);
  const f_t p_viol        = max_primal_violation(lp, solution);
  const f_t d_viol        = max_dual_violation(lp, settings, solution);
  settings.log.printf(
    "Crossover summary: crossover_backend=off (diagnostic interior point) status=%d "
    "obj=%+.8e primal_viol=%.3e dual_viol=%.3e\n",
    static_cast<int>(p_viol <= settings.primal_tol ? crossover_status_t::PRIMAL_FEASIBLE
                                                   : crossover_status_t::NUMERICAL_ISSUES),
    solution.user_objective,
    p_viol,
    d_viol);
  return p_viol <= settings.primal_tol ? crossover_status_t::PRIMAL_FEASIBLE
                                       : crossover_status_t::NUMERICAL_ISSUES;
}

variable_status_t from_highs_basis_status(int32_t status,
                                          double lower,
                                          double upper,
                                          double fixed_tol)
{
  // A basic variable stays basic even when its bounds coincide (e.g. the
  // degenerate slack of an equality row): relabelling it NONBASIC_FIXED would
  // leave cuOpt with fewer than m basic variables.
  if (status == HIGHS_XOVER_BASIS_BASIC) { return variable_status_t::BASIC; }
  if (std::abs(lower - upper) <= fixed_tol) { return variable_status_t::NONBASIC_FIXED; }
  switch (status) {
    case HIGHS_XOVER_BASIS_BASIC: return variable_status_t::BASIC;
    case HIGHS_XOVER_BASIS_LOWER: return variable_status_t::NONBASIC_LOWER;
    case HIGHS_XOVER_BASIS_UPPER: return variable_status_t::NONBASIC_UPPER;
    case HIGHS_XOVER_BASIS_ZERO: return variable_status_t::NONBASIC_FREE;
    default: return variable_status_t::NONBASIC_FREE;
  }
}

// Maps cuOpt's internal LP (A z = rhs, z in [lower, upper], with one unit
// column +/-e_i per inequality/ranged row and zero-cost [0,0] artificial
// columns) to HiGHS's row_lower <= A_struct x <= row_upper form. One unit
// column per row becomes the row's bounds; the other artificials (every row
// has one after convert_user_problem) are left out, since they are always 0.
struct highs_xover_mapping_t {
  std::vector<int> col_new_to_old;
  std::vector<int> dropped_artificials;
  std::vector<int> row_slack_col;
  std::vector<double> row_slack_sign;
  std::vector<double> col_cost, col_lower, col_upper, row_lower, row_upper;
  std::vector<int32_t> a_start, a_index;
  std::vector<double> a_value;
  std::vector<double> pt_primal, pt_dual, pt_reduced_cost;
};

bool build_highs_xover_mapping(const lp_problem_t<int, double>& lp,
                               const lp_solution_t<int, double>& initial_solution,
                               highs_xover_mapping_t& map)
{
  const int m = lp.num_rows;
  const int n = lp.num_cols;
  if (m <= 0 || n < m) { return false; }
  map.row_slack_col.assign(m, -1);
  map.row_slack_sign.assign(m, -1.0);
  auto fixed_zero = [&](int j) { return lp.lower[j] == 0.0 && lp.upper[j] == 0.0; };
  for (int j = 0; j < n; ++j) {
    const int start = lp.A.col_start[j];
    if (lp.A.col_start[j + 1] - start != 1 || lp.objective[j] != 0.0) { continue; }
    const int r    = lp.A.i[start];
    const double v = lp.A.x[start];
    if (r < 0 || r >= m || (v != 1.0 && v != -1.0)) { continue; }
    // Prefer a real bounded slack over a fixed [0,0] artificial column.
    if (map.row_slack_col[r] < 0 || (!fixed_zero(j) && fixed_zero(map.row_slack_col[r]))) {
      map.row_slack_col[r]  = j;
      map.row_slack_sign[r] = v;
    }
  }

  std::vector<char> is_slack(n, 0);
  for (int i = 0; i < m; ++i) {
    if (map.row_slack_col[i] >= 0) { is_slack[map.row_slack_col[i]] = 1; }
  }
  auto is_unit_artificial = [&](int j) {
    const int start = lp.A.col_start[j];
    return fixed_zero(j) && lp.objective[j] == 0.0 && lp.A.col_start[j + 1] - start == 1 &&
           std::abs(lp.A.x[start]) == 1.0;
  };
  map.col_new_to_old.clear();
  map.col_new_to_old.reserve(n);
  map.dropped_artificials.clear();
  for (int j = 0; j < n; ++j) {
    if (is_slack[j]) { continue; }
    (is_unit_artificial(j) ? map.dropped_artificials : map.col_new_to_old).push_back(j);
  }
  // HiGHS needs a column
  if (map.col_new_to_old.empty()) { map.col_new_to_old.swap(map.dropped_artificials); }
  const int num_col = static_cast<int>(map.col_new_to_old.size());
  if (num_col <= 0) { return false; }

  const double sense = lp.obj_scale < 0 ? -1.0 : 1.0;
  map.col_cost.resize(num_col);
  map.col_lower.resize(num_col);
  map.col_upper.resize(num_col);
  map.pt_primal.resize(num_col);
  map.pt_dual.resize(m);
  map.pt_reduced_cost.resize(num_col);
  for (int i = 0; i < m; ++i) {
    map.pt_dual[i] = sense * initial_solution.y[i];
  }
  map.a_start.assign(num_col + 1, 0);
  map.a_index.clear();
  map.a_value.clear();
  for (int k = 0; k < num_col; ++k) {
    const int j      = map.col_new_to_old[k];
    map.col_cost[k]  = sense * lp.objective[j];
    map.col_lower[k] = lp.lower[j];
    map.col_upper[k] = lp.upper[j];
    map.pt_primal[k] = initial_solution.x[j];
    // HiGHS HighsSolution stores duals in the model's sense (sense * min dual)
    map.pt_reduced_cost[k] = sense * initial_solution.z[j];
    for (int p = lp.A.col_start[j]; p < lp.A.col_start[j + 1]; ++p) {
      map.a_index.push_back(lp.A.i[p]);
      map.a_value.push_back(lp.A.x[p]);
    }
    map.a_start[k + 1] = static_cast<int32_t>(map.a_index.size());
  }

  map.row_lower.resize(m);
  map.row_upper.resize(m);
  for (int i = 0; i < m; ++i) {
    const int j = map.row_slack_col[i];
    if (j < 0) {
      map.row_lower[i] = lp.rhs[i];
      map.row_upper[i] = lp.rhs[i];
    } else if (map.row_slack_sign[i] < 0) {
      map.row_lower[i] = lp.rhs[i] + lp.lower[j];
      map.row_upper[i] = lp.rhs[i] + lp.upper[j];
    } else {
      map.row_lower[i] = lp.rhs[i] - lp.upper[j];
      map.row_upper[i] = lp.rhs[i] - lp.lower[j];
    }
  }
  return true;
}

// HighsXoverShouldStop: another solver of a concurrent solve finished, or the user interrupt.
template <typename i_t, typename f_t>
int32_t highs_crossover_should_stop(void* user_data)
{
  return cuopt::halt_requested(*static_cast<const simplex_solver_settings_t<i_t, f_t>*>(user_data))
           ? 1
           : 0;
}

template <typename i_t, typename f_t>
std::optional<crossover_status_t> highs_crossover(
  const lp_problem_t<i_t, f_t>& lp,
  const simplex_solver_settings_t<i_t, f_t>& settings,
  const lp_solution_t<i_t, f_t>& initial_solution,
  f_t start_time,
  lp_solution_t<i_t, f_t>& solution,
  std::vector<variable_status_t>& vstatus,
  std::string& fallback_reason,
  std::string& detail)
{
  if constexpr (!std::is_same_v<i_t, int> || !std::is_same_v<f_t, double>) {
    fallback_reason = "requires int/double";
    settings.log.printf("WARNING: Crossover backend 'highs' requires int/double; using native\n");
    return std::nullopt;
  } else {
    const auto& loader = shared_highs_xover_loader(settings.crossover_highs_library);
    if (!loader.available()) {
      fallback_reason = loader.diagnostic();
      settings.log.printf("WARNING: Crossover backend 'highs' unavailable (%s); using native\n",
                          loader.diagnostic().c_str());
      return std::nullopt;
    }
    if (toc(start_time) > settings.time_limit) { return crossover_status_t::TIME_LIMIT; }
    if (cuopt::halt_requested(settings)) {
      if (!settings.inside_mip) { settings.log.printf("Concurrent halt\n"); }
      return crossover_status_t::CONCURRENT_LIMIT;
    }
    const int m = lp.num_rows;
    const int n = lp.num_cols;
    highs_xover_mapping_t map;
    if (!build_highs_xover_mapping(lp, initial_solution, map)) {
      fallback_reason = "unexpected LP dimensions";
      settings.log.printf(
        "WARNING: Crossover backend 'highs': unexpected LP dims (m=%d n=%d); using native\n", m, n);
      return std::nullopt;
    }
    // col_cost = sense * lp.objective keeps cuOpt's cost scaling so cuOpt's
    // duals / reduced costs already have HiGHS's sign convention.
    const int32_t sense = lp.obj_scale < 0 ? -1 : 1;
    highs_xover_problem_view_t prob{};
    prob.num_col   = static_cast<int32_t>(map.col_new_to_old.size());
    prob.num_row   = m;
    prob.col_cost  = map.col_cost.data();
    prob.col_lower = map.col_lower.data();
    prob.col_upper = map.col_upper.data();
    prob.row_lower = map.row_lower.data();
    prob.row_upper = map.row_upper.data();
    prob.a_start   = map.a_start.data();
    prob.a_index   = map.a_index.data();
    prob.a_value   = map.a_value.data();
    prob.sense     = sense;
    prob.offset    = sense * lp.obj_constant;

    highs_xover_point_view_t pt{};
    pt.primal       = map.pt_primal.data();
    pt.dual         = map.pt_dual.data();
    pt.reduced_cost = map.pt_reduced_cost.data();
    pt.primal_tol   = settings.primal_tol;
    pt.dual_tol     = settings.dual_tol;

    // Clean-up of a non-optimal crossover vertex (crossover_highs_cleanup):
    // a PDLP point is only approximately complementary, so IPX crossover can
    // stop at a vertex that keeps the PDLP dual error (status 1) or, from a
    // loose point, at a primal-infeasible one (status 2).
    int cleanup = resolve_crossover_highs_cleanup(settings.crossover_highs_cleanup);
    if (cleanup == 1 && loader.compute_v2() == nullptr) {
      settings.log.printf(
        "WARNING: libhighs has highs_xover ABI revision %u (< 2); HiGHS clean-up unavailable, "
        "using cuOpt primal simplex clean-up\n",
        loader.revision());
      cleanup = 2;
    }
    settings.log.printf("Starting HiGHS crossover (%s, %s, clean-up %s)\n",
                        loader.build_info().c_str(),
                        loader.library_path().c_str(),
                        crossover_highs_cleanup_name(cleanup));
    highs_xover_result_t res;
    if (loader.compute_v3() != nullptr || loader.compute_v2() != nullptr) {
      highs_xover_options_view_t opts{};
      opts.cleanup          = cleanup == 1 ? HIGHS_XOVER_CLEANUP_SIMPLEX : HIGHS_XOVER_CLEANUP_NONE;
      opts.simplex_strategy = -1;
      opts.time_limit       = std::isfinite(settings.time_limit)
                                ? std::max(settings.time_limit - toc(start_time), 1e-3)
                                : 0.0;
      if (loader.compute_v3() != nullptr) {
        // The callback only reads the settings
        auto* user_data = const_cast<void*>(static_cast<const void*>(&settings));
        res             = compute_highs_xover_v3(
          loader.compute_v3(), prob, pt, opts, &highs_crossover_should_stop<i_t, f_t>, user_data);
      } else {
        res = compute_highs_xover_v2(loader.compute_v2(), prob, pt, opts);
      }
    } else {
      res = compute_highs_xover(loader.compute(), prob, pt);
    }
    // A stopped or timed out crossover ends the solve: never the native crossover (it would
    // start over), never a primal feasible or numerical status. Before revision 3 libhighs
    // reports a time limit as a failure or a non-optimal vertex, and ignores the halt flags.
    if (res.status != HIGHS_XOVER_STATUS_OPTIMAL) {
      if (res.status == HIGHS_XOVER_STATUS_STOPPED || cuopt::halt_requested(settings)) {
        settings.log.printf("HiGHS crossover stopped after %.2fs\n", res.wall_time);
        if (!settings.inside_mip) { settings.log.printf("Concurrent halt\n"); }
        return crossover_status_t::CONCURRENT_LIMIT;
      }
      if (res.status == HIGHS_XOVER_STATUS_TIME_LIMIT || toc(start_time) > settings.time_limit) {
        settings.log.printf("HiGHS crossover reached the time limit after %.2fs\n", res.wall_time);
        return crossover_status_t::TIME_LIMIT;
      }
    }
    if (res.status == HIGHS_XOVER_STATUS_FAILURE) {
      fallback_reason = res.error;
      settings.log.printf(
        "WARNING: HiGHS crossover failed (%s); falling back to native crossover\n",
        res.error.c_str());
      return std::nullopt;
    }

    solution.x.assign(n, 0.0);
    solution.y.assign(m, 0.0);
    solution.z.assign(n, 0.0);
    vstatus.resize(n);
    const auto num_col = static_cast<int>(map.col_new_to_old.size());
    for (int k = 0; k < num_col; ++k) {
      const int j   = map.col_new_to_old[k];
      solution.x[j] = res.primal[k];
      solution.z[j] = sense * res.reduced_cost[k];
      vstatus[j] =
        from_highs_basis_status(res.col_status[k], lp.lower[j], lp.upper[j], settings.fixed_tol);
    }
    // Structural row activities A_struct * x_struct (slack columns are 0 here).
    std::vector<f_t> ax(m, 0.0);
    matrix_vector_multiply(lp.A, 1.0, solution.x, 0.0, ax);
    for (int i = 0; i < m; ++i) {
      solution.y[i] = sense * res.dual[i];
      const int j   = map.row_slack_col[i];
      if (j >= 0) {
        const double sign = map.row_slack_sign[i];
        solution.x[j]     = sign * (lp.rhs[i] - ax[i]);
        solution.z[j]     = -sign * solution.y[i];
        // Row activity a x = rhs - sign * x_j: with a +1 slack (standard
        // form, or a unit structural column taken as the row's slack) the
        // row at its lower bound means the slack at its upper bound.
        int32_t row_status = res.row_status[i];
        if (sign > 0.0 && row_status == HIGHS_XOVER_BASIS_LOWER) {
          row_status = HIGHS_XOVER_BASIS_UPPER;
        } else if (sign > 0.0 && row_status == HIGHS_XOVER_BASIS_UPPER) {
          row_status = HIGHS_XOVER_BASIS_LOWER;
        }
        vstatus[j] =
          from_highs_basis_status(row_status, lp.lower[j], lp.upper[j], settings.fixed_tol);
      }
    }
    // Artificials HiGHS did not see: nonbasic at 0, reduced cost 0 - a_j^T y. HiGHS's basis has m
    // basic columns and rows without them.
    for (const int j : map.dropped_artificials) {
      const int p   = lp.A.col_start[j];
      solution.x[j] = 0.0;
      solution.z[j] = -lp.A.x[p] * solution.y[lp.A.i[p]];
      vstatus[j]    = variable_status_t::NONBASIC_FIXED;
    }

    solution.iterations = initial_solution.iterations + res.num_iterations;
    if (res.has_stats) { solution.iterations += res.stats.cleanup_iterations; }
    solution.objective      = compute_objective(lp, solution.x);
    solution.user_objective = compute_user_objective(lp, solution.objective);
    f_t p_viol              = max_primal_violation(lp, solution);
    f_t d_viol              = max_dual_violation(lp, settings, solution);

    // cuOpt clean-up (crossover_highs_cleanup = 2): primal simplex phase 2
    // from the primal-feasible HiGHS vertex.
    int cuopt_cleanup_iters = 0;
    double cuopt_cleanup_s  = 0.0;
    if (cleanup == 2 && res.status != HIGHS_XOVER_STATUS_OPTIMAL && p_viol <= settings.primal_tol) {
      const f_t t_clean                                   = tic();
      simplex_solver_settings_t<i_t, f_t> primal_settings = settings;
      primal_settings.iteration_limit                     = std::numeric_limits<i_t>::max();
      i_t primal_iter                                     = 0;
      const primal_status_t primal_status =
        primal_phase2(2, start_time, lp, primal_settings, vstatus, solution, primal_iter);
      cuopt_cleanup_s     = toc(t_clean);
      cuopt_cleanup_iters = primal_iter;
      solution.iterations += primal_iter;
      if (toc(start_time) > settings.time_limit) { return crossover_status_t::TIME_LIMIT; }
      if (cuopt::halt_requested(settings)) {
        if (!settings.inside_mip) { settings.log.printf("Concurrent halt\n"); }
        return crossover_status_t::CONCURRENT_LIMIT;
      }
      solution.objective      = compute_objective(lp, solution.x);
      solution.user_objective = compute_user_objective(lp, solution.objective);
      p_viol                  = max_primal_violation(lp, solution);
      d_viol                  = max_dual_violation(lp, settings, solution);
      if (primal_status == primal_status_t::OPTIMAL && p_viol <= settings.primal_tol &&
          is_dual_feasible(lp, settings, solution)) {
        res.status = HIGHS_XOVER_STATUS_OPTIMAL;
      }
    }

    settings.log.printf(
      "Crossover summary: crossover_backend=highs cleanup=%s status=%d obj=%+.8e "
      "highs_obj=%+.8e primal_viol=%.3e dual_viol=%.3e highs_primal_viol=%.3e "
      "highs_dual_viol=%.3e pushes=%d iters=%d xover_status=%d xover_obj=%+.8e "
      "xover_primal_viol=%.3e xover_dual_viol=%.3e xover_s=%.4f cleanup_run=%d "
      "cleanup_iters=%d cleanup_s=%.4f crossover_s=%.4f\n",
      crossover_highs_cleanup_name(cleanup),
      res.status,
      solution.user_objective,
      res.objective,
      p_viol,
      d_viol,
      res.max_primal_violation,
      res.max_dual_violation,
      res.num_pushes,
      res.num_iterations,
      res.has_stats ? res.stats.crossover_status : res.status,
      res.has_stats ? res.stats.crossover_objective : res.objective,
      res.has_stats ? res.stats.crossover_max_primal_violation : res.max_primal_violation,
      res.has_stats ? res.stats.crossover_max_dual_violation : res.max_dual_violation,
      res.has_stats ? res.stats.crossover_time : res.wall_time,
      (res.has_stats && res.stats.cleanup_run) || cuopt_cleanup_iters > 0 ? 1 : 0,
      res.has_stats ? res.stats.cleanup_iterations : cuopt_cleanup_iters,
      res.has_stats ? res.stats.cleanup_time : cuopt_cleanup_s,
      res.wall_time + cuopt_cleanup_s);

    if (res.status == HIGHS_XOVER_STATUS_OPTIMAL && p_viol <= settings.primal_tol &&
        is_dual_feasible(lp, settings, solution)) {
      if (settings.concurrent_halt != nullptr) { *settings.concurrent_halt = 1; }
      return crossover_status_t::OPTIMAL;
    }
    char text[160];
    std::snprintf(text,
                  sizeof(text),
                  " highs_status=%d objective=%+.8e primal_violation=%.1e dual_violation=%.1e",
                  res.status,
                  solution.user_objective,
                  p_viol,
                  d_viol);
    detail = text;
    return p_viol <= settings.primal_tol ? crossover_status_t::PRIMAL_FEASIBLE
                                         : crossover_status_t::NUMERICAL_ISSUES;
  }
}

const char* crossover_status_name(crossover_status_t status)
{
  switch (status) {
    case crossover_status_t::OPTIMAL: return "optimal";
    case crossover_status_t::PRIMAL_FEASIBLE: return "primal feasible";
    case crossover_status_t::DUAL_FEASIBLE: return "dual feasible";
    case crossover_status_t::TIME_LIMIT: return "time limit";
    case crossover_status_t::NUMERICAL_ISSUES: return "numerical issues";
    case crossover_status_t::CONCURRENT_LIMIT: return "stopped";
  }
  return "unknown";
}

template <typename i_t, typename f_t>
crossover_status_t crossover(const lp_problem_t<i_t, f_t>& lp,
                             const simplex_solver_settings_t<i_t, f_t>& settings,
                             const lp_solution_t<i_t, f_t>& initial_solution,
                             f_t start_time,
                             lp_solution_t<i_t, f_t>& solution,
                             std::vector<variable_status_t>& vstatus,
                             crossover_info_t* info)
{
  if (forced_crossover_status_for_tests.has_value()) {
    const auto status = *forced_crossover_status_for_tests;
    settings.log.printf("Crossover status forced to %d (test hook)\n", static_cast<int>(status));
    return status;
  }
  const int backend = resolve_crossover_backend(settings.crossover_backend);
  if (info != nullptr) { *info = crossover_info_t{backend, {}, {}}; }
  if (backend == 2) { return off_crossover(lp, settings, initial_solution, solution); }
  if (backend == 1) {
    std::string fallback_reason;
    std::string detail;
    const auto status = highs_crossover(
      lp, settings, initial_solution, start_time, solution, vstatus, fallback_reason, detail);
    if (status.has_value()) {
      if (info != nullptr) { info->detail = std::move(detail); }
      return *status;
    }
    if (info != nullptr) { *info = crossover_info_t{0, std::move(fallback_reason), {}}; }
  }
  return native_crossover(lp, settings, initial_solution, start_time, solution, vstatus);
}

#ifdef DUAL_SIMPLEX_INSTANTIATE_DOUBLE

template crossover_status_t crossover<int, double>(
  const lp_problem_t<int, double>& problem,
  const simplex_solver_settings_t<int, double>& settings,
  const lp_solution_t<int, double>& initial_solution,
  double start_time,
  lp_solution_t<int, double>& solution,
  std::vector<variable_status_t>& vstatus,
  crossover_info_t* info);

#endif

}  // namespace cuopt::mathematical_optimization::simplex
