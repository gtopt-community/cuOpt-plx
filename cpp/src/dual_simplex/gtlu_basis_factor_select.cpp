/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Backend selection and the factor handle of basis_update_mpf_t (always
// compiled, cuOpt's own standard). Without CUOPT_GTLU_FACTOR it also
// provides an empty gtlu_basis_factor_t that is never used: the backend
// then always resolves to cuOpt's own LU.

#include <dual_simplex/gtlu_basis_factor.hpp>

#include <utilities/logger.hpp>

#include <cstdlib>
#include <mutex>
#include <string>

namespace cuopt::mathematical_optimization::simplex {

#ifndef CUOPT_GTLU_FACTOR
bool gtlu_factor_available() { return false; }

struct gtlu_basis_factor_t::impl_t {};
gtlu_basis_factor_t::gtlu_basis_factor_t() : impl_(std::make_unique<impl_t>()) {}
gtlu_basis_factor_t::~gtlu_basis_factor_t() = default;
gtlu_basis_factor_t::gtlu_basis_factor_t(const gtlu_basis_factor_t& other)
  : impl_(std::make_unique<impl_t>()), counters_(other.counters_)
{
}
gtlu_basis_factor_t& gtlu_basis_factor_t::operator=(const gtlu_basis_factor_t& other)
{
  counters_ = other.counters_;
  return *this;
}
void gtlu_basis_factor_t::setup(double, double, int, double) {}
int gtlu_basis_factor_t::factor(int,
                                int,
                                const int*,
                                const int*,
                                const double*,
                                const std::vector<int>&,
                                std::vector<int>&,
                                std::vector<int>&)
{
  return -1;
}
void gtlu_basis_factor_t::ftran_dense(std::vector<double>&) {}
void gtlu_basis_factor_t::ftran_sparse(const std::vector<int>&,
                                       const std::vector<double>&,
                                       std::vector<int>&,
                                       std::vector<double>&,
                                       bool)
{
}
void gtlu_basis_factor_t::btran_dense(std::vector<double>&) {}
void gtlu_basis_factor_t::btran_sparse(const std::vector<int>&,
                                       const std::vector<double>&,
                                       std::vector<int>&,
                                       std::vector<double>&,
                                       bool)
{
}
gtlu_basis_factor_t::update_result_t gtlu_basis_factor_t::update(int) { return update_invalid; }
double gtlu_basis_factor_t::factor_work() const { return 0.0; }
double gtlu_basis_factor_t::last_solve_work() const { return 0.0; }
double gtlu_basis_factor_t::growth_work_since_factor() const { return 0.0; }
double gtlu_basis_factor_t::growth() const { return 0.0; }
int gtlu_basis_factor_t::dim() const { return 0; }
int64_t gtlu_basis_factor_t::lu_nnz() const { return 0; }
std::string gtlu_basis_factor_t::stats_string() const { return "gtlu: not built"; }
#endif

gtlu_factor_handle_t::gtlu_factor_handle_t()  = default;
gtlu_factor_handle_t::~gtlu_factor_handle_t() = default;
gtlu_factor_handle_t::gtlu_factor_handle_t(const gtlu_factor_handle_t& other)
  : p_(other.p_ ? std::make_unique<gtlu_basis_factor_t>(*other.p_) : nullptr),
    active_(other.active_)
{
}
gtlu_factor_handle_t& gtlu_factor_handle_t::operator=(const gtlu_factor_handle_t& other)
{
  if (this != &other) {
    p_      = other.p_ ? std::make_unique<gtlu_basis_factor_t>(*other.p_) : nullptr;
    active_ = other.active_;
  }
  return *this;
}
gtlu_factor_handle_t::gtlu_factor_handle_t(gtlu_factor_handle_t&& other) noexcept = default;
gtlu_factor_handle_t& gtlu_factor_handle_t::operator=(gtlu_factor_handle_t&& other) noexcept =
  default;

gtlu_basis_factor_t& gtlu_factor_handle_t::get()
{
  if (!p_) { p_ = std::make_unique<gtlu_basis_factor_t>(); }
  return *p_;
}

int resolve_simplex_factor_backend(int setting)
{
  int backend = setting;
  if (const char* env = std::getenv("CUOPT_SIMPLEX_FACTOR_BACKEND")) {
    const std::string v{env};
    if (v == "gtlu" || v == "1") {
      backend = 1;
    } else if (v == "native" || v == "cuopt" || v == "0") {
      backend = 0;
    }
  }
  if (backend == 1 && !gtlu_factor_available()) {
    static std::once_flag warned;
    std::call_once(warned, [] {
      CUOPT_LOG_WARN(
        "simplex_factor_backend=gtlu requested, but cuOpt was built without "
        "CUOPT_GTLU_FACTOR=ON; using native LU");
    });
    return 0;
  }
  return backend == 1 ? 1 : 0;
}

double resolve_gtlu_roundoff_drop(double setting)
{
  if (const char* env = std::getenv("CUOPT_GTLU_ROUNDOFF_DROP")) {
    char* end      = nullptr;
    const double v = std::strtod(env, &end);
    if (end != env) { return v; }
  }
  return setting;
}

double resolve_gtlu_refactor_growth(double setting)
{
  if (const char* env = std::getenv("CUOPT_GTLU_REFACTOR_GROWTH")) {
    char* end      = nullptr;
    const double v = std::strtod(env, &end);
    if (end != env) { return v; }
  }
  return setting;
}

}  // namespace cuopt::mathematical_optimization::simplex
