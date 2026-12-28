/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Adapter from basis_update_mpf_t to gtlu::BasisLu (gtopt-lu).
//
// Compiled with C++26 (the standard of gtlu) in the object library
// cuopt_gtlu when CUOPT_GTLU_FACTOR=ON; see gtlu_basis_factor.hpp. Only
// this file includes gtlu headers.

#include <dual_simplex/gtlu_basis_factor.hpp>

#include <gtlu/basis_lu.hpp>

#include <algorithm>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

static_assert(std::is_same_v<int, gtlu::Index>, "cuOpt's i_t = int must be gtlu::Index");

namespace cuopt::mathematical_optimization::simplex {

bool gtlu_factor_available() { return true; }

struct gtlu_basis_factor_t::impl_t {
  gtlu::BasisLu lu;
  gtlu::SparseVec work;     // sparse solves (all zero between calls)
  gtlu::SparseVec spike_x;  // the last FTRAN that saved the spike
  int m         = 0;
  bool spike_ok = false;
  // Refactor clock (growth_work_since_factor): U nonzeros at the factor,
  // and the solve work the updates caused since.
  int64_t u_nnz_factor = 0;
  double growth_work   = 0.0;

  // The part of the last solve's work due to the updates: reading the
  // Forrest-Tomlin row etas, and the rest in proportion to the entries the
  // updates added to U.  eta_work: gtlu's work units of the eta stage.
  void note_growth(double eta_work)
  {
    const double w     = static_cast<double>(lu.stats().last_solve_work);
    const double u     = static_cast<double>(lu.u_nnz());
    const double added = u - static_cast<double>(u_nnz_factor);
    eta_work           = std::min(eta_work, w);
    growth_work += eta_work;
    if (added > 0.0) {
      growth_work += (w - eta_work) * added / (static_cast<double>(lu.l_nnz()) + u);
    }
  }
};

namespace {

// gtlu's work units per eta entry or eta pivot a solve reads (the weight of
// BasisLuStats::sweep_work in last_solve_work)
constexpr double eta_read_work = 4.0;

// Running density averages of gtlu (SolveHint::stream): the solves of the
// basis change itself (entering column, leaving row) apart from the others
// (steepest-edge, bound flips, dense-ish refreshes), whose results are
// usually denser and would push the sparse ones to dense sweeps.
constexpr gtlu::SolveHint pivot_solve{.expected_density = -1.0, .stream = 0};
constexpr gtlu::SolveHint other_solve{.expected_density = -1.0, .stream = 1};

}  // namespace

gtlu_basis_factor_t::gtlu_basis_factor_t() : impl_(std::make_unique<impl_t>()) {}
gtlu_basis_factor_t::~gtlu_basis_factor_t() = default;
gtlu_basis_factor_t::gtlu_basis_factor_t(const gtlu_basis_factor_t& other)
  : impl_(std::make_unique<impl_t>(*other.impl_)), counters_(other.counters_)
{
}
gtlu_basis_factor_t& gtlu_basis_factor_t::operator=(const gtlu_basis_factor_t& other)
{
  if (this != &other) {
    impl_     = std::make_unique<impl_t>(*other.impl_);
    counters_ = other.counters_;
  }
  return *this;
}

void gtlu_basis_factor_t::setup(double pivot_threshold,
                                double pivot_tolerance,
                                int update_limit,
                                double roundoff_drop)
{
  gtlu::BasisLuOptions opts = impl_->lu.options();
  opts.pivot_threshold      = pivot_threshold;
  opts.pivot_tolerance      = pivot_tolerance;
  opts.update_limit         = std::max(1, update_limit);
  // cuOpt repairs a singular basis itself (basis_repair): gtlu reports the
  // unpivoted slots and rows
  opts.replace_singular = false;
  opts.update           = gtlu::UpdateMethod::forrest_tomlin;
  if (roundoff_drop >= 0) { opts.roundoff_drop = roundoff_drop; }
  impl_->lu.set_options(opts);
}

int gtlu_basis_factor_t::factor(int m,
                                int n,
                                const int* col_start,
                                const int* row_index,
                                const double* values,
                                const std::vector<int>& basic_list,
                                std::vector<int>& deficient,
                                std::vector<int>& slacks_needed)
{
  impl_t& d = *impl_;
  deficient.clear();
  slacks_needed.clear();
  d.spike_ok = false;
  if (d.m != m) {
    d.m = m;
    d.work.resize(m);
    d.spike_x.resize(m);
  } else {
    d.spike_x.clear();
  }
  const auto nnz = static_cast<std::size_t>(col_start[n]);
  const gtlu::CscView a{
    .n_rows  = m,
    .n_cols  = n,
    .col_ptr = {col_start, static_cast<std::size_t>(n) + 1},
    .row_idx = {row_index, nnz},
    .values  = {values, nnz},
  };
  ++counters_.factors;
  const auto result = d.lu.factor(a, std::span<const int>{basic_list.data(), basic_list.size()});
  d.growth_work     = 0.0;
  d.u_nnz_factor    = 0;
  if (result) {
    d.u_nnz_factor = d.lu.u_nnz();
    return 0;
  }
  if (result.error().status != gtlu::Status::singular) {
    ++counters_.failures;
    return -1;
  }
  const auto slots = d.lu.deficient_slots();
  const auto rows  = d.lu.deficient_rows();
  if (slots.empty() || slots.size() != rows.size()) {
    ++counters_.failures;
    return -1;
  }
  ++counters_.singular;
  deficient.assign(slots.begin(), slots.end());
  slacks_needed.assign(rows.begin(), rows.end());
  return static_cast<int>(deficient.size());
}

namespace {

// A solve vector that is not of the basis dimension is a caller bug: gtlu
// would leave it unsolved (older gtlu: silently), so it must never be
// taken as a solution.  The solve calls return no status that their
// callers check, so it is an exception, as require_native.
[[noreturn]] void gtlu_unsolved_error(const char* what)
{
  throw std::logic_error(
    std::format("gtlu_basis_factor_t::{}: the solve was refused (no factor)", what));
}

[[noreturn]] void gtlu_size_error(const char* what, std::size_t size, int m)
{
  throw std::logic_error(std::format(
    "gtlu_basis_factor_t::{}: vector of size {} for a basis of dimension {}", what, size, m));
}

}  // namespace

void gtlu_basis_factor_t::ftran_dense(std::vector<double>& x)
{
  ++counters_.ftrans;
  if (x.size() != static_cast<std::size_t>(impl_->m)) {
    ++counters_.size_mismatches;
    gtlu_size_error("ftran_dense", x.size(), impl_->m);
  }
  impl_->lu.ftran(std::span<double>{x.data(), x.size()});
  if (!impl_->lu.last_solve_ok()) { gtlu_unsolved_error("ftran_dense"); }
}

void gtlu_basis_factor_t::btran_dense(std::vector<double>& y)
{
  ++counters_.btrans;
  if (y.size() != static_cast<std::size_t>(impl_->m)) {
    ++counters_.size_mismatches;
    gtlu_size_error("btran_dense", y.size(), impl_->m);
  }
  impl_->lu.btran(std::span<double>{y.data(), y.size()});
  if (!impl_->lu.last_solve_ok()) { gtlu_unsolved_error("btran_dense"); }
}

namespace {

// (index, value) lists -> gtlu::SparseVec, which is all zero on entry.
// Duplicate indices are summed (cuOpt's sparse vectors have none).  An
// index outside the basis dimension throws (the vector is cleared first).
void gtlu_load(gtlu::SparseVec& w,
               const std::vector<int>& idx,
               const std::vector<double>& val,
               int64_t& size_mismatches)
{
  w.count       = 0;
  const auto nz = idx.size();
  for (std::size_t k = 0; k < nz; ++k) {
    const int i = idx[k];
    if (i < 0 || i >= w.size) {
      w.clear();
      ++size_mismatches;
      throw std::logic_error(std::format(
        "gtlu_basis_factor_t: sparse index {} outside the basis dimension {}", i, w.size));
    }
    const double v = val[k];
    if (v == 0.0) { continue; }
    if (w.array[i] != 0.0) {
      w.array[i] += v;
      if (w.array[i] == 0.0) { w.array[i] = 1e-300; }  // keep the listed entry nonzero
    } else {
      w.push(i, v);
    }
  }
}

// gtlu::SparseVec -> (index, value) lists. keep = false zeroes w.
void gtlu_store(gtlu::SparseVec& w, std::vector<int>& idx, std::vector<double>& val, bool keep)
{
  if (w.count < 0) { w.rebuild_index(); }
  idx.clear();
  val.clear();
  idx.reserve(w.count);
  val.reserve(w.count);
  for (int k = 0; k < w.count; ++k) {
    const int i    = w.index[k];
    const double v = w.array[i];
    if (v != 0.0) {
      idx.push_back(i);
      val.push_back(v);
    }
  }
  if (!keep) { w.clear(); }
}

}  // namespace

void gtlu_basis_factor_t::ftran_sparse(const std::vector<int>& rhs_index,
                                       const std::vector<double>& rhs_value,
                                       std::vector<int>& x_index,
                                       std::vector<double>& x_value,
                                       bool save_spike)
{
  impl_t& d = *impl_;
  ++counters_.ftrans;
  const auto skips  = d.lu.stats().eta_skips;
  const auto growth = [&] {
    if (!d.lu.last_solve_ok()) { gtlu_unsolved_error("ftran_sparse"); }
    // the FTRAN reads every eta, or none when no eta reads the vector
    const bool read = d.lu.stats().eta_skips == skips;
    d.note_growth(read ? eta_read_work *
                           static_cast<double>(d.lu.update_nnz() + d.lu.updates_since_factor())
                       : 0.0);
  };
  if (save_spike) {
    d.spike_x.clear();
    d.spike_ok = false;
    gtlu_load(d.spike_x, rhs_index, rhs_value, counters_.size_mismatches);
    d.lu.ftran(d.spike_x, true, pivot_solve);
    growth();
    gtlu_store(d.spike_x, x_index, x_value, true);
    d.spike_ok = true;
  } else {
    gtlu_load(d.work, rhs_index, rhs_value, counters_.size_mismatches);
    d.lu.ftran(d.work, false, other_solve);
    growth();
    gtlu_store(d.work, x_index, x_value, false);
  }
}

void gtlu_basis_factor_t::btran_sparse(const std::vector<int>& rhs_index,
                                       const std::vector<double>& rhs_value,
                                       std::vector<int>& y_index,
                                       std::vector<double>& y_value,
                                       bool leaving_row)
{
  impl_t& d = *impl_;
  ++counters_.btrans;
  gtlu_load(d.work, rhs_index, rhs_value, counters_.size_mismatches);
  d.lu.btran(d.work, leaving_row ? pivot_solve : other_solve);
  if (!d.lu.last_solve_ok()) { gtlu_unsolved_error("btran_sparse"); }
  // the BTRAN visits every eta pivot, and the etas of the nonzero ones
  // (not counted: their number is not reported)
  d.note_growth(eta_read_work * static_cast<double>(d.lu.updates_since_factor()));
  gtlu_store(d.work, y_index, y_value, false);
}

gtlu_basis_factor_t::update_result_t gtlu_basis_factor_t::update(int slot)
{
  impl_t& d = *impl_;
  ++counters_.updates;
  if (!d.spike_ok || slot < 0 || slot >= d.m) {
    ++counters_.invalid;
    return update_invalid;
  }
  const double alpha = d.spike_x.array[slot];
  d.spike_ok         = false;
  // Forrest-Tomlin from the pivot: the kept spike is the entering column
  const gtlu::UpdateStatus status = d.lu.update(slot, alpha);
  switch (status) {
    case gtlu::UpdateStatus::ok: return update_ok;
    case gtlu::UpdateStatus::refactor_needed:
      ++counters_.refactor_asked;
      return update_refactor_needed;
    case gtlu::UpdateStatus::unstable: ++counters_.unstable; return update_unstable;
    case gtlu::UpdateStatus::invalid: break;
  }
  ++counters_.invalid;
  return update_invalid;
}

double gtlu_basis_factor_t::factor_work() const
{
  return static_cast<double>(impl_->lu.stats().factor_work);
}

double gtlu_basis_factor_t::last_solve_work() const
{
  return static_cast<double>(impl_->lu.stats().last_solve_work);
}

double gtlu_basis_factor_t::growth_work_since_factor() const
{
  return impl_->growth_work;
}

double gtlu_basis_factor_t::growth() const { return static_cast<double>(impl_->lu.stats().growth); }

int gtlu_basis_factor_t::dim() const { return impl_->m; }

int64_t gtlu_basis_factor_t::lu_nnz() const
{
  return impl_->lu.l_nnz() + impl_->lu.u_nnz() + impl_->m;
}

std::string gtlu_basis_factor_t::stats_string() const
{
  const gtlu::BasisLuStats& s = impl_->lu.stats();
  return std::format(
    "gtlu: factors {} updates {} unstable {} ftrans {} btrans {} hyper_stages {} "
    "dense_stages {} kernel_dim {} pivot_ratio {:.3g} growth {:.3g} max_update_error {:.3g} "
    "l_nnz {} u_nnz {} update_nnz {} roundoff_drops {} factor_work {} solve_work {}",
    s.factors,
    s.updates,
    s.unstable_updates,
    s.ftrans,
    s.btrans,
    s.hyper_stages,
    s.dense_stages,
    s.kernel_dim,
    s.pivot_ratio,
    s.growth,
    s.max_update_error,
    impl_->lu.l_nnz(),
    impl_->lu.u_nnz(),
    impl_->lu.update_nnz(),
    s.roundoff_drops,
    s.factor_work,
    s.solve_work);
}

}  // namespace cuopt::mathematical_optimization::simplex
