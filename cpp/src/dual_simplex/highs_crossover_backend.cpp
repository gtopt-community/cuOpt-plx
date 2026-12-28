/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <dual_simplex/highs_crossover_backend.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <system_error>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace cuopt::mathematical_optimization::simplex {

namespace {

#ifdef _WIN32
using library_symbol_t = FARPROC;
void* open_library(const char* name) { return reinterpret_cast<void*>(LoadLibraryA(name)); }
void close_library(void* h) { FreeLibrary(reinterpret_cast<HMODULE>(h)); }
library_symbol_t find_symbol(void* h, const char* name)
{
  return GetProcAddress(reinterpret_cast<HMODULE>(h), name);
}
const char* library_error() { return "LoadLibrary failed"; }
#else
using library_symbol_t = void*;
void* open_library(const char* name) { return dlopen(name, RTLD_NOW | RTLD_LOCAL); }
void close_library(void* h) { dlclose(h); }
library_symbol_t find_symbol(void* h, const char* name) { return dlsym(h, name); }
const char* library_error()
{
  const char* err = dlerror();
  return err != nullptr ? err : "unknown dlopen/dlsym error";
}
#endif

template <typename fn_t>
fn_t symbol_as(library_symbol_t sym)
{
  return reinterpret_cast<fn_t>(sym);
}

bool parse_backend_name(const std::string& v, int& backend)
{
  if (v == "native" || v == "cuopt" || v == "0") {
    backend = 0;
    return true;
  }
  if (v == "highs" || v == "1") {
    backend = 1;
    return true;
  }
  if (v == "off" || v == "none" || v == "2") {
    backend = 2;
    return true;
  }
  return false;
}

bool parse_cleanup_name(const std::string& v, int& cleanup)
{
  if (v == "none" || v == "off" || v == "0") {
    cleanup = 0;
    return true;
  }
  if (v == "highs" || v == "1") {
    cleanup = 1;
    return true;
  }
  if (v == "cuopt" || v == "native" || v == "2") {
    cleanup = 2;
    return true;
  }
  return false;
}

}  // namespace

int resolve_crossover_highs_cleanup(int setting)
{
  int cleanup = setting;
  if (const char* env = std::getenv("CUOPT_CROSSOVER_HIGHS_CLEANUP")) {
    int from_env = cleanup;
    if (parse_cleanup_name(env, from_env)) { cleanup = from_env; }
  }
  if (cleanup < 0 || cleanup > 2) { return 1; }
  return cleanup;
}

const char* crossover_highs_cleanup_name(int cleanup)
{
  switch (cleanup) {
    case 0: return "none";
    case 2: return "cuopt";
    default: return "highs";
  }
}

int resolve_crossover_backend(int setting)
{
  int backend = setting;
  if (const char* env = std::getenv("CUOPT_CROSSOVER_BACKEND")) {
    int from_env = backend;
    if (parse_backend_name(env, from_env)) { backend = from_env; }
  }
  if (backend < 0 || backend > 2) { return 0; }
  return backend;
}

const char* crossover_backend_name(int backend)
{
  switch (backend) {
    case 1: return "highs";
    case 2: return "off";
    default: return "native";
  }
}

highs_xover_loader_t::~highs_xover_loader_t() { reset(); }

void highs_xover_loader_t::reset()
{
  if (handle_ != nullptr) { close_library(handle_); }
  handle_     = nullptr;
  compute_    = nullptr;
  compute_v2_ = nullptr;
  compute_v3_ = nullptr;
  revision_   = 0;
  build_info_.clear();
  diagnostic_.clear();
  library_path_.clear();
}

bool highs_xover_loader_t::load(const std::string& library_path)
{
  reset();
  std::ostringstream errors;
  auto try_symbols = [&](void* sym_handle, const char* label) {
    auto version_fn =
      symbol_as<highs_xover_abi_version_fn>(find_symbol(sym_handle, "highs_xover_abi_version"));
    auto info_fn =
      symbol_as<highs_xover_build_info_fn>(find_symbol(sym_handle, "highs_xover_build_info"));
    auto compute_fn =
      symbol_as<highs_xover_compute_fn>(find_symbol(sym_handle, "highs_xover_compute"));
    if (version_fn == nullptr || info_fn == nullptr || compute_fn == nullptr) {
      errors << label << ": highs_xover_* symbols not exported; ";
      return false;
    }
    const uint32_t version = version_fn();
    if (version != HIGHS_XOVER_ABI_VERSION) {
      errors << label << ": highs_xover ABI version " << version
             << " != " << HIGHS_XOVER_ABI_VERSION << "; ";
      return false;
    }
    const char* info = info_fn();
    build_info_      = info != nullptr ? info : "";
    compute_         = compute_fn;
    // Additive revision 2 (optional): highs_xover_compute_v2.
    auto revision_fn =
      symbol_as<highs_xover_abi_revision_fn>(find_symbol(sym_handle, "highs_xover_abi_revision"));
    auto compute_v2_fn =
      symbol_as<highs_xover_compute_v2_fn>(find_symbol(sym_handle, "highs_xover_compute_v2"));
    revision_ = revision_fn != nullptr ? revision_fn() : 1;
    if (revision_ >= 2 && compute_v2_fn != nullptr) { compute_v2_ = compute_v2_fn; }
    // Additive revision 3 (optional): highs_xover_compute_v3.
    auto compute_v3_fn =
      symbol_as<highs_xover_compute_v3_fn>(find_symbol(sym_handle, "highs_xover_compute_v3"));
    if (revision_ >= 3 && compute_v3_fn != nullptr) { compute_v3_ = compute_v3_fn; }
    diagnostic_ = std::string("loaded from ") + label;
    return true;
  };

  const std::string path = library_path.empty() ? default_highs_xover_library() : library_path;
  if (path.empty()) {
    diagnostic_ =
      "no HiGHS library: set crossover_highs_library to the absolute path of libhighs, or build "
      "cuOpt with -DCUOPT_HIGHS_LIBRARY=<path>";
    if (std::getenv("CUOPT_HIGHS_XOVER_LIBRARY") != nullptr) {
      diagnostic_ += "; the environment variable CUOPT_HIGHS_XOVER_LIBRARY is not read any more";
    }
    return false;
  }
  if (!std::filesystem::path(path).is_absolute()) {
    diagnostic_ = "crossover_highs_library must be an absolute path: " + path;
    return false;
  }
  handle_ = open_library(path.c_str());
  if (handle_ == nullptr) {
    diagnostic_ = "cannot open " + path + ": " + library_error();
    return false;
  }
  if (try_symbols(handle_, path.c_str())) {
    std::error_code ec;
    const auto resolved = std::filesystem::canonical(path, ec);
    library_path_       = ec ? path : resolved.string();
    return true;
  }
  reset();
  diagnostic_ = errors.str();
  return false;
}

const char* default_highs_xover_library()
{
#ifdef CUOPT_HIGHS_LIBRARY
  return CUOPT_HIGHS_LIBRARY;
#else
  return "";
#endif
}

namespace {

std::mutex g_shared_loader_mutex;
// by requested path; never unloaded, a solve may hold the function pointers
std::map<std::string, std::unique_ptr<highs_xover_loader_t>> g_shared_loaders;

}  // namespace

const highs_xover_loader_t& shared_highs_xover_loader(const std::string& library_path)
{
  std::lock_guard<std::mutex> lock(g_shared_loader_mutex);
  auto& loader = g_shared_loaders[library_path];
  if (!loader) {
    loader = std::make_unique<highs_xover_loader_t>();
    loader->load(library_path);
  }
  return *loader;
}

void reset_shared_highs_xover_loader_for_tests()
{
  std::lock_guard<std::mutex> lock(g_shared_loader_mutex);
  g_shared_loaders.clear();
}

namespace {

// The entry point to call: the first non-null of v3, v2, v1.
struct highs_xover_entry_t {
  highs_xover_compute_fn v1        = nullptr;
  highs_xover_compute_v2_fn v2     = nullptr;
  highs_xover_compute_v3_fn v3     = nullptr;
  HighsXoverShouldStop should_stop = nullptr;
  void* user_data                  = nullptr;
};

highs_xover_result_t compute_highs_xover_impl(const highs_xover_entry_t& entry,
                                              const highs_xover_problem_view_t& prob,
                                              const highs_xover_point_view_t& pt,
                                              const highs_xover_options_view_t* opts)
{
  highs_xover_result_t res;
  if (entry.v1 == nullptr && entry.v2 == nullptr && entry.v3 == nullptr) {
    res.error = "highs_xover_compute is null";
    return res;
  }
  if (prob.num_col <= 0 || prob.num_row < 0) {
    res.error = "invalid dimensions";
    return res;
  }
  if (prob.col_cost == nullptr || prob.col_lower == nullptr || prob.col_upper == nullptr ||
      prob.a_start == nullptr || pt.primal == nullptr) {
    res.error = "missing required problem or point array";
    return res;
  }
  if (prob.num_row > 0 && (prob.row_lower == nullptr || prob.row_upper == nullptr)) {
    res.error = "missing row bounds";
    return res;
  }
  if (prob.a_start[0] != 0 || prob.a_start[prob.num_col] < 0) {
    res.error = "invalid CSC column offsets";
    return res;
  }
  const int64_t nnz64 = prob.a_start[prob.num_col];
  if (nnz64 > std::numeric_limits<int32_t>::max()) {
    res.error = "nnz exceeds int32_t";
    return res;
  }
  for (int32_t j = 0; j < prob.num_col; ++j) {
    if (prob.a_start[j] < 0 || prob.a_start[j] > prob.a_start[j + 1]) {
      res.error = "CSC column offsets are not monotone";
      return res;
    }
  }

  const auto n = static_cast<std::size_t>(prob.num_col);
  const auto m = static_cast<std::size_t>(prob.num_row);
  res.primal.resize(n, 0.0);
  res.col_status.resize(n, HIGHS_XOVER_BASIS_LOWER);
  if (m > 0) {
    res.dual.resize(m, 0.0);
    res.row_status.resize(m, HIGHS_XOVER_BASIS_LOWER);
  }
  res.reduced_cost.resize(n, 0.0);

  HighsXoverProblem hp{};
  hp.num_col   = prob.num_col;
  hp.num_row   = prob.num_row;
  hp.col_cost  = prob.col_cost;
  hp.col_lower = prob.col_lower;
  hp.col_upper = prob.col_upper;
  hp.row_lower = prob.row_lower;
  hp.row_upper = prob.row_upper;
  hp.a_start   = prob.a_start;
  hp.a_index   = prob.a_index;
  hp.a_value   = prob.a_value;
  hp.sense     = prob.sense;
  hp.offset    = prob.offset;

  HighsXoverPoint hpt{};
  hpt.primal       = pt.primal;
  hpt.dual         = pt.dual;
  hpt.reduced_cost = pt.reduced_cost;
  hpt.primal_tol   = pt.primal_tol;
  hpt.dual_tol     = pt.dual_tol;

  HighsXoverResult out{};
  out.status       = HIGHS_XOVER_STATUS_FAILURE;
  out.primal       = res.primal.data();
  out.dual         = m > 0 ? res.dual.data() : nullptr;
  out.reduced_cost = res.reduced_cost.data();
  out.col_status   = res.col_status.data();
  out.row_status   = m > 0 ? res.row_status.data() : nullptr;

  char err_buf[512] = {};
  const auto t0     = std::chrono::steady_clock::now();
  int32_t rc        = HIGHS_XOVER_STATUS_FAILURE;
  if (entry.v3 != nullptr || entry.v2 != nullptr) {
    HighsXoverOptions ho{};
    ho.cleanup          = opts != nullptr ? opts->cleanup : HIGHS_XOVER_CLEANUP_NONE;
    ho.simplex_strategy = opts != nullptr ? opts->simplex_strategy : -1;
    ho.time_limit       = opts != nullptr ? opts->time_limit : 0.0;
    const auto err_size = static_cast<int32_t>(sizeof(err_buf));
    rc =
      entry.v3 != nullptr
        ? entry.v3(
            &hp, &hpt, &ho, entry.should_stop, entry.user_data, &out, &res.stats, err_buf, err_size)
        : entry.v2(&hp, &hpt, &ho, &out, &res.stats, err_buf, err_size);
    res.has_stats = true;
  } else {
    rc = entry.v1(&hp, &hpt, &out, err_buf, static_cast<int32_t>(sizeof(err_buf)));
  }
  const auto t1 = std::chrono::steady_clock::now();
  res.wall_time = std::chrono::duration<double>(t1 - t0).count();

  res.objective            = out.objective;
  res.max_primal_violation = out.max_primal_violation;
  res.max_dual_violation   = out.max_dual_violation;
  res.num_pushes           = out.num_pushes;
  res.num_iterations       = out.num_iterations;
  if (entry.v3 != nullptr &&
      (rc == HIGHS_XOVER_STATUS_STOPPED || rc == HIGHS_XOVER_STATUS_TIME_LIMIT)) {
    // A stop is not a failure: the caller must not retry with another crossover.
    res.status = rc;
    res.error  = err_buf;
  } else if (rc != HIGHS_XOVER_STATUS_OPTIMAL && rc != HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL) {
    res.status = HIGHS_XOVER_STATUS_FAILURE;
    res.error  = err_buf[0] != '\0' ? err_buf : "highs_xover_compute failed";
  } else {
    // Never report OPTIMAL when either status field reports non-optimal.
    res.status = (rc == HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL ||
                  out.status == HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL)
                   ? HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL
                   : HIGHS_XOVER_STATUS_OPTIMAL;
  }
  return res;
}

}  // namespace

highs_xover_result_t compute_highs_xover(highs_xover_compute_fn fn,
                                         const highs_xover_problem_view_t& prob,
                                         const highs_xover_point_view_t& pt)
{
  highs_xover_entry_t entry;
  entry.v1 = fn;
  return compute_highs_xover_impl(entry, prob, pt, nullptr);
}

highs_xover_result_t compute_highs_xover_v2(highs_xover_compute_v2_fn fn_v2,
                                            const highs_xover_problem_view_t& prob,
                                            const highs_xover_point_view_t& pt,
                                            const highs_xover_options_view_t& opts)
{
  if (fn_v2 == nullptr) {
    highs_xover_result_t res;
    res.error = "highs_xover_compute_v2 is null";
    return res;
  }
  highs_xover_entry_t entry;
  entry.v2 = fn_v2;
  return compute_highs_xover_impl(entry, prob, pt, &opts);
}

highs_xover_result_t compute_highs_xover_v3(highs_xover_compute_v3_fn fn_v3,
                                            const highs_xover_problem_view_t& prob,
                                            const highs_xover_point_view_t& pt,
                                            const highs_xover_options_view_t& opts,
                                            HighsXoverShouldStop should_stop,
                                            void* user_data)
{
  if (fn_v3 == nullptr) {
    highs_xover_result_t res;
    res.error = "highs_xover_compute_v3 is null";
    return res;
  }
  highs_xover_entry_t entry;
  entry.v3          = fn_v3;
  entry.should_stop = should_stop;
  entry.user_data   = user_data;
  return compute_highs_xover_impl(entry, prob, pt, &opts);
}

}  // namespace cuopt::mathematical_optimization::simplex
