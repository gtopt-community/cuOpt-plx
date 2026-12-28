/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// A solve in a process that has lost its GPU context returns an error that says so, and the solve
// that loses it returns an error too: neither ends the process.

#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <cuopt/mathematical_optimization/mip/solver_settings.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>
#include <utilities/gpu_context.hpp>

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <typeinfo>
#include <vector>

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

__global__ void write_to(int* address) { *address = 1; }

// An illegal write: CUDA destroys the context of the process
void lose_the_context()
{
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  write_to<<<1, 1, 0, stream>>>(reinterpret_cast<int*>(0x40));
  cudaStreamSynchronize(stream);
}

// min c'x, Ax = b, x >= 0 with a random sparse A whose normal equations have a dense factor
io::mps_data_model_t<int, double> random_lp(int rows, int cols)
{
  std::mt19937_64 generator(1);
  const auto draw = [&generator] {
    return static_cast<double>(generator() % 1000003u) / 1000003.0;
  };
  std::vector<double> values, rhs, cost(cols);
  std::vector<int> columns, offsets{0};
  for (auto& c : cost) {
    c = 1.0 + draw();
  }
  for (int i = 0; i < rows; ++i) {
    double activity = 0;
    for (int j = 0; j < cols; ++j) {
      if (j % rows != i && draw() >= 0.001) { continue; }
      values.push_back(1.0 + draw());
      columns.push_back(j);
      activity += values.back();
    }
    offsets.push_back(static_cast<int>(values.size()));
    rhs.push_back(activity);
  }
  io::mps_data_model_t<int, double> model;
  model.set_csr_constraint_matrix(values, columns, offsets);
  model.set_constraint_lower_bounds(rhs);
  model.set_constraint_upper_bounds(rhs);
  model.set_objective_coefficients(cost);
  model.set_variable_lower_bounds(std::vector<double>(cols, 0.0));
  model.set_variable_upper_bounds(
    std::vector<double>(cols, std::numeric_limits<double>::infinity()));
  return model;
}

// Solves twice in a process of its own, which ends with 0 when both solves return an error. The
// context is lost before the first solve, or in it when its log contains at_work.
template <typename settings_t, typename solve_t>
[[noreturn]] void lose_the_context_and_solve(settings_t& settings,
                                             bool during_the_solve,
                                             const std::string& at_work,
                                             const solve_t& solve)
{
  settings.presolver      = presolver_t::None;
  settings.log_to_console = false;
  settings.time_limit     = 60;
  const auto log_file     = std::filesystem::path(testing::TempDir()) /
                        ("lost_context_" + std::to_string(getpid()) + ".log");
  settings.log_file = log_file.string();
  if (!during_the_solve) { lose_the_context(); }
  std::atomic<bool> is_over{false};
  std::thread loser([&] {
    if (during_the_solve) {
      const auto is_at_work = [&] {
        std::ifstream stream(log_file);
        const std::string log{std::istreambuf_iterator<char>(stream), {}};
        return log.find(at_work) != std::string::npos;
      };
      while (!is_over && !is_at_work()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      lose_the_context();
    }
  });
  auto first = [&] {
    try {
      return solve();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "the solve throws %s: %s\n", typeid(e).name(), e.what());
      std::_Exit(4);
    }
  }();
  is_over = true;
  loser.join();
  std::filesystem::remove(log_file);
  const auto second       = solve();
  const auto first_error  = first.get_error_status();
  const auto second_error = second.get_error_status();
  const bool first_failed = first_error.get_error_type() == error_type_t::RuntimeError;
  const bool second_is_told =
    second_error.get_error_type() == error_type_t::RuntimeError &&
    std::string(second_error.what()).find("context of this process is lost") != std::string::npos;
  std::fprintf(stderr,
               "first: %s, %s\nsecond: %s\n",
               first.get_termination_status_string().c_str(),
               first_error.what(),
               second_error.what());
  std::_Exit((first_failed ? 0 : 1) + (second_is_told ? 0 : 2));
}

[[noreturn]] void solve_lp_while_the_context_is_lost(method_t method, bool during_the_solve)
{
  const raft::handle_t handle{};
  const auto model = random_lp(5000, 20000);
  pdlp_solver_settings_t<int, double> settings{};
  settings.method = method;
  // PDLP cannot meet these: the solve is still running when the context is lost
  settings.tolerances.absolute_primal_tolerance = 0;
  settings.tolerances.relative_primal_tolerance = 0;
  // The header of the iterations
  lose_the_context_and_solve(
    settings, during_the_solve, "Iter", [&] { return solve_lp(&handle, model, settings); });
}

[[noreturn]] void solve_mip_while_the_context_is_lost(bool during_the_solve)
{
  const raft::handle_t handle{};
  auto model = random_lp(5000, 20000);
  model.set_constraint_upper_bounds(
    std::vector<double>(5000, std::numeric_limits<double>::infinity()));
  model.set_variable_types(std::vector<char>(20000, 'I'));
  mip_solver_settings_t<int, double> settings{};
  lose_the_context_and_solve(
    settings, during_the_solve, "New solution from primal heuristics", [&] {
      return solve_mip(&handle, model, settings);
    });
}

}  // namespace

TEST(gpu_context, only_a_running_or_finished_stream_is_usable)
{
  EXPECT_FALSE(gpu_is_unusable(cudaSuccess));
  EXPECT_FALSE(gpu_is_unusable(cudaErrorNotReady));
  EXPECT_TRUE(gpu_is_unusable(cudaErrorIllegalAddress));
  EXPECT_NO_THROW(expect_gpu_context(cudaStreamPerThread));
}

// A host without a GPU or with an old driver has lost nothing
TEST(gpu_context, the_message_tells_a_lost_gpu_from_a_missing_one)
{
  for (const auto error : {cudaErrorIllegalAddress, cudaErrorLaunchFailure, cudaErrorUnknown}) {
    const auto message = unusable_gpu_message(error);
    EXPECT_NE(message.find("context of this process is lost"), std::string::npos) << message;
    EXPECT_NE(message.find("CUDA error " + std::to_string(error)), std::string::npos) << message;
  }
  for (const auto error :
       {cudaErrorNoDevice, cudaErrorInsufficientDriver, cudaErrorMemoryAllocation}) {
    EXPECT_TRUE(gpu_is_unusable(error));
    const auto message = unusable_gpu_message(error);
    EXPECT_EQ(message.find("lost"), std::string::npos) << message;
    EXPECT_NE(message.find("CUDA error " + std::to_string(error)), std::string::npos) << message;
  }
}

TEST(gpu_context, only_errors_of_the_gpu_libraries_become_a_status)
{
  const auto failure = [](const std::exception& e) { return gpu_failure(e, cudaStreamPerThread); };
  EXPECT_TRUE(failure(raft::cuda_error("x")).has_value());
  EXPECT_TRUE(failure(std::bad_alloc()).has_value());
  EXPECT_FALSE(failure(std::runtime_error("x")).has_value());
}

// On request only: the fault can reach other processes on the same GPU
TEST(gpu_context, a_lost_context_is_an_error_and_not_the_end_of_the_process)
{
  if (std::getenv("CUOPT_TEST_LOSE_GPU_CONTEXT") == nullptr) {
    GTEST_SKIP() << "set CUOPT_TEST_LOSE_GPU_CONTEXT on a GPU that no other process uses";
  }
  testing::FLAGS_gtest_death_test_style = "threadsafe";
  for (const auto method : {method_t::Barrier, method_t::PDLP, method_t::Concurrent}) {
    for (const bool during_the_solve : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << "method " << static_cast<int>(method) << " during " << during_the_solve);
      EXPECT_EXIT(solve_lp_while_the_context_is_lost(method, during_the_solve),
                  testing::ExitedWithCode(0),
                  "");
    }
  }
  for (const bool during_the_solve : {false, true}) {
    SCOPED_TRACE(testing::Message() << "MIP during " << during_the_solve);
    EXPECT_EXIT(
      solve_mip_while_the_context_is_lost(during_the_solve), testing::ExitedWithCode(0), "");
  }
}

}  // namespace cuopt::mathematical_optimization::simplex::test
