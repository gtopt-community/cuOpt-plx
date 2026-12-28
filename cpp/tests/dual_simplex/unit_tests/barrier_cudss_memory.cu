/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <cuopt/mathematical_optimization/constants.h>
#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <limits>
#include <random>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::simplex::test {

namespace {

// cudaMallocAsync serves cuDSS from the current pool of the device. A small pool makes the
// allocations of cuDSS fail and leaves those of RMM, which has its own pool, alone.
class small_cudss_pool_t {
 public:
  explicit small_cudss_pool_t(size_t bytes)
  {
    RAFT_CUDA_TRY(cudaGetDevice(&device_));
    RAFT_CUDA_TRY(cudaDeviceGetMemPool(&previous_, device_));
    cudaMemPoolProps props{};
    props.allocType     = cudaMemAllocationTypePinned;
    props.handleTypes   = cudaMemHandleTypeNone;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id   = device_;
    props.maxSize       = bytes;
    RAFT_CUDA_TRY(cudaMemPoolCreate(&pool_, &props));
    RAFT_CUDA_TRY(cudaDeviceSetMemPool(device_, pool_));
  }
  // Takes all that is left: the next allocation fails, however small it is
  void use_up()
  {
    for (size_t bytes = size_t{1} << 25; bytes >= 256; bytes /= 2) {
      void* block = nullptr;
      while (cudaMallocAsync(&block, bytes, cudaStreamPerThread) == cudaSuccess) {
        blocks_.push_back(block);
      }
    }
    cudaGetLastError();  // the failed allocations are expected: other calls would report them
  }
  ~small_cudss_pool_t()
  {
    for (void* block : blocks_) {
      cudaFreeAsync(block, cudaStreamPerThread);
    }
    cudaStreamSynchronize(cudaStreamPerThread);
    cudaDeviceSetMemPool(device_, previous_);
    cudaMemPoolDestroy(pool_);
  }

 private:
  int device_{0};
  cudaMemPool_t previous_{};
  cudaMemPool_t pool_{};
  std::vector<void*> blocks_;
};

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

}  // namespace

TEST(barrier_cudss_memory, failed_allocation_is_reported_as_out_of_memory)
{
  const raft::handle_t handle{};
  const auto model = random_lp(3000, 12000);
  pdlp_solver_settings_t<int, double> settings{};
  settings.method    = method_t::Barrier;
  settings.crossover = false;
  settings.presolver = presolver_t::None;
  settings.augmented = 0;
  {
    small_cudss_pool_t pool(size_t{32} << 20);
    testing::internal::CaptureStdout();
    auto solution         = solve_lp(&handle, model, settings);
    const std::string log = testing::internal::GetCapturedStdout();
    EXPECT_NE(static_cast<int>(solution.get_termination_status()),
              CUOPT_TERMINATION_STATUS_OPTIMAL);
    EXPECT_NE(log.find("Out of memory in barrier_solver_t"), std::string::npos) << log;
  }
  // The process goes on after the failure
  auto solution = solve_lp(&handle, model, settings);
  EXPECT_EQ(static_cast<int>(solution.get_termination_status()), CUOPT_TERMINATION_STATUS_OPTIMAL);
}

// The first allocation of the factorization, before any call of cuDSS that works on the matrix.
// This used to end the process.
TEST(barrier_cudss_memory, failure_before_the_analysis_is_reported_too)
{
  constexpr int m = 2000;
  // x_i + x_(i + 1) = 2: no row or column can be removed before the factorization
  io::mps_data_model_t<int, double> model;
  std::vector<double> values(2 * m, 1.0), rhs(m, 2.0), cost(m + 1);
  std::vector<int> columns(2 * m), offsets(m + 1);
  for (int i = 0; i < m; ++i) {
    columns[2 * i]     = i;
    columns[2 * i + 1] = i + 1;
    offsets[i + 1]     = 2 * (i + 1);
    cost[i]            = 1.0 + i % 7;
  }
  model.set_csr_constraint_matrix(values, columns, offsets);
  model.set_constraint_lower_bounds(rhs);
  model.set_constraint_upper_bounds(rhs);
  model.set_objective_coefficients(cost);
  model.set_variable_lower_bounds(std::vector<double>(m + 1, 0.0));
  model.set_variable_upper_bounds(
    std::vector<double>(m + 1, std::numeric_limits<double>::infinity()));
  const raft::handle_t handle{};
  pdlp_solver_settings_t<int, double> settings{};
  settings.method    = method_t::Barrier;
  settings.crossover = false;
  settings.presolver = presolver_t::None;
  settings.augmented = 0;
  {
    small_cudss_pool_t pool(size_t{2} << 20);
    pool.use_up();
    testing::internal::CaptureStdout();
    const auto solution   = solve_lp(&handle, model, settings);
    const std::string log = testing::internal::GetCapturedStdout();
    EXPECT_NE(solution.get_termination_status(), pdlp_termination_status_t::Optimal);
    EXPECT_NE(log.find("Out of memory in barrier_solver_t"), std::string::npos) << log;
  }
  // The failed allocation left its error pending once, and the next solve reported it
  const auto solution = solve_lp(&handle, model, settings);
  EXPECT_EQ(solution.get_termination_status(), pdlp_termination_status_t::Optimal);
}

}  // namespace cuopt::mathematical_optimization::simplex::test
