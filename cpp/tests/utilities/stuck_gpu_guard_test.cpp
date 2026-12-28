/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// A stream that never completes is a host function that does not return.

#include <utilities/stuck_gpu_guard.hpp>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <optional>
#include <thread>

namespace cuopt::test {

namespace {

void never_returns(void*)
{
  while (true) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
}

void returns_when_set(void* flag)
{
  while (!static_cast<std::atomic<bool>*>(flag)->load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
}

void solve_on_a_stuck_stream()
{
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  stuck_gpu_guard_t guard(0.2, 0.5);
  cudaLaunchHostFunc(stream, never_returns, nullptr);
  cudaStreamSynchronize(stream);
}

}  // namespace

TEST(stuck_gpu_guard, ends_the_process_when_a_stream_never_completes)
{
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(solve_on_a_stuck_stream(),
              ::testing::ExitedWithCode(stuck_gpu_guard_t::exit_code),
              "GPU has not finished its work.*Status: TimeLimit");
}

TEST(stuck_gpu_guard, a_slow_host_and_a_slow_device_are_left_alone)
{
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  std::atomic<bool> go{false};
  {
    stuck_gpu_guard_t guard(0.05, 1.0);
    // The device is late, but less than the grace time
    ASSERT_EQ(cudaLaunchHostFunc(stream, returns_when_set, &go), cudaSuccess);
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    go = true;
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    // The host is late by more than the grace time, with an idle device
    std::this_thread::sleep_for(std::chrono::milliseconds(2500));
  }
  cudaStreamDestroy(stream);
}

TEST(stuck_gpu_guard, ends_at_once_with_the_solve)
{
  const auto start = std::chrono::steady_clock::now();
  {
    stuck_gpu_guard_t long_limit(1000.0, 60.0);
    stuck_gpu_guard_t no_limit(std::numeric_limits<double>::infinity(), 60.0);
    stuck_gpu_guard_t off(0.0, 0.0);
  }
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(10));
}

TEST(stuck_gpu_guard, reads_the_environment)
{
  const auto grace = [](const char* text) {
    setenv("CUOPT_EXIT_IF_GPU_STUCK", text, 1);
    return stuck_gpu_guard_t::grace_from_environment();
  };
  EXPECT_EQ(grace("30"), std::optional<double>(30.0));
  EXPECT_EQ(grace("0"), std::optional<double>(0.0));
  EXPECT_EQ(grace("-1"), std::nullopt);
  EXPECT_EQ(grace("yes"), std::nullopt);
  EXPECT_EQ(grace(""), std::nullopt);
  EXPECT_EQ(grace("inf"), std::nullopt);
  unsetenv("CUOPT_EXIT_IF_GPU_STUCK");
  EXPECT_EQ(stuck_gpu_guard_t::grace_from_environment(), std::nullopt);
}

}  // namespace cuopt::test
