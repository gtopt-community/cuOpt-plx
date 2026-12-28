/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace cuopt {

/**
 * @brief Ends the process when the GPU does not finish its work after the time limit of a solve.
 *
 * A kernel that never ends cannot be stopped, and every host thread that waits for it stays
 * there: the solve never returns. After `time_limit` the guard asks the device to finish the work
 * it has. If that takes more than `grace` seconds the process ends with `exit_code` and a message
 * on stderr, without a solution. While the device goes on finishing its work nothing happens,
 * however long the host takes. It never acts before the time limit and never changes a result.
 *
 * Construct it on the thread, and for the device, of the solve. No guard without a time limit.
 */
class stuck_gpu_guard_t {
 public:
  static constexpr int exit_code        = 75;
  static constexpr double default_grace = 60.0;

  stuck_gpu_guard_t(double time_limit, double grace)
  {
    // Longer than a year is no limit; wait_for would overflow
    if (!(time_limit < 3.0e7) || !(grace > 0.0)) { return; }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { return; }
    monitor_ =
      std::thread([this, time_limit, grace, device]() { watch(time_limit, grace, device); });
  }

  stuck_gpu_guard_t(const stuck_gpu_guard_t&)            = delete;
  stuck_gpu_guard_t& operator=(const stuck_gpu_guard_t&) = delete;

  ~stuck_gpu_guard_t()
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      solve_ended_ = true;
    }
    changed_.notify_all();
    if (monitor_.joinable()) { monitor_.join(); }
  }

  /**
   * @brief Seconds of CUOPT_EXIT_IF_GPU_STUCK: a positive number, 0 for no guard; empty when it is
   * not set or not a number
   */
  static std::optional<double> grace_from_environment()
  {
    const char* text = std::getenv("CUOPT_EXIT_IF_GPU_STUCK");
    if (text == nullptr) { return std::nullopt; }
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(value) || value < 0.0) {
      return std::nullopt;
    }
    return value;
  }

 private:
  void watch(double time_limit, double grace, int device)
  {
    const std::chrono::duration<double> pause(grace);
    std::unique_lock<std::mutex> lock(mutex_);
    auto wait = std::chrono::duration<double>(std::max(time_limit, 0.0));
    while (!changed_.wait_for(lock, wait, [this]() { return solve_ended_; })) {
      device_ready_ = false;
      std::thread probe([this, device]() {
        cudaSetDevice(device);
        cudaDeviceSynchronize();
        std::lock_guard<std::mutex> probe_lock(mutex_);
        device_ready_ = true;
        changed_.notify_all();
      });
      if (!changed_.wait_for(lock, pause, [this]() { return device_ready_; })) {
        std::fprintf(stderr,
                     "cuOpt: the time limit of %g s has passed and the GPU has not finished its "
                     "work after %g s more. A kernel hangs: the process ends with code %d and "
                     "without a solution. Status: TimeLimit\n",
                     time_limit,
                     grace,
                     exit_code);
        std::_Exit(exit_code);
      }
      lock.unlock();
      probe.join();
      lock.lock();
      wait = pause;
    }
  }

  std::mutex mutex_;
  std::condition_variable changed_;
  bool solve_ended_{false};
  bool device_ready_{false};
  std::thread monitor_;
};

}  // namespace cuopt
