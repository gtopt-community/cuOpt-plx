/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <utilities/omp_helpers.hpp>

#include <functional>
#include <mutex>
#include <utility>

namespace cuopt {

/**
 * @brief Work that a task starts early and that another thread needs later.
 *
 * A thread that waits for a task with `omp taskwait` can get any other task of the team meanwhile.
 * If that task is long, the thread stays in it although the work it waits for has ended. Here the
 * thread that needs the result does the work itself if no task has started it, and otherwise only
 * waits.
 *
 * The work runs at most once. It must not wait for tasks, and it gets a flag that asks it to end
 * early.
 */
class background_build_t {
 public:
  explicit background_build_t(std::function<void(omp_atomic_t<bool>&)> work)
    : work_(std::move(work))
  {
  }

  // For the task: does the work, unless another thread has it
  void run()
  {
    std::call_once(once_, [this]() { work_(end_early_); });
  }

  // For the thread that needs the result: on return the work is done
  void finish()
  {
    end_early_.store(true, std::memory_order_release);
    run();
  }

  // For a thread that no longer needs it: on return the work has ended or will never start
  void cancel()
  {
    end_early_.store(true, std::memory_order_release);
    std::call_once(once_, []() {});
  }

 private:
  std::function<void(omp_atomic_t<bool>&)> work_;
  omp_atomic_t<bool> end_early_{false};
  std::once_flag once_;
};

}  // namespace cuopt
