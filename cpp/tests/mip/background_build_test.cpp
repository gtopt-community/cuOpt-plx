/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <utilities/background_build.hpp>

#include <gtest/gtest.h>

#include <omp.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <thread>

namespace cuopt::test {

namespace {
void pause() { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
}  // namespace

// The thread that needs the result must not get another task of the team while it waits
TEST(background_build, waiting_thread_takes_no_other_task)
{
  std::atomic<bool> started{false};
  std::atomic<bool> built{false};
  std::atomic<bool> waiting{false};
  std::atomic<bool> other_ran_in_wait{false};
  bool built_on_return = false;
  int team             = 0;

  background_build_t build([&](omp_atomic_t<bool>& end_early) {
    started = true;
    while (!end_early.load()) {
      pause();
    }
    // Time for the waiting thread to take the other task, if it did so
    for (int k = 0; k < 200 && !other_ran_in_wait; ++k) {
      pause();
    }
    built = true;
  });

#pragma omp parallel num_threads(2)
#pragma omp single
  {
    team = omp_get_num_threads();
    if (team == 2) {
      const int waiting_thread = omp_get_thread_num();
#pragma omp task shared(build)
      {
        build.run();
      }
      // No scheduling point here, so the other thread has to start the build
      while (!started) {
        pause();
      }
#pragma omp task shared(waiting, other_ran_in_wait)
      {
        if (waiting && omp_get_thread_num() == waiting_thread) { other_ran_in_wait = true; }
      }
      waiting = true;
      build.finish();
      built_on_return = built;
      waiting         = false;
    }
  }

  if (team != 2) { GTEST_SKIP() << "needs a team of two threads"; }
  EXPECT_TRUE(built_on_return);
  EXPECT_FALSE(other_ran_in_wait);
}

TEST(background_build, not_started_is_done_by_the_thread_that_needs_it)
{
  int runs       = 0;
  bool end_early = false;
  background_build_t build([&](omp_atomic_t<bool>& flag) {
    ++runs;
    end_early = flag.load();
  });
  build.finish();
  EXPECT_EQ(runs, 1);
  EXPECT_TRUE(end_early);
  // The late task and further cut passes find it done
  build.run();
  build.finish();
  build.cancel();
  EXPECT_EQ(runs, 1);
}

TEST(background_build, cancelled_never_starts)
{
  int runs   = 0;
  auto build = std::make_shared<background_build_t>([&](omp_atomic_t<bool>&) { ++runs; });
  build->cancel();
  build->run();
  EXPECT_EQ(runs, 0);
}

}  // namespace cuopt::test
