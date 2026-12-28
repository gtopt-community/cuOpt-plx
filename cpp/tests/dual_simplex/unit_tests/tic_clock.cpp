/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The clock of the solvers' time limits (tic / toc, timer_t::get_tic_start) is the steady clock.
// On the wall clock a clock step during a solve (NTP, a WSL resync after the host slept) made a
// 6 s MIP solve report 499 s and stop at its 60 s time limit (cuopt issue #2479).

#include <math_optimization/tic_toc.hpp>
#include <utilities/timer.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <thread>

namespace cuopt::mathematical_optimization::test {

namespace {
double steady_seconds()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

// tic() reads the steady clock, not the wall clock (whose epoch is decades away from it).
TEST(tic_clock, tic_is_the_steady_clock)
{
  const double before = steady_seconds();
  const double t      = tic();
  const double after  = steady_seconds();
  EXPECT_GE(t, before - 1e-3);
  EXPECT_LE(t, after + 1e-3);
}

TEST(tic_clock, tic_never_goes_back)
{
  double last = tic();
  for (int i = 0; i < 100000; ++i) {
    const double now = tic();
    ASSERT_GE(now, last);
    last = now;
  }
}

// The start a timer hands to the simplex and branch and bound (get_tic_start) is on the same
// clock: toc of it is the timer's own elapsed time.
TEST(tic_clock, timer_tic_start_matches_elapsed_time)
{
  const cuopt::timer_t timer(60.0);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const double via_toc   = toc(timer.get_tic_start());
  const double via_timer = timer.elapsed_time();
  EXPECT_GE(via_toc, 0.04);
  EXPECT_NEAR(via_toc, via_timer, 0.01);
}

}  // namespace cuopt::mathematical_optimization::test
