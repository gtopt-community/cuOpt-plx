/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <math_optimization/tic_toc.hpp>

#include <chrono>

namespace cuopt::mathematical_optimization {

// Seconds on the steady (monotonic) clock. The solvers' time limits are differences of tic()
// values; on the wall clock (gettimeofday) a clock adjustment while a solve runs (NTP step, a
// WSL clock resync after the host slept) moved them: a 6 s MIP solve reported
// "Explored 0 nodes in 499.26s" and stopped at its 60 s time limit.
double tic()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double toc(double start)
{
  double now = tic();
  return (now - start);
}

}  // namespace cuopt::mathematical_optimization
