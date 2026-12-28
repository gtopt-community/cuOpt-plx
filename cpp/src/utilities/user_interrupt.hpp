/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

#include <atomic>

namespace cuopt {

// The user interrupt flag of cuOptSetInterruptFlag: an int owned by the caller, which may set it
// from another thread (or a signal handler) while a solve runs. cuOpt only reads it, with a
// relaxed atomic load: a stale read costs one more poll, never a missed stop.
inline bool user_interrupt_requested(const int* flag) noexcept
{
  return flag != nullptr && __atomic_load_n(flag, __ATOMIC_RELAXED) != 0;
}

inline bool halt_flag_set(std::atomic<int>* halt) noexcept
{
  return halt != nullptr && halt->load() == 1;
}

// Whether a solve must stop now: the concurrent halt (another solver of a concurrent solve
// finished) or the user interrupt. The callers return their CONCURRENT_LIMIT status for both;
// the LP entry point (solve_lp_with_method) turns it into Interrupted when the user flag is set,
// so the inner loops (simplex phases, crossover, LU, PDLP) need a single check.
template <typename settings_t>
bool halt_requested(const settings_t& settings) noexcept
{
  return halt_flag_set(settings.concurrent_halt) ||
         user_interrupt_requested(settings.user_interrupt);
}

}  // namespace cuopt
