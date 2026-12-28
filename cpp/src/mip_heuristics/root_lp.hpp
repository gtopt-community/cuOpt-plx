/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_solution.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <format>
#include <mutex>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::mip {

// Value of root_lp_max_time, the default: the heuristics start when barrier has ended, also when
// barrier has a GPU of its own. On the GPU of the heuristics they always wait for its end, see
// root_barrier_gate_t.
constexpr double root_lp_wait_for_barrier = -1.0;

// How long the heuristics wait for a root LP by PDLP, or by barrier on another GPU, in seconds: at
// most `time_ratio` of the time left and at most `max_time`. A negative `max_time` asks for 15 s
// per million nonzeros, and 15 s for smaller models, since the cost of a PDLP iteration grows with
// the nonzeros.
template <typename f_t>
f_t root_lp_wait_limit(f_t max_time, f_t time_ratio, f_t time_left, std::size_t num_nonzeros)
{
  if (max_time < f_t(0)) { max_time = f_t(15) * std::max(f_t(1), f_t(num_nonzeros) / f_t(1e6)); }
  return std::min(max_time, time_left * time_ratio);
}

// How one solver of the root LP ended. x, y, z belong to the minimization that branch and
// bound solves; empty unless converged.
template <typename i_t, typename f_t>
struct root_lp_result_t {
  method_t method;
  pdlp_termination_status_t status;
  f_t user_objective;
  i_t iterations;
  f_t time;
  f_t l2_primal_residual;
  f_t l2_dual_residual;
  std::vector<f_t> x{};
  std::vector<f_t> y{};
  std::vector<f_t> z{};

  bool converged() const { return status == pdlp_termination_status_t::Optimal; }

  std::string to_string() const
  {
    return std::format(
      "{} {} in {:.2f}s, {} iterations, objective {:+.8e}, L2 residuals: primal {:.1e} dual {:.1e}",
      method_to_string(method),
      optimization_problem_solution_t<i_t, f_t>::get_termination_status_string(status),
      time,
      iterations,
      user_objective,
      l2_primal_residual,
      l2_dual_residual);
  }

  // The LP solves return the duals of a maximization with the user's sign
  void negate_duals()
  {
    for (auto& v : y) {
      v = -v;
    }
    for (auto& v : z) {
      v = -v;
    }
  }
};

// What to do with branch and bound when one of the solvers of the root LP ends
enum class root_lp_action_t {
  NONE,       // others may still converge, or the root is already decided
  HAND_OVER,  // this solution is the first converged one: give it to branch and bound
  GIVE_UP     // no solver converged: branch and bound has only its dual simplex
};

// Decides which solver of the root LP feeds branch and bound: the first one that
// converges, once. An unconverged point never does, because crossover from it can
// take far longer than the solve.
class root_lp_race_t {
 public:
  explicit root_lp_race_t(int num_solvers = 0) : running_(num_solvers) {}

  void restart(int num_solvers)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    running_ = num_solvers;
    decided_ = false;
  }

  // Each solver calls it once, when it ends
  root_lp_action_t finish(bool converged)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    --running_;
    if (decided_) { return root_lp_action_t::NONE; }
    if (converged) {
      decided_ = true;
      return root_lp_action_t::HAND_OVER;
    }
    if (running_ > 0) { return root_lp_action_t::NONE; }
    decided_ = true;
    return root_lp_action_t::GIVE_UP;
  }

 private:
  std::mutex mutex_;
  int running_;
  bool decided_{false};
};

// The GPU that barrier uses when a solve has more than one
constexpr int second_gpu_of_a_solve = 1;

// Whether the root barrier runs on the GPU of the heuristics
constexpr bool root_barrier_shares_gpu(int num_gpus, int heuristics_device)
{
  return num_gpus <= 1 || heuristics_device == second_gpu_of_a_solve;
}

// Keeps the GPU heuristics off the GPU while the root barrier runs on it. Side by side on an
// NVIDIA A40 the feasibility jump and the factorization of barrier did not end: with normal kernel
// launches in 4 of 4 runs with the load-balanced kernels of the jump, over several builds, and in
// 1 of 3 without them. The cause is not known.
//
// The heuristics start only when wait_is_over() says so. It depends on the state of barrier
// alone, never on time. Barrier can still be waiting for a thread when nobody needs it any more:
// then it is withdrawn, which it notices in begin(), before its first use of the GPU.
class root_barrier_gate_t {
 public:
  // The heuristics, before they hand barrier to another thread
  void queue() { state_.store(state_t::QUEUED); }

  // Barrier, before its first use of the GPU. False: withdrawn, it must not use the GPU.
  bool begin()
  {
    auto expected = state_t::QUEUED;
    return state_.compare_exchange_strong(expected, state_t::RUNNING);
  }

  // Barrier, after its last use of the GPU, however it ended
  void end() { state_.store(state_t::ENDED); }

  // The heuristics, until it returns true. `needed`: somebody can still use the result of barrier.
  bool wait_is_over(bool needed)
  {
    auto state = state_.load();
    if (state == state_t::QUEUED && !needed &&
        state_.compare_exchange_strong(state, state_t::WITHDRAWN)) {
      return true;
    }
    return state != state_t::QUEUED && state != state_t::RUNNING;
  }

  bool running() const { return state_.load() == state_t::RUNNING; }

  // Calls end() on every way out of the scope of a barrier that has begun
  class turn_t {
   public:
    explicit turn_t(root_barrier_gate_t& gate) : gate_(gate), granted_(gate.begin()) {}
    ~turn_t()
    {
      if (granted_) { gate_.end(); }
    }
    turn_t(const turn_t&)            = delete;
    turn_t& operator=(const turn_t&) = delete;
    bool granted() const { return granted_; }

   private:
    root_barrier_gate_t& gate_;
    const bool granted_;
  };

 private:
  enum class state_t { NONE, QUEUED, RUNNING, ENDED, WITHDRAWN };
  std::atomic<state_t> state_{state_t::NONE};
};

}  // namespace cuopt::mathematical_optimization::mip
