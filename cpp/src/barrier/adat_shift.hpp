/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

#include <limits>

namespace cuopt::mathematical_optimization::barrier {

// Relative shift of the diagonal of the factorized A D A': a_ii becomes a_ii (1 + shift).
//
// Near the optimum D = x / z spans many orders of magnitude, and rows tied together by columns
// with a large D (the balances of one storage over consecutive hours) have a Cholesky pivot far
// below a_ii: its true value is lost in the rounding of the subtractions that form it, which is
// of the order of eps x a_ii. The factor then holds noise, || A D A' dy - h || jumps from below
// 1e-2 to 1e3 and more within an iteration, and the refinement cannot repair it: the primal
// residual grows until the barrier gives up. A shift some orders above eps keeps every pivot
// above that noise. It is relative to each a_ii, because the rounding is, so rows of any
// magnitude keep their information. Only the factor, the preconditioner of the iterative
// refinement, is shifted; the refinement solves with the exact A D A'.
//
// The shift is not free: next to a large a_ii it can exceed a pivot that the rounding would have
// kept, and the refinement then has to recover as many directions as there are such rows. Applying
// it only once a factor is lost was tried: by then the iterate has drifted, and a unit-commitment
// LP that always finishes with the shift from the start failed in 1 of 14 runs.
inline constexpr double adat_shift_automatic = -1;
inline constexpr double adat_shift_off       = 0;
inline constexpr double max_adat_shift       = 1e-2;

// The automatic shift in units of eps, 2^7 eps = 2.8e-14. Measured on unit-commitment LPs with a
// network (1e5 and 2e5 rows): 0 and 0.45 eps lose the factor, 4.5 eps to 4500 eps finish without
// a failed direction, 45000 eps hinders the refinement so much that the barrier stalls. This is
// about the geometric middle of the two failures. Within the range the largest row violation
// grows with the shift.
inline constexpr double adat_shift_eps_units = 128;

template <typename f_t>
constexpr f_t automatic_adat_shift()
{
  return f_t(adat_shift_eps_units) * std::numeric_limits<f_t>::epsilon();
}

template <typename f_t>
constexpr bool is_valid_adat_shift(f_t setting)
{
  return setting == f_t(adat_shift_automatic) ||
         (setting >= f_t(adat_shift_off) && setting <= f_t(max_adat_shift));
}

// The shift of the setting barrier_adat_diagonal_shift
template <typename f_t>
constexpr f_t resolve_adat_shift(f_t setting)
{
  return setting < f_t(0) ? automatic_adat_shift<f_t>() : setting;
}

// Whether a barrier solve is repeated without the shift. Not on the augmented system, which has no
// shift, nor when the solve never started (bad_setup).
template <typename f_t>
constexpr bool retry_without_adat_shift(bool numerical_error,
                                        bool augmented_system,
                                        bool bad_setup,
                                        f_t shift)
{
  return numerical_error && !augmented_system && !bad_setup && shift > f_t(0);
}

// Ends a solve that the shifted factor keeps alive without getting closer to the tolerances:
// its directions no longer fail, so nothing else would stop it.
template <typename f_t>
class shifted_stall_t {
 public:
  static constexpr int window             = 50;   // iterations without progress
  static constexpr double progress_factor = 0.9;  // progress: the worst ratio falls below this

  // worst: largest residual of the iterate, each relative to its tolerance
  bool update(f_t worst)
  {
    if (worst < f_t(progress_factor) * best_) {
      best_             = worst;
      without_progress_ = 0;
      return false;
    }
    return ++without_progress_ >= window;
  }

 private:
  f_t best_{std::numeric_limits<f_t>::infinity()};
  int without_progress_{0};
};

// Diagonal entry of the factorized matrix; absolute is the shift of a retried search direction
template <typename f_t>
constexpr f_t shifted_adat_diagonal(f_t a_ii, f_t relative, f_t absolute)
{
  return a_ii + relative * a_ii + absolute;
}

}  // namespace cuopt::mathematical_optimization::barrier
