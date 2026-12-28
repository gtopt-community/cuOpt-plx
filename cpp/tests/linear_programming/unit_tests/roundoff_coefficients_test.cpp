/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Host-only tests of the removal of matrix coefficients at rounding level.

#include <linear_algebra/roundoff_coefficients.hpp>

#include <gtest/gtest.h>

#include <limits>
#include <vector>

namespace cuopt::mathematical_optimization::test {

namespace {

constexpr double k_inf = std::numeric_limits<double>::infinity();

struct csr_t {
  std::vector<int> offsets;
  std::vector<int> indices;
  std::vector<double> values;
};

}  // namespace

TEST(roundoff_coefficients, drops_only_entries_at_rounding_level_of_their_row)
{
  // Row 1 has small entries only: they are its data, not rounding
  csr_t A{{0, 3, 5, 6}, {0, 1, 2, 0, 1, 2}, {1.0, -1e-19, 1e-12, 1e-19, 2e-19, 4.0}};
  const std::vector<double> lb(3, -k_inf), ub(3, k_inf);
  const auto dropped =
    drop_roundoff_coefficients<int, double>(A.offsets, A.indices, A.values, lb, ub, 1e-6);
  EXPECT_EQ(dropped.count, 1u);
  EXPECT_EQ(dropped.largest, 1e-19);
  EXPECT_EQ(A.offsets, (std::vector<int>{0, 2, 4, 5}));
  EXPECT_EQ(A.indices, (std::vector<int>{0, 2, 0, 1, 2}));
  EXPECT_EQ(A.values, (std::vector<double>{1.0, 1e-12, 1e-19, 2e-19, 4.0}));
}

TEST(roundoff_coefficients, keeps_an_entry_that_moves_the_row)
{
  // 1e-16 x with x up to 1e12 is 1e-4: far above the tolerance, whatever the ratio
  csr_t A{{0, 2}, {0, 1}, {1.0, 1e-16}};
  const std::vector<double> lb{0, 0}, ub{1, 1e12};
  const auto dropped =
    drop_roundoff_coefficients<int, double>(A.offsets, A.indices, A.values, lb, ub, 1e-6);
  EXPECT_EQ(dropped.count, 0u);
  EXPECT_EQ(A.values.size(), 2u);
}

TEST(roundoff_coefficients, limits_the_sum_of_a_row)
{
  // Each entry moves the row by 4e-10 at most, and 1e-9 is allowed: two go, the rest stay
  csr_t A{{0, 5}, {0, 1, 2, 3, 4}, {1.0, 1e-16, 1e-16, 1e-16, 1e-16}};
  const std::vector<double> lb(5, 0.0), ub(5, 4e6);
  const auto dropped =
    drop_roundoff_coefficients<int, double>(A.offsets, A.indices, A.values, lb, ub, 1e-6);
  EXPECT_EQ(dropped.count, 2u);
  EXPECT_EQ(A.values.size(), 3u);
}

TEST(roundoff_coefficients, handles_empty_rows_and_missing_bounds)
{
  csr_t A{{0, 0, 2, 2}, {0, 1}, {-5.0, 1e-20}};
  const auto dropped =
    drop_roundoff_coefficients<int, double>(A.offsets, A.indices, A.values, {}, {}, 1e-6);
  EXPECT_EQ(dropped.count, 1u);
  EXPECT_EQ(A.offsets, (std::vector<int>{0, 0, 1, 1}));
}

}  // namespace cuopt::mathematical_optimization::test
