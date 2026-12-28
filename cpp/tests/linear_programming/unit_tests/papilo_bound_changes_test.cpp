/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <mip_heuristics/presolve/papilo_bound_changes.hpp>

#include <papilo/core/ProblemBuilder.hpp>
#include <papilo/core/postsolve/Postsolve.hpp>

#include <gtest/gtest.h>

namespace cuopt::mathematical_optimization::test {

namespace {

// min x0 + x1, row 0: x0 + x1 >= 1, row 1: x0 >= 1, 0 <= x <= 5
papilo::PostsolveStorage<double> storage_of_small_lp()
{
  papilo::ProblemBuilder<double> builder;
  builder.reserve(3, 2, 2);
  builder.setNumCols(2);
  builder.setNumRows(2);
  builder.setObjAll({1, 1});
  builder.setColLbAll({0, 0});
  builder.setColUbAll({5, 5});
  builder.setRowLhsAll({1, 1});
  builder.setRowRhsInfAll({1, 1});
  builder.addEntry(0, 0, 1.0);
  builder.addEntry(0, 1, 1.0);
  builder.addEntry(1, 0, 1.0);
  papilo::PostsolveStorage<double> storage(
    builder.build(), papilo::Num<double>{}, papilo::PresolveOptions{});
  storage.postsolveType = PostsolveType::kFull;
  return storage;
}

void save_row(papilo::PostsolveStorage<double>& storage, int row)
{
  const auto& matrix = storage.problem.getConstraintMatrix();
  storage.storeSavedRow(row,
                        matrix.getRowCoefficients(row),
                        matrix.getLeftHandSides()[row],
                        matrix.getRightHandSides()[row],
                        matrix.getRowFlags()[row]);
}

// x = (1, 0) with the given reduced cost of x1
papilo::Solution<double> postsolve(papilo::PostsolveStorage<double>& storage, double reduced_cost)
{
  papilo::Solution<double> reduced(papilo::Vec<double>{1, 0});
  reduced.type         = papilo::SolutionType::kPrimalDual;
  reduced.dual         = {3, 4};
  reduced.reducedCosts = {0, reduced_cost};
  papilo::Solution<double> full;
  papilo::Message message{};
  message.setVerbosityLevel(papilo::VerbosityLevel::kQuiet);
  papilo::Postsolve<double>{message, storage.getNum()}.undo(reduced, full, storage, false);
  return full;
}

}  // namespace

// FixContinuous moved the lower bound of x1 to 0. The entry before it saves row 1, which does not
// contain x1, or row 0, which does but forced nothing. The reduced cost belongs to the old bound.
TEST(papilo_bound_changes, tiny_change_keeps_the_dual_values)
{
  for (const int saved_row : {0, 1}) {
    SCOPED_TRACE(saved_row);
    auto storage = storage_of_small_lp();
    save_row(storage, saved_row);
    storage.storeVarBoundChange(true, 1, -1e-12, false, 0.0);
    EXPECT_NE(postsolve(storage, 2).dual, (papilo::Vec<double>{3, 4}))
      << "Papilo no longer needs this rule";

    EXPECT_EQ(mip::ignore_tiny_bound_changes(storage), 1);
    const auto solution = postsolve(storage, 2);
    EXPECT_EQ(solution.dual, (papilo::Vec<double>{3, 4}));
    EXPECT_EQ(solution.reducedCosts, (papilo::Vec<double>{0, 2}));
  }
}

// Row 0 forced one bound, or both bounds, of x1: its dual value takes the reduced cost. An infinite
// bound is stored with any number, also with one that equals the new bound.
TEST(papilo_bound_changes, real_change_moves_the_reduced_cost)
{
  for (const bool both : {false, true}) {
    for (const bool infinite : {false, true}) {
      SCOPED_TRACE(testing::Message() << both << infinite);
      auto storage = storage_of_small_lp();
      save_row(storage, 0);
      if (both) { storage.storeVarBoundChange(true, 1, -1.0, false, 0.0); }
      storage.storeVarBoundChange(false, 1, infinite ? 0.0 : 5.0, infinite, 0.0);
      EXPECT_EQ(mip::ignore_tiny_bound_changes(storage), 0);
      const auto solution = postsolve(storage, -2);
      EXPECT_EQ(solution.dual, (papilo::Vec<double>{1, 4}));
      EXPECT_EQ(solution.reducedCosts, (papilo::Vec<double>{2, 0}));
    }
  }
}

}  // namespace cuopt::mathematical_optimization::test
