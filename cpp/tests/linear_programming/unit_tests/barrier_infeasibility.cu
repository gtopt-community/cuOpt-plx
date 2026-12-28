/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Primal infeasibility detection of the barrier, on synthetic LPs.

#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

namespace cuopt::mathematical_optimization::test {

namespace {

// Transport LP: sources with capacity 10 supply sinks with demand
// 10 * load, through arcs of random costs. Feasible if load <= 1. For load
// <= 6 every row is feasible on its own: only the combination of all is not.
std::string transport_lp(int size, double load)
{
  std::mt19937 gen(7);
  std::uniform_real_distribution<double> cost(1.0, 50.0);
  std::ostringstream lp;
  lp << "Minimize\n obj:";
  for (int i = 0; i < size; ++i) {
    for (int j = 0; j < size; ++j) {
      lp << " + " << cost(gen) << " x" << i << "_" << j << "\n";
    }
  }
  lp << "\nSubject To\n";
  for (int i = 0; i < size; ++i) {
    lp << " s" << i << ":";
    for (int j = 0; j < size; ++j) {
      lp << " + x" << i << "_" << j;
    }
    lp << " <= 10\n";
  }
  for (int j = 0; j < size; ++j) {
    lp << " d" << j << ":";
    for (int i = 0; i < size; ++i) {
      lp << " + x" << i << "_" << j;
    }
    lp << " >= " << 10.0 * load << "\n";
  }
  lp << "Bounds\n";
  for (int i = 0; i < size; ++i) {
    for (int j = 0; j < size; ++j) {
      lp << " 0 <= x" << i << "_" << j << " <= 5\n";
    }
  }
  lp << "End\n";
  return lp.str();
}

auto solve(const std::string& lp, method_t method, bool detection = true, int iterations = 200)
{
  static const raft::handle_t handle{};
  auto problem                             = io::read_lp_from_string<int, double>(lp);
  auto settings                            = pdlp_solver_settings_t<int, double>{};
  settings.method                          = method;
  settings.presolver                       = presolver_t::None;
  settings.iteration_limit                 = iterations;
  settings.time_limit                      = 60;
  settings.barrier_infeasibility_detection = detection;
  return solve_lp(&handle, problem, settings);
}

// Infeasible by construction: the sum of the equality rows r0 and r1 is contradicted by r40.
// The violation (about 1 against right-hand sides up to 4e5) hides in the relative primal
// residual, while the dual objective diverges; the barrier stopped on a factorization failure
// and returned the iterate as a suboptimal solution with a relative objective gap of 1.
const char* const violated_row_lp = R"(
Minimize
 obj: + 4.0877512907593205 x0 + 5.168735348906858 x1 + 1.7968193910905155 x2 + 3.6363607081210203 x3 + 5.400979759786113 x4 + 2.094924016223997 x5 + 8.29819741965027 x6 + 8.480678705041468 x7 + 5.88697724203486 x8 + 4.783072575286825 x9 + 7.863326765572065 x10 + 9.433005491516523 x11 + 3.471680505296447 x12 + 2.7630672019381533 x13 + 3.5875623711978357 x14 + 8.67534423152737 x15 + 1.063806435846722 x16 + 3.506900600073436 x17 + 8.358107524261595 x18 + 0.42642672979330964 x19 + 7.5278704503132685 x20 + 2.5652786203028715 x21 + 0.7455388658858626 x22 + 8.90513358951281 x23 + 5.037710954753627 x24 + 4.918637839214746 x25 + 0.14028238305297905 x26 + 2.4098659454749387 x27 + 8.65224169428896 x28 + 3.8608395935789988 x29 + 8.045985731101503 x30 + 3.6844844070128495 x31 + 1.9646403041970937 x32 + 8.403330357829828 x33 + 8.191850573899538 x34 + 8.754607443267796 x35 + 6.5921230026416575 x36 + 0.6010203169089421 x37 + 5.225007960883947 x38 + 5.621094313889161 x39 + 5.319215173112649 x40 + 9.490765496466768 x41 + 8.269650602674192 x42 + 5.097335170962443 x43 + 4.178545941357055 x44 + 9.707923567993236 x45 + 9.024166934339362 x46 + 2.885594412935459 x47 + 9.266005861869177 x48 + 3.2293875136681724 x49 + 3.389016895714481 x50 + 4.206995743524529 x51 + 3.137128906878702 x52 + 3.810051357338302 x53 + 2.2541796991172043 x54 + 3.1737793185294514 x55 + 9.94467923578404 x56 + 4.859241895613416 x57 + 0.7851797907060551 x58 + 9.153652852800779 x59
Subject To
 r0: + 20.866471173238462 x27 - 0.00816931383905057 x29 + 0.02930091250176474 x37 - 18.163355937744928 x40 - 2.1102262215598997 x57 = 2622.3005468534348
 r1: - 0.014734869074603096 x13 + 0.8142411560062077 x30 + 0.023218265967175442 x36 + 5.253165056647249 x40 + 0.010732104787512917 x50 = -2635.1973322082677
 r2: - 1.5336717096204362 x11 - 0.0553883679699704 x25 + 0.034643812487347186 x42 - 1.9270372275498 x49 - 0.006387248777818146 x58 = -310.15426711370037
 r3: - 0.25054107518222957 x15 - 6.561616986287869 x22 - 2.387151212920933 x29 + 2.0128486434236774 x35 + 0.18451403492748772 x39 >= -84042.81879523423
 r4: + 0.03663837339646703 x6 - 0.22860292073692765 x8 + 0.026412473021493733 x32 - 0.5728136078840386 x43 + 0.03295344918562907 x51 = -19629.042728874654
 r5: - 4.7791907048777915 x6 + 1.8457651288533647 x10 - 0.01455316692010468 x32 - 4.763692713080647 x38 + 0.5275087654413205 x45 >= 499117.26450453204
 r6: + 0.012718914732397769 x3 + 0.06477496285046608 x11 + 58.60359323059753 x40 - 1.289898419484479 x47 + 0.41626296930925266 x54 >= 3504.1669893038334
 r7: + 43.190981526190825 x17 + 0.9460628793031081 x21 + 0.0032636586612795715 x35 - 29.580256334721344 x36 + 4.653865912942568 x39 >= 0.2970230756168633
 r8: - 16.97318273063043 x1 - 1.1953374001944077 x4 + 0.028005621638700306 x23 + 0.25505530378321073 x27 - 1.6142178677060721 x39 >= 32.937178523168754
 r9: + 0.13706040237857647 x4 - 1.7472679972390093 x10 - 0.027286499908679273 x11 + 1.9692685191057426 x15 - 5.140308660082991 x29 = -398860.0074629455
 r10: + 14.717476694578277 x9 + 0.5774030835661027 x12 + 0.14353741856900534 x14 + 7.758119121767936 x30 - 0.006317738106891587 x35 <= 92.57336025028178
 r11: + 0.007312396041190419 x1 + 0.04469095795446067 x9 - 0.880052255361631 x12 + 18.293797553926538 x13 + 0.007053644184488829 x30 >= 2895272.553750112
 r12: + 0.010744002593877689 x15 + 0.09021185729029393 x30 + 42.45830940545422 x39 + 0.025692924747742756 x50 - 9.057503985202192 x56 >= -1017.261320955826
 r13: - 0.024256169357965113 x19 + 0.07025626647054883 x25 - 0.7949790597599298 x35 + 0.051425604397211035 x42 - 34.25108969642037 x43 <= -468548.72065415664
 r14: - 0.018867817555690388 x5 - 7.468274290823886 x7 + 5.173200993447794 x26 + 0.0013009582779766225 x49 + 0.002522714076417636 x57 >= 67250.00143313246
 r15: + 0.9764499534997159 x3 - 0.017215640263336465 x5 + 0.11498529608260107 x10 + 0.007228854726906352 x20 + 0.4086317257744088 x48 <= 406407.89957371104
 r16: - 0.05955813567192739 x1 + 0.03125079750471907 x19 - 1.4586445809503894 x24 + 0.05800902887835596 x33 - 16.463394269511408 x51 = -260976.29841200967
 r17: - 0.008368414440823663 x3 + 19.438954590509656 x6 - 0.04048155303278248 x18 - 5.297369938772927 x38 + 0.11538412778455155 x46 = -6693.298755741862
 r18: - 0.6713227731514676 x17 - 0.025755100300917832 x20 - 0.03435909212987302 x22 - 11.320611919600019 x47 + 1.737559964308966 x50 >= -7240.855032202478
 r19: - 0.052334954062599214 x28 + 0.025842746681257557 x31 - 26.402302179771713 x33 - 1.4888108181452986 x41 + 0.12634444508711398 x49 >= -76081.40341609727
 r20: - 4.266532609407749 x15 + 6.105899125149474 x25 + 0.04106204625035568 x26 + 0.16378380315467142 x38 + 6.582177040064345 x54 <= -142013.34923536566
 r21: - 0.12304151448739196 x2 - 0.10110156150368971 x17 - 0.19225195644083828 x30 + 0.2595433494745775 x43 + 0.00622028678728313 x57 >= 3627.58051877982
 r22: + 0.5735801342880116 x5 + 0.6461649257768421 x26 - 10.757059016040936 x38 - 0.015027304036603671 x46 - 10.10363315180081 x48 >= -430201.0592115311
 r23: + 0.036879720043360945 x2 + 0.038622483023366606 x5 - 0.39724787419767776 x45 + 0.04817878158211298 x47 + 0.021088004570818695 x55 = 14.658747961767755
 r24: - 34.03754383479264 x14 + 0.013300182915797418 x22 - 0.008616035217681903 x24 + 0.03429424098264862 x26 - 1.2858251329551356 x35 <= -3002.4518600719935
 r25: + 0.6508969565850632 x8 + 4.291889149174823 x22 - 0.6526842176241325 x25 - 0.007749612281433173 x33 - 0.959270163918598 x40 <= 73420.86659849717
 r26: - 0.009949507043170998 x33 + 0.010119490712736486 x36 - 14.310169250894656 x38 + 1.405093880416123 x47 - 15.053939629859522 x59 >= -4900679.842432903
 r27: - 0.0050838498492801225 x4 + 1.8751510920387915 x21 - 27.04919850464484 x36 - 0.01685918088654419 x46 + 0.08502163746194757 x53 <= 18.076565283797613
 r28: + 18.047733536130686 x19 - 0.0006222338913421161 x33 + 3.6611727755393044 x40 + 0.06558709713427334 x45 - 2.833906459433763 x48 >= -119556.83269159375
 r29: - 0.6715692271297877 x27 + 0.06761343593965571 x39 - 0.35996308876919836 x44 - 0.5044771531980483 x54 + 1.0183136259840848 x57 = -84.51042060542939
 r30: - 5.196086304288422 x10 - 4.749078690966576 x26 - 2.6580907096056974 x30 - 0.5175650578325983 x46 - 3.712104082607008 x49 = -1506978.9525089082
 r31: - 17.79121934613736 x5 + 0.8499784441955298 x15 - 5.36970462319719 x20 - 0.19688320425691583 x41 - 0.13251853828619284 x44 <= 41326.21932081556
 r32: + 0.012340511993677063 x12 - 0.05495841357796311 x30 + 0.13579878945647844 x56 - 45.75874529861126 x58 - 5.196826944432586 x59 >= -1683971.2521018805
 r33: + 0.018365149204523964 x22 - 26.069412620230068 x27 - 5.745701915608938 x30 + 17.72491228977232 x47 - 0.09950921537637508 x55 <= 7641.473851068258
 r34: + 0.9262601438966789 x8 + 0.010885532384002356 x23 + 0.17274932259426218 x40 - 0.4025896292113746 x41 - 17.261972621768198 x42 <= 51251.8525969293
 r35: + 0.010455856606588182 x3 - 0.007985346199159787 x13 - 1.3178523921928795 x32 + 0.0067976206382341035 x48 - 5.081128731089903 x59 <= -1493032.4314150163
 r36: + 0.06809080871827805 x13 - 0.003543087570636973 x29 + 19.632062139760066 x38 + 0.9680188582822226 x47 - 0.9436118761499175 x53 = 19490.12483394964
 r37: - 0.28153971734608707 x4 + 1.344343624593651 x15 + 12.934490451748461 x25 + 5.991296888803346 x35 + 72.86387589400223 x58 = 132974.07534792763
 r38: + 0.012946198794650442 x5 - 3.482297917167898e-05 x34 - 5.94924293989751 x36 - 5.0991212890358515 x48 - 25.385867958682496 x52 >= -225100.09848098323
 r39: + 5.116560322149903 x2 - 6.4626402083025685 x29 + 2.7547762714315813 x36 + 0.013383118602191513 x40 + 0.056398751236325595 x45 >= -1723.173794997823
 r40: - 0.014734869074603096 x13 + 20.866471173238462 x27 - 0.00816931383905057 x29 + 0.8142411560062077 x30 + 0.023218265967175442 x36 + 0.02930091250176474 x37 - 12.91019088109768 x40 + 0.010732104787512917 x50 - 2.1102262215598997 x57 >= -10.117428283866321
Bounds
 0 <= x1 <= 0.030701463782463845
 0 <= x2 <= 0.00032975424880390443
 0 <= x5 <= 0.023125944668609545
 0 <= x9 <= 0.29637126379052825
 0 <= x11 <= 0.6372216091655912
 0 <= x12 <= 172.6853863728725
 0 <= x14 <= 76.08497582421259
 0 <= x18 <= 67698.24132644718
 0 <= x19 <= 107.47905495839319
 0 <= x26 <= 30233.36093077847
 0 <= x27 <= 254.8436055131889
 0 <= x34 <= 586982.2727623357
 0 <= x42 <= 0.0016037895256704297
 0 <= x44 <= 75.86877421627378
 0 <= x46 <= 11.86269086929157
 0 <= x52 <= 0.34955080224186375
 0 <= x53 <= 217.76816055666103
End
)";

// Random infeasible LP, the generator of the violated-row LP below: 40 rows of 5 entries of
// magnitudes 1e-2 .. 1e2 around a point of magnitudes 1e-3 .. 1e6, 40 % of the columns with an
// upper bound; rows 0 and 1 are equalities and the last row contradicts their sum. The dual
// objective diverges, but the certificate often needs the 1e8 box on the columns without an
// upper bound, and its reach then stops shrinking.
io::mps_data_model_t<int, double> random_infeasible_lp(unsigned seed)
{
  constexpr int n      = 60;
  constexpr int m      = 40;
  constexpr double inf = std::numeric_limits<double>::infinity();
  std::mt19937 rng(seed);
  auto uniform = [&](double lo, double hi) {
    return std::uniform_real_distribution<double>(lo, hi)(rng);
  };
  std::vector<double> x0(n), c(n), lower(n, 0.0), upper(n, inf);
  for (int j = 0; j < n; ++j) {
    const double magnitude = std::pow(10.0, uniform(-3.0, 6.0));
    x0[j]                  = magnitude * uniform(0.0, 1.0);
    const bool bounded     = uniform(0.0, 1.0) >= 0.6;
    c[j]                   = uniform(0.1, 10.0);
    if (bounded) { upper[j] = x0[j] * uniform(1.0, 3.0); }
  }
  std::vector<std::vector<std::pair<int, double>>> rows;
  std::vector<double> row_lower, row_upper;
  std::vector<int> columns(n);
  std::iota(columns.begin(), columns.end(), 0);
  for (int i = 0; i < m; ++i) {
    std::shuffle(columns.begin(), columns.end(), rng);
    std::vector<std::pair<int, double>> row;
    double v = 0.0;
    for (int t = 0; t < 5; ++t) {
      const double a = uniform(-1.0, 1.0) * std::pow(10.0, uniform(-2.0, 2.0));
      row.emplace_back(columns[t], a);
      v += a * x0[columns[t]];
    }
    const int sense = std::uniform_int_distribution<int>(0, 2)(rng);  // E, G, L
    const double d  = sense == 0 ? 0.0 : std::abs(v) * uniform(0.0, 0.1);
    rows.push_back(row);
    row_lower.push_back(sense == 2 ? -inf : v - d);
    row_upper.push_back(sense == 1 ? inf : v + d);
  }
  // Rows 0 and 1 as equalities at their right-hand sides; a last row asks for more than their sum
  const double b0 = row_lower[0] > -inf ? row_lower[0] : row_upper[0];
  const double b1 = row_lower[1] > -inf ? row_lower[1] : row_upper[1];
  row_lower[0] = row_upper[0] = b0;
  row_lower[1] = row_upper[1] = b1;
  auto sum                    = rows[0];
  sum.insert(sum.end(), rows[1].begin(), rows[1].end());
  rows.push_back(sum);
  row_lower.push_back(b0 + b1 + 0.2 * (1.0 + std::abs(b0 + b1)));
  row_upper.push_back(inf);
  std::vector<double> values;
  std::vector<int> indices, offsets{0};
  for (const auto& row : rows) {
    std::map<int, double> merged;
    for (const auto& [j, a] : row) {
      merged[j] += a;
    }
    for (const auto& [j, a] : merged) {
      indices.push_back(j);
      values.push_back(a);
    }
    offsets.push_back(static_cast<int>(indices.size()));
  }
  io::mps_data_model_t<int, double> model;
  model.set_csr_constraint_matrix(values, indices, offsets);
  model.set_constraint_lower_bounds(row_lower);
  model.set_constraint_upper_bounds(row_upper);
  model.set_objective_coefficients(c);
  model.set_variable_lower_bounds(lower);
  model.set_variable_upper_bounds(upper);
  model.set_maximize(false);
  return model;
}

// Solves with the given method and settings changes
template <typename change_t>
auto solve_with(const io::mps_data_model_t<int, double>& problem, change_t change)
{
  static const raft::handle_t handle{};
  auto settings       = pdlp_solver_settings_t<int, double>{};
  settings.method     = method_t::Barrier;
  settings.presolver  = presolver_t::None;
  settings.time_limit = 60;
  change(settings);
  return solve_lp(&handle, problem, settings);
}

}  // namespace

TEST(barrier_infeasibility, transport_overloaded)
{
  for (const double load : {1.01, 1.5, 4.0}) {
    const auto solution = solve(transport_lp(12, load), method_t::Barrier);
    EXPECT_EQ(solution.get_termination_status(), pdlp_termination_status_t::PrimalInfeasible)
      << "load " << load;
  }
}

// A barrier that does not end optimal still reports the iterations it ran (it reported 0: only
// the optimal path filled the count): the count matches the one of the log line.
TEST(barrier_infeasibility, proven_infeasible_reports_its_iterations)
{
  const auto log = std::filesystem::temp_directory_path() /
                   ("cuopt_infeasible_iterations_" + std::to_string(::getpid()) + ".log");
  const auto problem  = io::read_lp_from_string<int, double>(transport_lp(12, 1.5));
  const auto solution = solve_with(problem, [&](auto& settings) {
    settings.iteration_limit                 = 200;
    settings.barrier_infeasibility_detection = true;
    settings.log_to_console                  = false;
    settings.log_file                        = log.string();
  });
  std::stringstream text;
  text << std::ifstream(log).rdbuf();
  std::filesystem::remove(log);
  ASSERT_EQ(solution.get_termination_status(), pdlp_termination_status_t::PrimalInfeasible);
  const std::string marker = "Primal infeasible: verified in ";
  const auto at            = text.str().find(marker);
  ASSERT_NE(at, std::string::npos);
  const int logged = std::stoi(text.str().substr(at + marker.size()));
  EXPECT_GT(logged, 0);
  EXPECT_EQ(solution.get_additional_termination_information().number_of_steps_taken, logged);
}

TEST(barrier_infeasibility, transport_feasible_is_unchanged)
{
  for (const double load : {0.5, 0.99, 1.0}) {
    const auto on  = solve(transport_lp(12, load), method_t::Barrier, true);
    const auto off = solve(transport_lp(12, load), method_t::Barrier, false);
    ASSERT_EQ(on.get_termination_status(), pdlp_termination_status_t::Optimal) << "load " << load;
    EXPECT_NEAR(on.get_objective_value(),
                off.get_objective_value(),
                1e-5 * (1 + std::abs(off.get_objective_value())));
  }
}

TEST(barrier_infeasibility, disabled)
{
  const auto solution = solve(transport_lp(12, 1.5), method_t::Barrier, false);
  EXPECT_NE(solution.get_termination_status(), pdlp_termination_status_t::PrimalInfeasible);
  EXPECT_NE(solution.get_termination_status(), pdlp_termination_status_t::Optimal);
}

TEST(barrier_infeasibility, concurrent)
{
  EXPECT_EQ(solve(transport_lp(12, 1.5), method_t::Concurrent).get_termination_status(),
            pdlp_termination_status_t::PrimalInfeasible);
  EXPECT_EQ(solve(transport_lp(12, 0.9), method_t::Concurrent).get_termination_status(),
            pdlp_termination_status_t::Optimal);
}

// Feasible points far away from the initial iterate must not be excluded.
TEST(barrier_infeasibility, feasible_far_away)
{
  const auto solution = solve(
    "Minimize\n obj: x + y + z\nSubject To\n c1: 0.0001 x - y >= 1000\n c2: 0.001 y - z >= 1\n"
    " c3: x + y + z >= 1\nEnd\n",
    method_t::Barrier);
  EXPECT_EQ(solution.get_termination_status(), pdlp_termination_status_t::Optimal);
  EXPECT_NEAR(solution.get_objective_value(), 2.0001e7, 20);
}

// x0 >= 1, x_k >= growth * x_{k-1} + 1: the solution is growth^length times
// larger than the first iterates, which look infeasible for a while.
TEST(barrier_infeasibility, feasible_growing_chain)
{
  for (const auto& [growth, length] :
       {std::pair{10, 8}, {100, 5}, {1000, 3}, {10000, 2}, {1000, 4}, {300, 5}, {30, 8}}) {
    std::ostringstream lp;
    lp << "Minimize\n obj: x0";
    for (int k = 1; k <= length; ++k) {
      lp << " + x" << k;
    }
    lp << "\nSubject To\n c0: x0 >= 1\n";
    for (int k = 1; k <= length; ++k) {
      lp << " c" << k << ": x" << k << " - " << growth << " x" << k - 1 << " >= 1\n";
    }
    lp << "End\n";
    EXPECT_NE(solve(lp.str(), method_t::Barrier).get_termination_status(),
              pdlp_termination_status_t::PrimalInfeasible)
      << "growth " << growth << " length " << length;
  }
}

// The growing chain with every other row divided by the growth (x_k / g - x_{k-1} >= 1), as the
// synthetic set writes it. The certificate declared the three below infeasible while it leaned
// on the box around the early iterates, far below the solution (1e10 .. 1e12).
std::string scaled_growing_chain(int growth, int length)
{
  std::ostringstream lp;
  lp.precision(17);
  lp << "Minimize\n obj: x0";
  for (int k = 1; k <= length; ++k) {
    lp << " + x" << k;
  }
  lp << "\nSubject To\n c0: x0 >= 1\n";
  for (int k = 1; k <= length; ++k) {
    if (k % 2 == 1) {
      lp << " c" << k << ": " << 1.0 / growth << " x" << k << " - x" << k - 1 << " >= 1\n";
    } else {
      lp << " c" << k << ": x" << k << " - " << growth << " x" << k - 1 << " >= 1\n";
    }
  }
  lp << "End\n";
  return lp.str();
}

TEST(barrier_infeasibility, feasible_scaled_chain_1000_4)
{
  EXPECT_NE(solve(scaled_growing_chain(1000, 4), method_t::Barrier).get_termination_status(),
            pdlp_termination_status_t::PrimalInfeasible);
}

TEST(barrier_infeasibility, feasible_scaled_chain_300_5)
{
  EXPECT_NE(solve(scaled_growing_chain(300, 5), method_t::Barrier).get_termination_status(),
            pdlp_termination_status_t::PrimalInfeasible);
}

TEST(barrier_infeasibility, feasible_scaled_chain_30_8)
{
  EXPECT_NE(solve(scaled_growing_chain(30, 8), method_t::Barrier).get_termination_status(),
            pdlp_termination_status_t::PrimalInfeasible);
}

TEST(barrier_infeasibility, free_variables)
{
  // x - y = 1, y - z = 1, z - x = -1 needs 0 = 1; with -2 it is feasible.
  const std::string head =
    "Minimize\n obj: w + v\nSubject To\n c1: x - y + w = 1\n c2: y - z - w + v = 1\n c3: z - x - v "
    "= ";
  const std::string tail = "\nBounds\n x free\n y free\n z free\n w <= 3\n v <= 3\nEnd\n";
  EXPECT_EQ(solve(head + "-1" + tail, method_t::Barrier).get_termination_status(),
            pdlp_termination_status_t::PrimalInfeasible);
  EXPECT_EQ(solve(head + "-2" + tail, method_t::Barrier).get_termination_status(),
            pdlp_termination_status_t::Optimal);
}

// An unbounded LP is not primal infeasible.
TEST(barrier_infeasibility, unbounded_is_not_infeasible)
{
  const auto solution =
    solve("Minimize\n obj: - x - y\nSubject To\n c1: x - y <= 1\n c2: x - y >= -1\nEnd\n",
          method_t::Barrier,
          true,
          100);
  EXPECT_NE(solution.get_termination_status(), pdlp_termination_status_t::PrimalInfeasible);
}

// With dualization the barrier sees the dual, whose infeasibility leaves two
// possible statuses for the user problem.
TEST(barrier_infeasibility, dualized_unbounded)
{
  static const raft::handle_t handle{};
  auto problem = io::read_lp_from_string<int, double>(
    "Minimize\n obj: - x - y\nSubject To\n c1: x - y <= 1\n c2: x - y >= -1\n c3: x + y >= 1\n"
    " c4: x + 2 y >= 1\nEnd\n");
  auto settings       = pdlp_solver_settings_t<int, double>{};
  settings.method     = method_t::Barrier;
  settings.presolver  = presolver_t::None;
  settings.dualize    = 1;
  settings.time_limit = 60;
  const auto solution = solve_lp(&handle, problem, settings);
  EXPECT_NE(solution.get_termination_status(), pdlp_termination_status_t::PrimalInfeasible);
  EXPECT_NE(solution.get_termination_status(), pdlp_termination_status_t::Optimal);
}

TEST(barrier_infeasibility, never_suboptimal_with_a_violated_row)
{
  for (const bool detection : {true, false}) {
    const auto solution = solve(violated_row_lp, method_t::Barrier, detection);
    EXPECT_NE(solution.get_termination_status(), pdlp_termination_status_t::Optimal)
      << "detection " << detection << ", objective " << solution.get_objective_value();
  }
}

// The small LP of cuopt issue #2476: r0 and r1 fix the left side of r3 at -13, below -10.12
TEST(barrier_infeasibility, issue_2476_large_right_side_hides_the_violated_row)
{
  const std::string lp = R"(
Minimize
 obj: 2.763 x + 2.41 y
Subject To
 r0: 20.87 y = 2622
 r1: - 0.01473 x = -2635
 r2: 18.29 x >= 2895000
 r3: - 0.01473 x + 20.87 y >= -10.12
Bounds
 0 <= x <= inf
 0 <= y <= inf
End
)";
  for (const bool detection : {true, false}) {
    const auto solution = solve(lp, method_t::Barrier, detection);
    EXPECT_NE(solution.get_termination_status(), pdlp_termination_status_t::Optimal)
      << "detection " << detection << ", objective " << solution.get_objective_value();
  }
}

// A certificate that depends on the box and makes no progress stops the barrier early with
// numerical issues. Whether a run gets there depends on the GPU (the factorization can fail
// first), so the test asks for it on at least one of 20 random infeasible LPs (about 40 % of
// them stop that way), and for none of them to come back as a solution.
TEST(barrier_infeasibility, box_dependent_certificate_stops_early)
{
  const auto log = std::filesystem::temp_directory_path() /
                   ("cuopt_box_stall_" + std::to_string(::getpid()) + ".log");
  int stopped = 0;
  for (unsigned seed = 0; seed < 20; ++seed) {
    const auto solution = solve_with(random_infeasible_lp(seed), [&](auto& settings) {
      settings.iteration_limit                 = 500;
      settings.barrier_infeasibility_detection = true;
      settings.log_to_console                  = false;
      settings.log_file                        = log.string();
    });
    std::stringstream text;
    text << std::ifstream(log).rdbuf();
    std::filesystem::remove(log);
    EXPECT_NE(solution.get_termination_status(), pdlp_termination_status_t::Optimal)
      << "seed " << seed;
    if (text.str().find("Infeasibility likely, certificate depends on the") != std::string::npos) {
      // The early stop is a numerical error, after which the solve is repeated without the ADAT
      // diagonal shift; that one may find a certificate that does not depend on the box.
      const auto status = solution.get_termination_status();
      EXPECT_TRUE(status == pdlp_termination_status_t::NumericalError ||
                  status == pdlp_termination_status_t::PrimalInfeasible)
        << "seed " << seed << " status " << static_cast<int>(status);
      ++stopped;
    }
  }
  EXPECT_GT(stopped, 0);
}

// The per-row condition rejects a relaxed solution on its own: with the objective gap condition
// out of the way (a relative gap tolerance of 10, beyond the 0.1 limit of set_parameter, so
// any gap passes it), the violated row of the LP above still keeps it from being returned as a
// suboptimal solution.
TEST(barrier_infeasibility, violated_row_rejected_without_the_gap_condition)
{
  const auto problem = io::read_lp_from_string<int, double>(violated_row_lp);
  for (const bool detection : {true, false}) {
    const auto solution = solve_with(problem, [&](auto& settings) {
      settings.iteration_limit                   = 200;
      settings.barrier_infeasibility_detection   = detection;
      settings.tolerances.relative_gap_tolerance = 10.0;
    });
    EXPECT_NE(solution.get_termination_status(), pdlp_termination_status_t::Optimal)
      << "detection " << detection << ", objective " << solution.get_objective_value();
  }
}

}  // namespace cuopt::mathematical_optimization::test
