/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <gtest/gtest.h>
#include <sys/wait.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

class cli_test_t : public ::testing::Test {
 protected:
  void SetUp() override
  {
    // Create a temporary directory for test files
    test_dir = std::filesystem::temp_directory_path() / "cuopt_cli_test";
    std::filesystem::create_directories(test_dir);

    // Create a sample MPS file
    mps_file = test_dir / "test.mps";
    std::ofstream mps(mps_file);
    mps << "NAME          TEST\n"
        << "ROWS\n"
        << " N  OBJ\n"
        << " L  R1\n"
        << " L  R2\n"
        << "COLUMNS\n"
        << "    X1        OBJ        1\n"
        << "    X1        R1         1\n"
        << "    X2        OBJ        2\n"
        << "    X2        R2         1\n"
        << "    X3        OBJ        3\n"
        << "    X3        R1         1\n"
        << "    X4        OBJ        4\n"
        << "    X4        R2         1\n"
        << "    X5        OBJ        5\n"
        << "    X5        R1         1\n"
        << "RHS\n"
        << "    RHS1      R1         5\n"
        << "    RHS1      R2         3\n"
        << "ENDATA\n";
    mps.close();

    // Create a sample solution file
    sol_file = test_dir / "test.sol";
    std::ofstream sol(sol_file);
    sol << "# Status: Optimal\n"
        << "# Objective value: 1.0\n"
        << "X1 1.0\n"
        << "X2 2.0\n"
        << "X3 3.0\n"
        << "X4 4.0\n"
        << "X5 5.0\n";
    sol.close();
  }

  void TearDown() override
  {
    // Clean up temporary files
    std::filesystem::remove_all(test_dir);
  }

  std::filesystem::path test_dir;
  std::filesystem::path mps_file;
  std::filesystem::path sol_file;

  // Helper function to run the CLI and capture output
  std::string run_cli(const std::vector<std::string>& args)
  {
    std::stringstream cmd;
    cmd << "cuopt_cli ";
    for (const auto& arg : args) {
      cmd << arg << " ";
    }

    // Redirect stderr to stdout
    cmd << "2>&1";

    FILE* pipe = popen(cmd.str().c_str(), "r");
    if (!pipe) { throw std::runtime_error("popen() failed!"); }

    std::string result;
    char buffer[128];
    while (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
      result += buffer;
    }

    pclose(pipe);
    return result;
  }

  // Same as run_cli, but also reports the exit code and sets an env var for the child only.
  std::string run_cli_with_exit_code(const std::vector<std::string>& args,
                                     const std::string& env_prefix,
                                     int& exit_code)
  {
    std::stringstream cmd;
    if (!env_prefix.empty()) { cmd << env_prefix << " "; }
    cmd << "cuopt_cli ";
    for (const auto& arg : args) {
      cmd << arg << " ";
    }
    cmd << "2>&1";

    FILE* pipe = popen(cmd.str().c_str(), "r");
    if (!pipe) { throw std::runtime_error("popen() failed!"); }

    std::string result;
    char buffer[128];
    while (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
      result += buffer;
    }

    int status = pclose(pipe);
    exit_code  = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return result;
  }
};

// --gpu-memory-limit: a solve that fits is the same solve, one that does not fit fails
TEST_F(cli_test_t, gpu_memory_limit)
{
  int exit_code = -1;
  auto output   = run_cli_with_exit_code(
    {mps_file.string(), "--method", "3", "--gpu-memory-limit", "2"}, "", exit_code);
  EXPECT_EQ(exit_code, 0) << output;
  EXPECT_NE(output.find("Optimal"), std::string::npos) << output;
  const std::string label = "GPU memory pool: peak ";
  const auto p            = output.find(label);
  ASSERT_NE(p, std::string::npos) << output;
  const double peak = std::stod(output.substr(p + label.size()));
  EXPECT_GT(peak, 0.0);
  EXPECT_LE(peak, 2.0);

  // No limit, the default: no message
  output = run_cli_with_exit_code({mps_file.string(), "--method", "3"}, "", exit_code);
  EXPECT_EQ(exit_code, 0) << output;
  EXPECT_EQ(output.find(label), std::string::npos) << output;
}

TEST_F(cli_test_t, gpu_memory_limit_too_small)
{
  // The factor of a 3000 x 3000 dense matrix takes 36 MB, one block of the pool holds 33.6 MB
  const auto big = test_dir / "big.mps";
  {
    const int n = 3000;
    std::ofstream mps(big);
    mps << "NAME BIG\nROWS\n N OBJ\n";
    for (int i = 0; i < n; ++i) {
      mps << " G R" << i << "\n";
    }
    mps << "COLUMNS\n";
    for (int j = 0; j < n; ++j) {
      mps << " X" << j << " OBJ " << 1 + j % 7 << "\n";
      for (int k = 0; k < 100; ++k) {
        mps << " X" << j << " R" << (j * 13 + k * 29) % n << " " << 1 + (j + k) % 5 << "\n";
      }
    }
    mps << "RHS\n";
    for (int i = 0; i < n; ++i) {
      mps << " RHS1 R" << i << " " << 10 + i % 11 << "\n";
    }
    mps << "ENDATA\n";
  }
  const std::vector<std::string> args{
    big.string(), "--method", "3", "--presolve", "0", "--crossover", "false"};
  int exit_code = -1;
  auto output   = run_cli_with_exit_code(args, "", exit_code);
  EXPECT_EQ(exit_code, 0) << output;
  EXPECT_NE(output.find("Optimal"), std::string::npos) << output;

  auto limited = args;
  limited.insert(limited.end(), {"--gpu-memory-limit", "0.04"});
  output = run_cli_with_exit_code(limited, "", exit_code);
  EXPECT_EQ(output.find("Optimal solution found"), std::string::npos) << output;
  const std::string label = "GPU memory pool: peak ";
  const auto p            = output.find(label);
  ASSERT_NE(p, std::string::npos) << output;
  EXPECT_LE(std::stod(output.substr(p + label.size())), 0.04) << output;
}

TEST_F(cli_test_t, gpu_memory_limit_rejects_bad_values)
{
  // 1 is an error message; an uncaught exception ends the program with another code
  for (const char* value : {"-1", "nan", "much", "0.02", "2GB", "1e999"}) {
    int exit_code = 0;
    const auto output =
      run_cli_with_exit_code({mps_file.string(), "--gpu-memory-limit", value}, "", exit_code);
    EXPECT_EQ(exit_code, 1) << value << ": " << output;
  }
}

TEST_F(cli_test_t, basic_usage)
{
  auto output = run_cli({mps_file.string()});

  // Check if solution file was created
  auto expected_sol_file = test_dir / "test.sol";
  EXPECT_TRUE(std::filesystem::exists(expected_sol_file));

  // Check if solution file contains expected content
  std::ifstream sol(expected_sol_file);
  std::string content((std::istreambuf_iterator<char>(sol)), std::istreambuf_iterator<char>());
  EXPECT_TRUE(content.find("Status:") != std::string::npos);
  EXPECT_TRUE(content.find("Objective value:") != std::string::npos);
  EXPECT_TRUE(output.find("RAM usage:") != std::string::npos);
}

TEST_F(cli_test_t, with_initial_solution)
{
  auto output = run_cli({mps_file.string(), "--initial-solution", sol_file.string()});

  // Check if solution file was created
  auto expected_sol_file = test_dir / "test.sol";
  EXPECT_TRUE(std::filesystem::exists(expected_sol_file));

  // Check if solution file contains expected content
  std::ifstream sol(expected_sol_file);
  std::string content((std::istreambuf_iterator<char>(sol)), std::istreambuf_iterator<char>());
  EXPECT_TRUE(content.find("Status:") != std::string::npos);
  EXPECT_TRUE(content.find("Objective value:") != std::string::npos);
}

TEST_F(cli_test_t, invalid_mps_file)
{
  auto invalid_file = test_dir / "invalid.mps";
  std::ofstream invalid(invalid_file);
  invalid << "INVALID CONTENT";
  invalid.close();

  auto output = run_cli({invalid_file.string()});
  std::cout << "Output: " << output << std::endl;
  EXPECT_TRUE(output.find("error") != std::string::npos ||
              output.find("Error") != std::string::npos);
}

TEST_F(cli_test_t, missing_required_argument)
{
  auto output = run_cli({});
  EXPECT_TRUE(output.find("0 provided") != std::string::npos ||
              output.find("Usage") != std::string::npos);
}

TEST_F(cli_test_t, unrecognized_argument)
{
  auto output = run_cli({mps_file.string(), "--dummy-argument"});
  EXPECT_TRUE(output.find("Unknown argument: --dummy-argument") != std::string::npos);
}

TEST_F(cli_test_t, wrong_parameter_type)
{
  // Test with string value for numeric parameter
  auto output = run_cli({mps_file.string(), "--time-limit", "invalid"});
  EXPECT_TRUE(output.find("error") != std::string::npos ||
              output.find("Error") != std::string::npos);

  // Test with non-numeric value for iteration limit
  output = run_cli({mps_file.string(), "--iteration-limit", "abc"});
  EXPECT_TRUE(output.find("error") != std::string::npos ||
              output.find("Error") != std::string::npos);
}

TEST_F(cli_test_t, partial_solution_file)
{
  // Create a partial solution file
  auto partial_sol_file = test_dir / "partial.sol";
  std::ofstream partial(partial_sol_file);
  partial << "X1 1.0\nX3 2.0\n";
  partial.close();

  // Run CLI with partial solution file
  auto output = run_cli({mps_file.string(), "--initial-solution", partial_sol_file.string()});
  EXPECT_TRUE(output.find("Variable not found in solution:") != std::string::npos);

  // Check if solution file was created
  auto expected_sol_file = test_dir / "test.sol";
  EXPECT_TRUE(std::filesystem::exists(expected_sol_file));

  // Check if solution file contains expected content
  std::ifstream sol(expected_sol_file);
  std::string content((std::istreambuf_iterator<char>(sol)), std::istreambuf_iterator<char>());
  EXPECT_TRUE(content.find("Status:") != std::string::npos);
  EXPECT_TRUE(content.find("Objective value:") != std::string::npos);
}

// Regression test for https://github.com/NVIDIA/cuopt/issues/1896: a bad threading library
// used to abort the process instead of falling back to single-threaded cuDSS.
TEST_F(cli_test_t, cudss_threading_layer_fallback_does_not_crash)
{
  // The CLI only writes a solution file when --solution-file is passed; remove the fixture
  // test.sol so the test can't pass on stale content instead of a real write.
  auto expected_sol_file = test_dir / "test.sol";
  std::filesystem::remove(expected_sol_file);

  int exit_code = -1;
  // Disable presolve so --method 3 actually reaches cudssSetThreadingLayer.
  auto output =
    run_cli_with_exit_code({mps_file.string(),
                            "--method",
                            "3",
                            "--presolve",
                            "0",
                            "--solution-file",
                            expected_sol_file.string()},
                           "CUDSS_THREADING_LIB=/nonexistent/libcudss_mtlayer_gomp.so.1",
                           exit_code);
  std::cout << "Output: " << output << std::endl;

  EXPECT_EQ(exit_code, 0);
  EXPECT_TRUE(output.find("falling back to single-threaded cuDSS") != std::string::npos);
  EXPECT_TRUE(output.find("FAILED: CUDSS call ended unsuccessfully") == std::string::npos);

  EXPECT_TRUE(std::filesystem::exists(expected_sol_file));
  std::ifstream sol(expected_sol_file);
  std::string content((std::istreambuf_iterator<char>(sol)), std::istreambuf_iterator<char>());
  EXPECT_TRUE(content.find("Status: Optimal") != std::string::npos);
}

int main(int argc, char** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
