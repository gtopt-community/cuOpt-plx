# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

# Single binary for all numopt tests that require internal symbols (cuopt_static).
# Add new internal numopt tests here instead of creating separate STATIC_LIB targets.
ConfigureTest(NUMOPT_INTERNAL_TEST
    ${CUOPT_TEST_DIR}/internal/main.cu
    # utilities
    ${CUOPT_TEST_DIR}/utilities/stuck_gpu_guard_test.cpp
    # dual_simplex
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/solve.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/primal.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/solve_barrier.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/fast_crossover.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/crossover_vertex.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/device_sparse_matrix_test.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/crossover_status.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/crossover_singular_basis.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/crossover_pushes.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/crossover_failure_barrier.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/barrier_direction_retry.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/barrier_objective_gap.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/barrier_dual_objective.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/barrier_cudss_memory.cu
    ${CUOPT_TEST_DIR}/linear_programming/unit_tests/gpu_context_test.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/barrier_cudss_systems.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/barrier_dense_columns.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/barrier_fixed_variables.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/barrier_primal_proximal.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/barrier_divergence.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/right_looking_ldlt.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/gtlu_factor.cu
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/crossover_failure_pdlp.cu
    # linear_programming
    ${CUOPT_TEST_DIR}/linear_programming/pdlp_test.cu
    ${CUOPT_TEST_DIR}/linear_programming/unit_tests/pdlp_memory_test.cu
    ${CUOPT_TEST_DIR}/linear_programming/unit_tests/optimization_problem_test.cu
    ${CUOPT_TEST_DIR}/linear_programming/unit_tests/reduced_matrix_test.cu
    ${CUOPT_TEST_DIR}/linear_programming/unit_tests/presolve_test.cu
    ${CUOPT_TEST_DIR}/linear_programming/unit_tests/finite_result_test.cu
    ${CUOPT_TEST_DIR}/linear_programming/unit_tests/papilo_bound_changes_test.cpp
    ${CUOPT_TEST_DIR}/linear_programming/unit_tests/crossover_solution_size_test.cu
    ${CUOPT_TEST_DIR}/linear_programming/parser_test.cpp
    # mip
    ${CUOPT_TEST_DIR}/mip/lns_test.cu
    ${CUOPT_TEST_DIR}/mip/miplib_test.cu
    ${CUOPT_TEST_DIR}/mip/mip_node_test.cpp
    ${CUOPT_TEST_DIR}/mip/problem_test.cu
    ${CUOPT_TEST_DIR}/mip/population_test.cu
    ${CUOPT_TEST_DIR}/mip/elim_var_remap_test.cu
    ${CUOPT_TEST_DIR}/mip/bounds_standardization_test.cu
    ${CUOPT_TEST_DIR}/mip/multi_probe_test.cu
    ${CUOPT_TEST_DIR}/mip/cuts_test.cu
    ${CUOPT_TEST_DIR}/mip/unit_test.cu
    ${CUOPT_TEST_DIR}/mip/integer_with_real_bounds.cu
    ${CUOPT_TEST_DIR}/mip/empty_fixed_problems_test.cu
    ${CUOPT_TEST_DIR}/mip/presolve_test.cu
    ${CUOPT_TEST_DIR}/mip/block_bve_test.cu
    ${CUOPT_TEST_DIR}/mip/bhw_coeff_reduce_test.cpp
    ${CUOPT_TEST_DIR}/mip/gf2_presolve_test.cpp
    ${CUOPT_TEST_DIR}/mip/indicator_strengthening_test.cpp
    ${CUOPT_TEST_DIR}/mip/probing_implied_bound_test.cpp
    ${CUOPT_TEST_DIR}/mip/arc_flow_test.cu
    ${CUOPT_TEST_DIR}/mip/single_lock_dual_aggregation_test.cpp
    ${CUOPT_TEST_DIR}/mip/termination_test.cu
    ${CUOPT_TEST_DIR}/mip/final_point_check_test.cu
    ${CUOPT_TEST_DIR}/mip/small_implied_bound_test.cu
    ${CUOPT_TEST_DIR}/mip/determinism_test.cu
    ${CUOPT_TEST_DIR}/mip/root_crossover_test.cu
    # qp
    ${CUOPT_TEST_DIR}/qp/unit_tests/mps_ranged_rows_test.cu
    # socp
    ${CUOPT_TEST_DIR}/socp/barrier_kernels_test.cu
    ${CUOPT_TEST_DIR}/socp/second_order_cone_kernels.cu
    ${CUOPT_TEST_DIR}/socp/sparse_augmented_kkt_test.cu
    ${CUOPT_TEST_DIR}/socp/solve_barrier_socp.cu
    ${CUOPT_TEST_DIR}/socp/general_quadratic_test.cu
    ${CUOPT_TEST_DIR}/socp/scaling_test.cu
    LABELS numopt
    STATIC_LIB)

# Host-only (CPU, no GPU / RMM pool in main) tests of the pluggable simplex
# LU and crossover backends, against a small mock highs_xover_* library.
add_library(cuopt_mock_highs_xover SHARED
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/mock_highs_xover.cpp)
target_include_directories(cuopt_mock_highs_xover PRIVATE "${CUOPT_TEST_DIR}/../src")
set_target_properties(cuopt_mock_highs_xover PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

ConfigureTest(NUMOPT_HOST_TEST
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/pluggable_backends.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/infeasibility_certificate.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/barrier_stopping.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/barrier_adat_shift.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/phase2_duals.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/tic_clock.cpp
    ${CUOPT_TEST_DIR}/dual_simplex/unit_tests/dualize_objective.cpp
    ${CUOPT_TEST_DIR}/linear_programming/unit_tests/roundoff_coefficients_test.cpp
    ${CUOPT_TEST_DIR}/linear_programming/unit_tests/presolve_claim_test.cpp
    ${CUOPT_TEST_DIR}/mip/probing_implied_bound_test.cpp
    ${CUOPT_TEST_DIR}/mip/strong_branching_test.cpp
    ${CUOPT_TEST_DIR}/mip/background_build_test.cpp
    ${CUOPT_TEST_DIR}/mip/cpufj_host_lp_test.cpp
    LABELS numopt
    STATIC_LIB)
# The real_highs.* tests run the crossover backend on a real libhighs; without one they are skipped
set(CUOPT_TEST_HIGHS_LIBRARY "${CUOPT_HIGHS_LIBRARY}" CACHE STRING "libhighs of the real_highs.* tests of NUMOPT_HOST_TEST; default CUOPT_HIGHS_LIBRARY")
target_compile_definitions(NUMOPT_HOST_TEST PRIVATE
    CUOPT_TEST_HIGHS_LIBRARY="${CUOPT_TEST_HIGHS_LIBRARY}"
    CUOPT_MOCK_HIGHS_XOVER_PATH="$<BUILD_INTERFACE:$<TARGET_FILE:cuopt_mock_highs_xover>>")
add_dependencies(NUMOPT_HOST_TEST cuopt_mock_highs_xover)
