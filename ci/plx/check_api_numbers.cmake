# SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
# SPDX-License-Identifier: Apache-2.0
# cmake -P ci/plx/check_api_numbers.cmake: the check of the configuration, alone
cmake_minimum_required(VERSION 3.25)
set(cpp "${CMAKE_CURRENT_LIST_DIR}/../../cpp")
include("${cpp}/cmake/check_api_numbers.cmake")
cuopt_check_api_numbers("${cpp}/include/cuopt/mathematical_optimization/constants.h")
message(STATUS "C API numbers: no duplicates")
