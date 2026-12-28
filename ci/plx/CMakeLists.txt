# SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
# SPDX-License-Identifier: Apache-2.0
# Compiles gtopt-lu and the adapter of the simplex to it, without CUDA (CI).
cmake_minimum_required(VERSION 3.25)
project(cuopt_plx_adapter LANGUAGES CXX)
set(cpp "${CMAKE_CURRENT_SOURCE_DIR}/../../cpp")
file(READ "${cpp}/cmake/thirdparty/get_gtlu.cmake" recipe)
# the recipe names the adapter relative to the source directory of cpp/
string(REPLACE "\${CMAKE_CURRENT_SOURCE_DIR}" "${cpp}" recipe "${recipe}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/get_gtlu.cmake" "${recipe}")
include("${CMAKE_CURRENT_BINARY_DIR}/get_gtlu.cmake")
