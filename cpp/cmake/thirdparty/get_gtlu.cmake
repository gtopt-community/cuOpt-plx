# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

# gtlu (gtopt-lu, MIT OR Apache-2.0; used here under Apache-2.0): the basis
# factorisation behind the simplex setting simplex_factor_backend = 1
# (CUOPT_SIMPLEX_FACTOR_BACKEND=gtlu) when CUOPT_GTLU_FACTOR=ON.
#
# gtlu is C++26 while cuOpt keeps C++20: gtlu's sources and the adapter
# src/dual_simplex/gtlu_basis_factor.cpp, the only file that includes gtlu,
# form the object library cuopt_gtlu, compiled with C++26 and hidden
# visibility, and linked into cuopt_mathopt and cuopt_static.  No gtlu type
# appears in a cuOpt header (gtlu_basis_factor.hpp is a PIMPL), so nothing
# else changes standard and libcuopt gains no link dependency.
#
#   GTLU_SOURCE_DIR  a gtopt-lu source tree (a checkout), or
#   GTLU_GIT_TAG     a tag / commit of GTLU_GIT_REPOSITORY to fetch

set(GTLU_SOURCE_DIR "" CACHE PATH
  "gtopt-lu source tree for CUOPT_GTLU_FACTOR (empty: fetch GTLU_GIT_TAG)")
set(GTLU_GIT_REPOSITORY "https://github.com/gtopt-community/gtopt-lu.git"
  CACHE STRING "gtopt-lu repository fetched when GTLU_SOURCE_DIR is empty")
# the public BasisLu line: SolveHint density streams, refused solves reported
# (last_solve_ok), pivots judged against their own row and column
# v0.4.0, by commit: a tag can move
set(GTLU_GIT_TAG "fb7e9ba1a6b67b76cd49b128f973e667fc54143b"
  CACHE STRING "gtopt-lu tag or commit to fetch")

if(NOT GTLU_SOURCE_DIR)
  include(FetchContent)
  # SOURCE_SUBDIR that does not exist: populate only, do not add gtlu's
  # own CMake project (its targets, tests and install rules)
  FetchContent_Declare(gtlu
    GIT_REPOSITORY ${GTLU_GIT_REPOSITORY}
    GIT_TAG ${GTLU_GIT_TAG}
    SOURCE_SUBDIR cuopt-no-cmake)
  FetchContent_MakeAvailable(gtlu)
  set(GTLU_SOURCE_DIR_USED ${gtlu_SOURCE_DIR})
else()
  set(GTLU_SOURCE_DIR_USED ${GTLU_SOURCE_DIR})
endif()

if(NOT EXISTS "${GTLU_SOURCE_DIR_USED}/include/gtlu/basis_lu.hpp")
  message(FATAL_ERROR
    "CUOPT_GTLU_FACTOR: ${GTLU_SOURCE_DIR_USED} has no include/gtlu/basis_lu.hpp (gtlu::BasisLu)")
endif()

file(GLOB_RECURSE GTLU_LIBRARY_SOURCES CONFIGURE_DEPENDS "${GTLU_SOURCE_DIR_USED}/src/*.cpp")
add_library(cuopt_gtlu OBJECT
  ${GTLU_LIBRARY_SOURCES}
  ${CMAKE_CURRENT_SOURCE_DIR}/src/dual_simplex/gtlu_basis_factor.cpp)
set_target_properties(cuopt_gtlu PROPERTIES
  CXX_STANDARD 26
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  CXX_SCAN_FOR_MODULES OFF
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(cuopt_gtlu PRIVATE
  "${GTLU_SOURCE_DIR_USED}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_definitions(cuopt_gtlu PRIVATE GTLU_VERSION="cuopt-embedded")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  target_compile_options(cuopt_gtlu PRIVATE -march=x86-64-v3)
endif()
message(STATUS "cuOpt simplex: gtlu basis factorisation from ${GTLU_SOURCE_DIR_USED}")
