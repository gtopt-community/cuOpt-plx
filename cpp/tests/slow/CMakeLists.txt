# SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
# SPDX-License-Identifier: Apache-2.0
#
# Slow test tier (CUOPT_SLOW_TESTS=ON): long regression solves of real models whose data live as
# assets of a data-only release, fetched into a cache on first use. Label "slow"; see README.md.

find_program(CUOPT_SLOW_BASH bash REQUIRED)

# One ctest per "case" line of each manifest: slow.<manifest stem>.<case>
foreach(manifest IN ITEMS pcp_week.manifest)
  get_filename_component(stem ${manifest} NAME_WE)
  file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/${manifest} case_lines REGEX "^case ")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                                         ${CMAKE_CURRENT_SOURCE_DIR}/${manifest})
  foreach(line IN LISTS case_lines)
    string(REGEX REPLACE "^case +([^ ]+) .*" "\\1" case_name "${line}")
    set(test_name slow.${stem}.${case_name})
    add_test(NAME ${test_name}
             COMMAND ${CUOPT_SLOW_BASH} ${CMAKE_CURRENT_SOURCE_DIR}/run_mps_case.sh
                     $<TARGET_FILE:cuopt_cli> ${CMAKE_CURRENT_SOURCE_DIR}/${manifest} ${case_name})
    # one GPU solve at a time; 77 = data not available; TIMEOUT only guards against a hang (2 h),
    # the solve itself has no time limit
    set_tests_properties(${test_name} PROPERTIES LABELS slow SKIP_RETURN_CODE 77 TIMEOUT 7200
                                                 RESOURCE_LOCK cuopt_gpu)
  endforeach()
endforeach()
