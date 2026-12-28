# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

# Stops the configuration when two attributes, or two termination statuses, of the C API have the
# same number. This fork adds numbers of its own, and a merge can bring in others with the same
# value. The header is read as text, so that a number nobody listed anywhere is seen too.
function(cuopt_check_api_numbers header)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${header}")
  foreach(group "CUOPT_[A-Z_]*ATTR_" "CUOPT_TERMINATION_STATUS_")
    file(STRINGS "${header}" defines REGEX "^#define[ \t]+${group}[A-Z0-9_]+[ \t]+[0-9]+")
    if(NOT defines)
      message(FATAL_ERROR "${header}: no number found for ${group}*")
    endif()
    set(numbers "")
    foreach(define IN LISTS defines)
      string(REGEX MATCH "^#define[ \t]+([A-Z0-9_]+)[ \t]+([0-9]+)" _ "${define}")
      set(name "${CMAKE_MATCH_1}")
      set(number "${CMAKE_MATCH_2}")
      if(number IN_LIST numbers)
        message(FATAL_ERROR "${header}: ${name} and ${name_of_${number}} have the number ${number}")
      endif()
      list(APPEND numbers "${number}")
      set(name_of_${number} "${name}")
    endforeach()
  endforeach()
endfunction()
