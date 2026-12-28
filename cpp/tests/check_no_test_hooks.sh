#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
# SPDX-License-Identifier: Apache-2.0
#
# check_no_test_hooks.sh <library>: the library reads no CUOPT_TEST_* environment variable and
# exports none of the internal test hooks, so nothing outside can inject a failure into a solve.
set -euo pipefail
lib=$1
rc=0
if grep -aoE 'CUOPT_TEST_[A-Z_]+' "$lib" | sort -u | grep .; then
  echo "$lib: names a CUOPT_TEST_* environment variable" >&2
  rc=1
fi
symbols=$(nm -DC --defined-only "$lib")
if grep -E '_for_tests|_test_hooks' <<< "$symbols"; then
  echo "$lib: exports a test hook" >&2
  rc=1
fi
exit $rc
