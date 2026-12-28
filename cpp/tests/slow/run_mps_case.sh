#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
# SPDX-License-Identifier: Apache-2.0
#
# One case of the slow test tier: fetch a compressed MPS from a public data release into the cache,
# check its pinned sha256s, solve it with cuopt_cli and compare the outcome with the expectation
# of the manifest. Exit 0 pass, 1 fail, 77 skip (no data).
#
# usage: run_mps_case.sh <cuopt_cli> <manifest> <case>
#
# manifest lines (# starts a comment):
#   source <base URL of the release assets> <cache subdirectory>
#   options <cuopt_cli options used for every case>
#   case <name> <file> <file sha256> <mps sha256> <expect> <reference objective|-> <relative tolerance|->
# The wall time is logged as information only, never a pass condition (no time limit on the solve;
# the ctest TIMEOUT of the CMakeLists is only a hang guard).
# The file is the MPS compressed with zstd (.zst, also --long=31) or xz (.xz); <mps sha256> pins the
# decompressed MPS.
# expect: optimal (Optimal only), solution (Optimal or Suboptimal), no_solution (never Optimal or
# Suboptimal: proven infeasible, stopped or numerical error all pass).
#
# environment: CUOPT_TESTDATA_CACHE (default ~/.cache/cuopt-testdata), CUOPT_TESTDATA_URL
# (overrides the manifest's base URL, e.g. a local mirror: file:///path), CUOPT_SLOW_LOG_DIR (default: current directory),
# CUOPT_SLOW_EXTRA_ARGS (appended to the manifest options).
set -u
cli=$1; manifest=$2; name=$3
skip() { echo "SKIP: $*"; exit 77; }
fail() { echo "FAIL: $*"; exit 1; }

read -r _ url tag < <(grep -E '^source ' "$manifest")
url=${CUOPT_TESTDATA_URL:-$url}
options=$(sed -n 's/^options //p' "$manifest")
read -r _ _ file sha mps_sha expect ref rtol < <(awk -v n="$name" '$1 == "case" && $2 == n' "$manifest")
[ -n "${file:-}" ] || fail "case $name is not in $manifest"

cache=${CUOPT_TESTDATA_CACHE:-$HOME/.cache/cuopt-testdata}/$tag
mkdir -p "$cache"
data=$cache/$file
sha_ok() { [ -s "$data" ] && [ "$(sha256sum "$data" | cut -d' ' -f1)" = "$sha" ]; }
fetch() {
  command -v curl > /dev/null || return 1
  curl -fsSL --retry 3 -o "$data.part" "$url/$file" && mv "$data.part" "$data"
}
if ! sha_ok; then
  fetch || skip "$file is not in $cache and could not be fetched from $url"
  sha_ok || fail "$file: sha256 differs from the pinned $sha"
fi
case $file in
  *.zst) decompress=(zstd -q -dc --long=31 --memory=2048MB) ;;
  *.xz) decompress=(xz -dc) ;;
  *) fail "unknown compression of $file" ;;
esac
command -v "${decompress[0]}" > /dev/null || skip "${decompress[0]} is needed to decompress $file"

work=$(mktemp -d "${TMPDIR:-/tmp}/cuopt-slow-XXXXXX")
trap 'rm -rf "$work"' EXIT
"${decompress[@]}" "$data" > "$work/$name.mps" || fail "cannot decompress $data"
[ "$(sha256sum "$work/$name.mps" | cut -d' ' -f1)" = "$mps_sha" ] || fail "decompressed MPS: sha256 differs from the pinned $mps_sha"

log=${CUOPT_SLOW_LOG_DIR:-$PWD}/slow_$name.log
t0=$(date +%s.%N)
# shellcheck disable=SC2086
"$cli" "$work/$name.mps" $options ${CUOPT_SLOW_EXTRA_ARGS:-} > "$log" 2>&1
rc=$?
wall=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')

if grep -q '^Optimal solution found' "$log"; then status=optimal
elif grep -q '^Suboptimal solution found' "$log"; then status=suboptimal
elif grep -qE 'Primal infeasible: verified|Solve status Primal Infeasible' "$log"; then status=infeasible
elif grep -q 'Infeasibility likely' "$log"; then status=stopped
elif grep -qi 'numerical error' "$log"; then status=numerical
elif grep -qi 'time limit' "$log"; then status=time_limit
else status=other; fi
objective=$(grep -m1 -E '^Objective [+-]' "$log" | awk '{print $2}')
echo "case $name: status $status, objective ${objective:--}, wall ${wall} s, cuopt_cli rc $rc, log $log"

case $expect in
  optimal) [ $status = optimal ] || fail "expected Optimal, got $status" ;;
  solution) [ $status = optimal ] || [ $status = suboptimal ] || fail "expected Optimal or Suboptimal, got $status" ;;
  no_solution)
    { [ $status = optimal ] || [ $status = suboptimal ]; } && fail "expected no solution (infeasible LP), got $status"
    [ $status = other ] && fail "no solver status in the log (rc $rc)" ;;
  *) fail "unknown expectation $expect" ;;
esac
if [ "$ref" != - ]; then
  [ -n "$objective" ] || fail "no objective in the log"
  awk -v o="$objective" -v r="$ref" -v t="$rtol" 'BEGIN { d = (o - r) / (r < 0 ? -r : r); if (d < 0) d = -d;
    printf "objective %s vs reference %s: relative difference %.2e (tolerance %s)\n", o, r, d, t; exit !(d <= t) }' ||
    fail "objective off the reference"
fi
echo PASS
