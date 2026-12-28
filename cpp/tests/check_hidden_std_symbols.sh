#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
# SPDX-License-Identifier: Apache-2.0
#
# Fails when a shared library exports std:: template instantiations or the symbols of the
# embedded TBB / KaMinPar, WEAK included (cpp/libcuopt_exports.map makes them local). Exported,
# the dynamic linker binds the library's own calls to a host executable's copies, built with
# another libstdc++ or -std.
set -euo pipefail

library="${1}"
exports="$(
  readelf --dyn-syms --wide "${library}" \
    | awk '$7 != "UND" && $8 ~ /^_ZN?K?[RO]?St|^_ZNK?3tbb|^_ZNK?8kaminpar/ { print $8 }' \
    | sed 's/@.*//'
)"
if [[ -n "${exports}" ]]; then
  echo "${library} exports $(wc -l <<< "${exports}") std:: / tbb:: / kaminpar:: symbols, e.g.:"
  c++filt <<< "${exports}" | sed -n '1,10p'
  exit 1
fi
# The C API stays exported
defined="$(readelf --dyn-syms --wide "${library}" | awk '$7 != "UND" && $8 != "" { n++ } END { print n + 0 }')"
if [[ "${defined}" -eq 0 ]]; then
  echo "${library} exports nothing"
  exit 1
fi
echo "${library}: no std:: / tbb:: / kaminpar:: symbols exported"
