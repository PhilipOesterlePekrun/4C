#!/usr/bin/env bash

# This file is part of 4C multiphysics licensed under the
# GNU Lesser General Public License v3.0 or later.
#
# See the LICENSE.md file in the top-level for license information.
#
# SPDX-License-Identifier: LGPL-3.0-or-later

set -euo pipefail

if [[ ${1:-} != --cpus || ${2:-} != *,* ]]; then
  echo "Usage: $0 --cpus 0,2,4,6 [serial openblas serial_mkl mkl cuda]" >&2
  exit 2
fi
cpus=$2
shift 2
if (( $# == 0 )); then set -- openblas mkl cuda; fi
# Include each requested backend's reference once, even for an MKL-only run.
backends=()
declare -A selected=()
add_backend() {
  if [[ ! ${selected[$1]+yes} ]]; then
    backends+=("$1")
    selected[$1]=1
  fi
}
for backend in "$@"; do
  case $backend in
    serial|openblas|cuda) add_backend serial ;;
    serial_mkl|mkl) add_backend serial_mkl ;;
    *) echo "Unknown backend $backend" >&2; exit 2 ;;
  esac
  add_backend "$backend"
done

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mkdir -p .codex-tmp
out=$(mktemp -d "$PWD/.codex-tmp/check-4c.XXXXXXXX")
echo "Validation output in $out"
cp "$here"/../tests/input_files/rough_contact_solver.xml "$out/"
cd "$out"

# Both fixtures check four displacements against their own tolerances.
# Require successful result checks and exactly one global solve count.
check_run() {
  local backend=$1 prefix="$fixture-$1-$ranks"
  echo "Checking $prefix"
  timeout --kill-after=20s "${CHECK_4C_TIMEOUT:-10m}" "$here/run.sh" \
    --backend "$backend" --cpus "$cpus" --ranks "$ranks" -- "$input" "$prefix" \
    >"$prefix.log" 2>&1 || { tail -n 25 "$prefix.log" >&2; exit 1; }
  calls=$(awk -v backend="$backend" -v ranks="$ranks" '
    /OK \(4\)/ { passed = 1 }
    /tests stay unevaluated/ { failed = 1 }
    $1 == "MIRCO_SUMMARY" {
      summaries++
      if ($2 == "backend=" backend && $3 == "ranks=" ranks && $4 ~ /^calls=[0-9]+$/)
        calls = substr($4, 7)
    }
    END {
      if (!passed || failed || summaries != 1 || calls + 0 < 1 || calls % 2) exit 1
      print calls
    }' "$prefix.log") || { echo "Invalid results or summary in $prefix.log" >&2; exit 1; }
}

for fixture in patchtest varying_roughness; do
  input="$here/../tests/input_files/roughcontact2d_mirco_$fixture.4C.yaml"
  reference=
  for ranks in 1 2; do
    for backend in "${backends[@]}"; do
      check_run "$backend"
      if [[ -z $reference ]]; then
        reference=$calls
      elif [[ $calls != "$reference" ]]; then
        echo "$backend with $ranks rank(s) made $calls MIRCO calls, expected $reference" >&2
        exit 1
      fi
    done
    echo "$fixture passed with $ranks rank(s) and $reference MIRCO calls"
  done
done
