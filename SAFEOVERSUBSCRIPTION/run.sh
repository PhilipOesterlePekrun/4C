#!/usr/bin/env bash

# This file is part of 4C multiphysics licensed under the
# GNU Lesser General Public License v3.0 or later.
#
# See the LICENSE.md file in the top-level for license information.
#
# SPDX-License-Identifier: LGPL-3.0-or-later

set -euo pipefail

usage() {
  cat <<'HELP'
run.sh --backend serial|serial_mkl|openblas|mkl|cuda --cpus ID,ID,... [options] -- INPUT OUTPUT [4C args]
  --ranks N       Defaults to one MPI rank per CPU. Use 1 for the threaded reference.
  --binary FILE   Override the corresponding Razerw 4C_0 executable.
  --blas FILE     Override the corresponding LP64 runtime shared library.
  --passive       Zero spin instead of the default 30000 GNU spin iterations.
  --dry-run       Print the launch settings without creating files or running MPI.
Single node, Linux and Open MPI. Select one logical CPU per physical core.
HELP
}
die() { echo "$*" >&2; exit 2; }
backend= cpus= ranks= binary= blas= dry=0 spin=30000
while (($#)); do
  case $1 in
    --backend|--cpus|--ranks|--binary|--blas)
      (( $# >= 2 )) || die "Missing value for $1"
      printf -v "${1#--}" '%s' "$2"
      shift 2 ;;
    --passive) spin=0; shift ;;
    --dry-run) dry=1; shift ;;
    --help|-h) usage; exit 0 ;;
    --) shift; break ;;
    *) die "Unknown option $1. Use -- before the 4C arguments." ;;
  esac
done
(($#)) || { usage >&2; exit 2; }

base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
tpl=$HOME/rd/tpl
ob=$tpl/OpenBLAS_base
default_blas=$ob/install_Serial/lib/libopenblas.so.0
threads=1
case $backend in
  serial) build=builds_tkSerial_/openblasSerial_6.3 ;;
  cuda) build=builds_tkCuda_NO_TPETRA_INST_6.3 ;;
  openblas)
    build=builds_tkOpenMP_/openblasThreadOpenMP_NO_TPETRA_INST_6.3
    default_blas=$ob/install_OpenMP_Thread/lib/libopenblas.so.0 ;;
  serial_mkl|mkl)
    if [[ $backend == serial_mkl ]]; then
      build=builds_tkSerial_/mklRT_6.3
    else
      build=builds_tkOpenMP_/mklRT_NO_TPETRA_INST_6.3
    fi
    default_blas=$tpl/oneapi_base/install/mkl/2026.1/lib/libmkl_rt.so ;;
  *) die "Specify --backend serial, serial_mkl, openblas, mkl or cuda." ;;
esac
# Prefer this profile's Trilinos over inherited paths from another build.
trilinos=$HOME/rd/Trilinos_Base/Upstream_E_int_${build#builds_t}/install/lib
if [[ -z $binary ]]; then
  binary=$base/$build/4C
  export LD_LIBRARY_PATH="$trilinos${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
blas=${blas:-$default_blas}
[[ $cpus =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] || die "Specify --cpus as comma-separated CPU IDs."
IFS=, read -ra ids <<< "$cpus"
ranks=${ranks:-${#ids[@]}}
[[ $ranks =~ ^[1-9][0-9]*$ ]] && (( ranks <= ${#ids[@]} )) || die "Invalid MPI rank count."
python3 - "$cpus" <<'PY'
import os
import sys
ids = list(map(int, sys.argv[1].split(",")))
if len(ids) != len(set(ids)) or not set(ids) <= os.sched_getaffinity(0) or max(ids) >= 1024:
    sys.exit("CPUs must be distinct, allowed by this allocation and below 1024.")
PY

# Let libgomp see the entire allocation at process startup. CUDA and Serial
# instead enter 4C pinned to the rank's CPU and keep that binding throughout.
while IFS= read -r name; do
  case $name in
    OMP_*|GOMP_*|KMP_*|KOKKOS_*|MKL_*|OPENBLAS_*|FOUR_C_MIRCO_*|OMPI_MPI_THREAD_LEVEL)
      unset "$name" ;;
  esac
done < <(compgen -e)
[[ -z ${LD_PRELOAD:-} ]] || die "Clear LD_PRELOAD before selecting a BLAS backend."
export FOUR_C_MIRCO_BACKEND=$backend
if [[ $backend == openblas || $backend == mkl ]]; then
  threads=${#ids[@]}
  export OMP_PLACES="{${cpus//,/\},\{}}" OMP_PROC_BIND=close
  if ((spin)); then export OMP_WAIT_POLICY=ACTIVE; else export OMP_WAIT_POLICY=PASSIVE; fi
  export GOMP_SPINCOUNT=$spin
else
  export OMP_PROC_BIND=false OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
fi
export OMP_NUM_THREADS=$threads OMP_THREAD_LIMIT=$threads OMP_DYNAMIC=FALSE
export KOKKOS_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads OPENBLAS_DEFAULT_NUM_THREADS=$threads
if [[ $backend == mkl || $backend == serial_mkl ]]; then
  export MKL_INTERFACE_LAYER=LP64 MKL_DYNAMIC=FALSE MKL_NUM_THREADS=$threads
  if [[ $backend == serial_mkl ]]; then
    export MKL_THREADING_LAYER=SEQUENTIAL MKL_DOMAIN_NUM_THREADS=MKL_DOMAIN_ALL=1
  else
    export MKL_THREADING_LAYER=GNU
  fi
elif [[ $backend == cuda ]]; then
  export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0} KOKKOS_DEVICE_ID=0
  [[ -n $CUDA_VISIBLE_DEVICES && $CUDA_VISIBLE_DEVICES != *,* ]] || die "Select exactly one visible GPU."
fi
printf 'MIRCO_LAUNCH backend=%s ranks=%s cpus=%s threads=%s places=%s spin=%s gpu=%s\n' \
  "$backend" "$ranks" "$cpus" "$threads" "${OMP_PLACES:-none}" "${GOMP_SPINCOUNT:-0}" "${CUDA_VISIBLE_DEVICES:-none}" >&2
printf 'binary=%q blas=%q\n' "$binary" "$blas" >&2
if ((dry)); then
  printf '4C arguments'
  printf ' %q' "$@"
  printf '\n'
  exit 0
fi
[[ -f $binary && -x $binary ]] || die "Missing executable $binary"
[[ -f $blas && -r $blas ]] || die "Missing shared library $blas"
blas=$(realpath -e "$blas")
binary=$(realpath -e "$binary")

# Indirect SuiteSparse dependencies must use the same BLAS as Trilinos.
scratch=${FOUR_C_RUNTIME_DIR:-$PWD/.codex-tmp}
mkdir -p "$scratch"
runtime=$(mktemp -d "$(realpath "$scratch")/mirco.XXXXXXXX")
trap 'rm -rf -- "$runtime"' EXIT
for lib in libblas.so.3 liblapack.so.3 libopenblas.so.0; do
  ln -s "$blas" "$runtime/$lib"
done
export LD_LIBRARY_PATH="$runtime:$(dirname "$blas"):$tpl/ParMETIS_base/install/lib:$tpl/METIS_base/install/lib:$tpl/superlu_dist_base/install/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ $backend == cuda ]]; then export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64:/usr/lib/wsl/lib:$LD_LIBRARY_PATH; fi
export TMPDIR="$runtime"
libraries=$(ldd "$binary")
if [[ $backend == cuda ]] && grep -E 'libcudart[.]so[.]([0-9]|1[0-2])([. ]|$)' <<< "$libraries" >&2; then
  die "Incompatible CUDA runtime. Use CUDA 13.4 throughout this stack."
fi
if grep -E 'not found|lib(iomp|omp)\.so|libiomp5|libmkl_intel_thread' <<< "$libraries" >&2; then
  die "Unresolved dependency or incompatible OpenMP runtime."
fi
while read -r lib arrow path rest; do
  case $lib in
    libopenblas.so*|libblas.so*|liblapack.so*|libmkl_rt.so*)
      [[ $path -ef $blas ]] || die "Unexpected BLAS provider $path" ;;
  esac
done <<< "$libraries"

launch=(taskset -c "$cpus" mpirun -np "$ranks" --bind-to none --map-by slot)
if [[ $backend == serial || $backend == serial_mkl || $backend == cuda ]]; then
  launch+=(bash -c 'IFS=, read -ra cpus <<< "$1"; shift; exec taskset -c "${cpus[OMPI_COMM_WORLD_LOCAL_RANK]}" "$@"' rank "$cpus")
fi
"${launch[@]}" "$binary" "$@"
