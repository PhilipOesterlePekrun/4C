#!/usr/bin/env bash

# This file is part of 4C multiphysics licensed under the
# GNU Lesser General Public License v3.0 or later.
#
# See the LICENSE.md file in the top-level for license information.
#
# SPDX-License-Identifier: LGPL-3.0-or-later

# Compile the production gate and a small driver against installed Kokkos.
set -euo pipefail
if (($# != 2)); then echo "Usage: $0 openblas|mkl|cuda|serial|serial_mkl CPU,CPU,..." >&2; exit 2; fi
backend=$1
cpus=$2
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
src=$(dirname "$here")
tpl=$HOME/rd/tpl
ob=$tpl/OpenBLAS_base
blas=$ob/install_Serial/lib/libopenblas.so.0
flags=(-std=c++20 -O2 -DOMPI_SKIP_MPICXX)
link=(-ldl)
unset OMPI_CXX
case $backend in
  openblas)
    suffix=kOpenMP_/openblasThreadOpenMP_NO_TPETRA_INST
    blas=$ob/install_OpenMP_Thread/lib/libopenblas.so.0
    flags+=(-fopenmp)
    link+=(-fopenmp) ;;
  serial_mkl)
    suffix=kSerial_/mklRT
    blas=$tpl/oneapi_base/install/mkl/2026.1/lib/libmkl_rt.so ;;
  mkl)
    suffix=kOpenMP_/mklRT_NO_TPETRA_INST
    blas=$tpl/oneapi_base/install/mkl/2026.1/lib/libmkl_rt.so
    flags+=(-fopenmp)
    link+=(-fopenmp) ;;
  cuda)
    suffix=kCuda_NO_TPETRA_INST
    export OMPI_CXX=$src/utilities/clangcuda++ CLANGCUDA_CUDA_PATH=/usr/local/cuda-13.4
    export CLANGCUDA_CLANG_PATH=/usr/bin/clang++ CLANGCUDA_ARCH=sm_89
    export PATH=$CLANGCUDA_CUDA_PATH/bin:$PATH
    flags+=(-DCLANGCUDA_MODE_DEVICE)
    link+=(-L"$CLANGCUDA_CUDA_PATH/lib64" -lcudart) ;;
  serial) suffix=kSerial_/openblasSerial ;;
  *) echo "Invalid backend $backend" >&2; exit 2 ;;
esac
p=${TRILINOS_PREFIX:-$HOME/rd/Trilinos_Base/Upstream_E_int_${suffix}_6.3/install}
config=${FOUR_C_CONFIG_DIR:-$HOME/rd/4C_Base/builds_t${suffix}_6.3/src/config/config}
[[ -f $config/4C_config.hpp && -f $p/lib/libkokkoscore.so ]] ||
  { echo "Configure 4C after installing Trilinos first" >&2; exit 1; }
scratch=${FOUR_C_RUNTIME_DIR:-$PWD/.codex-tmp}
mkdir -p "$scratch"
work=$(mktemp -d "$(realpath "$scratch")/gate.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work" FOUR_C_RUNTIME_DIR="$work"
contact=$src/src/contact_constitutivelaw/src
flags+=(-I"$contact" -I"$config" -isystem "$p/include/kokkos" -isystem "$p/include")
mpicxx "${flags[@]}" -c "$contact/4C_contact_constitutivelaw_mirco_execution.cpp" -o "$work/gate.o"
mpicxx "${flags[@]}" -c "$here/4C_mirco_gate_test.cpp" -o "$work/test.o"
mpicxx "$work/gate.o" "$work/test.o" -L"$p/lib" -Wl,-rpath,"$p/lib" -lkokkoscore "$blas" "${link[@]}" -o "$work/test"
export LD_LIBRARY_PATH="$p/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmd=("$here/run.sh" --backend "$backend" --binary "$work/test" --cpus "$cpus")
timeout -k 5s 120s "${cmd[@]}" --ranks 1 -- 100
timeout -k 5s 120s "${cmd[@]}" -- 1000
if [[ $backend == openblas || $backend == mkl ]]; then
  timeout -k 5s 120s "${cmd[@]}" --passive -- 1000
fi
