// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <Kokkos_Core.hpp>
#include <TpetraCore_config.h>

// Trilinos 16.2: even a Serial Tpetra Map uses HostSpace::device_type for its
// host mirror. With OpenMP enabled only in Kokkos, Tpetra ETI omits this table.
#if defined(KOKKOS_ENABLE_OPENMP) && defined(HAVE_TPETRA_EXPLICIT_INSTANTIATION) && \
    defined(HAVE_TPETRA_INST_INT_INT) && !defined(HAVE_TPETRA_INST_OPENMP)
#include <Tpetra_Details_FixedHashTable_decl.hpp>
#include <Tpetra_Details_FixedHashTable_def.hpp>

template class Tpetra::Details::FixedHashTable<int, int, Kokkos::HostSpace::device_type>;
#endif
