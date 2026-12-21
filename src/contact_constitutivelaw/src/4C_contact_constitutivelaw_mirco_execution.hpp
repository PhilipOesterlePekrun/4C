// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#ifndef FOUR_C_CONTACT_CONSTITUTIVELAW_MIRCO_EXECUTION_HPP
#define FOUR_C_CONTACT_CONSTITUTIVELAW_MIRCO_EXECUTION_HPP

#include "4C_config.hpp"

#include <mpi.h>

#include <functional>

FOUR_C_NAMESPACE_OPEN

namespace CONTACT::MircoExecution
{
  /// One per process, collective on MPI_COMM_WORLD, inside the lifetime of Kokkos.
  /// A normal launch without FOUR_C_MIRCO_BACKEND leaves the node loop unchanged.
  class Scope
  {
   public:
    Scope();
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
  };

  /// All ranks, including those with no owned nodes, enter in the same order.
  /// Work must be local and must not require progress from another rank.
  void run(MPI_Comm interface_comm, const std::function<void()>& work);

  /// True for runs started with the benchmark launcher, including the Serial reference.
  bool enabled();
}  // namespace CONTACT::MircoExecution

FOUR_C_NAMESPACE_CLOSE

#endif
