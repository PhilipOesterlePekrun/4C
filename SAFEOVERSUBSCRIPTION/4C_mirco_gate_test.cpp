// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

// Standalone MPI test of the production gate. Run on a single shared-memory node.
#include "4C_contact_constitutivelaw_mirco_execution.hpp"

#include <dlfcn.h>
#include <Kokkos_Core.hpp>
#include <sched.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string_view>
#include <thread>
#include <vector>

#ifdef KOKKOS_ENABLE_OPENMP
#include <omp.h>
#endif

extern "C" void dgemm_(const char*, const char*, const int*, const int*, const int*, const double*,
    const double*, const int*, const double*, const int*, const double*, double*, const int*);

namespace
{
  void check(bool valid, const char* message)
  {
    if (valid) return;
    std::fprintf(stderr, "FAIL: %s\n", message);
    MPI_Abort(MPI_COMM_WORLD, 2);
    std::abort();
  }

  double cpu_time()
  {
    timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return t.tv_sec + 1.e-9 * t.tv_nsec;
  }

  void compute()
  {
    int result = 0;
    Kokkos::parallel_reduce("sum", 1024, KOKKOS_LAMBDA(int i, int& value) { value += i; }, result);
    check(result == 523776, "Kokkos reduction");

    const int n = 192;
    const double one = 1, zero = 0;
    std::vector<double> a(n * n, 2), b(n * n, 3), c(n * n);
    dgemm_("N", "N", &n, &n, &n, &one, a.data(), &n, b.data(), &n, &zero, c.data(), &n);
    for (double value : c) check(value == 6 * n, "BLAS product");
  }

  void test(int rounds)
  {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const char* name = std::getenv("FOUR_C_MIRCO_BACKEND");
    check(name && FourC::CONTACT::MircoExecution::enabled(), "run through run.sh");
    const std::string_view backend(name);
    const bool ordered = backend != "serial" && backend != "serial_mkl";

    // Independent, process-shared counters for arrival, exclusivity and completion.
    static_assert(std::atomic_ref<int>::is_always_lock_free);
    MPI_Win window;
    void* memory = nullptr;
    MPI_Aint bytes = 3 * sizeof(int);
    MPI_Win_allocate_shared(
        rank == 0 ? bytes : 0, 1, MPI_INFO_NULL, MPI_COMM_WORLD, &memory, &window);
    int unit;
    MPI_Win_shared_query(window, 0, &bytes, &unit, &memory);
    auto* counters = static_cast<int*>(memory);
    std::atomic_ref<int> arrived(counters[0]), busy(counters[1]), completed(counters[2]);
    if (rank == 0) arrived = busy = completed = 0;
    MPI_Barrier(MPI_COMM_WORLD);

    const int macro_cpu = sched_getcpu();
#ifdef KOKKOS_ENABLE_OPENMP
    const int threads = omp_get_num_places();
    auto count = reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT,
        std::string_view(name) == "mkl" ? "MKL_Get_Max_Threads" : "openblas_get_num_threads"));
    int cpu;
    omp_get_place_proc_ids(rank, &cpu);
    check(cpu == macro_cpu && count != nullptr, "rank CPU and BLAS runtime");
    omp_get_place_proc_ids(0, &cpu);
#endif
    double parked_cpu = 0;
    int calls = 0;
    for (int step = 0; step < rounds; ++step)
    {
      if (step % 17 == rank) std::this_thread::sleep_for(std::chrono::microseconds(80));
      ++arrived;
      const double start = cpu_time();
      double owner = 0;
      FourC::CONTACT::MircoExecution::run(MPI_COMM_WORLD,
          [&]()
          {
            const double begin = cpu_time();
            ++calls;
            if (ordered)
            {
              check(arrived == (step + 1) * size, "early entry");
              check(busy++ == 0 && completed == step * size + rank, "owner order");
            }
#ifdef KOKKOS_ENABLE_OPENMP
            check(sched_getcpu() == cpu && omp_get_max_threads() == threads && count() == threads,
                "team CPU and thread counts");
#endif
            // Include ranks without work, alternating with real Kokkos and BLAS calls.
            if (step % 31 == 0 && (step / 31 + rank) % 3 != 1) compute();
            if (step < 4) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (ordered)
            {
              ++completed;
              --busy;
            }
            owner = cpu_time() - begin;
          });
      parked_cpu += cpu_time() - start - owner;
      if (ordered) check(completed == (step + 1) * size, "early return");
      check(sched_getcpu() == macro_cpu, "restore rank CPU");
#ifdef KOKKOS_ENABLE_OPENMP
      check(omp_get_max_threads() == 1 && count() == 1, "restore macro counts");
#endif
    }
    check(calls == rounds, "callback count");
    if (backend == "serial_mkl")
    {
      auto max_threads = reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "MKL_Get_Max_Threads"));
      check(max_threads && max_threads() == 1, "serial MKL after BLAS work");
    }
    double total;
    MPI_Reduce(&parked_cpu, &total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
      std::printf("PASS backend=%s ranks=%d callbacks=%d outside_callback_cpu_s=%.6f\n", name, size,
          size * rounds, total);
    MPI_Win_free(&window);
  }
}  // namespace

int main(int argc, char** argv)
{
  int provided;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  {
    Kokkos::ScopeGuard kokkos;
    FourC::CONTACT::MircoExecution::Scope execution;
    test(argc > 1 ? std::atoi(argv[1]) : 1000);
  }
  MPI_Finalize();
}
