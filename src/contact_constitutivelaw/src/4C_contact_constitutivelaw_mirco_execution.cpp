// This file is part of 4C multiphysics licensed under the
// GNU Lesser General Public License v3.0 or later.
//
// See the LICENSE.md file in the top-level for license information.
//
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "4C_contact_constitutivelaw_mirco_execution.hpp"

#include <Kokkos_Core.hpp>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string_view>
#include <type_traits>
#include <vector>

#ifdef __linux__
#include <dlfcn.h>
#endif

#if defined(__linux__) && defined(KOKKOS_ENABLE_OPENMP)
#include <omp.h>
#include <sched.h>
#include <semaphore.h>

#include <cerrno>
#endif

FOUR_C_NAMESPACE_OPEN

namespace CONTACT::MircoExecution
{
  namespace
  {
    // An exception cannot propagate past sleeping peers or a collective destructor.
    [[noreturn]] void fail(const char* message)
    {
      int rank;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      std::fprintf(stderr, "MIRCO rank %d: %s\n", rank, message);
      MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
      std::abort();
    }

    std::string_view setting(const char* name)
    {
      const auto* value = std::getenv(name);
      return value ? value : "";
    }

    enum Backend
    {
      disabled,
      serial,
      serial_mkl,
      cuda,
      openblas,
      mkl
    };

    Backend backend()
    {
      const auto name = setting("FOUR_C_MIRCO_BACKEND");
      if (name.empty()) return disabled;
      if (name == "serial") return serial;
      if (name == "serial_mkl") return serial_mkl;
      if (name == "cuda") return cuda;
      if (name == "openblas") return openblas;
      if (name == "mkl") return mkl;
      fail("Unknown FOUR_C_MIRCO_BACKEND.");
    }

#ifdef __linux__
    template <class Function>
    Function symbol(const char* name)
    {
      auto* address = dlsym(RTLD_DEFAULT, name);
      if (!address) fail(dlerror());
      return reinterpret_cast<Function>(address);
    }
#endif

#if defined(__linux__) && defined(KOKKOS_ENABLE_OPENMP)
    void pin(int cpu)
    {
      cpu_set_t mask;
      CPU_ZERO(&mask);
      CPU_SET(cpu, &mask);
      if (sched_setaffinity(0, sizeof(mask), &mask) != 0) fail("Cannot pin the primary thread.");
    }

    bool pinned_to(int cpu)
    {
      cpu_set_t mask;
      return sched_getaffinity(0, sizeof(mask), &mask) == 0 && CPU_COUNT(&mask) == 1 &&
             CPU_ISSET(cpu, &mask);
    }

    void post(sem_t& semaphore)
    {
      if (sem_post(&semaphore) != 0) fail("sem_post failed.");
    }

    void wait_for(sem_t& semaphore)
    {
      while (sem_wait(&semaphore) != 0)
        if (errno != EINTR) fail("sem_wait failed.");
    }

    class OpenMPTeam
    {
     public:
      OpenMPTeam(Backend mode, MPI_Comm node, int rank, int size) : rank_(rank), size_(size)
      {
        const int threads = omp_get_num_places();
        if (threads < size || omp_get_max_threads() != threads ||
            Kokkos::OpenMP().concurrency() != threads || omp_get_dynamic() ||
            omp_get_proc_bind() != omp_proc_bind_close)
          fail("Use one OpenMP place per selected CPU and at most one MPI rank per place.");

        Dl_info runtime{};
        if (!dladdr(dlsym(RTLD_DEFAULT, "omp_get_max_threads"), &runtime) ||
            std::string_view(runtime.dli_fname).find("libgomp") == std::string_view::npos ||
            (setting("GOMP_SPINCOUNT") != "30000" && setting("GOMP_SPINCOUNT") != "0"))
          fail("Use run.sh with GNU OpenMP and bounded or passive waiting.");

        cpus_.resize(threads);
        for (int i = 0; i < threads; ++i)
        {
          if (omp_get_place_num_procs(i) != 1) fail("Expected singleton OpenMP places.");
          omp_get_place_proc_ids(i, &cpus_[i]);
          if (cpus_[i] < 0 || cpus_[i] >= CPU_SETSIZE) fail("Invalid CPU ID.");
          for (int j = 0; j < i; ++j)
            if (cpus_[i] == cpus_[j]) fail("Duplicate OpenMP place.");
        }
        int count = threads;
        MPI_Bcast(&count, 1, MPI_INT, 0, node);
        if (count != threads) fail("Inconsistent node team sizes.");
        auto places = cpus_;
        MPI_Bcast(places.data(), threads, MPI_INT, 0, node);
        if (places != cpus_) fail("Inconsistent CPU lists on the same node.");

        if (mode == mkl)
        {
          if (setting("MKL_THREADING_LAYER") != "GNU" || setting("MKL_INTERFACE_LAYER") != "LP64" ||
              dlsym(RTLD_DEFAULT, "openblas_get_parallel"))
            fail("Expected only oneMKL GNU LP64.");
          // Use the C entry points. The lowercase Fortran setters take pointers.
          symbol<void (*)(int)>("MKL_Set_Dynamic")(0);
          set_threads_ = symbol<void (*)(int)>("MKL_Set_Num_Threads");
          get_threads_ = symbol<int (*)()>("MKL_Get_Max_Threads");
        }
        else
        {
          if (dlsym(RTLD_DEFAULT, "MKL_Get_Max_Threads") ||
              symbol<int (*)()>("openblas_get_parallel")() != 2)
            fail("Expected only the OpenMP build of OpenBLAS.");
          set_threads_ = symbol<void (*)(int)>("openblas_set_num_threads");
          get_threads_ = symbol<int (*)()>("openblas_get_num_threads");
        }

        configure(0, threads);
        int errors = 0;
#pragma omp parallel reduction(+ : errors)
        {
          if (omp_get_num_threads() != threads || !pinned_to(cpus_[omp_get_thread_num()])) ++errors;
        }
        if (errors) fail("OpenMP workers are not bound to the requested places.");
        configure(rank_, 1);

        // A unified shared window avoids file names and stale gate files. Only
        // rank zero allocates storage. No MPI calls are needed while ranks sleep.
        if (size == 1) return;
        MPI_Aint bytes = (1 + 2 * size) * sizeof(sem_t);
        void* base = nullptr;
        MPI_Win_allocate_shared(rank == 0 ? bytes : 0, 1, MPI_INFO_NULL, node, &base, &window_);
        int* model = nullptr;
        int found;
        MPI_Win_get_attr(window_, MPI_WIN_MODEL, &model, &found);
        if (!found || *model != MPI_WIN_UNIFIED) fail("Need unified MPI shared memory.");
        int unit;
        MPI_Win_shared_query(window_, 0, &bytes, &unit, &base);
        arrival_ = static_cast<sem_t*>(base);
        turn_ = arrival_ + 1;
        done_ = turn_ + size;
        if (rank == 0)
          for (int i = 0; i < 1 + 2 * size; ++i)
            if (sem_init(arrival_ + i, 1, 0) != 0) fail("sem_init failed.");
        MPI_Barrier(node);
      }

      ~OpenMPTeam()
      {
        if (window_ != MPI_WIN_NULL)
        {
          // Scope synchronizes the node before destruction.
          if (rank_ == 0)
            for (int i = 0; i < 1 + 2 * size_; ++i)
              if (sem_destroy(arrival_ + i) != 0) fail("sem_destroy failed.");
          MPI_Win_free(&window_);
        }
        configure(0, cpus_.size());
      }

      void run(const std::function<void()>& work)
      {
        if (omp_in_parallel()) fail("Nested MIRCO team.");
        if (rank_ == 0)
        {
          for (int i = 1; i < size_; ++i) wait_for(*arrival_);
        }
        else
        {
          post(*arrival_);
          wait_for(turn_[rank_]);
        }

        configure(0, cpus_.size());
        work();
        Kokkos::fence("MIRCO OpenMP handoff");
        configure(rank_, 1);

        // Each earlier owner sleeps again until the last owner is done.
        // A separate release per rank prevents token theft on immediate reuse.
        if (rank_ + 1 < size_)
        {
          post(turn_[rank_ + 1]);
          wait_for(done_[rank_]);
        }
        else
          for (int i = 0; i < rank_; ++i) post(done_[i]);
      }

     private:
      void configure(int place, int threads) const
      {
        pin(cpus_[place]);
        omp_set_num_threads(threads);
        set_threads_(threads);
        if (get_threads_() != threads || omp_get_max_threads() != threads ||
            !pinned_to(cpus_[place]))
          fail("OpenMP/BLAS thread count or primary affinity mismatch.");
      }

      int rank_, size_;
      std::vector<int> cpus_;
      void (*set_threads_)(int);
      int (*get_threads_)();
      MPI_Win window_ = MPI_WIN_NULL;
      sem_t *arrival_ = nullptr, *turn_ = nullptr, *done_ = nullptr;
    };
    std::unique_ptr<OpenMPTeam> team;
#endif

    MPI_Comm node = MPI_COMM_NULL;
    int rank = 0, size = 0;
    Backend mode = disabled;
    bool running = false;
  }  // namespace

  Scope::Scope()
  {
    mode = backend();
    int expected = mode;
    MPI_Bcast(&expected, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (expected != mode) fail("Inconsistent FOUR_C_MIRCO_BACKEND across ranks.");
    if (!enabled()) return;

    int provided;
    MPI_Query_thread(&provided);
    if (provided < MPI_THREAD_FUNNELED) fail("MPI_THREAD_FUNNELED required.");
    int world_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, world_rank, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &rank);
    MPI_Comm_size(node, &size);

    if (mode == serial || mode == serial_mkl)
    {
#ifdef __linux__
      if (mode == serial_mkl && (setting("MKL_THREADING_LAYER") != "SEQUENTIAL" ||
                                    setting("MKL_INTERFACE_LAYER") != "LP64" ||
                                    dlsym(RTLD_DEFAULT, "openblas_get_parallel") ||
                                    symbol<int (*)()>("MKL_Get_Max_Threads")() != 1))
        fail("Expected sequential LP64 oneMKL for the serial MKL reference.");
#endif
#ifdef KOKKOS_ENABLE_SERIAL
      if (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::Serial>) return;
#endif
      fail("Expected a Kokkos Serial build.");
    }
    if (mode == cuda)
    {
#ifdef KOKKOS_ENABLE_CUDA
      if (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::Cuda> &&
          Kokkos::Cuda().cuda_device() == 0 && Kokkos::num_devices() == 1)
        return;
#endif
      fail("Expected a CUDA build with one visible GPU per node.");
    }
#if defined(__linux__) && defined(KOKKOS_ENABLE_OPENMP)
    if (!std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::OpenMP>)
      fail("Expected Kokkos OpenMP as the default execution space.");
    team = std::make_unique<OpenMPTeam>(mode, node, rank, size);
#else
    fail("Expected a Linux Kokkos OpenMP build.");
#endif
  }

  Scope::~Scope()
  {
    if (!enabled()) return;
    MPI_Barrier(node);
#if defined(__linux__) && defined(KOKKOS_ENABLE_OPENMP)
    team.reset();
#endif
    MPI_Comm_free(&node);
    mode = disabled;
  }

  bool enabled() { return mode != disabled; }

  void run(MPI_Comm interface_comm, const std::function<void()>& work)
  {
    if (!enabled() || mode == serial || mode == serial_mkl) return work();
    if (running) fail("Recursive entry into the MIRCO node phase.");
    running = true;
    int relation;
    MPI_Comm_compare(interface_comm, MPI_COMM_WORLD, &relation);
    if (relation != MPI_IDENT && relation != MPI_CONGRUENT)
      fail("The MIRCO interface must include all world ranks in order.");

    try
    {
      if (mode == cuda)
      {
        Kokkos::fence("MIRCO CUDA entry");
        MPI_Barrier(node);
        for (int owner = 0; owner < size; ++owner)
        {
          if (rank == owner)
          {
            work();
            Kokkos::fence("MIRCO CUDA handoff");
          }
          MPI_Barrier(node);
        }
      }
#if defined(__linux__) && defined(KOKKOS_ENABLE_OPENMP)
      else
        team->run(work);
#endif
      running = false;
    }
    catch (const std::exception& error)
    {
      fail(error.what());
    }
    catch (...)
    {
      fail("Exception in local MIRCO work.");
    }
  }
}  // namespace CONTACT::MircoExecution

FOUR_C_NAMESPACE_CLOSE
