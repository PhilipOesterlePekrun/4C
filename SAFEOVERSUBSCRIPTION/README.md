# Running the multiscale MIRCO cases

Use `run.sh` as the launcher in batch scripts as well as manual runs. It starts
Open MPI itself. The paper comparisons use the same contact law in all builds.
A direct launch without `FOUR_C_MIRCO_BACKEND` leaves the MPI node loop concurrent.

## Razerw builds

On Razerw, open these two command files in order.

1. `~/rd/Trilinos_Base/aux/BUILD/SafeOversubscription_6.3.txt`
2. `~/rd/4C_Base/aux/MIRCO_paper_interface/BUILD/SafeOversubscription_6.3.txt`

Paste one line or the entire first file into Bash. Once the selected Trilinos
installs succeed, paste the matching lines from the second file. For example,
these two commands build the Serial MKL reference.

```bash
bash ~/rd/Trilinos_Base/aux/BUILD/SafeOversubscription_6.3.sh serial_mkl
bash ~/rd/4C_Base/aux/MIRCO_paper_interface/BUILD/SafeOversubscription_6.3.sh serial_mkl
```

For 4C source edits, rerun only the matching 4C command. CMake configures
again and Ninja reuses the cached build and unchanged objects. A new Trilinos
install, changed 4C preset files or build script, or an unrecognized build
directory causes a fresh 4C build, including the FetchContent checkouts.

Each Trilinos command starts fresh, including the install and BLAS paths.
Before a fresh build, the script renames any existing output for that profile
to a sibling ending in `.previous-<timestamp>`. These backups use disk space
until removed. Rebuild the matching 4C profile after reinstalling Trilinos.

All Razerw builds use six parallel jobs. Each command runs in its own shell
and uses the adjacent JSON presets with CMake 4.4. The build settings
expire when the command finishes. You can start `run.sh` in a fresh terminal.
It selects the matching executable and libraries and sets the thread counts
and rank placement for the CPUs you specify.

| Backend | MIRCO execution space | BLAS and LAPACK | Node loop |
| --- | --- | --- | --- |
| `serial` | Kokkos Serial | serial OpenBLAS | concurrent MPI reference |
| `openblas` | Kokkos OpenMP | OpenMP OpenBLAS | one rank at a time |
| `serial_mkl` | Kokkos Serial | sequential oneMKL 2026.1, LP64 | concurrent MPI reference |
| `mkl` | Kokkos OpenMP | oneMKL 2026.1, GNU threads, LP64 | one rank at a time |
| `cuda` | Kokkos CUDA | cuBLAS and cuSOLVER, serial host OpenBLAS | one rank per GPU turn |

Compare `openblas` with `serial` and `mkl` with `serial_mkl`. Both serial
profiles pin each MPI rank to one CPU and bypass the gate. `serial_mkl`
uses `MKL_THREADING_LAYER=SEQUENTIAL` and one MKL thread per rank.

Trilinos 16.2.2 includes Epetra. All profiles use its bundled Kokkos and
Kokkos Kernels, Serial Tpetra and unthreaded Epetra. Keep the existing
SuperLU_DIST `#undef fma` change in Razerw's Trilinos checkout. The GPU profile
uses CUDA 13.4 throughout, `sm_89`, and 4C's Clang wrapper. The OpenMP builds
provide two missing Tpetra host hash table symbols when only Serial is
instantiated. Kokkos keeps its full OpenMP pool throughout the run.

4C fetches `PhilipOesterlePekrun/MIRCO` at
`0c3c9afee65994aad0432da1137326ee4a0c9f68`. The 4C build script reuses local Git
objects for FetchContent, including the September CUDA build's dependency
clones. Each new build gets its own checkout of the pinned revision.
No standalone MIRCO installation is needed.

The rough-contact inputs require ArborX for the bounding volume search.
Both presets fetch the 4C-pinned revision with MPI enabled. The search uses
host vectors and runs on Kokkos Serial in these five builds, including CUDA.
The selected MIRCO backend still handles the microscale solves.

## Run

The examples use four WSL guest CPU IDs for a functional check. For multiscale
scaling runs on Razerw, follow the paper's `sim/standaloneMirco/inputScript`
procedure. First restrict the WSL VM to the 16 E cores in Windows and verify
the mask. Then select guest CPUs from 0 through 15 with `--cpus`. Guest IDs
alone cannot select a physical core type. Restore the original Windows
affinity after the campaign.

Run from the input directory so companion files resolve. Use a fresh output
directory for each experiment.

```bash
safe=$HOME/rd/4C_Base/4C_0/SAFEOVERSUBSCRIPTION
cd ~/rd/4C_Base/4C_0/tests/input_files
input=$PWD/roughcontact2d_mirco_patchtest.4C.yaml
out=$(mktemp -d "$HOME/rd/4C_Base/run-mirco.XXXXXXXX")
"$safe/run.sh" --backend serial   --cpus 0,2,4,6 -- "$input" "$out/mpi"
"$safe/run.sh" --backend openblas --cpus 0,2,4,6 --ranks 1 -- "$input" "$out/omp"
"$safe/run.sh" --backend openblas --cpus 0,2,4,6 -- "$input" "$out/hybrid"
"$safe/run.sh" --backend serial_mkl --cpus 0,2,4,6 -- "$input" "$out/mpi_mkl"
"$safe/run.sh" --backend mkl      --cpus 0,2,4,6 -- "$input" "$out/mkl"
CUDA_VISIBLE_DEVICES=0 "$safe/run.sh" --backend cuda --cpus 0,2,4,6 -- "$input" "$out/gpu"
```

The default rank count is the CPU count. `--ranks 1` also gives the single-rank
MKL or GPU reference. Keep the CPU list fixed across comparisons. `--dry-run`
prints the selection without launching. `--binary` and `--blas` override the
default paths. Store stdout and stderr together to retain the launch settings.

The supplied launcher targets one Linux node with Open MPI, Bash, Python 3
and `taskset`. It sets affinity and thread variables before Kokkos starts,
and creates private BLAS aliases for indirect SuiteSparse dependencies.
Set `FOUR_C_RUNTIME_DIR` to choose writable scratch space, default
`$PWD/.codex-tmp`. Keep `LD_PRELOAD` empty. Select a single visible GPU
for CUDA. All ranks use logical device zero.

## What is serialized

4C requests `MPI_THREAD_FUNNELED` and splits the world communicator by
shared-memory node. Each rank retains its own source nodes. All ranks enter
each MIRCO interface in the same order, including ranks with no work. The
local loop updates contact status, evaluates the pressure, reuses it for the
backward difference, and stores the nodal forces and derivatives. It must
stay free of MPI communication and outstanding requests needing peer progress.
The interface communicator must be identical or congruent to the world
communicator. Other constitutive laws bypass the gate.

* OpenMP ranks have distinct primary CPUs and one ordinary OpenMP and BLAS
  thread during macro work. Process-shared semaphores in an MPI shared
  window synchronize arrival. Each owner moves to the first place, restores
  the full team, finishes and fences its batch, then restores its macro
  settings before waking the next rank. Earlier owners sleep until the last
  rank releases them. GNU workers spin for at most 30000 iterations by
  default. `--passive` selects zero spin. Kokkos can warn at startup because
  it counts every rank's resident team.
* CUDA ranks keep their CPU affinity. A barrier precedes the rank loop.
  Each owner fences GPU work before the next barrier. MPI waiters may use CPU
  time. Each rank retains a CUDA context and its own surface data.

The exclusive interval covers local contact-law batches. Topography setup,
redistribution and other Kokkos kernels can still use the initialized backend
outside that interval. The implementation uses node-local ordering. Multi-node
launch and performance have not been validated.

## Checks and timings

```bash
safe=$HOME/rd/4C_Base/4C_0/SAFEOVERSUBSCRIPTION
cd ~/rd/4C_Base
"$safe/check_gate.sh" openblas 0,2,4,6
"$safe/check_4c.sh" --cpus 0,2,4,6
```

`check_gate.sh` compiles a small driver after Trilinos installation and 4C
configuration. Repeat with `mkl`, `cuda`, `serial` or `serial_mkl`. It checks startup,
repeated arrivals, rank order, completion, Kokkos reductions and BLAS products.
OpenMP checks include primary affinity and thread counts during both phases.
`outside_callback_cpu_s` includes switching, synchronization and worker
spin across ranks.

`check_4c.sh` needs the full binaries. It runs the patch and varying-roughness
cases with one and two ranks, checks all four displacements per run and
compares global solve counts across all selected builds and rank counts.
By default it runs all five profiles. Append `mkl` to check the MKL pair
alone, or `openblas` for the OpenBLAS pair. CUDA uses `serial` as its reference.
Logs and numerical output are retained in a fresh `.codex-tmp/check-4c.*`
directory under the working directory.

Use `Calculation` for the simulation time. `CONTACT::ConstitutiveLaw::node phase`
includes waiting and local work. `CONTACT::ConstitutiveLaw::owned node work`
covers the local loop. `MIRCO_SUMMARY` reports the global number of
`Evaluate()` calls, the sum of rank-local solve seconds and their maximum.
Zero-work ranks contribute zero. For concurrent MPI solves the sum counts
overlapping work. Compare the node-phase maximum separately from the solver
and assembly timings. Verify the same contact workload, solver iterations
and numerical results before comparing runtimes.
