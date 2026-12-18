# OptiX SER as an if/else separator

On a GPU the 32 threads of a warp wait for each other when they take different branches or run loops of different length. OptiX shader execution reordering (SER) lets a thread pause at a call of `optixReorder` and continue in a warp regrouped by the driver. The programs in this repository take computation that has an if/else or a loop of varying length and run it in two OptiX forms next to CUDA kernels that do the same work:

- as a ray generation program with a reorder call at the branch, with no geometry and no rays;
- with the branch turned into a ray: the condition decides whether the task's ray hits a strip or misses, and the closest-hit or miss program does the work of the branch.

Everything is in `apps/`: one directory per application, two directories with the code they share (`common/`, `driver/`), and three scripts that fetch the data, check the programs and measure them.

## Requirements

- Linux, an RTX GPU and a compatible driver.
- CUDA Toolkit.
- OptiX 8.x or 9.x headers, for example from <https://github.com/NVIDIA/optix-dev>.
- Nsight Compute (`ncu`), only for the hardware counters.
- For `apps/fetch.sh` only: internet access, git, curl, gunzip, unzip, and Python 3 with Pillow and venv. The script installs numpy, h5py and scipy into `apps/tools/venv`.

Tested with an RTX PRO 6000 Blackwell, CUDA 13.4 and the OptiX 9.1 headers on an aarch64 host.

Every Makefile and script takes the same settings:

| Variable | Meaning |
|---|---|
| `OPTIX` | directory that contains `include/optix.h` |
| `ARCH` | SM number of the target GPU, for example 89 for Ada, 120 for Blackwell |
| `CUDA_HOME` | root of the CUDA Toolkit. Scripts only; the Makefiles use the `nvcc` on `PATH` |

`OPTIX` has no default. For `ARCH` and `CUDA_HOME` the scripts default to the test machine, 120 and `/usr/local/cuda-13.4`, so set all three. Select the GPU with `CUDA_VISIBLE_DEVICES`; the programs use visible device 0. Run `make clean` before changing the architecture or the SDK.

## Quick start

```sh
export OPTIX=/path/to/OptiX ARCH=89 CUDA_HOME=/usr/local/cuda
cd apps
./fetch.sh      # downloads data and third-party source, about 2 GB; compiles nothing
./check.sh      # builds every application, runs each briefly and checks its results
./measure.sh    # the full measurements: times and hardware counters
```

To try one application first: `./check.sh twoway` builds and checks the two-way if/else, which needs no download. The section [Running](#running) describes the three scripts.

## Applications

All directories are in `apps/`.

**Two branches**

| Directory | Task | Code | Input |
|---|---|---|---|
| `poisson/` | a Poisson count for every pixel of a photo | NumPy | 1927 photo |
| `kepler/` | Kepler's equation | orbitize! | generated from its priors |
| `lattice/` | one step of a lattice Boltzmann flow | FluidX3D | scan of a sandstone |

**Several branches**

| Directory | Task | Code | Input |
|---|---|---|---|
| `transit/` | brightness of a star behind its planet | batman | NASA Exoplanet Archive |
| `igamma/` | upper incomplete gamma function | PyTorch | generated |
| `steam/` | density of water and steam | CoolProp IF97 | generated |
| `impvol/` | implied volatility of an option price | Let's Be Rational | generated |

**A rare branch with most of the work**

| Directory | Task | Code | Input |
|---|---|---|---|
| `cascade/` | face detection windows | OpenCV | 1927 photo |
| `delaunay/` | is a point inside the sphere through four others | gDel3D | cells of the sandstone scan of `lattice/` |

**Loops whose length is known at the start**

| Directory | Task | Code | Input |
|---|---|---|---|
| `xsbench/` | nuclear cross-section lookups | ANL XSBench | its reactor models |
| `rsbench/` | multipole cross-section lookups | ANL RSBench | its reactor models |
| `polygon/` | is a place inside a country polygon | cuSpatial | GeoNames places, Natural Earth countries |
| `gasoptics/` | absorption by the minor gases of the atmosphere | rte-rrtmgp-cpp | RFMIP atmospheres, RRTMGP tables |
| `setjoin/` | similar pairs of texts | gpussjoin | DBLP titles and authors |
| `swalign/` | Smith-Waterman alignment scores | written here | UniProt Swiss-Prot |

**Loops whose length shows only at the end**

| Directory | Task | Code | Input |
|---|---|---|---|
| `mcml/` | photon transport in tissue | written after the MCML paper | MCX benchmark 1 |
| `geodesic/` | distance of two points on the ellipsoid | GeographicLib | its published test set |
| `flow/` | dense optical flow of a pixel | OpenCV | Middlebury photos RubberWhale |
| `treewalk/` | k-d tree nearest neighbour | written here | three point sets that are not part of this repository |
| `pilots/` | adaptive integration of the Lorenz equations | written here | a grid of parameters |

**Loops with several branches inside**

| Directory | Task | Code | Input |
|---|---|---|---|
| `quicksilver/` | neutron transport proxy application | LLNL Quicksilver with a patch | CORAL2 problems |
| `mcgpu/` | x-ray imaging Monte Carlo | FDA MC-GPU v1.5b with a patch | its breast phantom |

**Synthetic**

| Directory | Task |
|---|---|
| `twoway/` | two branches with half of the tasks each |
| `skew/` | up to 32 branches: equally likely, or one rare branch that does all the work |

The sources of `transit/`, `setjoin/` and `lattice/` have licences that do not fit into this repository: batman and gpussjoin are under the GPL 3, FluidX3D excludes commercial and military use and asks for the altered source to be published along with results. `fetch.sh` downloads them into `APP/upstream/`, and `APP/port.py` turns them into a header. Read these licences before you pass on the programs or the headers.

## Paths

Each experiment runs the same tasks through the paths below and compares their results. The benchmark programs stop with an error on a mismatch; the Quicksilver and MC-GPU scripts record a checksum of the tallies of every run. The path names appear in the CSV output.

| Path | Meaning |
|---|---|
| `cuda` | the original kernel of the program, or a direct CUDA kernel, without any separation |
| `cuda_sort`, `cuda_refill` | hand-written software separation in CUDA. `cuda_sort` sorts the tasks by their kind and runs the same kernel in that order. `cuda_refill`, in `mcml/` only, lets a thread whose task has ended take the next task at once |
| `raygen_plain` | the same code as an OptiX ray generation program without `optixReorder` |
| `raygen_ser` | the same with the reorder call |
| `rt_hm_ser` | the branch as a ray, in three steps: `optixTraverse` finds out whether the task's ray hits a strip or misses, `optixReorder()` regroups the threads by that outcome, and `optixInvoke` runs the closest-hit or miss program, which does the work of the branch. For a loop the ray is the test of the loop: before every stretch of steps a task with work left hits a strip, whose closest-hit program does the steps, and a finished task misses |

`flow/`, `pilots/`, `quicksilver/` and `mcgpu/` have no software separation: their tasks cannot be told apart before they run.

`raygen_plain` and `raygen_ser` run in a pipeline without geometry. `rt_hm_ser` runs in a pipeline that holds a row of strips; `common/strips.h` and `common/strips_device.h` describe the scene and the rays.

## Running

The three scripts are in `apps/` and are started there. They take the same arguments: names of application directories from the tables above, or nothing for all applications.

```sh
./fetch.sh steam xsbench
./check.sh steam xsbench
./measure.sh steam xsbench
```

Every run of `check.sh` or `measure.sh` writes its output to new folders `results/<host>-<timestamp>-<tag>/` beside `apps/`.

### `fetch.sh [APP ...]`

Downloads the input data and the third-party source that is not part of this repository, and converts the data. Applications that need no download are skipped. The script needs internet access and compiles nothing, so on a cluster it can run where there is no GPU. Its header lists what it downloads for each application.

The three point sets of `treewalk/` are not downloaded; see [Notes on single applications](#notes-on-single-applications).

### `check.sh [APP ...]`

Builds the applications from scratch and runs each of them once, with the sizes of the measurements and few timing trials. Every program compares the results of all its paths with each other, and most also with an independent reference; a difference makes it fail. The script prints one line per application and returns the number of failures as exit status:

```
twoway       ok       16 s
skew         ok       19 s
```

What the programs printed is in `results/<host>-<timestamp>-check/APP.log`. `TRIALS` sets the number of timing trials (default 3). All applications together take about 18 minutes on the test machine.

### `measure.sh [APP ...]`

Measures the time of every path and collects the hardware counters with Nsight Compute. Run `check.sh` first: it builds Quicksilver and MC-GPU, which `measure.sh` does not build again.

`measure.sh` calls one script per application, with fixed settings. To measure with other settings, call that script yourself and set its environment variables:

| Application | Script | Environment variables |
|---|---|---|
| `twoway` | `twoway/sweep.sh` | `N`, `ROUNDS`, `LAYOUTS`, `NCU` |
| `skew` | `skew/sweep.sh` | `N`, `NCU` |
| `xsbench` | `xsbench/run.sh` | `LOOKUPS`, `GRIDS`, `BLOCKS`, `TRIALS`, `NCU` |
| `rsbench` | `rsbench/run.sh` | `LOOKUPS`, `BLOCKS`, `TRIALS`, `NCU` |
| `mcml` | `mcml/run.sh` | `N`, `INTERVALS`, `NCU` |
| `quicksilver` | `quicksilver/run.sh` | `CASES`, `PATHS`, `LIMIT`, `GPU_TIME` |
| `mcgpu` | `mcgpu/run.sh` | `INPUT`, `HISTORIES`, `REPEATS`, `PATHS`, `NCU`, `NCU_HISTORIES`, `EVENTS` |
| `swalign` | `swalign/run.sh` | `QUERIES`, `SUBSETS`, `LAYOUTS`, `FRACTION_BITS`, `TRIALS`, `NCU` |
| `treewalk` | `treewalk/run.sh` | `NN_CASES`, `DATA`, `BLOCK`, `TRIALS`, `NCU` |
| `pilots` | `pilots/run.sh` | `NCU` |
| every other application | `./run.sh APP ...` | `ORDERS`, `BLOCK`, `TRIALS`, `NCU`, `MAX_REGISTERS` |

The header of each script describes its variables, their defaults and the files it writes. `TAG` sets the suffix of the results folder in all of them. For example:

```sh
ORDERS=file TRIALS=15 ./run.sh steam kepler
ROUNDS="256 2048" LAYOUTS=shuffled twoway/sweep.sh
CASES=1:16:163840 quicksilver/run.sh
```

The variables that several scripts share:

| Variable | Meaning |
|---|---|
| `TRIALS` | timing trials per path, an odd number |
| `NCU` | hardware counters: `1` collects them, `0` or empty skips them. In `twoway/sweep.sh` and `swalign/run.sh` the value names the cases to profile |
| `BLOCK`, `BLOCKS` | threads per block of the CUDA kernels, one value or a list |
| `ORDERS` | `file`: the tasks in the order of the input. `shuffled`: the same tasks in random order. Default: both |
| `PATHS` | the paths to run, default all |

### Output

The CSV files in a results folder have one line per case. The columns named `<path>_ms` are the times of the paths in milliseconds per launch: the median of the timing trials, without data transfer, the check of the results, OptiX compilation and warm-up. Quicksilver and MC-GPU report the times of their own timers in seconds, and a checksum of their tallies that must be the same for all paths. `ncu.csv` has one line per profiled launch; see [Hardware counters](#hardware-counters).

### Notes on single applications

- `treewalk`: its inputs are three point sets, `bigcross.bin`, `wave.bin` and `susy.bin`, that are not part of this repository and are not downloaded. The scripts look for them in the directory `DATA`, by default `treewalk/data/`, and skip a set that is missing. `NN_CASES` of `treewalk/run.sh`, a list of `file:points:interval`, selects other files. A point set is a file with a 16-byte header (uint64 number of points, uint64 dimension) followed by float32 coordinates.
- `delaunay`: `run.sh` gives its OptiX programs 255 registers per thread unless `MAX_REGISTERS` is set, because its exact arithmetic does not fit into the 128 that OptiX allows by default.
- `mcgpu`: a run needs about 9 GB of host memory.
- `quicksilver`: `quicksilver/run.sh` stops a run after `LIMIT` seconds (default 1800) and reports it as failed.
- `transit`, `setjoin`, `lattice`: read the licences of their downloaded sources, see [Applications](#applications).

### Running a program by hand

The scripts build the programs and then start them. To run a single case, take the command line from the script. A benchmark program that is started without arguments prints the arguments it expects:

```sh
cd apps/twoway
make OPTIX=/path/to/OptiX ARCH=89
./twoway_bench raygen.ptx hitmiss.ptx 1048576 2048 alternating 15
```

### Register limit

The benchmark programs read the environment variable `MAX_REGISTERS`, the number of registers a thread of an OptiX program may use (`OptixModuleCompileOptions::maxRegisterCount`). Unset or 0 is the default of OptiX, 128; the largest value is 255. `./registers.py [APP ...]` runs the OptiX programs of the applications, all but `mcgpu`, with both limits and writes the times and counters of both.

## Hardware counters

```sh
cd apps
HEADER=1 KERNEL=optixLaunch common/ncu.sh ../results/k8 "K=8" 3 \
  skew/skew_bench skew/raygen.ptx skew/hitmiss.ptx 1048576 8 eq 1024 1024 shuffled 15
```

`common/ncu.sh REPORT LABEL COUNT command...` profiles the first `COUNT` kernel launches of a command with Nsight Compute, writes `REPORT.ncu-repz` and prints one CSV line per launch: GPU time, active threads per warp instruction, warp and thread instructions, divergent branches, global load and store sectors, active warps per SM, and warp instructions an SM executes per active cycle. `KERNEL` restricts the profile to kernels of that name; all OptiX launches are named `optixLaunch`. The benchmark programs launch every path once for the check before timing, in the order of their CSV columns, so the first launches are one per path; the example profiles `raygen_plain`, `raygen_ser` and `rt_hm_ser`. The measuring scripts use `common/ncu.sh` in this way.

## Build notes

- nvcc 13.4 assembles the PTX it emits with ptxas as a check. ptxas cannot resolve the OptiX intrinsics and prints `Unknown symbol '_optix_...'`, so nvcc exits non-zero although the file is complete. The build rules accept the file if it contains a ray generation entry.
- MC-GPU stores negative values in plain `char`. On aarch64, where `char` is unsigned, it must be built with `-Xcudafe --signed_chars`, otherwise it runs and gives wrong results. `mcgpu/build.sh` sets the flag.
- With driver 620.70, an optimised OptiX module of Quicksilver never finishes a launch if `MCT_Nearest_Facet` is inlined. `quicksilver/add/qs_optix_device.cu` declares the function `__noinline__`. `quicksilver/run.sh` stops a run after `LIMIT` seconds (default 1800) and reports it as failed.
- All builds except those of `twoway/`, `skew/`, `xsbench/`, `rsbench/` and `swalign/` use `-fmad=false`, so that CUDA kernels and OptiX programs round identically and results can be compared bit for bit.

## Sources and licences

- XSBench (revision ba08e52) and RSBench (revision 34b6447): Argonne National Laboratory, MIT License; see `apps/xsbench/LICENSE.XSBench` and `apps/rsbench/LICENSE.RSBench`.
- Quicksilver: Lawrence Livermore National Laboratory, <https://github.com/LLNL/Quicksilver>, BSD licence; this repository holds only a patch and added files.
- MC-GPU v1.5b: FDA, <https://github.com/DIDSR/VICTRE_MCGPU>, public domain; this repository holds only a patch and added files.
- The photon transport, Smith-Waterman and nearest-neighbour kernels are written for this repository from the published algorithms and contain no code of other programs.
- Code of other projects in the application directories: NumPy (BSD), cuSpatial (Apache 2.0), GeographicLib (MIT), PyTorch (BSD), CoolProp IF97 (MIT), OpenCV (Apache 2.0), rte-rrtmgp-cpp (BSD), orbitize! (BSD), gDel3D (BSD), with the licence texts in the directories; Let's Be Rational, Peter Jäckel, with its notice in the header. Downloaded and not included: batman (GPL 3), gpussjoin (GPL 3), FluidX3D (its own licence).
- Data: UniProtKB/Swiss-Prot; GeoNames (CC BY 4.0); Natural Earth (public domain); GeodTest of GeographicLib; the photo of the 1927 Solvay conference from Wikimedia Commons; RRTMGP gas tables and RFMIP atmospheres; the NASA Exoplanet Archive; DBLP (CC0); the Berea sandstone scan of Imperial College London; RubberWhale of the Middlebury optical flow benchmark.

## API documentation

- NVIDIA OptiX Programming Guide, chapter 8, Shader execution reordering. <https://raytracing-docs.nvidia.com/optix8/guide/optix_guide.241022.LTR.pdf>
- NVIDIA OptiX public device header, with the description of `optixReorder` and of the default nop hit object. <https://github.com/NVIDIA/optix-dev/blob/main/include/optix_device.h>
