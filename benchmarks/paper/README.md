# Reproducible linear benchmarks

This public directory contains the seven geometries, protocols and runners for
a new campaign. It requires neither manuscripts nor historical records.
Measurements are obtained again using the hardware and solver of each run;
timings are not retrieved from the paper.

## Complete campaign with one command

From the repository root, with CuFHom installed with GPU support
(`python -m pip install -e '.[gpu,test]'`):

```bash
python tools/fetch_external.py                 # Pinned FANS (UNO-CG) and FFTHomPy
python -m benchmarks.paper.reproduce --list    # Stages and task counts
python -m benchmarks.paper.reproduce           # Everything, stage by stage
```

`reproduce` runs each task in its own process, one after another, with one BLAS
thread and synchronous compilation, saving records in `results/reproduce/`.
After an interruption, the same command resumes where it stopped; failures are
preserved and are not silently retried. `--dry-run` shows completed and pending
tasks, `--only <stage> ...` limits execution (for example `--only verification`),
and `--skip-external` skips FANS and FFTHomPy. Source hashes are fixed at the
start; resumption is refused if they change.

| Stage | Description |
| --- | --- |
| `seed` | Unmeasured kernel-cache seeding for each specialization |
| `six_native` | Six cells, three grids, FP64/mixed (+ FP64 reference at 10⁻¹⁰) and FP32; first calls |
| `six_cold` | The same conditions as cold calls (empty private caches) |
| `six_ext` | FANS FP64 and FFTHomPy FP64/FP32 on the same cells and grids |
| `public` | Tolerance, assembly, FP32, public-image, contrast and reference protocols |
| `public_ext` | External tolerance series (each stops at its first rejected target) and contrast |
| `fans_fp32_limit` | FANS FP32 on the two-phase image at η=10^-4.5 and 10⁻⁵ |
| `ablations` | Paired component ablations |
| `cumulative` | Cumulative internal reference, one optimization per level |
| `scaling_cold`, `scaling_cached` | Cold and first calls from 64³ to 512³ |
| `scaling_ext` | FANS 64³–256³ and FFTHomPy 63³–245³ |
| `verification` | Dense systems, rectangular cells, Hashin and residual bounds |
| `direct_assembly` | Paired first calls for direct and corrected assembly |
| `memory_peaks` | Instrumented memory peaks from 384³ to 512³ |
| `df64_audit` | Elementary df64 operations and FP64 reevaluation |
| `fans_memory` | PyTorch allocator peaks during FANS calls |
| `counters` | Nsight Compute counters (only with `--only counters`; requires `ncu`) |

The complete campaign takes roughly a day on a recent consumer GPU. A FANS call
that runs out of memory with PyTorch's default allocator is retained and retried
once with `expandable_segments:True`. Each stage can also be run manually using
the modules described below.

## Setup and quick check

To solve your own problem without configuring a campaign, use
`homogenize(labels, stiffness, precision="fp64")`, as explained in the
[usage guide](../../docs/USAGE.md). Campaigns in this directory specify their own
precision modes (`fp32`, `fp64`, `mixed`), tolerances and devices in JSON protocols;
they do not inherit the API's automatic CPU/GPU detection.

From the root, with CuFHom installed (`python -m pip install -e '.[test]'`):

```bash
python benchmarks/paper/run.py --help
python benchmarks/paper/run.py --dry-run
python benchmarks/paper/run.py --backend numpy --small --output results/smoke
```

`--small` uses FP64 and 8³/9³ grids. It checks installation and data; it does not
produce a paper benchmark. The complete campaign requires CuPy/CUDA, a compatible
GPU and sufficient memory. External CPU/GPU runners are optional and documented
alongside their adapters.

```bash
CUFHOM_FUSED_COMPILE=sync python benchmarks/paper/run.py \
  --protocol benchmarks/paper/protocols/public.json \
  --output results/public_new
```

Each condition and session runs sequentially in a separate process. Output
directories must be new: no records are overwritten. `results/` is excluded from
Git. To compare performance, reserve the GPU, fix affinity/thread counts where
appropriate and keep the same environment; the runner records affinity, thread
variables, versions, CPU and GPU, but does not guarantee exclusive device access.

## Protocols

| JSON | Description |
| --- | --- |
| `public.json` | Public image: HEX8 192³, GaNi 189³, FP64/mixed, η=10⁻⁶, three processes per condition and three warm calls. |
| `six_cells.json` | Six cells, HEX8 64³/128³/192³ and GaNi 63³/125³/189³; FP64 tensor reference at 10⁻¹⁰. |
| `fp32.json` | Public image, FP32 at 10⁻⁵ and comparison with a nominal FP64 reference. Material rounding is identified separately. |
| `six_cells_fp32.json` | The six cells and their three grids, FP32 at 10⁻⁵, with a nominal FP64 reference. |
| `tolerance.json` | Tolerance attempts, including rejected ones; one process per point, without timing repetitions. |
| `assembly.json` | η=10⁻²…10⁻⁸, direct/corrected tensors from the same solution, five warm calls and an FP64 reference at 10⁻¹². |
| `contrast.json` | χ=10⁻³…10³, including χ=1; E₁=1 and ν₁=ν₂=0.30. |
| `reference.json` | χ–ν₀ sweep with nominal contrast handled separately; μ₀ fixed within each contrast. |
| `scaling.json` | 64³…512³ in both formulations, recording the actual residency policy. |

Configuration is editable JSON rather than dated campaign code. One call solves
all six unit Mandel strains from zero, with relative η and zero absolute
tolerance. On CUDA, HEX8 uses nodal-force Linf and GaNi uses projected-stress RMS:
sharing η does not equate their norms or their errors relative to the continuum.
On CPUs, GaNi uses its reference path, identified in the result. FP64 uses FP64
accumulation and Krylov arithmetic; mixed precision uses FP64 accumulation, FP32
Krylov and native df64 evaluations; FP32 also rounds the coefficients. A native
audit is not presented as an independent operator or a certificate of exact
arithmetic.

FP32 errors against the nominal reference include the difference introduced by
rounded coefficients as well as solution error. On their own, they are not
interpreted as iterative error for the rounded material.

In contrast sweeps, `null` means **nominal public material**
(E=75/400, ν=0.30/0.20), not χ=1. Numerical contrasts replace the material with
E=(1,χ), ν=(0.30,0.30). The resampled image stays exactly the same. μ₀ is computed
from the isotropic projection of the arithmetic mean of the nominal FP64 phase
matrices, without volume weighting. For the two isotropic phases it is
(μ₁+μ₂)/2. This μ₀ is retained when varying ν₀ and across precision modes;
λ₀=2μ₀ν₀/(1−2ν₀). The numerical reference tensor used to measure algebraic error
is a separate concept and is saved with its six audits.

## Cold calls on scaling grids

The cold-call runner retains a separate process per condition and pass, with
private CuPy and CuFHom caches that are empty at the start of each timer:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 python -B -m benchmarks.paper.cold_scaling \
  --output results/cold_scaling_new
```

The default protocol measures the public two-phase image at
64/128/192/256/320/384/448/512, HEX8/GaNi and FP64/mixed at η=10⁻⁶:
32 configurations and three passes, for 96 cold calls in total. `--dry-run`
shows the inventory without running the GPU. `--resume` preserves previous
attempts and failures; it retries only conditions without an accepted record,
using new caches. It requires the same sources and protocol.

This timer excludes host descriptor construction, reference selection, sampling,
imports and CUDA context creation, matching the boundary of the historical
scaling figures. It includes preparation inside `homogenize`, synchronous
compilation, six loads from zero, audits, assembly and synchronized return.
The CUDA driver cache is preserved. No solver warm-up is run, and the empty
cache state is recorded before the timer starts.

JSON records include tensors, six residuals, counts, residency, environment and
sampled memory. Actual sources, hashes, logs and caches are saved for each
attempt. The program does not interpret cold-call overhead.

For first and warm calls, use the general `run.py` runner with the public
protocols. Its timing boundary is described below; cold-call and general-runner
records retain their own definitions and are not combined automatically.

## What each general-runner record measures

- Separate first and complete warm calls; warm calls solve all six loads again
  from zero. They do not reuse the solution.
- The timer includes material descriptor construction, six solves, fresh native
  audits and corrected assembly, with CUDA synchronization. It excludes
  reading/sampling, imports, context creation, reference selection and writing.
  The first call may include compilation and first-use plans; it is not
  automatically equated with historical paper boundaries.
- Six counts, six absolute/relative residuals, thresholds and acceptance states
  per call; exceptions and rejected points are retained. The homogeneous case
  may have a zero initial norm and a `null` relative residual; it has zero
  updates and is excluded from normalization by the minimum.
- Direct and corrected matrices when the path returns them. Their difference
  comes from the same solutions. **Direct assembly is not timed separately**:
  its error shares the corrected call's time.
- Global free memory sampled every 20 ms relative to the baseline before each
  call; final active/reserved CuPy pool values and actual residency. This is
  not a total peak per process, and other allocations can affect it. Sampling
  can change the observed time.
- Hashes of indices, nominal/used coefficients and Python sources, plus Git
  revision and environment. Nonfinite native metadata are saved as `null` with
  a list of paths; accepted physical norms must be finite.
- Host RAM/swap capacity and availability, current RSS and peak RSS over the
  process lifetime, before and after each call. `VmHWM` also includes preparation
  and earlier calls; it is not presented as an isolated call peak or total host
  storage. Missing procfs measurements are explicitly marked unavailable.

Tight references are computed **after** the measured calls to avoid warming the
first call. CPU, GPU and CUPTI timings are not mixed, and discretization errors
are not inferred from algebraic errors. Distributions across sessions are
descriptive; three sessions do not constitute a confidence interval on their own.

## Implementation ablations

Runners and variants are grouped in [ablations/](ablations/README.md).

```bash
python -m benchmarks.paper.ablations --pair hex_stencil --dry-run
CUFHOM_FUSED_COMPILE=sync python -m benchmarks.paper.ablations \
  --pair hex_stencil --precision fp64
```

Outputs are saved in new directories under `results/ablations/`; controls run in
isolated processes without modifying the solver. The guide details pairs,
tolerances, timers and limits of interpretation.

## Tables and diagnostics for a new campaign

```bash
python benchmarks/paper/summarize.py results/public_new
```

This writes `tables/points.csv`, retaining failed states, six residuals and six
counts per row, first-call times and the warm-call distribution. For the χ–ν₀
sweep, it adds `reference_curves.csv` (absolute and normalized values),
`reference_diagnostics.csv` (sampled minima and penalties at ν₀=0.30/0.48), and
`reference_comparisons.csv` (FP64/mixed differences and reciprocal-contrast
differences at matching ν₀). χ=1 and zero-work curves are not normalized.
These diagnostics compare measured points and do not prove a continuous optimum
or independence from contrast. Paper figures and values are not overwritten;
a new campaign is reviewed before replacing published evidence.

## Independent comparators and optional profiles

`external.py` uses the original packages, never `cufhom_core` as a substitute:

```bash
python -m benchmarks.paper.external ffthompy --case public --grid 189 \
  --source external/FFTHomPy --precision fp64 --eta 1e-6 \
  --output results/ffthompy_session1.json
python -m benchmarks.paper.external fans --case public --grid 192 \
  --source external/UNOCG --eta 1e-6 \
  --output results/fans_session1.json
```

Dependency setup and pinned revisions are in
[docs/REPRODUCIBILITY.md](../../docs/REPRODUCIBILITY.md).
FANS here is the PyTorch implementation of `FansPreconditioner` distributed in
UNOCG, used in the paper's GPU comparison; it is not the FANS C++ program.
It requires neither UNO weights nor the large training files. Grids for this
FANS comparator must be even; FFTHomPy/GaNi comparisons use odd grids. Each
command produces one first call and three warm calls, all from zero; for three
sessions, run three separate processes with new output names. FFTHomPy also
supports FP32 storage.

The new comparator boundary includes material preparation, six solves, assembly
and a fresh physical audit. Imports, context creation, reading and input
generation are excluded. The FFTHomPy audit uses IEEE FP64 and the material
actually stored; norms remain specific to each formulation. The comparator
retains the revision and hashes of external sources. Its timings do not
automatically replace historical timings, whose boundaries varied by campaign.
FANS FP32 is not run as a comparison at matched accuracy.

`external_call.py` wraps the same adapters for a first call in a new process,
as in the campaign: `--contrast` replaces the public image's material with
E=(1,χ), ν=(0.30,0.30), and `--sample-memory` samples global device memory during
a FANS call. Without `--source`, it uses `external/UNOCG` or `external/FFTHomPy`
if present, otherwise installed packages.

```bash
python -m benchmarks.paper.external_call fans --case particles --grid 192 \
  --output results/external/particles_fans_n192_s1.json
```

## Cold calls for the six cells

`cold_call.py` measures a cold call in a new process with empty private caches
and the same timing boundary as `run.py`; with `--reuse-cache`, it measures the
next first call using that cache, without compilation. The `six_cold` stage of
`reproduce` covers six cells, three grids, three precision modes and three
interleaved sessions.

## First calls for scaling

After the 96 cold calls in `cold_scaling`, `cached_scaling.py` measures each
first call in a new process using a copy of its cold call's cache. It adds the
six odd GaNi grids paired with FFTHomPy, each with an unmeasured seed process:

```bash
python -B -m benchmarks.paper.cached_scaling --cold results/cold_scaling_new \
  --output results/cached_scaling_new
```

## Implementation and continuum verification

`verification.py` compares each path's six-load tensor (NumPy FP64, CUDA FP64
with generated FFTs or cuFFT, mixed and FP32) against the Schur complement of
an independently assembled dense system (from
`tests/fft/linear/test_discrete_reference_verification.py`); it repeats the
calculation on rectangular cells with axis permutation and length scaling;
solves Hashin's coated sphere in FP64 at η=10⁻¹⁰ on ten grids per discretization;
and checks residual energy bounds.

```bash
CUFHOM_FUSED_COMPILE=sync python -m benchmarks.paper.verification \
  --output results/verification
```

Each path and grid runs in its own process; existing records are preserved,
and execution resumes where it stopped.

## Exact memory peaks

`memory_peaks.py` repeats large scaling calls (384³, 448³, 512³; HEX8/GaNi;
FP64/mixed) in instrumented processes, separate from timing measurements:
a CuPy `MemoryHook` updates peak allocated and reserved pool memory at every
allocation and deallocation, live pinned allocations are counted, and process
`VmHWM` is recorded. It does not measure transfers.

```bash
python -m benchmarks.paper.memory_peaks --output results/memory_peaks
```

## Direct versus corrected assembly

`homogenize(..., assembly="direct")` returns the tensor assembled from the mean
stresses of the same accepted solutions and, on CUDA, skips solution retention
and residual contractions. `direct_assembly.py` measures alternating first calls
of both assemblies within the same sessions on the two-phase cell (HEX8 192³,
GaNi 189³, FP64 and mixed, η = 10⁻² to 10⁻⁸, three sessions).

```bash
CUFHOM_FUSED_COMPILE=sync python -m benchmarks.paper.direct_assembly \
  --output results/direct_assembly
```

## Auditing df64 evaluations

`df64_audit.py` measures production df64 operations (addition, multiplication,
division, square root) on 2²² pairs per class against `numpy.longdouble` (x87,
64-bit significand). Using the FP64 specialization of the same kernels, it also
reevaluates in FP64 every candidate that production evaluates in df64 during
22 mixed/FP32 solves. Shadow evaluations use their own buffers and do not change
iterates or decisions.

```bash
CUFHOM_FUSED_COMPILE=sync python -m benchmarks.paper.df64_audit \
  --output results/df64_audit
```

## FANS memory

`fans_memory.py` records peak allocated and reserved memory from the PyTorch
allocator during FANS FP64 calls (six cells, 64³/128³/192³), one process per
call. This is not a timing measurement.

```bash
python -m benchmarks.paper.fans_memory --source external/UNOCG \
  --output results/fans_memory
```

## Hardware counters (Nsight Compute)

`counters.py` profiles one six-load FP32 call per configuration (two-phase cell,
HEX8 192³, GaNi 189³, η=10⁻⁵) with `ncu` in application-replay mode, without
flushing caches or fixing clock frequencies. The first call compiles outside
the `measure` NVTX range; the second is profiled. Pairs are generated/full-grid
staged/cuFFT GaNi and stencil/all-node gather/cuFFT HEX8, using controls from
`ablations/`. `ncu` is taken from `CUFHOM_NCU` or `PATH`. If the driver restricts
counters to administrators (`RmProfilingAdminOnly=1`), only collection runs
with sudo:

```bash
sudo "$(command -v python)" -m benchmarks.paper.counters \
  --output results/counters --resume
python -m benchmarks.paper.counters --summarize results/counters
```

After completion, the directory is returned to the repository owner. Bytes and
launches are reported per PCG iteration and voxel, including preparation,
residual checks and assembly. Kernel time is the sum of durations serialized
by the profiler, not a call time.

## Optional profiles

To collect events from a warm call, with PyTorch/CUPTI available:

```bash
python -m benchmarks.paper.profile --solver cufhom --discretization hex8 \
  --precision fp64 --grid 192 --output results/profile_hex8.json
python -m benchmarks.paper.profile --solver fans --grid 192 \
  --source external/UNOCG --output results/profile_fans.json
```

The profile saves a Chrome trace and a summary by event name, together with
solutions and audits. Its duration is instrumented; it is not an unprofiled
benchmark time. Event sums may overlap; the union of recorded intervals does
not certify complete physical utilization either.
