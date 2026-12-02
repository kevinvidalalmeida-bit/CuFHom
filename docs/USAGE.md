# Using CuFHom

## Homogenization with standard options

`homogenize` accepts a 3D integer label image and a table of elastic matrices for
each phase. Only those inputs are required; precision can be selected by name.
This example works with a CPU installation:

```python
import numpy as np
from cufhom.fft import homogenize

labels = np.indices((4, 4, 4)).sum(axis=0).astype(np.int32) % 2
C = 2 * np.eye(6)
C[:3, :3] += 1
result = homogenize(labels, np.stack([C, 4 * C]), precision="fp64")
print(result["C"])
print(result["backend"], result["precision"])
```

Each label selects a matrix from the table. Full matrices `(n_phases, 6, 6)` or
upper-triangle rows `(n_phases, 21)` are accepted. They must be symmetric and
positive definite. Labels must be valid table indices. The Mandel order is
11, 22, 33, 23, 13, 12; shear components use Mandel normalization. All phases use
the same stress units.

## Options and defaults

| Option | Choices | Default when omitted |
| --- | --- | --- |
| `precision` | `"fp32"`, `"fp64"`, `"mixed"` | FP64 on CPUs, mixed on CUDA for unprepared inputs |
| `discretization` | `"gani"`, `"hex8"` | `"gani"` |
| `backend` | `"auto"`, `"numpy"`, `"cupy"` | `"auto"`: CUDA if a device is available, otherwise CPU |
| `lengths` | Three physical cell lengths X, Y, Z | `(1.0, 1.0, 1.0)` |
| `rtol` | Relative tolerance for the native residual | `1e-5` with `precision="fp32"`; `1e-6` otherwise |

GaNi is Fourier–Galerkin with numerical integration; HEX8 uses fully integrated
trilinear elements. Change `discretization="hex8"` to compare formulations.
`lengths` describes the physical cell, not the number of voxels. The elastic
reference and memory planning are selected internally; tolerances can be adjusted
if the problem requires it.

### Precision modes

| Mode | Coefficients and accumulated solution | Krylov vectors | Device |
| --- | --- | --- | --- |
| `"fp32"` | FP32 | FP32 | CPU or CUDA |
| `"fp64"` | FP64 | FP64 | CPU or CUDA |
| `"mixed"` | FP64 | FP32 | CUDA |

Mixed precision uses fresh df64 evaluations by default in its CUDA paths; FP64
retains IEEE FP64 arithmetic. FP32 rounds the coefficients: switching to FP64
later does not recover the values before rounding. The returned tensor is
presented as an FP64 array even in FP32 mode, but this format does not increase
the accuracy of the computed solution.

Use `backend="numpy"` to force CPU execution. Use `backend="cupy"` to require
CUDA; this needs CuPy and a compatible device. Requesting `"mixed"` without CUDA
produces an explicit error. Automatic selection happens at the start: an
out-of-memory or convergence failure does not change the precision or run the
problem on another device.

## Interpreting the output

Each call solves six unit Mandel strains. The result includes:

- `C`: effective 6 × 6 stiffness matrix.
- `backend`, `precision`, `dtype`, `working`: configuration actually used.
- `iterations`: six update counts.
- `audits`: six fresh residuals, thresholds and acceptance states.
- `precision_contract`: arithmetic for materials, iterations and evaluations.

On CUDA, HEX8 uses the nodal-force Linf norm and GaNi uses projected-stress RMS.
The same `rtol` does not equate the norms or demonstrate the same error relative
to the continuum. Algebraic error against a reference for the same discrete
problem does not measure discretization error either. The solver rejects loads
that have not converged.

## Analytical Hashin example

After installing GPU dependencies, add Matplotlib and run:

```bash
python -m pip install -e '.[examples]'
python examples/hashin_convergence.py
```

The command uses **CUDA and mixed precision** by default, solves GaNi and HEX8,
and generates one figure with three panels: a cross-section of the voxelized
geometry, bulk-modulus error and execution time. It retains matrices, audits,
iterations, versions and input hashes in `results.json`, and the curve in
`convergence.csv`. Each run creates a new directory under `results/hashin/`;
`--output` selects a directory that does not yet exist. For a small CPU check:

```bash
python examples/hashin_convergence.py --backend numpy --precision fp64 \
  --grids 8 14 --repeats 1
```

### Grid selection

Leave `--grid-policy auto` for standard use. `--grids` specifies requested sizes;
the policy selects the smallest allowed size greater than or equal to each
request. The console and JSON show both requested and actual sizes. Requests
that map to the same size are solved only once.

| Policy | Selection |
| --- | --- |
| `auto` | `odd-13` for GaNi and `even-13` for HEX8; default |
| `even` | Even sizes, with no prime-factor restriction |
| `odd` | Odd sizes, with no prime-factor restriction |
| `even-13` | Even sizes with prime factors no greater than 13 |
| `odd-13` | Odd sizes with prime factors no greater than 13 |

For example:

```bash
python examples/hashin_convergence.py --grid-policy odd-13 --grids 16 32 64
```

The `-13` policies use the factors **2, 3, 5, 7, 11 and 13**. They do not require
multiples of 13: 63 = 3² × 7 meets the condition. The rule is part of the package
and is shared by checks for generated CUDA FFTs. Solvers also check shared
memory: they may use library FFTs when the generated path does not support a grid.
This selection does not guarantee optimal timing.

The default requested sizes are 16, 24, 32, 48, 64, 96, 128 and 192. With `auto`,
GaNi selects 21, 25, 33, 49, 65, 99, 135 and 195; HEX8 retains the requested sizes.
Odd GaNi grids allow comparisons with the external FFTHomPy adapter; this example
does not run that comparator. Generated HEX8 FFTs require an even final axis:
choosing `odd` or `odd-13` for both methods allows that parity to be studied with
library FFTs in HEX8. Both methods retain the same continuous geometry, with
potentially different discretizations; timings do not represent a comparison at
equal error.

The general function is available to prepare any geometry:

```python
from cufhom.fft import select_grid

n = select_grid(128)  # 135: auto for GaNi
n_hex8 = select_grid(128, discretization="hex8")  # 128
n_odd = select_grid(17, "odd")  # 17; odd-13 would select 21
```

Resolution is selected **before voxelization**. `homogenize` preserves the input
image and does not change the resolution of an already discretized geometry.
The existing runner's measurement and plotting functions can be reused for other
public cases:

```python
from benchmarks.paper.run import run_convergence, plot_convergence

study, section, output = run_convergence("laminate", grids=(16, 32, 64))
plot_convergence(study, section, output / "convergence.png")
```

Without `reference_bulk`, the plot shows the change in modulus between grids.
An analytical reference must be added explicitly, as in the Hashin example;
other materials are not assigned an analytical solution.

### Reference and convergence criterion

The example reuses the public materials and radii in `benchmarks/paper/inputs/`.
For a sphere with a concentric core and coating, the hydrostatic reference from
[Hashin (1962)](https://doi.org/10.1115/1.3636446) is

$$
K_H=K_s+\frac{f(K_c-K_s)(K_s+4G_s/3)}
 {K_s+4G_s/3+(1-f)(K_c-K_s)}.
$$

Here `f = 0.14` is the core fraction within the coated sphere; `c` denotes the
core and `s` the coating. The surrounding matrix has bulk modulus
`K_H = 1.237735849056604`, making the sphere neutral under hydrostatic loading.
Only `K = sum(C[:3, :3])/9` is compared; this solution is not an analytical
reference for all stiffness components or for the shear modulus. The radial
derivation is also given in
[Milton, equation 7.11 and its derivation](https://www.math.utah.edu/~milton/TheoryCompositesNOPRINT.pdf).

The check records whether, on each method's finest grid, both the relative error
against `K_H` and the change from the previous grid are at most **0.1 %**. This is
an empirical check of those grids. It does not prove independence from any
subsequent refinement. Physical radii stay fixed: voxelization can produce
nonmonotonic errors. A successfully completed study may miss this target; the
JSON and console report the two states separately.

### Timing

Each point measures the complete `homogenize` call: material preparation, six
loads from zero, audits and stiffness assembly. CUDA is synchronized before and
after the timer. Voxel generation, imports and CUDA context creation are excluded.
The first call is recorded separately from the three default warm repetitions;
it may include compilation and cache preparation. The figure shows the median
and minimum–maximum range of warm repetitions, not confidence intervals. Method
order alternates between grid levels within a single process.

GaNi and HEX8 use different native residual norms. The figure also shows
analytical error to help interpret timing alongside the accuracy obtained.
Use the reproducibility protocols for controlled campaigns.

## Fibre geometries

Select the physical geometry, resolution and a new directory:

```bash
cufhom-generate --output results/geometry --vf .08 --ar 4 --grid 72
cufhom-generate --help
cufhom-generate --help-all
```

The `--box` and `--diameter` lengths use the same unit. `--grid` gives voxels per
axis; `--vf` is the target volume fraction; `--ar` is the length/diameter ratio.
Standard help shows physical options and their defaults. Full help adds
relaxation and proposal budgets and tolerances; these remain available to
existing commands.

Defaults are straight capsule-shaped fibres, `vf=0.15`, `ar=8`, `box=16`, diameter
1, a 96³ grid and two threads. `--fiber-model flexible` selects segmented fibres.
Straight fibres use A2 and A4 closure by default; flexible fibres use A2.
`--a2 a11 a22` specifies diagonal orientation with `a33=1-a11-a22`;
`--orientation-json` accepts full A2/A4 tensors.

For example, to request cylindrical fibres and anisotropic orientation:

```bash
cufhom-generate --output results/oriented --shape cylinder \
  --vf .08 --ar 4 --box 12 --grid 72 --a2 .6 .3
```

Generation and voxelization are audited separately. The output directory contains
the configuration, summary and accepted geometry. Orientation and penetration
tolerances are not equilibrium tolerances. Existing output directories are not
reused.

## Advanced controls and compatibility

There is no need to combine `dtype` and `working` when using `precision`. Those
parameters remain available to existing code. Contradictory combinations are
rejected. When `precision` is omitted, an `IndexedMaterial` retains its storage;
working mode and tolerance retain legacy defaults. For example, a prepared FP32
descriptor keeps `rtol=1e-6` unless explicitly overridden. Descriptors are not
rounded again to match a different requested mode.

`atol=0`, `maxiter=3000`, `storage="auto"`, `execution="optimized"` and
`evaluation="df64"` remain the defaults. Execution, residency and evaluation
controls support specialized studies; they are not needed to choose precision.
GaNi requires automatic memory planning.

`verify_tensor=True` retains fields and reevaluates the matrix on a CPU in FP64
at additional cost. `energy_rtol` changes the acceptance criterion to an energy
error estimate on CUDA. Both options are disabled by default; their results alone
do not certify rounding or error relative to the continuum.

The `solve_homogenization(parameters)` API remains available for oriented fibre
geometries, configuration files and field export. It retains historical keys such
as `solver_real_dtype` and `fft_backend`. The `precision` selector described here
belongs to `homogenize`.

## Paper campaigns

The seven microstructures, materials, protocols and comparators are in
[benchmarks/paper/](../benchmarks/paper/README.md). Warm calls solve all six loads
again from zero. Timing and memory are recorded by campaign; GPU profiles do not
replace uninstrumented timings. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for
CPU/CUDA steps and the distinction between new measurements and values reported
in the paper.
