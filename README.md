<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cufhom-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/cufhom-logo-light.svg">
    <img src="docs/assets/cufhom-logo-light.svg" alt="CuFHom" width="500">
  </picture>
</h1>

<p align="center"><strong>FFT homogenization of heterogeneous materials on CPUs and GPUs.</strong></p>

**CuFHom — CUDA Fourier Homogenization** computes the effective stiffness of
voxelized periodic solids. It solves six equilibrium problems in Mandel notation
using Fourier–Galerkin with numerical integration (**GaNi**) or fully integrated
trilinear hexahedral elements (**HEX8**).

[Installation](#installation) · [Quick start](#quick-start) ·
[Usage guide](docs/USAGE.md) · [Reproducibility](docs/REPRODUCIBILITY.md)

## Features

- **Two formulations:** GaNi and HEX8 share the same input of phase labels and
  elastic stiffness matrices, including anisotropic phases.
- **Three GPU precision modes:** FP32, FP64 and mixed precision, with freshly
  evaluated residuals and explicit acceptance checks for all six loads.
- **Periodic geometries:** straight or flexible fibres, with controls for volume
  fraction and orientation.
- **Reproducible experiments:** seven microstructures, protocols, and records of
  inputs, convergence, timing and memory.

## Installation

Requires **Python 3.11 or later**. To install from the repository:

```bash
git clone https://github.com/kevinvidalalmeida-bit/CuFHom.git
cd CuFHom
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in
PowerShell. The base installation includes NumPy, SciPy and Numba and runs on CPUs.

### Enable GPU support

With an NVIDIA GPU, a compatible driver and **CUDA Toolkit 12.x** installed:

```bash
python -m pip install -e '.[gpu]'
python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceCount(), 'GPUs available')"
```

The `gpu` extra installs CuPy 13 for CUDA 12; local validation used CuPy 13.6.
For other CUDA environments, see the
[CuPy installation guide](https://docs.cupy.dev/en/v13.6.0/install.html).
If CUDA libraries are installed through NVIDIA wheels, run
`source tools/env_gpu.sh` in the active environment to locate libraries and headers.

### Check the installation

```bash
python examples/smoke_cpu.py
cufhom-generate --help
```

The example compares the stiffness of a homogeneous material with its analytical
solution. CPU/GPU testing instructions are in [docs/TESTING.md](docs/TESTING.md).

## Quick start

The input is a 3D label image and a table of stiffness matrices for each phase:

```python
import numpy as np
from cufhom.fft import homogenize

# Two isotropic phases; moduli use the same stress units.
labels = np.indices((4, 4, 4)).sum(axis=0).astype(np.int32) % 2
C = 2 * np.eye(6)
C[:3, :3] += 1
stiffness = np.stack([C, 4 * C])

result = homogenize(labels, stiffness, precision="fp64")
print(result["C"])
print(result["backend"], result["precision"])
```

`result["C"]` is the effective 6 × 6 stiffness matrix, in the same units as the
input. The Mandel order is `(11, 22, 33, 23, 13, 12)`, with √2 normalization for
shear components. `result["audits"]` contains the six equilibrium checks, and
`result["iterations"]` contains their iteration counts.

| Selection | CPU | NVIDIA GPU | Material and solution / iterations |
| --- | --- | --- | --- |
| `precision="fp32"` | Yes | Yes | FP32 / FP32 |
| `precision="fp64"` | Yes | Yes | FP64 / FP64 |
| `precision="mixed"` | — | Yes | FP64 / FP32 |

The device is detected automatically. To require a GPU and use mixed precision:

```python
result = homogenize(labels, stiffness, backend="cupy", precision="mixed")
```

Without an explicit precision selection, unprepared inputs use FP64 on CPUs and
mixed precision on GPUs. GaNi is the default formulation;
`discretization="hex8"` selects HEX8. Tolerances, the reference material and memory
planning have default values. The [usage guide](docs/USAGE.md) explains the
options, conventions and interpretation of residuals.

## Examples

Run these commands from the repository root:

| Command | Description |
| --- | --- |
| `python examples/smoke_cpu.py` | Analytical validation on a CPU |
| `python examples/smoke_cpu.py --geometry` | Validation and straight/flexible fibre cells |
| `python examples/hashin_convergence.py` | Hashin on a GPU with mixed precision: one figure showing a cross-section, GaNi/HEX8 convergence and timing |
| `cufhom-generate --output results/geometry --vf .08 --ar 4 --grid 72` | Generate and audit a periodic geometry |

To obtain the complete Hashin figure with the CUDA environment described above:

```bash
python -m pip install -e '.[gpu,examples]'
python examples/hashin_convergence.py
```

This uses a GPU, mixed precision and automatic grid selection. It saves one figure
with a cross-section, convergence and timing, plus CSV/JSON data in a new directory
under `results/hashin/`. You can select `--precision fp64` or change grid selection
with `--grid-policy`; `auto` is sufficient to get started. The
[example guide](docs/USAGE.md#analytical-hashin-example) explains the options and
convergence criterion.

`cufhom-generate --help` shows common options; `--help-all` shows all controls.
Results are written to new directories.

## Reproduce the experiments

Inputs, protocols and runners are in
[benchmarks/paper/](benchmarks/paper/README.md). To check the protocol and solve
two small conditions on a CPU:

```bash
python benchmarks/paper/run.py --dry-run
python benchmarks/paper/run.py --backend numpy --small --output results/smoke
```

To run the complete campaign, stage by stage with automatic resumption, on an
NVIDIA GPU:

```bash
python -m pip install -e '.[gpu,test]'
python tools/fetch_external.py                 # Pinned FANS (UNO-CG) and FFTHomPy
python -m benchmarks.paper.reproduce --list    # Stages and task counts
python -m benchmarks.paper.reproduce           # Everything, one task at a time
```

Records are saved in `results/reproduce/`; `--only <stage>` runs a single stage,
and `--skip-external` skips the external comparators.

Complete campaigns use CUDA and retain all six audits, matrices, input and source
hashes, environment information and measurement boundaries. See the
[reproducibility guide](docs/REPRODUCIBILITY.md) and
[campaign protocols](benchmarks/paper/README.md) for new measurements.

## Structure

```text
src/
  geometry/       Geometry generation, voxelization and auditing
  materials/      Elasticity and Mandel conventions
  fft/linear/     GaNi and HEX8 solvers
  cli/            Geometry generation command
core/             Incorporated FFTHomPy core
examples/         Runnable examples
benchmarks/paper/  Reproducibility inputs and protocols
tests/            Numerical validation and integration tests
docs/             Guides and project logo
```

## Contributing

To install development tools:

```bash
python -m pip install -e '.[dev]'
python -m pytest -m 'not gpu and not slow'
```

[CONTRIBUTING.md](CONTRIBUTING.md) describes style checks, tests and packaging.
CUDA tests require an available GPU and `python -m pytest --gpu -m gpu`.

## License and citation

Original code uses the [MIT license](LICENSE). The incorporated core retains
its [license](core/LICENSE) and
[FFTHomPy attribution](third_party/ffthompy/README.md). External data retain
their [terms and provenance](benchmarks/paper/inputs/README.md).
To cite the software, see [CITATION.cff](CITATION.cff).
