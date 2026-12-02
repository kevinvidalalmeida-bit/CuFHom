# Implementation ablations

```bash
python -m benchmarks.paper.ablations --pair hex_stencil --dry-run
CUFHOM_FUSED_COMPILE=sync python -m benchmarks.paper.ablations \
  --pair hex_stencil --precision fp64 --output results/ablations/stencil_fp64
```

AB/BA order alternates across three paired sessions; each arm uses its own
process, one warm-up and five warm calls. Material and reference preparation
take place outside the ablation timer. Audits, tensors, counts and counters
confirming that the variant actually ran are retained. `summary.json` reports
variant/control ratios for each session and their range.

| Pair | Control / variant |
| --- | --- |
| `hex_stencil` | Production / general gather at all nodes. |
| `hex_krylov` | Production / separate Krylov passes. |
| `hex_parseval` | Separate Krylov / additional spatial product. |
| `hex_inverse` | Stored / reconstructed inverse; FP64 only. |
| `hex_fft`, `gani_fft` | Production / library FFT path. |
| `gani_krylov` | Production / separate vector updates. |
| `gani_krylov_energy` | Production / separate Krylov and energy operations. |
| `gani_energy` | Separate vectors / separate vectors and energy. |
| `gani_slabs` | Production / same kernels, staged slab scheduling. |
| `gani_reference` | Standard reference / 2μ₀I tensor. Changes the preconditioner. |
| `gani_loads` | Reused phase spectra / six directly transformed load components. FP64, mixed or FP32. |
| `hex_evaluation`, `gani_evaluation` | Fresh df64 / IEEE FP64 evaluation, keeping FP32 iterations and FP64 accumulation; mixed precision only. |

Evaluation pairs reject other precision modes to avoid accidentally comparing
two equivalent FP64 paths. Each audit retains the arithmetic actually used.
The load pair checks `phase_spectra_rhs` for all six loads in both arms; it fails
if the control does not reuse spectra or if the variant still reuses them.
Before reporting ratios, the summary checks matching inputs and, except for the
pair studying the reference, matching references; it also checks physical
acceptance and finite matrices. It retains all six counts and residuals per call
and the tensor differences.

```bash
CUFHOM_FUSED_COMPILE=sync python -m benchmarks.paper.ablations \
  --pair gani_loads --precision mixed --n 21 --sessions 1 \
  --output results/ablations/pilot_gani_loads
CUFHOM_FUSED_COMPILE=sync python -m benchmarks.paper.ablations \
  --pair hex_evaluation --precision mixed --n 24 --sessions 1 \
  --output results/ablations/pilot_hex_evaluation
```

These small sizes check controls and acceptance; they do not reproduce historical
timings. Omitting `--n` selects 189³/192³ for new measurements.

`--n 24` (HEX8) or `--n 21` (GaNi) requests an explicit pilot. Variants use private
interfaces and changes local to each process; they never modify the installed
solver. They must fail if those interfaces change. Some controls change several
operations and may alter iteration counts: the entire ratio is not attributed to
a single instruction, and factors are not multiplied. The staged GaNi path with
cuFFT and the slab scheduling control are distinct. GPU event profiles complement
these measurements; their timings do not replace the duration of a complete call.

## Organization and outputs

All ablation code is in this directory: `__init__.py` contains the runner and
validation, `controls.py` contains variants local to each process, and
`__main__.py` provides the command entry point. The production solver is not
modified.

Run commands from the repository root. Omitting `--output` creates a new directory
under `results/ablations/` with the pair, precision and a unique identifier.
Explicit output paths must also be new. Outputs are ignored by Git and contain
JSON timing records, 6×6 matrices, counts and audits; volumetric fields are not
exported. Keep new measurements separate from historical campaigns and measure
performance with no other GPU workloads. The runner uses synchronous compilation
by default to finish warm-up before measured calls; it records any explicit
environment configuration.

The paper's table uses archived historical measurements. The archive names
`hex_gather`, `gani_slab_order`, `hex_ieee` and `gani_ieee` correspond to
`hex_stencil`, `gani_slabs`, `hex_evaluation` and `gani_evaluation` in this runner.
The `gani_krylov` and `gani_reference` pairs are available for new extensions;
their presence in the runner does not imply that they have entries in the
historical table. The reference control changes the preconditioner and records
`reference_changed=true`, preserving the same physical problem.

## Cumulative internal reference

`python -m benchmarks.paper.ablations.cumulative --output <new-dir>` measures an
unoptimized internal reference using the same protocol (HEX8: staged Gauss-point
action and cuFFT; GaNi: cuFFT with directly transformed loads), then adds one
optimization per step in a fixed order through to CuFHom FP64 and mixed precision.
Each level checks that its controls were executed.
