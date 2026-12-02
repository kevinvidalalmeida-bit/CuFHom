# Reproducing the linear experiments

The public code includes the library, its tests, CPU examples and a reproducible
campaign in `benchmarks/paper/`. It does not require manuscript files.

## Setup

```bash
python -m pip install -e '.[dev]'
python examples/smoke_cpu.py
python benchmarks/paper/run.py --dry-run
python benchmarks/paper/run.py --backend numpy --small --output results/smoke
```

`--small` checks the installation and inputs on small grids, without CUDA. The
complete campaign needs CuPy/CUDA and sufficient memory. Each run requires a new
directory and preserves failures and audits. New results do not overwrite previous
measurements or automatically replace those reported in the paper.

## Complete campaign with one command

```bash
python -m pip install -e '.[gpu,test]'
python tools/fetch_external.py
python -m benchmarks.paper.reproduce --dry-run
python -m benchmarks.paper.reproduce
```

`tools/fetch_external.py` downloads UNO-CG (FANS) and FFTHomPy at the revisions
pinned below; FANS also needs PyTorch with CUDA, h5py and einops.
`benchmarks.paper.reproduce` runs every stage in order, each task in its own
process, and resumes with the same command after interruption. The stages and
their modules are described in the
[campaign guide](../benchmarks/paper/README.md#complete-campaign-with-one-command).
The seven geometries are regenerated deterministically from
`benchmarks/paper/inputs/`; their hashes are in `geometry_checks.json`.

## Inputs and protocols

- `benchmarks/paper/inputs/`: geometries, materials and a compressed public image
  with a CC BY 4.0 license and provenance. Other grids are regenerated.
- `benchmarks/paper/protocols/`: grids, tolerances, precision modes and sessions.
- `benchmarks/paper/run.py`: six Mandel loads per call; separate first and warm
  calls, always starting from zero.
- [`benchmarks/paper/ablations/`](../benchmarks/paper/ablations/README.md): grouped
  implementation controls, run with `python -m benchmarks.paper.ablations`; new
  results are saved under `results/ablations/`.
- `benchmarks/paper/summarize.py`: CSV files and diagnostics for a new campaign.

The [campaign guide](../benchmarks/paper/README.md) documents each timer, residual
norm, precision mode and memory measurement. The two formulations use different
norms; the same tolerance does not imply the same physical error. Timings depend
on the hardware, environment and device load.

The standard API allows `precision="fp32"`, `"fp64"` or `"mixed"` and automatic
CPU/GPU detection, as explained in the [usage guide](USAGE.md). Performance runners
use explicit devices and precision modes in their protocols: `run.py` requires
CUDA by default and does not fall back to a CPU. Protocols retain their own
tolerances; changes to the standard API defaults do not alter them.

## Optional external references

The revisions used by the adapters are pinned in
[external_sources.json](../benchmarks/paper/protocols/external_sources.json).
To obtain only the code in ignored local checkouts:

```bash
git clone --filter=blob:none --sparse https://github.com/DataAnalyticsEngineering/UNOCG.git external/UNOCG
git -C external/UNOCG checkout 461f74f7a40f1c6c6d8ac053f6130428650a0133
git -C external/UNOCG sparse-checkout set unocg

git clone --filter=blob:none --sparse https://github.com/vondrejc/FFTHomPy.git external/FFTHomPy
git -C external/FFTHomPy checkout 2c23c80dd2cab46f1090103e613b4f886b3daac7
git -C external/FFTHomPy sparse-checkout set ffthompy
```

FANS here is UNOCG's `FansPreconditioner`, implemented in PyTorch. It needs neither
UNO weights nor training data. Install each reference's dependencies in its
benchmark environment; PyTorch needs CUDA for FANS and CUPTI for profiling.
Adapters accept `--source` and retain external revisions and hashes. FFTHomPy
restores legacy aliases within the process without editing upstream code.

## Distribution

The wheel contains the library and its licenses. The source distribution adds
tests, examples and compact inputs for reproducing experiments. Third-party data
and programs retain their licenses and attributions.

This public repository contains only the linear software and its benchmarks.
To export a snapshot of the latest commit:

```bash
python tools/export_public.py dist/cufhom-public.tar.gz
```

Before publishing changes, check all commits and tags:

```bash
python tools/check_public_tree.py --all
```

The check rejects reserved paths even in earlier commits. `export-ignore` rules
affect downloadable archives and do not remove content from Git history.
Reserved research material stays in a separate local checkout and is not sent
to this repository.
