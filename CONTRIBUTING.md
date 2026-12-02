# Contributing to CuFHom

Describe the problem and expected behaviour before proposing broad changes to
numerical formulations or data formats.

## Environment and checks

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m ruff check src core tests examples benchmarks tools
python -m ruff format --check src tests examples benchmarks tools
python -m pytest
python -m build
```

Use PEP 8 naming and formatting, and PEP 257 docstrings for public modules,
classes, functions and methods in original code. Document inputs, outputs, units,
tensor conventions and failures when they are not self-evident. Ruff applies the
rules configured in `pyproject.toml`; it does not replace a review of docstring
content. The incorporated core retains its original formatting and notices.

Include behavioural tests with analytical references or independent checks where
appropriate. Avoid depending on campaign data. The [testing guide](docs/TESTING.md)
describes CPU/GPU markers and explicit CUDA opt-in.

## Results and provenance

Reproducible campaigns are in [benchmarks/paper/](benchmarks/paper/README.md).
Preserve source and input hashes when changing a solver. Each run must write to a
new directory to preserve previous results. Run comparative benchmarks with no
other GPU workloads; record the environment, residuals and exact boundaries of
each timer.

Original code is distributed under the [MIT license](LICENSE). Preserve third-party
licenses and attributions, and document the terms for new external data or
materials. Reproducibility and distribution are described in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Versioning

We follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html):
`MAJOR.MINOR.PATCH`. `1.0.0` identifies the first stable public API; incompatible
changes increment `MAJOR`, compatible features increment `MINOR`, and compatible
fixes increment `PATCH`. Initial development uses `0.y.z`. A release retains its
identity: historical results keep the version that was actually executed.

## Public content

Contribute only to the linear software and its benchmarks. Keep manuscripts,
figures, measurement records and nonlinear research out of this repository and
its history. Redistributable inputs and protocols allow new results to be
generated and saved in ignored directories. Run
`python tools/check_public_tree.py --all` before pushing changes. Downloadable
archive exclusions do not protect Git history.
