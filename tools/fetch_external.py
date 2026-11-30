"""Fetch the external reference solvers at their pinned revisions.

Clones UNO-CG (FANS preconditioner, PyTorch) and FFTHomPy into ``external/``
(ignored by Git) at the commits fixed in
``benchmarks/paper/protocols/external_sources.json``, with sparse checkouts of
their Python packages only. Existing checkouts are verified, not replaced.

    python tools/fetch_external.py
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINNED = json.loads(
    (ROOT / "benchmarks/paper/protocols/external_sources.json").read_text()
)
TARGETS = {"FANS_GPU": ("UNOCG", "unocg"), "FFTHomPy_CPU": ("FFTHomPy", "ffthompy")}


def git(*args, cwd=None):
    """Run git and return its standard output."""
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def main():
    """Command-line entry point."""
    for key, (folder, package) in TARGETS.items():
        repository, commit = PINNED[key]["repository"], PINNED[key]["commit"]
        target = ROOT / "external" / folder
        if not target.exists():
            print(f"cloning {repository} -> external/{folder}", flush=True)
            target.parent.mkdir(exist_ok=True)
            git(
                "clone",
                "--filter=blob:none",
                "--sparse",
                "--no-checkout",
                repository,
                str(target),
            )
            git("sparse-checkout", "set", package, cwd=target)
            git("checkout", "--detach", commit, cwd=target)
        head = git("rev-parse", "HEAD", cwd=target)
        if head != commit:
            sys.exit(
                f"external/{folder} is at {head}, expected {commit}; remove it or check out the pinned commit"
            )
        if not (target / package / "__init__.py").is_file():
            sys.exit(f"external/{folder}/{package} is missing")
        print(f"external/{folder}: {commit} ({PINNED[key]['license']})", flush=True)
    print(
        "FANS also needs CUDA-enabled PyTorch, h5py and einops; FFTHomPy needs NumPy and SciPy."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
