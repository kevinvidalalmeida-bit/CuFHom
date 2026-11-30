"""First-call times of direct and residual-corrected assembly (two-phase cell).

Both assemblies use the same solver, tolerance and acceptance; direct
assembly (homogenize(assembly='direct')) skips the retention of completed
solutions and the residual contractions. Each condition runs in a fresh
process through benchmarks.paper.run.worker with the timing boundary of the
public assembly study (fresh material descriptor, six solves from zero, fresh
audits and assembly), with kernels already cached. Within each session the two
assemblies alternate per condition, and the condition order rotates between
sessions. An untimed process per condition first loads the cached kernels.

    CUFHOM_FUSED_COMPILE=sync python -m benchmarks.paper.direct_assembly \
        --output results/direct_assembly
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GRID = {"hex8": 192, "gani": 189}
ETAS = [10.0**-k for k in range(2, 9)]


def point(disc, precision, eta, session, assembly):
    """One worker point of the direct-assembly study."""
    return dict(
        case="public",
        discretization=disc,
        precision=precision,
        eta=eta,
        contrast=None,
        nu0=None,
        n=GRID[disc],
        session=session,
        backend="cupy",
        warm_calls=0,
        reference_eta=None,
        assembly=assembly,
    )


def launch(p, target):
    """Run one worker process."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.paper.run",
            "--worker-json",
            json.dumps(p),
            "--output",
            str(target),
        ],
        check=True,
        cwd=ROOT,
    )


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sessions", type=int, default=3)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    conditions = [(d, p, e) for d in GRID for p in ("fp64", "mixed") for e in ETAS]
    warm = output / "warmup"
    warm.mkdir(exist_ok=True)
    for d, p, e in conditions:
        target = warm / f"{d}_{p}_eta{e:.3e}.json"
        if not target.exists():
            launch(point(d, p, e, 0, "direct"), target)
    for session in range(1, args.sessions + 1):
        shift = (session - 1) * len(conditions) // args.sessions
        order = conditions[shift:] + conditions[:shift]
        for k, (d, p, e) in enumerate(order):
            pair = (
                ("corrected", "direct")
                if (k + session) % 2
                else ("direct", "corrected")
            )
            for assembly in pair:
                target = (
                    output
                    / f"public_{d}_{p}_n{GRID[d]}_eta{e:.3e}_{assembly}_s{session}.json"
                )
                if not target.exists():
                    print(target.name, flush=True)
                    launch(point(d, p, e, session, assembly), target)
    print("done:", output)


if __name__ == "__main__":
    main()
