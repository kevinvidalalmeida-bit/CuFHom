"""Device-memory peak of the FANS reference calls (PyTorch caching allocator).

Supports the GTX 1050 Ti interpretation: whether a FANS FP64 call at
eta = 1e-6 fits the 4 GiB of dedicated GTX memory. Runs on the RTX 5070 Ti, one
fresh process per cell and grid, with the same adapter (external.fans) and
pinned UNO-CG source as the comparisons; records torch.cuda max allocated and
max reserved bytes over the call, which exclude the CUDA context and memory
outside the PyTorch allocator. Not a timing measurement.

    python -m benchmarks.paper.fans_memory --source external/UNOCG --output results/fans_memory
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASES = [
    "particles",
    "polycrystal",
    "gyroid",
    "random_short_fibres",
    "laminate",
    "hashin",
]
GRIDS = (64, 128, 192)
SOURCE = None  # UNO-CG checkout (--source); None uses the installed package


def child(case, n, target):
    """Run one configuration in this child process."""
    import torch

    from .cases import prepare_case
    from .external import fans

    index, table, _ = prepare_case(case, n)
    torch.zeros(1, device="cuda").sum()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    call = fans(index, table, 1e-6, source=SOURCE)
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    Path(target).write_text(
        json.dumps(
            dict(
                case=case,
                n=n,
                eta=1e-6,
                status=call["status"],
                iterations=call["iterations"],
                max_allocated=torch.cuda.max_memory_allocated() - base,
                max_reserved=torch.cuda.max_memory_reserved(),
                allocator=os.environ.get("PYTORCH_ALLOC_CONF", "default"),
                device_total=total,
                scope="PyTorch caching allocator only; excludes CUDA context and non-PyTorch allocations",
            ),
            indent=1,
        )
        + "\n"
    )


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--source", type=Path, help="UNO-CG checkout root (default: installed unocg)"
    )
    parser.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--target", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    global SOURCE
    SOURCE = args.source
    if args.child:
        return child(args.child[0], int(args.child[1]), args.target)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for n in GRIDS:
        for case in CASES:
            target = output / f"{case}_n{n}.json"
            if target.exists():
                continue
            env = dict(
                os.environ,
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            if case == "polycrystal" and n == 192:
                # As in the campaign: the default allocator runs out of the 16 GiB device.
                env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
            print(target.name, flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    __spec__.name,
                    "--child",
                    case,
                    str(n),
                    "--target",
                    str(target),
                    *(["--source", str(SOURCE)] if SOURCE else []),
                ],
                check=True,
                cwd=ROOT,
                env=env,
            )
    print("done:", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
