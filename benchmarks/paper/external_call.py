"""One external reference call (FANS GPU or FFTHomPy CPU) in its own process.

Thin wrapper around ``benchmarks.paper.external`` that keeps the adapters
unchanged and records one first call in a fresh process:

* ``--contrast`` replaces the public two-phase material by E = (1, contrast),
  nu = (0.30, 0.30), as ``run.py`` does for the contrast protocol;
* ``--sample-memory`` (FANS) samples global device memory every 20 ms relative
  to the free memory after CUDA-context initialization, the metric CuFHom
  records as ``sampled_device_increment_bytes``. A CUDA out-of-memory error is
  then recorded as ``capacity_limit``.

Sources: ``--source`` (a checkout root), otherwise ``external/UNOCG`` or
``external/FFTHomPy`` beneath the repository when present, otherwise the
installed package. The pinned revisions are those of
``protocols/external_sources.json``. Writes one new JSON record; never
overwrites. Exit code 0 only when every load passes its true-residual check.

    python -m benchmarks.paper.external_call fans --case particles --grid 192 \
        --output results/external/particles_fans_fp64_n192_s1.json
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.paper import external as ext  # noqa: E402
from benchmarks.paper.cases import CASES, prepare_case  # noqa: E402
from benchmarks.paper.run import environment, isotropic, plain, strict_record  # noqa: E402

PINNED = ROOT / "benchmarks/paper/protocols/external_sources.json"
CHECKOUT = {"fans": "UNOCG", "ffthompy": "FFTHomPy"}


def default_source(solver):
    """Checkout beneath external/ when present; None selects the installed package."""
    path = ROOT / "external" / CHECKOUT[solver]
    return path if path.is_dir() else None


class TorchMemorySampler:
    """Sampled global device-memory increment around one FANS call."""

    def __init__(self, torch):
        self.torch, self.samples, self.stop = torch, [], threading.Event()

    def __enter__(self):
        """Start sampling."""
        self.torch.zeros(1, device="cuda").sum()
        self.torch.cuda.synchronize()
        self.baseline = self.torch.cuda.mem_get_info()[0]

        def sample():
            while not self.stop.is_set():
                self.samples.append(self.torch.cuda.mem_get_info()[0])
                self.stop.wait(0.02)

        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *unused):
        """Stop sampling."""
        self.stop.set()
        self.thread.join()

    def report(self):
        """Summary of the sampled memory."""
        return {
            "sampled_device_increment_bytes": max(
                0, self.baseline - min(self.samples, default=self.baseline)
            ),
            "samples": len(self.samples),
            "interval_requested_s": 0.02,
            "allocator_reserved_after_bytes": self.torch.cuda.memory_reserved(),
            "scope": "global device use relative to free memory after context initialization; "
            "sampled, not total process peak; sampling may perturb timing",
        }


def main(argv=None):
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("solver", choices=("fans", "ffthompy"))
    parser.add_argument("--case", choices=CASES, default="public")
    parser.add_argument("--grid", type=int, required=True)
    parser.add_argument("--eta", type=float, default=1e-6)
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--contrast", type=float)
    parser.add_argument("--session", type=int, default=1)
    parser.add_argument("--source", type=Path, help="Upstream checkout root")
    parser.add_argument(
        "--sample-memory", action="store_true", help="FANS: sample device memory"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    if args.solver == "fans" and args.precision != "fp64":
        parser.error(
            "FANS FP32 is excluded from the comparisons (see external.py --fans-fp32-limit)"
        )
    if args.contrast is not None and (args.case != "public" or not args.contrast > 0):
        parser.error("--contrast requires the public image and a positive value")
    if args.sample_memory and args.solver != "fans":
        parser.error("--sample-memory applies to FANS")
    source = args.source or default_source(args.solver)
    index, table, metadata = prepare_case(args.case, args.grid)
    if args.contrast is not None:
        full = np.stack([isotropic(1, 0.3), isotropic(args.contrast, 0.3)])
        i, j = np.triu_indices(6)
        table = full[:, i, j]  # packed upper triangle, as prepare_case returns
        assert np.array_equal(ext.unpack(table), full)
        metadata = dict(
            metadata, constituents={"E": [1, args.contrast], "nu": [0.3, 0.3]}
        )
    record = {
        "solver": args.solver,
        "precision": args.precision,
        "eta": args.eta,
        "contrast": args.contrast,
        "case": args.case,
        "n": args.grid,
        "session": args.session,
        "input": metadata,
        "environment": environment(),
        "external_source": None if source is None else str(source),
        "external_pinned": json.loads(PINNED.read_text()),
        "timing_scope": "host inputs already loaded; preparation through audited tensor "
        "(first call in a fresh process)",
        "calls": [],
    }
    sampler = None
    try:
        if args.solver == "fans":
            if args.sample_memory:
                import torch

                with TorchMemorySampler(torch) as sampler:
                    call = ext.fans(index, table, args.eta, source=source)
                call["memory_measurement"] = sampler.report()
            else:
                call = ext.fans(index, table, args.eta, source=source)
        else:
            call = ext.ffthompy(
                index, table, args.eta, source=source, precision=args.precision
            )
        call["state"] = "first"
        record["calls"].append(call)
        record["status"] = call["status"]
    except Exception as error:  # preserved, never retried silently
        oom = (
            "OutOfMemoryError" in type(error).__name__
            or "out of memory" in str(error).lower()
        )
        record.update(
            status="capacity_limit" if oom and args.sample_memory else "failed",
            error=repr(error),
            out_of_memory=oom,
        )
        if sampler is not None:
            record["memory_measurement"] = sampler.report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(
            strict_record(record), stream, indent=2, default=plain, allow_nan=False
        )
    return 0 if record["status"] == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
