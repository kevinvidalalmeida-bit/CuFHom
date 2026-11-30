"""Exact memory peaks of the large-grid calls of the grid-scaling study.

Instrumented runs, separate from the timed scaling campaign; each condition
runs in a fresh process with the call options of the scaling study (two-phase
cell, eta = 1e-6, df64 evaluation, automatic residency) after one untimed call
that loads the cached kernels. Recorded per call:

  device_allocated_peak  maximum of the bytes held by live CuPy memory-pool
                         allocations, updated at every allocation and release
                         (cupy.cuda.MemoryHook), so transient maxima are not
                         missed; includes cuFFT work areas allocated by CuPy;
                         excludes the CUDA context, loaded modules and library
                         allocations outside the pool
  device_reserved_peak   maximum of the memory-pool reservation (total_bytes),
                         checked at every allocation
  pinned_live_peak       maximum of the bytes held by live pinned host
                         allocations (cupy.cuda.alloc_pinned_memory)
  host_rss_peak          VmHWM of the process after the call (process lifetime,
                         includes input preparation)
  device_used_before     global device use before the call (cudaMemGetInfo),
                         i.e. context, modules and other processes
  time_s                 call time with instrumentation (not a benchmark)

Host-device transfer volumes are not recorded.

    python -m benchmarks.paper.memory_peaks --output results/memory_peaks
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import time
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GRIDS = (384, 448, 512)


def vm(field):
    """Vm."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) * 1024
    return None


def child(n, disc, precision, target):
    """Run one configuration in this child process."""
    import cupy as cp
    from cufhom.fft import IndexedMaterial, homogenize
    from cufhom.fft.linear.common import isotropic_reference
    from cupy.cuda import memory_hook

    from .cases import prepare_case

    index, table, metadata = prepare_case("public", n)
    reference, _, _ = isotropic_reference(
        IndexedMaterial(index, table, dtype="float64").stiffness
    )
    options = dict(
        discretization=disc,
        backend="cupy",
        working="float64" if precision == "fp64" else "float32",
        reference=reference,
        rtol=1e-6,
        atol=0.0,
        maxiter=3000,
        evaluation="df64",
    )
    pool = cp.get_default_memory_pool()

    def call():
        material = IndexedMaterial(index, table, dtype="float64")
        with contextlib.redirect_stdout(io.StringIO()):
            return homogenize(material, **options)

    if os.environ.get("CUFHOM_MEMORY_WARMUP", "1") != "0":
        call()  # loads the cached kernels; not recorded
    # Release what the untimed call retains (cuFFT plans and pool blocks), so
    # that the residency planner sees the free memory of a fresh process.
    cp.fft.config.get_plan_cache().clear()
    pool.free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()

    state = dict(live=0, peak=0, reserved=0)

    class Hook(memory_hook.MemoryHook):
        name = "peak"

        def malloc_postprocess(self, **kw):
            state["live"] += kw["mem_size"]
            state["peak"] = max(state["peak"], state["live"])
            state["reserved"] = max(state["reserved"], pool.total_bytes())

        def free_postprocess(self, **kw):
            state["live"] -= kw["mem_size"]

    pinned = dict(live=0, peak=0)
    original = cp.cuda.alloc_pinned_memory

    def tracked(size):
        memory = original(size)
        pinned["live"] += size
        pinned["peak"] = max(pinned["peak"], pinned["live"])
        weakref.finalize(
            memory.mem, lambda: pinned.__setitem__("live", pinned["live"] - size)
        )
        return memory

    cp.cuda.alloc_pinned_memory = tracked
    import cupyx._pinned_array as pa

    if hasattr(pa, "cupy"):
        pa.cupy.cuda.alloc_pinned_memory = tracked
    free, total = cp.cuda.runtime.memGetInfo()
    cp.cuda.Device().synchronize()
    begin = time.perf_counter()
    with Hook():
        result = call()
    cp.cuda.Device().synchronize()
    elapsed = time.perf_counter() - begin
    assert all(a["accepted"] for a in result["audits"])
    Path(target).write_text(
        json.dumps(
            dict(
                n=n,
                discretization=disc,
                precision=precision,
                voxels=n**3,
                iterations=result["iterations"],
                device_allocated_peak=state["peak"],
                device_reserved_peak=state["reserved"],
                pinned_live_peak=pinned["peak"],
                host_rss_peak=vm("VmHWM"),
                device_used_before=total - free,
                device_total=total,
                time_s=elapsed,
                residency=result.get("memory"),
                input_index_sha256=metadata["index_sha256"],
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
    parser.add_argument("--child", nargs=3, help=argparse.SUPPRESS)
    parser.add_argument("--target", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        n, disc, precision = args.child
        return child(int(n), disc, precision, args.target)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for n in GRIDS:
        for disc in ("hex8", "gani"):
            for precision in ("fp64", "mixed"):
                target = output / f"n{n}_{disc}_{precision}.json"
                if not target.exists():
                    print(target.name, flush=True)
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            __spec__.name,
                            "--child",
                            str(n),
                            disc,
                            precision,
                            "--target",
                            str(target),
                        ],
                        check=True,
                        cwd=ROOT,
                        env=dict(os.environ, CUFHOM_FUSED_COMPILE="sync"),
                    )
    print("done:", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
