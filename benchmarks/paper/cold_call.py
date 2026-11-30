"""One cold CuFHom call: fresh process, private empty application caches.

Same clock boundary as ``benchmarks/paper/run.py`` (fresh material descriptor,
six zero-start solves, native fresh audits and corrected assembly included;
imports, CUDA context, input loading and reference selection excluded), plus
synchronous compilation of every kernel from empty CuPy/CuFHom disk caches,
as in ``benchmarks/paper/cold_scaling.py``. The CUDA driver cache is retained.
No CuPy kernel runs before the clock. Writes one new JSON record.

With ``--reuse-cache`` the same code times a first call: a new process that
reuses the cache filled by the preceding cold call, so nothing compiles.

    python -m benchmarks.paper.cold_call --case particles --disc hex8 \
        --precision fp64 --grid 192 --eta 1e-6 --session 1 \
        --cache results/cold_cells/caches/six/x --output results/cold_cells/six/x.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import sysconfig
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--case", required=True)
    parser.add_argument("--disc", choices=("hex8", "gani"), required=True)
    parser.add_argument("--precision", choices=("fp64", "mixed", "fp32"), required=True)
    parser.add_argument("--grid", type=int, required=True)
    parser.add_argument("--eta", type=float, required=True)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reuse-cache",
        action="store_true",
        help="first call: reuse the cache filled by the preceding cold call (nothing may compile)",
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    if args.reuse_cache:
        if not any(p.is_file() for p in args.cache.rglob("*")):
            parser.error("--reuse-cache needs the cache of a completed cold call")
    else:
        args.cache.mkdir(parents=True, exist_ok=False)
        (args.cache / "cupy").mkdir()
    os.environ.update(
        CUPY_CACHE_DIR=str(args.cache / "cupy"),
        CUFHOM_KERNEL_CACHE=str(args.cache / "dispatch.json"),
        CUFHOM_FUSED_COMPILE="sync",
    )
    runtime = Path(sysconfig.get_path("purelib")) / "nvidia/cuda_runtime"
    if (
        not os.environ.get("CUDA_PATH")
        and (runtime / "include/cuda_runtime.h").exists()
    ):
        os.environ["CUDA_PATH"] = str(runtime)

    from benchmarks.paper.cases import prepare_case
    from benchmarks.paper.run import (
        MemorySampler,
        digest,
        environment,
        host_memory,
        plain,
        strict_record,
    )

    point = dict(
        case=args.case,
        discretization=args.disc,
        precision=args.precision,
        n=args.grid,
        eta=args.eta,
        session=args.session,
        regime="first" if args.reuse_cache else "cold",
    )
    record = dict(point=point, status="running", cache=str(args.cache))
    try:
        import cupy as cp
        from cufhom.fft import IndexedMaterial, homogenize
        from cufhom.fft.linear.common import isotropic_reference

        record["environment"] = environment()
        cp.cuda.runtime.free(0)  # context only; no kernel that could fill the cache
        cp.cuda.Device().synchronize()
        index, table, inputs = prepare_case(args.case, args.grid)
        dtype = "float32" if args.precision == "fp32" else "float64"
        working = "float64" if args.precision == "fp64" else "float32"
        nominal = IndexedMaterial(index, table, dtype="float64")
        reference, bulk, shear = isotropic_reference(nominal.stiffness)
        record.update(
            inputs=inputs,
            input_hashes=dict(index=digest(index), stiffness_nominal=digest(table)),
            timing_boundary="imports/context and input loading, reference selection excluded; fresh material descriptor construction, synchronous kernel compilation from empty application caches, six solves from zero, native fresh audits and corrected assembly included; synchronized GPU",
            cache_policy="private empty application caches per process; CUDA driver cache retained; no kernel before the clock",
        )
        before = [
            str(p.relative_to(args.cache)) for p in args.cache.rglob("*") if p.is_file()
        ]
        record["application_cache_files_before"] = before
        if before and not args.reuse_cache:
            raise RuntimeError("Application cache populated before the cold clock")
        cp.cuda.Device().synchronize()
        with MemorySampler(cp) as sampler:
            begin = time.perf_counter()
            material = IndexedMaterial(index, table, dtype=dtype)
            with contextlib.redirect_stdout(io.StringIO()):
                result = homogenize(
                    material,
                    discretization=args.disc,
                    backend="cupy",
                    working=working,
                    reference=reference,
                    rtol=args.eta,
                    evaluation="df64",
                    maxiter=3000,
                    atol=0.0,
                )
            cp.cuda.Device().synchronize()
            elapsed = time.perf_counter() - begin
        if len(result["audits"]) != 6 or not all(
            a["accepted"] for a in result["audits"]
        ):
            raise RuntimeError("Six fresh physical acceptance audits required")
        record.update(
            status="accepted",
            time_s=elapsed,
            iterations=result["iterations"],
            mean_updates=float(np.mean(result["iterations"])),
            audits=result["audits"],
            C_corrected=result["C"],
            execution=result["execution"],
            residency=result.get("memory"),
            precision_contract=result["precision_contract"],
            memory_measurement=sampler.report(),
            host_memory_after=host_memory(),
        )
    except Exception as error:  # preserved, never retried silently
        record.update(
            status="failed", error=repr(error), traceback=traceback.format_exc()
        )
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    record["application_cache_files_after"] = [
        str(p.relative_to(args.cache)) for p in args.cache.rglob("*") if p.is_file()
    ]
    if args.reuse_cache and record["status"] == "accepted":
        new = {
            f for f in record["application_cache_files_after"] if f.endswith(".cubin")
        } - {
            f
            for f in record.get("application_cache_files_before", [])
            if f.endswith(".cubin")
        }
        record["kernels_compiled_in_call"] = sorted(new)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(
            strict_record(record), stream, indent=2, default=plain, allow_nan=False
        )
    return 0 if record["status"] == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
