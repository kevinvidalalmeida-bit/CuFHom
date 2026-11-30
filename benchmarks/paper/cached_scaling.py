"""First CuFHom calls of the grid-scaling study, with kernels already cached.

Run after ``cold_scaling`` has completed its 96 native cold calls: each first
call runs in a new process on a private copy of the cache filled by the
matching cold call, so nothing compiles inside the clock. The six odd GaNi
grids matched to FFTHomPy (63^3 to 245^3) receive their own untimed seed process
before each measured process. External solvers are run separately
(``external_call --sample-memory``).

    python -B -m benchmarks.paper.cached_scaling --cold results/cold_scaling \
        --output results/cached_scaling
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from benchmarks.paper.cases import prepare_case  # noqa: E402
from benchmarks.paper.cold_scaling import GRIDS, conditions, dump, name  # noqa: E402
from benchmarks.paper.run import MemorySampler, digest, environment, host_memory  # noqa: E402

ODD_GRIDS = (63, 99, 125, 165, 189, 245)


def read_source_hashes(path):
    """Read file digests, excluding the JSON encoder's metadata field."""
    values = json.loads(path.read_text())
    values.pop("nonfinite_native_metadata_encoded_as_null", None)
    return values


def points():
    """Include all native curves and every odd-grid native speed-up control."""
    result = []
    for session in range(1, 4):
        result.extend(
            dict(p, role="native")
            for p in conditions(GRIDS, 3)
            if p["session"] == session
        )
        result.extend(
            dict(
                n=n,
                discretization="gani",
                precision="fp64",
                session=session,
                role="matched_gani",
            )
            for n in ODD_GRIDS
        )
    return result


def worker(point, destination, cache, seed=False):
    """Time cached calls using the descriptor-excluded cold-call boundary."""
    os.environ.update(
        CUPY_CACHE_DIR=str(cache / "cupy"),
        CUFHOM_KERNEL_CACHE=str(cache / "dispatch.json"),
        CUFHOM_FUSED_COMPILE="sync",
    )
    runtime = Path(sysconfig.get_path("purelib")) / "nvidia/cuda_runtime"
    if (
        not os.environ.get("CUDA_PATH")
        and (runtime / "include/cuda_runtime.h").exists()
    ):
        os.environ["CUDA_PATH"] = str(runtime)
    record = dict(
        point=point,
        status="running",
        cache=str(cache),
        case="public",
        calls=[],
        seed_only=seed,
    )
    try:
        import cupy as cp
        from cufhom.fft import IndexedMaterial, homogenize
        from cufhom.fft.linear.common import isotropic_reference

        record["environment"] = environment()
        cp.cuda.runtime.free(0)
        cp.cuda.Device().synchronize()
        index, table, inputs = prepare_case("public", point["n"])
        material = IndexedMaterial(index, table, dtype="float64")
        reference, bulk, shear = isotropic_reference(material.stiffness)
        record.update(
            inputs=inputs,
            input_hashes=dict(
                index=digest(index), stiffness=digest(material.stiffness)
            ),
            reference=dict(matrix=reference, bulk=bulk, shear=shear),
            timing_boundary="host index/table, material descriptor, reference selection, imports and CUDA context excluded; synchronized homogenize with in-call setup, six zero-start solves, native fresh audits, corrected assembly and host tensor return included",
            cache_policy="fresh process with private application caches populated by a separate cold/seed process; CUDA driver cache retained",
        )
        files_before = [
            str(p.relative_to(cache)) for p in cache.rglob("*") if p.is_file()
        ]
        record["application_cache_files_before"] = files_before
        if bool(files_before) == seed:
            raise RuntimeError(
                "Seed cache must be empty; measured first-call cache must be populated"
            )
        for repetition in range(1):
            host_before = host_memory()
            cp.cuda.Device().synchronize()
            with MemorySampler(cp) as sampler:
                start = time.perf_counter()
                with contextlib.redirect_stdout(io.StringIO()) as captured:
                    result = homogenize(
                        material,
                        discretization=point["discretization"],
                        backend="cupy",
                        working="float64"
                        if point["precision"] == "fp64"
                        else "float32",
                        reference=reference,
                        rtol=1e-6,
                        atol=0.0,
                        maxiter=3000,
                        evaluation="df64",
                    )
                cp.cuda.Device().synchronize()
                elapsed = time.perf_counter() - start
            audits = result["audits"]
            tensor = np.asarray(result["C"])
            if len(audits) != 6 or not all(
                a["accepted"] and a["relative"] <= 1e-6 for a in audits
            ):
                raise RuntimeError("All six fresh residual checks must pass")
            if (
                tensor.shape != (6, 6)
                or not np.isfinite(tensor).all()
                or np.linalg.eigvalsh(tensor).min() <= 0
            ):
                raise RuntimeError("Invalid six-load tensor")
            record["calls"].append(
                dict(
                    state="seed" if seed else "first",
                    time_s=elapsed,
                    eta=1e-6,
                    C_corrected=tensor,
                    C_direct=result.get("C_stress"),
                    audits=audits,
                    iterations=result["iterations"],
                    mean_updates=float(np.mean(result["iterations"])),
                    precision_contract=result["precision_contract"],
                    execution=result["execution"],
                    residency=result.get("memory"),
                    memory_measurement=sampler.report(),
                    host_memory_before=host_before,
                    host_memory_after=host_memory(),
                    solver_stdout=captured.getvalue(),
                )
            )
        record["status"] = "accepted"
    except Exception as error:
        record.update(
            status="failed", error=repr(error), traceback=traceback.format_exc()
        )
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    record["application_cache_files_after"] = [
        str(p.relative_to(cache)) for p in cache.rglob("*") if p.is_file()
    ]
    dump(destination, record)
    return int(record["status"] != "accepted")


def main():
    """Run independent first-call sessions serially without altering cold caches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker-json", help=argparse.SUPPRESS)
    parser.add_argument("--cache", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--seed-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_json:
        return worker(
            json.loads(args.worker_json), args.output, args.cache, args.seed_only
        )
    planned = points()
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    native=96,
                    matched_gani=18,
                    measured_processes=len(planned),
                    warm_calls_per_process=0,
                    external_solvers_executed=False,
                    points=planned,
                ),
                indent=2,
            )
        )
        return 0
    cold, output = args.cold.resolve(), args.output.resolve()
    state = json.loads((cold / "state.json").read_text())
    if state["status"] != "complete" or len(state["accepted_records"]) != 96:
        parser.error(
            "Finish the 96 native cold calls before launching the cached campaign"
        )
    source_hashes = read_source_hashes(cold / "source_sha256.json")
    source_hashes[str(Path(__file__).resolve().relative_to(ROOT))] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    for relative, expected in source_hashes.items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            parser.error(f"Source differs from the cold campaign: {relative}")
    if output.exists() and not args.resume:
        parser.error("Use a new output directory or --resume")
    if not output.exists():
        output.mkdir(parents=True)
        for folder in ("records", "logs", "caches", "seeds"):
            (output / folder).mkdir()
        shutil.copy2(__file__, output / "cached_scaling.py")
        dump(output / "source_sha256.json", source_hashes)
        dump(
            output / "protocol.json",
            dict(
                points=planned,
                sessions=3,
                warm_calls=0,
                cold_source=str(cold),
                native_conditions=32,
                matched_gani_conditions=6,
                cache="private copy of matching cold cache; odd grids use a separate seed process",
                timing="same descriptor-excluded boundary as cold campaign",
                external_solvers_executed=False,
            ),
        )
    elif json.loads((output / "protocol.json").read_text())["points"] != planned:
        parser.error("Resume protocol differs")
    elif read_source_hashes(output / "source_sha256.json") != source_hashes:
        parser.error("Resume sources differ")
    accepted, failed = [], []
    for index, point in enumerate(planned, 1):
        stem = name(point)
        previous = sorted((output / "records").glob(stem + "_attempt*.json"))
        valid = [
            p for p in previous if json.loads(p.read_text())["status"] == "accepted"
        ]
        if valid:
            accepted.append(str(valid[0].relative_to(output)))
            continue
        identifier = f"{stem}_attempt{len(previous) + 1:02d}"
        cache = output / "caches" / identifier
        destination = output / "records" / (identifier + ".json")
        print(f"[{index}/{len(planned)}] {identifier} ({point['role']})", flush=True)
        if point["role"] == "native":
            original = next(
                json.loads((cold / r).read_text())
                for r in state["accepted_records"]
                if json.loads((cold / r).read_text())["point"]
                == {k: v for k, v in point.items() if k != "role"}
            )
            shutil.copytree(original["cache"], cache)
        else:
            (cache / "cupy").mkdir(parents=True)
        common = [
            sys.executable,
            "-B",
            "-m",
            "benchmarks.paper.cached_scaling",
            "--cold",
            str(cold),
            "--worker-json",
            json.dumps(point),
            "--cache",
            str(cache),
        ]
        seed_ok = True
        if point["role"] == "matched_gani":
            seed_record = output / "seeds" / (identifier + ".json")
            with (output / "logs" / (identifier + "_seed.log")).open("x") as log:
                run = subprocess.run(
                    [*common, "--seed-only", "--output", str(seed_record)],
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            seed_ok = run.returncode == 0
        if seed_ok:
            with (output / "logs" / (identifier + ".log")).open("x") as log:
                run = subprocess.run(
                    [*common, "--output", str(destination)],
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if (
                run.returncode == 0
                and destination.exists()
                and json.loads(destination.read_text())["status"] == "accepted"
            ):
                accepted.append(str(destination.relative_to(output)))
                print("  accepted first call", flush=True)
            else:
                failed.append(identifier)
                print("  failed; retained logs and record", flush=True)
        else:
            failed.append(identifier)
            print("  seed failed; retained log", flush=True)
        dump(
            output / "state.json",
            dict(
                status="running",
                completed=index,
                total=len(planned),
                accepted_records=accepted,
                failed_attempts_this_invocation=failed,
                updated_utc=datetime.now(timezone.utc).isoformat(),
            ),
        )
    dump(
        output / "state.json",
        dict(
            status="complete" if len(accepted) == len(planned) else "incomplete",
            completed=len(planned),
            total=len(planned),
            accepted_records=accepted,
            failed_attempts_this_invocation=failed,
            updated_utc=datetime.now(timezone.utc).isoformat(),
        ),
    )
    print(f"Accepted {len(accepted)}/{len(planned)} first-call sessions", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
