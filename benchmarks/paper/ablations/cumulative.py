"""Cumulative internal baseline: from unoptimized operations to full CuFHom.

Each level adds one CuFHom optimization to the previous level, on the
two-phase public cell (HEX8 192^3, GaNi 189^3), so that every component of the
single-substitution ablations appears as one step:

HEX8
  h0  staged Gauss-point action, library cuFFT preconditioner, FP64
  h1  + preintegrated element blocks with a nodal gather at every node
  h2  + homogeneous-node stencil
  h3  + generated FFT preconditioning with spectral product (Krylov passes separate)
  h4  + fused Krylov updates (CuFHom FP64)
  h5  + mixed precision, FP64 fresh residual evaluation
  h6  + df64 fresh residual evaluation (CuFHom mixed)
GaNi (compact compatible coordinates at every level)
  g0  library cuFFT route, six directly transformed loads, FP64
  g1  + reused phase spectra
  g2  + generated FFT pipeline in whole-grid stages (Krylov/energy separate)
  g3  + slab-interleaved execution
  g4  + fused Krylov and energy (CuFHom FP64)
  g5  + mixed precision, FP64 fresh residual evaluation
  g6  + df64 fresh residual evaluation (CuFHom mixed)

Every level runs in its own process with the ablation protocol: one call that
compiles kernels, then five synchronized six-load calls from zero; the level
time is their median. Sessions rotate the level order. Levels use the same
operator, reference, tolerance and fresh acceptance as CuFHom; controls are the
process-local ones of ``controls.py``. The installed solver is not modified.

    CUFHOM_FUSED_COMPILE=sync python -m benchmarks.paper.ablations.cumulative \
        --output results/ablations/cumulative
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

from ..run import ROOT, digest, environment, plain, strict_record

LEVELS = {
    "h0": ("hex8", "fp64", ("reference_operator", "library")),
    "h1": ("hex8", "fp64", ("library", "gather")),
    "h2": ("hex8", "fp64", ("library",)),
    "h3": ("hex8", "fp64", ("hex_krylov_separate",)),
    "h4": ("hex8", "fp64", ()),
    "h5": ("hex8", "mixed", ("ieee_evaluation",)),
    "h6": ("hex8", "mixed", ()),
    "g0": ("gani", "fp64", ("library", "direct_loads")),
    "g1": ("gani", "fp64", ("library",)),
    "g2": ("gani", "fp64", ("gani_energy", "slabs")),
    "g3": ("gani", "fp64", ("gani_energy",)),
    "g4": ("gani", "fp64", ()),
    "g5": ("gani", "mixed", ("ieee_evaluation",)),
    "g6": ("gani", "mixed", ()),
}


def install(controls, counts):
    """Install the process-local controls of one level."""
    from cufhom.fft.linear import coordinates, hex8_fused

    from . import controls as control

    for name in controls:
        if name == "library":
            coordinates.fused_supported = lambda *args: False
            hex8_fused.fused_pcg = lambda op: None
        elif name == "direct_loads":
            control.patch_gani_direct_loads(counts)
        elif name == "hex_krylov_separate":
            control.patch_hex8("krylov_separate", counts)
        elif name == "gani_energy":
            control.patch_gani_energy(counts)
        elif name == "gather":
            control.patch_hex8("gather", counts)
        elif name == "slabs":
            control.patch_gani_slabs(counts)
        elif name not in ("reference_operator", "ieee_evaluation"):
            raise ValueError(name)


def worker(level, target, n=None, calls=5):
    """Record one compiling call and ``calls`` synchronized six-load calls."""
    import cupy as cp
    from cufhom.fft import IndexedMaterial, homogenize
    from cufhom.fft.linear.common import isotropic_reference

    from ..cases import prepare_case

    kind, precision, controls = LEVELS[level]
    record = dict(
        level=level,
        discretization=kind,
        precision=precision,
        controls=list(controls),
        environment=environment(),
        status="running",
    )
    try:
        n = n or (192 if kind == "hex8" else 189)
        index, table, metadata = prepare_case("public", n)
        material = IndexedMaterial(index, table, dtype="float64")
        reference, _, _ = isotropic_reference(material.stiffness)
        counts = defaultdict(int)
        install(controls, counts)
        options = dict(
            discretization=kind,
            reference=reference,
            rtol=1e-6,
            working="float64" if precision == "fp64" else "float32",
            evaluation="float64"
            if precision == "fp64" or "ieee_evaluation" in controls
            else "df64",
        )
        if "reference_operator" in controls:
            options["execution"] = "reference"
        cp.zeros(1).sum()
        cp.cuda.Device().synchronize()
        record.update(
            n=n,
            inputs=metadata,
            input_hashes=dict(index=digest(index)),
            reference=reference,
            options={k: v for k, v in options.items() if k != "reference"},
            timing_boundary="material/reference built outside; synchronized six-load homogenize with fresh native audits and corrected assembly",
            calls=[],
        )
        for repetition in range(calls + 1):
            cp.cuda.Device().synchronize()
            begin = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                result = homogenize(material, **options)
            cp.cuda.Device().synchronize()
            elapsed = time.perf_counter() - begin
            if len(result["audits"]) != 6 or not all(
                a["accepted"] for a in result["audits"]
            ):
                raise RuntimeError("Fresh six-load audit failed")
            record["calls"].append(
                dict(
                    state="compile" if repetition == 0 else "recorded",
                    time_s=elapsed,
                    iterations=result["iterations"],
                    C=result["C"],
                    execution=result["execution"],
                    implementation=result.get("implementation"),
                    preconditioner_fft=[
                        a["native"].get("preconditioner_fft") for a in result["audits"]
                    ],
                    phase_spectra_rhs=[
                        a["native"].get("phase_spectra_rhs") for a in result["audits"]
                    ],
                    evaluation=[a.get("evaluation") for a in result["audits"]],
                    precision_contract=result["precision_contract"],
                )
            )
        check(level, record, counts)
        record.update(status="accepted", instrumentation=dict(counts))
    except Exception as error:
        record.update(
            status="failed", error=repr(error), traceback=traceback.format_exc()
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as stream:
        json.dump(
            strict_record(record), stream, default=plain, indent=2, allow_nan=False
        )
    return int(record["status"] != "accepted")


def check(level, record, counts):
    """Fail unless the requested controls were actually exercised."""
    kind, _, controls = LEVELS[level]
    calls = record["calls"]
    library = "library" in controls
    if kind == "hex8":
        ffts = {f for c in calls for f in c["preconditioner_fft"]}
        if library != (ffts == {"cufft"}):
            raise RuntimeError(f"HEX8 FFT path {ffts} does not match level {level}")
        staged = {c["execution"] for c in calls} == {"staged_quadrature"}
        if staged != ("reference_operator" in controls):
            raise RuntimeError("HEX8 operator does not match level")
        if "gather" in controls and counts["gather_launches"] == 0:
            raise RuntimeError("All-node gather was not exercised")
        if "hex_krylov_separate" in controls and counts["separate_iterations"] == 0:
            raise RuntimeError("Separate HEX8 Krylov passes were not exercised")
    expected = (
        "float64"
        if record["precision"] == "fp64" or "ieee_evaluation" in controls
        else "df64"
    )
    if not all(e.startswith(expected) for c in calls for e in c["evaluation"]):
        raise RuntimeError("Fresh evaluation arithmetic does not match level")
    if kind != "hex8":
        executions = {c["execution"] for c in calls}
        if library != (executions == {"library_fft"}):
            raise RuntimeError(
                f"GaNi execution {executions} does not match level {level}"
            )
        spectra = {s for c in calls for s in c["phase_spectra_rhs"]}
        if spectra != {"direct_loads" not in controls}:
            raise RuntimeError("GaNi load construction does not match level")
        if "slabs" in controls and counts["staged_actions"] == 0:
            raise RuntimeError("Whole-grid GaNi stages were not exercised")
        if (
            "gani_energy" in controls
            and counts["compiled_separate_energy_kernels"] == 0
        ):
            raise RuntimeError("Separate GaNi Krylov/energy kernels were not exercised")


def main():
    """Command-line entry point."""
    os.environ.setdefault("CUFHOM_FUSED_COMPILE", "sync")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=list(LEVELS))
    parser.add_argument(
        "--n", type=int, help="Explicit pilot grid (default: 192 HEX8, 189 GaNi)"
    )
    parser.add_argument("--level", choices=LEVELS, help=argparse.SUPPRESS)
    parser.add_argument("--target", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.level:
        return worker(args.level, args.target, args.n)
    if args.output.exists():
        raise FileExistsError(f"Use a new directory: {args.output}")
    args.output.mkdir(parents=True)
    times = defaultdict(list)
    for session in range(1, args.sessions + 1):
        shift = (session - 1) % len(args.levels)
        order = args.levels[shift:] + args.levels[:shift]
        if session % 2 == 0:
            order = order[::-1]
        for level in order:
            target = args.output / f"session{session}_{level}.json"
            command = [
                sys.executable,
                "-m",
                __spec__.name,
                "--output",
                str(args.output),
                "--level",
                level,
                "--target",
                str(target),
            ]
            if args.n:
                command += ["--n", str(args.n)]
            subprocess.run(command, check=True, cwd=ROOT)
            record = json.loads(target.read_text())
            if record["status"] != "accepted":
                raise RuntimeError(f"{target}: {record['error']}")
            times[level].append(
                statistics.median(
                    c["time_s"] for c in record["calls"] if c["state"] == "recorded"
                )
            )
    summary = {}
    for kind, prefix in (("hex8", "h"), ("gani", "g")):
        levels = [lv for lv in args.levels if lv.startswith(prefix)]
        base = f"{prefix}0"
        for level in levels:
            entry = dict(
                median_s=statistics.median(times[level]),
                range_s=[min(times[level]), max(times[level])],
                per_session_s=times[level],
            )
            if base in times:
                ratios = [b / t for b, t in zip(times[base], times[level])]
                entry.update(
                    speedup_vs_baseline=statistics.median(ratios),
                    speedup_range=[min(ratios), max(ratios)],
                )
            summary[level] = entry
    (args.output / "summary.json").write_text(
        json.dumps(
            dict(
                levels={
                    k: dict(discretization=v[0], precision=v[1], controls=list(v[2]))
                    for k, v in LEVELS.items()
                    if k in args.levels
                },
                results=summary,
                interpretation="cumulative levels in a fixed order; per-session paired ratios to the level-0 baseline; not confidence intervals",
            ),
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
