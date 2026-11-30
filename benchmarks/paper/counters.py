"""Hardware counters (Nsight Compute) for paired CuFHom execution paths.

When counter access is restricted to administrators (NVIDIA driver option
RmProfilingAdminOnly=1), the collection step runs as root, once:

    sudo "$(command -v python)" -m benchmarks.paper.counters --output results/counters

(from the repository root). Every configuration runs in its own process under
``ncu`` on the two-phase cell (HEX8 192^3, GaNi 189^3) in FP32 at eta = 1e-5.
A first homogenize call compiles kernels outside the profiled range; the second,
complete six-load call is profiled inside the NVTX range ``measure``. Application
replay reruns the process for each metric pass, without cache flushing or clock
control, so L2 state between kernels is the natural one. Kernels are serialized
by the profiler, so summed kernel durations are not call times.

Configurations (process-local controls of ``ablations/controls.py``):

    gani_generated   CuFHom: generated slab-interleaved FFT pipeline
    gani_whole_grid  same generated kernels in whole-grid stages
    gani_cufft       cuFFT operator path
    hex8_stencil     CuFHom: homogeneous-node stencil, generated FFT preconditioning
    hex8_gather      preintegrated nodal gather at every node
    hex8_cufft       cuFFT preconditioner path

Outputs (owned by the repository owner): ``<config>.ncu-repz``, ``<config>.csv``
(raw per-kernel metrics), ``<config>.json`` (iterations, tensor, audits) and
``manifest.json``. ``python -m benchmarks.paper.counters --summarize <dir>``
aggregates them without root.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import pwd
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = {
    "gani_generated": ("gani", ()),
    "gani_whole_grid": ("gani", ("slabs",)),
    "gani_cufft": ("gani", ("library",)),
    "hex8_stencil": ("hex8", ()),
    "hex8_gather": ("hex8", ("gather",)),
    "hex8_cufft": ("hex8", ("library",)),
}
METRICS = [
    "gpu__time_duration.sum",
    "dram__bytes_op_read.sum",
    "dram__bytes_op_write.sum",
    "lts__t_bytes.sum",
    "lts__t_sectors.sum",
    "lts__t_sectors_lookup_hit.sum",
    "l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__maximum_warps_per_active_cycle_pct",
]
# Nsight Compute executable: CUFHOM_NCU, otherwise ``ncu`` on PATH.
NCU = Path(os.environ.get("CUFHOM_NCU") or shutil.which("ncu") or "ncu")


def child(config, target, n=None):
    """Compile in one call, then run the profiled six-load call in NVTX 'measure'."""
    import contextlib

    import cupy as cp
    import numpy as np
    from cufhom.fft import IndexedMaterial, homogenize
    from cufhom.fft.linear.common import isotropic_reference

    from .ablations.cumulative import install
    from .cases import prepare_case

    kind, controls = CONFIGS[config]
    n = n or (192 if kind == "hex8" else 189)
    index, table, _ = prepare_case("public", n)
    material = IndexedMaterial(index, table, dtype="float32")
    reference, _, _ = isotropic_reference(
        IndexedMaterial(index, table, dtype="float64").stiffness
    )
    counts = {}
    from collections import defaultdict

    counts = defaultdict(int)
    install(controls, counts)
    options = dict(
        discretization=kind,
        reference=reference,
        rtol=1e-5,
        working="float32",
        evaluation="df64",
    )
    with contextlib.redirect_stdout(io.StringIO()):
        homogenize(material, **options)
    cp.cuda.Device().synchronize()
    cp.cuda.nvtx.RangePush("measure")
    with contextlib.redirect_stdout(io.StringIO()):
        result = homogenize(material, **options)
    cp.cuda.Device().synchronize()
    cp.cuda.nvtx.RangePop()
    if not all(a["accepted"] for a in result["audits"]):
        raise RuntimeError("Fresh six-load audit failed")
    record = dict(
        config=config,
        discretization=kind,
        controls=list(controls),
        n=n,
        voxels=n**3,
        precision="fp32",
        eta=1e-5,
        iterations=result["iterations"],
        C=np.asarray(result["C"]).tolist(),
        execution=result["execution"],
        preconditioner_fft=[
            a["native"].get("preconditioner_fft") for a in result["audits"]
        ],
        instrumentation=dict(counts),
    )
    Path(target).write_text(json.dumps(record, indent=1) + "\n")


def report(output, config):
    """Return the exported report (compressed .ncu-repz in recent ncu versions)."""
    for suffix in (".ncu-repz", ".ncu-rep"):
        path = output / f"{config}{suffix}"
        if path.exists():
            return path
    return None


def export_csv(output, config):
    """Write the raw per-kernel page with locale-independent numbers."""
    raw = subprocess.run(
        [
            str(NCU),
            "--import",
            str(report(output, config)),
            "--csv",
            "--page",
            "raw",
            "--print-units",
            "base",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=dict(os.environ, LC_ALL="C", LANG="C"),
    ).stdout
    (output / f"{config}.csv").write_text(raw)


def collect(output, configs, n=None, resume=False):
    """Run every configuration under ncu (needs counter access) and hand files back."""
    if not NCU.exists():
        sys.exit(f"ncu not found at {NCU}; install Nsight Compute or set CUFHOM_NCU")
    if output.exists() and not resume:
        sys.exit(f"Use a new directory or --resume: {output}")
    owner = pwd.getpwuid(ROOT.stat().st_uid)
    output.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        CUFHOM_FUSED_COMPILE="sync",
        CUPY_CACHE_DIR=str(output / "cache/cupy"),
        CUFHOM_KERNEL_CACHE=str(output / "cache/dispatch.json"),
    )
    runtime = Path(sys.prefix) / "lib/python3.12/site-packages/nvidia/cuda_runtime"
    if not env.get("CUDA_PATH") and (runtime / "include/cuda_runtime.h").exists():
        env["CUDA_PATH"] = str(runtime)
    for config in configs:
        if resume and report(output, config) and (output / f"{config}.json").exists():
            print("kept", config, flush=True)
            export_csv(output, config)
            continue
        command = [
            str(NCU),
            "--target-processes",
            "all",
            "--replay-mode",
            "application",
            "--cache-control",
            "none",
            "--clock-control",
            "none",
            "--nvtx",
            "--nvtx-include",
            "measure/",
            "--metrics",
            ",".join(METRICS),
            "--export",
            str(output / config),
            "--force-overwrite",
            sys.executable,
            "-m",
            "benchmarks.paper.counters",
            "--child",
            config,
            "--target",
            str(output / f"{config}.json"),
        ]
        if n:
            command += ["--n", str(n)]
        print("running", config, flush=True)
        with (output / f"{config}.log").open("w") as log:
            subprocess.run(
                command,
                check=True,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        export_csv(output, config)
    (output / "manifest.json").write_text(
        json.dumps(
            dict(
                ncu=str(NCU),
                metrics=METRICS,
                configs={c: CONFIGS[c] for c in configs},
                replay="application",
                cache_control="none",
                clock_control="none",
                nvtx_range="measure",
                gpu=subprocess.run(
                    ["nvidia-smi", "-L"], capture_output=True, text=True
                ).stdout.strip(),
            ),
            indent=1,
        )
        + "\n"
    )
    shutil.rmtree(output / "cache", ignore_errors=True)
    for path in [output, *output.rglob("*")]:
        os.chown(path, owner.pw_uid, owner.pw_gid)
    print("done:", output)


def number(value):
    """Convert an Nsight Compute value to a float."""
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return float("nan")


# HEX8 nodal-action kernels; the remaining HEX8 kernels apply K0^+ and the Krylov updates.
NODAL = ("interior", "interface")


def kernel_rows(folder, config):
    """Kernel rows."""
    text = (folder / f"{config}.csv").read_text()
    rows = list(csv.DictReader(io.StringIO(text[text.index('"ID"') :])))
    return [r for r in rows if r.get("Kernel Name") and r["ID"].isdigit()]


def aggregate(rows, iterations, voxels):
    """Per-iteration, per-voxel quantities of a set of profiled kernels."""

    def s(metric):
        return sum(number(r[metric]) for r in rows)

    time_ns = s("gpu__time_duration.sum")
    dram = s("dram__bytes_op_read.sum") + s("dram__bytes_op_write.sum")

    def weight(metric):
        return (
            sum(number(r[metric]) * number(r["gpu__time_duration.sum"]) for r in rows)
            / time_ns
        )

    scale = 1 / (iterations * voxels)
    return dict(
        launches=len(rows),
        launches_per_iteration=len(rows) / iterations,
        kernel_time_s=time_ns * 1e-9,
        dram_bytes=dram,
        dram_bytes_per_iteration_per_voxel=dram * scale,
        dram_read_bytes=s("dram__bytes_op_read.sum"),
        dram_write_bytes=s("dram__bytes_op_write.sum"),
        global_request_bytes_per_iteration_per_voxel=(
            s("l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum")
            + s("l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum")
        )
        * scale,
        l2_bytes_per_iteration_per_voxel=s("lts__t_bytes.sum") * scale,
        l2_hit_rate=s("lts__t_sectors_lookup_hit.sum") / s("lts__t_sectors.sum"),
        shared_wavefronts=s("l1tex__data_pipe_lsu_wavefronts_mem_shared.sum"),
        achieved_dram_bandwidth_GBs=dram / time_ns,
        dram_throughput_pct_time_weighted=weight(
            "dram__throughput.avg.pct_of_peak_sustained_elapsed"
        ),
        sm_throughput_pct_time_weighted=weight(
            "sm__throughput.avg.pct_of_peak_sustained_elapsed"
        ),
        achieved_occupancy_pct_time_weighted=weight(
            "sm__warps_active.avg.pct_of_peak_sustained_active"
        ),
        theoretical_occupancy_pct_time_weighted=weight(
            "sm__maximum_warps_per_active_cycle_pct"
        ),
    )


def summarize_config(folder, config):
    """Whole profiled call and, for HEX8, its nodal-action / K0^+-Krylov split."""
    rows = kernel_rows(folder, config)
    record = json.loads((folder / f"{config}.json").read_text())
    iterations, voxels = sum(record["iterations"]), record["voxels"]
    out = dict(
        iterations=iterations, voxels=voxels, call=aggregate(rows, iterations, voxels)
    )
    if record["discretization"] == "hex8":
        nodal = [r for r in rows if any(k in r["Kernel Name"] for k in NODAL)]
        rest = [r for r in rows if not any(k in r["Kernel Name"] for k in NODAL)]
        out.update(
            nodal_action=aggregate(nodal, iterations, voxels),
            preconditioner_krylov=aggregate(rest, iterations, voxels),
        )
    return out


def summarize(folder):
    """Aggregate per-kernel counters into per-call and per-iteration quantities."""
    out = {
        c: summarize_config(folder, c)
        for c in CONFIGS
        if (folder / f"{c}.csv").exists()
    }
    (folder / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--n", type=int, help="Explicit pilot grid")
    parser.add_argument("--summarize", type=Path)
    parser.add_argument(
        "--resume", action="store_true", help="Keep finished configurations"
    )
    parser.add_argument("--child", choices=CONFIGS, help=argparse.SUPPRESS)
    parser.add_argument("--target", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        return child(args.child, args.target, args.n)
    if args.summarize:
        return summarize(args.summarize)
    if not args.output:
        parser.error("--output or --summarize is required")
    return collect(args.output.resolve(), args.configs, args.n, args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
