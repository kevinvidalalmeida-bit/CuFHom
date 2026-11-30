"""Run the complete linear benchmark campaign, stage by stage, with one command.

    python -m benchmarks.paper.reproduce --list          # stages and task counts
    python -m benchmarks.paper.reproduce --dry-run       # what is done / pending
    python -m benchmarks.paper.reproduce                 # everything, in order
    python -m benchmarks.paper.reproduce --only verification six_native
    python -m benchmarks.paper.reproduce --skip-external # CuFHom only

Every task runs in its own process, one after another (never concurrently, so
GPU and CPU timings do not interfere), with single-threaded BLAS and
synchronous kernel compilation. A task is done when its record exists; failed
tasks leave their record (or a marker under ``markers/``) and are not retried
silently, so an interrupted campaign resumes where it stopped by running the
same command again. Source hashes are frozen at the first start; a resume
refuses to continue if a measured source changed.

Stages (default order):

  seed              unmeasured kernel-cache seeding for every specialization
  six_native        six cells, three grids, FP64/mixed (+ FP64 reference at
                    eta 1e-10) and FP32; first calls with cached kernels
  six_cold          the same conditions as cold calls (empty private caches)
  six_ext           FANS FP64 and FFTHomPy FP64/FP32 on the same cells and grids
  public            tolerance, assembly, FP32, public, contrast and reference
                    protocols on the two-phase image
  public_ext        external tolerance series (each stops at its first rejected
                    target) and contrast sweep
  fans_fp32_limit   FANS FP32 on the two-phase image at eta 10^-4.5 and 10^-5
  ablations         paired component ablations
  cumulative        cumulative internal baseline (one optimization per level)
  scaling_cold      cold calls 64^3..512^3 (benchmarks.paper.cold_scaling)
  scaling_cached    first calls on copies of those caches (cached_scaling)
  scaling_ext       FANS 64^3..256^3 and FFTHomPy 63^3..245^3 first calls
  verification      dense-system, rectangular-cell, Hashin and bound checks
  direct_assembly   paired first calls of direct and corrected assembly
  memory_peaks      instrumented memory peaks at 384^3..512^3
  df64_audit        df64 elementary operations and FP64 re-evaluation
  fans_memory       PyTorch allocator peaks of the FANS calls
  counters          Nsight Compute counters (opt-in: --only counters; needs
                    ncu and, where counters are restricted, root)

External solvers use ``external/UNOCG`` and ``external/FFTHomPy`` when present
(see docs/REPRODUCIBILITY.md for the pinned revisions), otherwise the installed
packages. A FANS call that runs out of device memory with the default PyTorch
allocator is kept and repeated once with ``expandable_segments:True``.

Records are written under ``--output`` (default ``results/reproduce``, ignored
by Git). Summaries: ``python benchmarks/paper/summarize.py <dir>`` and the
``--summarize`` options of the individual modules.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.paper.run import expand  # noqa: E402

PY = sys.executable
PROTOCOLS = ROOT / "benchmarks/paper/protocols"
CASES = [
    "particles",
    "polycrystal",
    "gyroid",
    "random_short_fibres",
    "laminate",
    "hashin",
]
GRID = {"hex8": [64, 128, 192], "gani": [63, 125, 189]}
SESSIONS = (1, 2, 3)
DECADES = [10.0**-k for k in range(1, 16)]
CONTRASTS = [1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]
ABLATIONS = {
    "hex_stencil": ("fp64", "mixed", "fp32"),
    "hex_fft": ("fp64", "mixed", "fp32"),
    "hex_krylov": ("fp64", "mixed", "fp32"),
    "hex_inverse": ("fp64",),
    "hex_parseval": ("fp64", "mixed", "fp32"),
    "hex_evaluation": ("mixed",),
    "gani_fft": ("fp64", "mixed", "fp32"),
    "gani_slabs": ("fp64", "mixed", "fp32"),
    "gani_krylov_energy": ("fp64", "mixed", "fp32"),
    "gani_loads": ("fp64", "mixed", "fp32"),
    "gani_energy": ("fp64", "mixed", "fp32"),
    "gani_evaluation": ("mixed",),
}
STAGES = [
    "seed",
    "six_native",
    "six_cold",
    "six_ext",
    "public",
    "public_ext",
    "fans_fp32_limit",
    "ablations",
    "cumulative",
    "scaling_cold",
    "scaling_cached",
    "scaling_ext",
    "verification",
    "direct_assembly",
    "memory_peaks",
    "df64_audit",
    "fans_memory",
    "counters",
]
OPT_IN = {"counters"}
EXTERNAL = {"six_ext", "public_ext", "fans_fp32_limit", "scaling_ext", "fans_memory"}
BASE_ENV = {
    "CUFHOM_FUSED_COMPILE": "sync",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}
FROZEN = [
    "src/**/*.py",
    "core/**/*.py",
    "benchmarks/paper/**/*.py",
    "benchmarks/paper/protocols/*.json",
    "benchmarks/paper/inputs/*",
]
EXPANDABLE = {"PYTORCH_ALLOC_CONF": "expandable_segments:True"}


def now():
    """Return the current UTC time in ISO format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def source_hashes():
    """SHA-256 of every measured source file."""
    hashes = {}
    for pattern in FROZEN:
        for path in sorted(ROOT.glob(pattern)):
            if "__pycache__" in path.parts or not path.is_file():
                continue
            hashes[str(path.relative_to(ROOT))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return hashes


def point_name(p):
    """Stable record name of a protocol point."""
    extra = ""
    if p["contrast"] is not None:
        extra += f"_chi{p['contrast']:g}"
    if p["nu0"] is not None:
        extra += f"_nu{p['nu0']:g}"
    return f"{p['case']}_{p['discretization']}_{p['precision']}_n{p['n']}_eta{p['eta']:.3e}{extra}_s{p['session']}"


def protocol_points(name):
    """Expand one protocol, interleaving its sessions."""
    protocol = json.loads((PROTOCOLS / f"{name}.json").read_text())
    # Interleave sessions: every condition of session 1 before any of session 2.
    return sorted(expand(protocol, "cupy", False), key=lambda p: p["session"])


class Builder:
    """Task list of the campaign; paths are relative to the output directory."""

    def __init__(self, out):
        self.out, self.tasks = out, []

    def add(
        self,
        stage,
        name,
        cmd,
        kind="file",
        out=None,
        done=None,
        timeout=3600,
        env=None,
        group=None,
        retry_env=None,
    ):
        """Append one task."""
        out = out or self.out / stage / f"{name}.json"
        self.tasks.append(
            dict(
                id=f"{stage}/{name}",
                stage=stage,
                kind=kind,
                cmd=cmd,
                out=out,
                done=done or out,
                timeout=timeout,
                env=env or {},
                group=group,
                retry_env=retry_env,
            )
        )

    def native(self, stage, point, name, timeout=3600):
        """Append one native run.py task."""
        out = self.out / stage / f"{name}.json"
        self.add(
            stage,
            name,
            [
                PY,
                str(ROOT / "benchmarks/paper/run.py"),
                "--worker-json",
                json.dumps(point),
                "--output",
                str(out),
            ],
            out=out,
            timeout=timeout,
        )

    def external(
        self,
        stage,
        solver,
        case,
        n,
        eta,
        precision,
        session,
        contrast=None,
        group=None,
        sample_memory=False,
        timeout=4 * 3600,
    ):
        """Append one external first-call task."""
        tag = (
            f"{case}_{solver}_{precision}_n{n}_eta{eta:.3e}"
            + (f"_chi{contrast:g}" if contrast is not None else "")
            + f"_s{session}"
        )
        out = self.out / stage / f"{tag}.json"
        cmd = [
            PY,
            "-m",
            "benchmarks.paper.external_call",
            solver,
            "--case",
            case,
            "--grid",
            str(n),
            "--eta",
            repr(eta),
            "--precision",
            precision,
            "--session",
            str(session),
            "--output",
            str(out),
        ]
        if contrast is not None:
            cmd += ["--contrast", repr(contrast)]
        if sample_memory:
            cmd.append("--sample-memory")
        self.add(
            stage,
            tag,
            cmd,
            out=out,
            timeout=timeout,
            group=group,
            retry_env=EXPANDABLE if solver == "fans" else None,
        )

    def directory(
        self, stage, name, cmd, done_name, timeout, fresh=False, resume_flag=None
    ):
        """Append one task that writes a directory."""
        out = self.out / stage / name
        self.add(
            stage,
            name,
            cmd + ["--output", str(out)],
            kind="fresh_dir" if fresh else "dir",
            out=out,
            done=out / done_name,
            timeout=timeout,
        )
        if resume_flag:
            self.tasks[-1]["resume_flag"] = resume_flag


def build_tasks(out):
    """Complete ordered task list of the campaign."""
    b = Builder(out)
    # Seed the persistent kernel cache (unmeasured) for every specialization.
    seen = set()
    for proto in (
        "six_cells",
        "six_cells_fp32",
        "tolerance",
        "assembly",
        "fp32",
        "contrast",
    ):
        for p in protocol_points(proto):
            key = (p["case"], p["discretization"], p["precision"], p["n"])
            if key in seen:
                continue
            seen.add(key)
            seed = dict(
                p,
                session=0,
                warm_calls=0,
                reference_eta=None,
                eta=1e-6 if p["precision"] != "fp32" else 1e-5,
            )
            b.native(
                "seed",
                seed,
                f"{p['case']}_{p['discretization']}_{p['precision']}_n{p['n']}",
            )
    for proto in ("six_cells", "six_cells_fp32"):
        for p in protocol_points(proto):
            b.native("six_native", p, point_name(p))
    for s in SESSIONS:
        for case in CASES:
            for disc in ("hex8", "gani"):
                for n in GRID[disc]:
                    for prec, eta in (("fp64", 1e-6), ("mixed", 1e-6), ("fp32", 1e-5)):
                        name = f"{case}_{disc}_{prec}_n{n}_eta{eta:.3e}_s{s}"
                        cache = out / "six_cold" / "caches" / name
                        b.add(
                            "six_cold",
                            name,
                            [
                                PY,
                                "-m",
                                "benchmarks.paper.cold_call",
                                "--case",
                                case,
                                "--disc",
                                disc,
                                "--precision",
                                prec,
                                "--grid",
                                str(n),
                                "--eta",
                                repr(eta),
                                "--session",
                                str(s),
                                "--cache",
                                str(cache),
                                "--output",
                                str(out / "six_cold" / f"{name}.json"),
                            ],
                            timeout=3 * 3600,
                        )
                        b.tasks[-1]["cache"] = cache
    for s in SESSIONS:
        for case in CASES:
            for n in GRID["hex8"]:
                b.external("six_ext", "fans", case, n, 1e-6, "fp64", s)
            for n in GRID["gani"]:
                b.external("six_ext", "ffthompy", case, n, 1e-6, "fp64", s)
                b.external("six_ext", "ffthompy", case, n, 1e-5, "fp32", s)
    for proto in ("tolerance", "assembly", "fp32", "public", "contrast", "reference"):
        for p in protocol_points(proto):
            b.native("public", p, f"{proto}/{point_name(p)}")
    for solver, n, precision in (
        ("fans", 192, "fp64"),
        ("ffthompy", 189, "fp64"),
        ("ffthompy", 189, "fp32"),
    ):
        for eta in DECADES:
            b.external(
                "public_ext",
                solver,
                "public",
                n,
                eta,
                precision,
                1,
                group=f"tol_{solver}_{precision}",
            )
    for solver, n in (("fans", 192), ("ffthompy", 189)):
        for chi in CONTRASTS:
            b.external("public_ext", solver, "public", n, 1e-6, "fp64", 1, contrast=chi)
    for eta in (10**-4.5, 1e-5):
        name = f"public_fans_fp32_n192_eta{eta:.3e}"
        target = out / "fans_fp32_limit" / f"{name}.json"
        b.add(
            "fans_fp32_limit",
            name,
            [
                PY,
                "-m",
                "benchmarks.paper.external",
                "fans",
                "--case",
                "public",
                "--grid",
                "192",
                "--precision",
                "fp32",
                "--eta",
                repr(eta),
                "--warm",
                "0",
                "--fans-fp32-limit",
                "--output",
                str(target),
            ],
            out=target,
            timeout=4 * 3600,
        )
        if (ROOT / "external/UNOCG").is_dir():
            b.tasks[-1]["cmd"] += ["--source", str(ROOT / "external/UNOCG")]
    for pair, precisions in ABLATIONS.items():
        for prec in precisions:
            b.directory(
                "ablations",
                f"{pair}_{prec}",
                [
                    PY,
                    "-m",
                    "benchmarks.paper.ablations",
                    "--pair",
                    pair,
                    "--precision",
                    prec,
                ],
                "summary.json",
                4 * 3600,
                fresh=True,
            )
    b.directory(
        "cumulative",
        "levels",
        [PY, "-m", "benchmarks.paper.ablations.cumulative"],
        "summary.json",
        6 * 3600,
        fresh=True,
    )
    cold = out / "scaling_cold" / "records"
    b.add(
        "scaling_cold",
        "records",
        [PY, "-B", "-m", "benchmarks.paper.cold_scaling", "--output", str(cold)],
        kind="resumable",
        out=cold,
        done=out / "scaling_cold" / "complete",
        timeout=12 * 3600,
    )
    b.tasks[-1]["resume_flag"] = "--resume"
    cached = out / "scaling_cached" / "records"
    b.add(
        "scaling_cached",
        "records",
        [
            PY,
            "-B",
            "-m",
            "benchmarks.paper.cached_scaling",
            "--cold",
            str(cold),
            "--output",
            str(cached),
        ],
        kind="resumable",
        out=cached,
        done=out / "scaling_cached" / "complete",
        timeout=12 * 3600,
    )
    b.tasks[-1]["resume_flag"] = "--resume"
    for s in SESSIONS:
        for n in (64, 128, 192) + ((256,) if s == 1 else ()):
            b.external(
                "scaling_ext", "fans", "public", n, 1e-6, "fp64", s, sample_memory=True
            )
        for n in (63, 99, 125, 165, 189, 245):
            b.external("scaling_ext", "ffthompy", "public", n, 1e-6, "fp64", s)
    for stage, module, timeout in (
        ("verification", "benchmarks.paper.verification", 12 * 3600),
        ("direct_assembly", "benchmarks.paper.direct_assembly", 12 * 3600),
        ("memory_peaks", "benchmarks.paper.memory_peaks", 12 * 3600),
        ("df64_audit", "benchmarks.paper.df64_audit", 12 * 3600),
    ):
        b.directory(stage, "records", [PY, "-m", module], "complete", timeout)
    fans_memory = [PY, "-m", "benchmarks.paper.fans_memory"]
    if (ROOT / "external/UNOCG").is_dir():
        fans_memory += ["--source", str(ROOT / "external/UNOCG")]
    b.directory("fans_memory", "records", fans_memory, "complete", 6 * 3600)
    b.directory(
        "counters",
        "records",
        [PY, "-m", "benchmarks.paper.counters"],
        "complete",
        12 * 3600,
        resume_flag="--resume",
    )
    return b.tasks


def status_of(path):
    """Status field of a JSON record, if readable."""
    try:
        return json.loads(path.read_text()).get("status")
    except Exception:
        return None


def oom(path):
    """Whether a failed record reports out of memory."""
    try:
        record = json.loads(path.read_text())
    except Exception:
        return False
    text = json.dumps(record.get("error", "")).lower()
    return (
        bool(record.get("out_of_memory"))
        or "out of memory" in text
        or "outofmemory" in text
    )


def gpu_snapshot():
    """GPU utilization, memory and temperature from nvidia-smi."""
    try:
        return subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except Exception as error:
        return repr(error)


def selected(tasks, only, skip_external):
    """Tasks of the requested stages."""
    stages = set(only) if only else set(STAGES) - OPT_IN
    if skip_external:
        stages -= EXTERNAL
    return [t for t in tasks if t["stage"] in stages]


def execute(task, out, log):
    """Run one task and log its outcome."""
    cmd = list(task["cmd"])
    if task["kind"] == "fresh_dir" and task["out"].exists():
        task["out"].rename(
            task["out"].with_name(task["out"].name + f"_incomplete_{int(time.time())}")
        )
    if task.get("resume_flag") and task["out"].exists():
        cmd.append(task["resume_flag"])
    if task.get("cache") is not None and task["cache"].exists():
        # Interrupted cold call: keep its cache aside and start from an empty one.
        task["cache"].rename(
            task["cache"].with_name(
                task["cache"].name + f"_interrupted_{int(time.time())}"
            )
        )
    entry = dict(
        id=task["id"], stage=task["stage"], start=now(), gpu_before=gpu_snapshot()
    )
    begin = time.perf_counter()
    env = dict(os.environ, **BASE_ENV, **task["env"])
    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            timeout=task["timeout"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        entry.update(returncode=proc.returncode, tail=proc.stdout[-2000:])
    except subprocess.TimeoutExpired:
        entry.update(returncode="timeout")
    entry.update(elapsed_s=time.perf_counter() - begin, end=now())
    if task["kind"] == "file":
        if not task["out"].exists():
            task["out"].parent.mkdir(parents=True, exist_ok=True)
            task["out"].write_text(
                json.dumps(
                    {
                        "status": "failed",
                        "reason": f"no record; returncode {entry['returncode']}",
                        "tail": entry.get("tail", "")[-1500:],
                    }
                )
            )
        entry["status"] = status_of(task["out"])
    elif entry["returncode"] == 0:
        task["done"].parent.mkdir(parents=True, exist_ok=True)
        task["done"].write_text(now())
        entry["status"] = "done"
    else:
        entry["status"] = "failed"
    log(entry)
    return entry


def run(tasks, out):
    """Run the selected tasks sequentially."""
    out.mkdir(parents=True, exist_ok=True)
    freeze = out / "freeze.json"
    hashes = source_hashes()
    if freeze.exists():
        frozen = json.loads(freeze.read_text())["sources"]
        changed = sorted(
            k for k in set(frozen) | set(hashes) if frozen.get(k) != hashes.get(k)
        )
        if changed:
            raise SystemExit(
                f"Measured sources changed since this campaign started: {changed[:10]}"
            )
    else:
        commit = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        freeze.write_text(
            json.dumps(
                dict(
                    started=now(),
                    git_head=commit,
                    python=PY,
                    sources=hashes,
                    env=BASE_ENV,
                ),
                indent=1,
            )
        )
    lock = out / "driver.lock"
    if lock.exists():
        pid = int(lock.read_text() or 0)
        if pid and Path(f"/proc/{pid}").exists():
            raise SystemExit(f"Another campaign driver is running (pid {pid})")
    lock.write_text(str(os.getpid()))

    def log(entry):
        with (out / "tasks.jsonl").open("a") as stream:
            stream.write(json.dumps(entry) + "\n")

    failed_groups = set()
    try:
        for number, task in enumerate(tasks, 1):
            marker = out / "markers" / (task["id"].replace("/", "__") + ".failed.json")
            if task["done"].exists() or marker.exists():
                if task.get("group") and status_of(task["out"]) != "accepted":
                    failed_groups.add(task["group"])
                continue
            if task.get("group") in failed_groups:
                task["out"].parent.mkdir(parents=True, exist_ok=True)
                task["out"].write_text(
                    json.dumps(
                        {
                            "status": "skipped",
                            "reason": "an earlier target in this series was not accepted",
                        }
                    )
                )
                log(dict(id=task["id"], status="skipped", utc=now()))
                continue
            print(f"[{number}/{len(tasks)}] {now()} {task['id']}", flush=True)
            entry = execute(task, out, log)
            if (
                task["kind"] == "file"
                and entry["status"] != "accepted"
                and task.get("retry_env")
                and oom(task["out"])
            ):
                kept = task["out"].with_name(
                    task["out"].stem + ".default_allocator.json"
                )
                task["out"].rename(kept)
                print(
                    f"    out of memory with the default allocator ({kept.name} kept); "
                    "repeating with expandable segments",
                    flush=True,
                )
                entry = execute(
                    dict(task, env=dict(task["env"], **task["retry_env"])), out, log
                )
            if (
                task["kind"] == "file"
                and task.get("group")
                and entry["status"] != "accepted"
            ):
                failed_groups.add(task["group"])
            if task["kind"] != "file" and entry["status"] != "done":
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(json.dumps(entry))
            print(f"    {entry['status']} ({entry['elapsed_s']:.1f} s)", flush=True)
    finally:
        lock.unlink(missing_ok=True)
    print(f"{now()} campaign finished; records in {out}", flush=True)


def main(argv=None):
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results/reproduce")
    parser.add_argument(
        "--only", nargs="+", choices=STAGES, help="Run only these stages"
    )
    parser.add_argument(
        "--skip-external", action="store_true", help="Skip FANS and FFTHomPy stages"
    )
    parser.add_argument(
        "--list", action="store_true", help="List stages and task counts"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show done/pending tasks per stage"
    )
    args = parser.parse_args(argv)
    out = args.output.resolve()
    tasks = build_tasks(out)
    if args.list or args.dry_run:
        chosen = {t["id"] for t in selected(tasks, args.only, args.skip_external)}
        report = {}
        for stage in STAGES:
            group = [t for t in tasks if t["stage"] == stage]
            entry = dict(
                tasks=len(group), selected=any(t["id"] in chosen for t in group)
            )
            if args.dry_run:
                entry["done"] = sum(1 for t in group if t["done"].exists())
            report[stage] = entry
        print(json.dumps(dict(output=str(out), stages=report), indent=1))
        return 0
    run(selected(tasks, args.only, args.skip_external), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
