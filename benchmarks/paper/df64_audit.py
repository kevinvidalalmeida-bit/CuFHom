"""Independent audit of the df64 (double-float) evaluations of CuFHom.

elementary
    The production df64 device operations (precision.DF64_CUDA: addition,
    multiplication, division, square root) on 2^22 operand pairs per class,
    compared with an x87 extended-precision reference (64-bit significand,
    unit roundoff 2^-64, so reference rounding is 2^-16 times below the df64
    error). Inputs are the df64 pairs produced by from_f64 and enter the
    reference exactly. Classes: random signs and magnitudes 2^[-20,20], and,
    for addition, cancelling pairs b = -a(1 + 2^-k m), k in [1, 40].

solves
    Production mixed-precision and FP32 six-load solves with df64 acceptance.
    At every fresh evaluation, process-local shadows re-evaluate the same
    candidate with the FP64 specialization of the same kernels:
      GaNi  transforms: df64 and FP64 evaluation pipelines with a homogeneous
            table (phase 1) and FP64 residual storage, no load; relative
            Euclidean difference of the outputs
            action: the same pipelines with the cell's table and the load;
            Euclidean residual difference over the load residual ||b|| (z = 0)
            acceptance: the measure ||G h|| of both, and its zero-fluctuation
            value M0 in FP64
      HEX8  action and acceptance: the fresh nodal residual f - K u in df64 and
            FP64 kernels with FP64 output; max-norm difference over M0 = max|f|
            (the acceptance norm), and the measures of both.
    Each check is classified by M <= eta M0 in both arithmetics. The shadows
    use their own buffers; the production evaluation, iterates and decisions
    are unchanged. df64 shadows store their residual in FP64, a storage
    that production df64 evaluations (FP32 residuals) do not use.

    CUFHOM_FUSED_COMPILE=sync python -m benchmarks.paper.df64_audit \
        --output results/df64_audit
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = 1 << 22
STRICT = {"hex8": 10**-12.5, "gani": 10**-13.5}  # strictest accepted mixed tolerances
RUNS = [
    *[
        ("public", d, "mixed", eta)
        for d in ("hex8", "gani")
        for eta in (1e-6, 1e-9, 1e-12, STRICT[d])
    ],
    *[("public", d, "fp32", 1e-5) for d in ("hex8", "gani")],
    *[
        (case, d, "mixed", 1e-6)
        for case in (
            "particles",
            "polycrystal",
            "gyroid",
            "random_short_fibres",
            "laminate",
            "hashin",
        )
        for d in ("hex8", "gani")
    ],
]
GRID = {"hex8": 192, "gani": 189}

KERNEL = r"""
extern "C" __global__ void df64_ops(const double* a,const double* b,float* out,const long long n){
 const long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return;
 const df x=from_f64(a[i]),y=from_f64(b[i]);
 const df ax=x.hi<0.f?-x:x;
 const df r[4]={x+y,x*y,x/y,df_sqrt(ax)};
 for(int k=0;k<4;k++){out[(8*i)+2*k]=r[k].hi;out[(8*i)+2*k+1]=r[k].lo;}
}
"""


def elementary(target):
    """Elementary."""
    import cupy as cp
    from cufhom.fft.linear.precision import DF64_CUDA

    assert np.finfo(np.longdouble).nmant >= 63, "x87 extended precision required"
    kernel = cp.RawKernel(DF64_CUDA + KERNEL, "df64_ops", options=("--std=c++14",))
    rng = np.random.default_rng(20261127)

    def operand(n):
        return (
            rng.choice([-1.0, 1.0], n)
            * rng.uniform(1, 2, n)
            * np.exp2(rng.integers(-20, 21, n))
        )

    def pairs(x):
        hi = x.astype(np.float32)
        return hi, (x - hi.astype(np.float64)).astype(np.float32)

    def exact(hi, lo):
        return hi.astype(np.longdouble) + lo.astype(np.longdouble)

    out = {}
    for name in ("general", "cancellation"):
        a = operand(SAMPLES)
        if name == "general":
            b = operand(SAMPLES)
        else:
            b = -a * (
                1 + rng.uniform(1, 2, SAMPLES) * np.exp2(-rng.integers(1, 41, SAMPLES))
            )
        result = cp.empty(8 * SAMPLES, cp.float32)
        kernel(
            ((SAMPLES + 255) // 256,),
            (256,),
            (cp.asarray(a), cp.asarray(b), result, np.int64(SAMPLES)),
        )
        result = cp.asnumpy(result).reshape(SAMPLES, 4, 2)
        x, y = exact(*pairs(a)), exact(*pairs(b))
        references = {
            "addition": x + y,
            "multiplication": x * y,
            "division": x / y,
            "square root": np.sqrt(np.abs(x)),
        }
        ops = ("addition",) if name == "cancellation" else references
        for k, op in enumerate(
            ("addition", "multiplication", "division", "square root")
        ):
            if op not in ops:
                continue
            ref = references[op]
            got = exact(result[:, k, 0], result[:, k, 1])
            rel = np.abs((got - ref) / ref).astype(np.float64)
            out[f"{op} ({name})"] = dict(
                operation=op,
                operands=name,
                samples=SAMPLES,
                max=float(rel.max()),
                median=float(np.median(rel)),
                mean=float(rel.mean()),
                max_log2=float(np.log2(rel.max())),
                max_in_u2=float(rel.max() * 2.0**48),
            )
    Path(target).write_text(
        json.dumps(
            dict(
                reference="numpy longdouble (x87, 64-bit significand)",
                u="2^-24 (FP32)",
                inputs="df64 pairs from from_f64 of FP64 operands; exact in the reference",
                results=out,
            ),
            indent=1,
        )
        + "\n"
    )


def install(checks):
    """Shadow every production fresh evaluation in FP64 (see module docstring)."""
    import cupy as cp
    from cufhom.fft.linear import evaluation as ev
    from cufhom.fft.linear.hex8_general import Hex8Operator

    busy = [False]
    E = ev.EvaluationPipeline
    init, inverse, forward = E.__init__, E.inverse, E.forward
    shadows, m0 = {}, {}

    def new_init(
        self,
        Q,
        descriptor,
        arithmetic="df64",
        ids=None,
        solution="float64",
        residual="float32",
    ):
        init(self, Q, descriptor, arithmetic, ids, solution, residual)
        self._audit = (Q, descriptor, ids, solution)

    def new_inverse(self, z, k1_start=0, k1_count=None, base=0):
        if not busy[0]:
            if k1_count not in (None, self.shape[1]):
                raise RuntimeError("Slab-streamed evaluations are outside this audit")
            self._z = z.copy()
        return inverse(self, z, k1_start, k1_count, base)

    def shadow(self, arithmetic, homogeneous):
        Q, descriptor, ids, solution = self._audit
        key = (id(self), arithmetic, homogeneous)
        if key not in shadows:
            p = E(Q, descriptor, arithmetic, ids, solution, "float64")
            if homogeneous:
                table = np.zeros((p.table.shape[0], 24))
                table[:, :21] = cp.asnumpy(descriptor.material_table)[1]
                p.table = ev._real_pairs(table, arithmetic)
            shadows[key] = p
        return shadows[key]

    def run(p, z, macro, n):
        r = cp.empty(n, cp.complex128)
        if z is None:
            p.zero()
        else:
            p.inverse(z)
        result = p.forward(macro, r)
        p.release()
        return r, np.sqrt(result[1])

    def new_forward(self, macro, r):
        out = forward(self, macro, r)
        z = getattr(self, "_z", None)
        if busy[0] or self.arithmetic != "df64" or z is None:
            return out
        self._z = None
        busy[0] = True
        try:
            key = tuple(np.round(np.asarray(macro, float), 12))
            if key not in m0:
                b, measure = run(shadow(self, "float64", False), None, macro, r.size)
                m0[key] = (measure, float(cp.linalg.norm(b)))
            r_df, m_df = run(shadow(self, "df64", False), z, macro, r.size)
            r_64, m_64 = run(shadow(self, "float64", False), z, macro, r.size)
            t_df, _ = run(shadow(self, "df64", True), z, np.zeros(6), r.size)
            t_64, _ = run(shadow(self, "float64", True), z, np.zeros(6), r.size)
            checks.append(
                dict(
                    discretization="gani",
                    load=list(key),
                    production_measure=float(np.sqrt(out[1])),
                    measure_df64=float(m_df),
                    measure_fp64=float(m_64),
                    m0_fp64=float(m0[key][0]),
                    action_difference=float(cp.linalg.norm(r_df - r_64) / m0[key][1]),
                    transform_difference=float(
                        cp.linalg.norm(t_df - t_64) / cp.linalg.norm(t_64)
                    ),
                )
            )
        finally:
            busy[0] = False
        return out

    E.__init__, E.inverse, E.forward = new_init, new_inverse, new_forward

    residual_into = Hex8Operator._residual_into
    hex_m0 = {}

    def hex_residual(self, x, macro, out):
        value = residual_into(self, x, macro, out)
        if (
            busy[0]
            or self.evaluation != "df64"
            or type(self).action is not Hex8Operator.action
        ):
            return value
        busy[0] = True
        try:
            key = tuple(np.round(np.asarray(macro, float), 12))
            r_df = cp.empty(out.shape, cp.float64)
            m_df = residual_into(self, x, macro, r_df)
            self.evaluation = "float64"
            try:
                r_64 = cp.empty(out.shape, cp.float64)
                m_64 = residual_into(self, x, macro, r_64)
                if key not in hex_m0:
                    hex_m0[key] = residual_into(
                        self, cp.zeros_like(x), macro, cp.empty(out.shape, cp.float64)
                    )
            finally:
                self.evaluation = "df64"
            assert m_df == value, "shadow df64 evaluation differs from production"
            checks.append(
                dict(
                    discretization="hex8",
                    load=list(key),
                    production_measure=float(value),
                    measure_df64=float(m_df),
                    measure_fp64=float(m_64),
                    m0_fp64=float(hex_m0[key]),
                    action_difference=float(cp.abs(r_df - r_64).max() / hex_m0[key]),
                    transform_difference=None,
                )
            )
        finally:
            busy[0] = False
        return value

    Hex8Operator._residual_into = hex_residual


def solve(case, disc, precision, eta, target):
    """Solve."""
    import cupy as cp
    from cufhom.fft import IndexedMaterial, homogenize
    from cufhom.fft.linear.common import isotropic_reference

    from .cases import prepare_case

    checks = []
    install(checks)
    index, table, metadata = prepare_case(case, GRID[disc])
    material = IndexedMaterial(
        index, table, dtype="float32" if precision == "fp32" else "float64"
    )
    reference, _, _ = isotropic_reference(
        IndexedMaterial(index, table, dtype="float64").stiffness
    )
    with contextlib.redirect_stdout(io.StringIO()):
        result = homogenize(
            material,
            discretization=disc,
            reference=reference,
            rtol=eta,
            working="float32",
            evaluation="df64",
        )
    cp.cuda.Device().synchronize()
    audits = result["audits"]
    assert all(a["accepted"] for a in audits) and {a["evaluation"] for a in audits} == {
        "df64"
    }
    for c in checks:
        c["accept_df64"] = c["measure_df64"] <= eta * c["m0_fp64"]
        c["accept_fp64"] = c["measure_fp64"] <= eta * c["m0_fp64"]
        assert c["m0_fp64"] > 0, c
        c["measure_difference_over_m0"] = (
            abs(c["measure_df64"] - c["measure_fp64"]) / c["m0_fp64"]
        )
    Path(target).write_text(
        json.dumps(
            dict(
                case=case,
                discretization=disc,
                precision=precision,
                eta=eta,
                n=GRID[disc],
                iterations=result["iterations"],
                final_relative=[a["relative"] for a in audits],
                checks=checks,
                input_hashes=dict(index=metadata["index_sha256"]),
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
    parser.add_argument("--run", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--target", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--elementary", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.elementary:
        return elementary(args.target)
    if args.run is not None:
        return solve(*RUNS[args.run], args.target)
    if args.output is None:
        parser.error("--output is required")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUFHOM_FUSED_COMPILE="sync")
    jobs = [(["--elementary"], output / "elementary.json")]
    for i, (case, disc, precision, eta) in enumerate(RUNS):
        jobs.append(
            (["--run", str(i)], output / f"{case}_{disc}_{precision}_eta{eta:.3e}.json")
        )
    for extra, target in jobs:
        if not target.exists():
            print(target.name, flush=True)
            subprocess.run(
                [sys.executable, "-m", __spec__.name, *extra, "--target", str(target)],
                check=True,
                cwd=ROOT,
                env=env,
            )
    print("done:", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
