"""Implementation and continuum verification of the CuFHom six-load tensor.

Two levels complement the external solver comparisons (discrete-solution
verification against FANS, FFTHomPy and tight algebraic references):

implementation
    The complete six-load tensor of every execution path is compared with the
    Schur complement of an independently assembled dense system
    (``tests/fft/linear/test_discrete_reference_verification.py``): GaNi from a
    full DFT matrix and pointwise projector symbols, HEX8 from separately
    differentiated trilinear elements with 2x2x2 Gauss quadrature. No production
    Q, B, element table, FFT symbol or solver is reused. Cells are fully
    anisotropic two-phase media with unequal cell lengths, either random labels
    or an ellipsoidal inclusion (homogeneous-node stencil and interface gather
    both active), on even, odd and mixed grids. FP32 paths are compared with
    the dense solution of their FP32-rounded coefficients.

continuum
    Hashin coated sphere: the periodic cell keeps the exact bulk modulus of the
    neutral coated sphere, because the outer hydrostatic field is uniform and
    periodic. FP64 at eta = 1e-10 on ten grids per discretization; the effective
    bulk modulus is (1/9) sum_ij C_iijj.

Every configuration runs in its own process; the controls are the process-local
ones of the ablations. The installed solver is not modified.

    CUFHOM_FUSED_COMPILE=sync python -m benchmarks.paper.verification \
        --output results/verification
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
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SHAPES = [(4, 4, 4), (5, 7, 9), (8, 8, 8), (6, 8, 10)]
CELLS = ("random", "inclusion")
PATHS = {
    # name: (backend, material dtype, working, evaluation, eta, controls)
    "numpy_fp64": ("numpy", "float64", "float64", "float64", 1e-10, ()),
    "cuda_fp64": ("cupy", "float64", "float64", "float64", 1e-10, ()),
    "cuda_fp64_cufft": ("cupy", "float64", "float64", "float64", 1e-10, ("library",)),
    "cuda_mixed": ("cupy", "float64", "float32", "df64", 1e-6, ()),
    "cuda_fp32": ("cupy", "float32", "float32", "df64", 1e-5, ()),
}
GRIDS = {
    "hex8": [16, 24, 32, 48, 64, 96, 128, 192, 256, 384],
    "gani": [15, 25, 33, 49, 63, 99, 125, 189, 273, 385],
}


def cell(kind, shape):
    """Return labels, a fully anisotropic two-phase table and the reference."""
    from tests.fft.linear.test_discrete_reference_verification import audit_case

    labels, table, c0 = audit_case(shape)
    if kind == "inclusion":
        x = np.stack(
            np.meshgrid(*[(np.arange(s) + 0.5) / s - 0.5 for s in shape], indexing="ij")
        )
        radii = np.array([0.33, 0.27, 0.30])
        labels = (np.sum((x / radii[:, None, None, None]) ** 2, axis=0) < 1).astype(
            np.int32
        )
    return labels, table, c0


def homogeneous_node_fraction(labels):
    """Fraction of periodic nodes whose eight incident elements share a label."""
    same = np.ones(labels.shape, bool)
    for c in np.ndindex(2, 2, 2):
        same &= np.roll(labels, c, axis=(0, 1, 2)) == labels
    return float(same.mean())


def exact_tensors(target):
    """Dense independent tensors, also for the FP32-rounded coefficients."""
    from tests.fft.linear.test_discrete_reference_verification import explicit_problem

    out = []
    for kind in ("gani", "hex8"):
        for name in CELLS:
            for shape in SHAPES:
                labels, table, _ = cell(name, shape)
                exact = explicit_problem(kind, labels, table)[2]
                rounded = explicit_problem(
                    kind, labels, table.astype(np.float32).astype(float)
                )[2]
                out.append(
                    dict(
                        discretization=kind,
                        cell=name,
                        shape=shape,
                        phase_fraction=float(labels.mean()),
                        homogeneous_nodes=homogeneous_node_fraction(labels),
                        C=exact.tolist(),
                        C_fp32_coefficients=rounded.tolist(),
                    )
                )
    target.write_text(json.dumps(out, indent=1) + "\n")


def implementation(path, exact, target):
    """Run one execution path on every dense-verified cell."""
    from collections import defaultdict

    from cufhom.fft.linear.framework import homogenize

    from tests.fft.linear.test_discrete_reference_verification import LENGTHS

    from .ablations.cumulative import install

    backend, dtype, working, evaluation, eta, controls = PATHS[path]
    counts = defaultdict(int)
    install(controls, counts)
    rows = []
    for ref in json.loads(Path(exact).read_text()):
        labels, table, c0 = cell(ref["cell"], tuple(ref["shape"]))
        options = dict(
            discretization=ref["discretization"],
            lengths=LENGTHS,
            reference=c0,
            rtol=eta,
            dtype=dtype,
        )
        if backend == "numpy":
            options["backend"] = "numpy"
        else:
            options.update(working=working, evaluation=evaluation)
        with contextlib.redirect_stdout(io.StringIO()):
            result = homogenize(labels, table, **options)
        C = np.asarray(result["C"], dtype=float)
        E = np.asarray(ref["C_fp32_coefficients" if dtype == "float32" else "C"])
        audits = result["audits"]
        assert len(audits) == 6 and all(a["accepted"] for a in audits)
        rows.append(
            dict(
                discretization=ref["discretization"],
                cell=ref["cell"],
                shape=ref["shape"],
                homogeneous_nodes=ref["homogeneous_nodes"],
                relative_difference=float(np.linalg.norm(C - E) / np.linalg.norm(E)),
                asymmetry=float(np.linalg.norm(C - C.T) / np.linalg.norm(C)),
                max_true_residual=max(float(a["relative"]) for a in audits),
                iterations=result["iterations"],
                execution=result.get("execution"),
                preconditioner_fft=sorted(
                    {str(a.get("native", {}).get("preconditioner_fft")) for a in audits}
                ),
                evaluation=sorted({str(a.get("evaluation")) for a in audits}),
            )
        )
    Path(target).write_text(
        json.dumps(
            dict(
                path=path,
                backend=backend,
                dtype=dtype,
                working=working,
                evaluation=evaluation,
                eta=eta,
                controls=list(controls),
                rows=rows,
            ),
            indent=1,
        )
        + "\n"
    )


def continuum(kind, n, target):
    """One FP64 Hashin six-load call at eta = 1e-10."""
    import cupy as cp
    from cufhom.fft import IndexedMaterial, homogenize
    from cufhom.fft.linear.common import isotropic_reference

    from .cases import INPUTS, prepare_case

    moduli = json.loads((INPUTS / "materials.json").read_text())["hashin"]["moduli"]
    index, table, metadata = prepare_case("hashin", n)
    material = IndexedMaterial(index, table, dtype="float64")
    reference, _, _ = isotropic_reference(material.stiffness)
    cp.cuda.Device().synchronize()
    begin = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        result = homogenize(
            material,
            discretization=kind,
            reference=reference,
            rtol=1e-10,
            working="float64",
            evaluation="float64",
        )
    cp.cuda.Device().synchronize()
    elapsed = time.perf_counter() - begin
    assert all(a["accepted"] for a in result["audits"])
    C = np.asarray(result["C"], dtype=float)
    fractions = np.bincount(index.ravel(), minlength=3) / index.size
    bulk = C[:3, :3].sum() / 9
    Path(target).write_text(
        json.dumps(
            dict(
                discretization=kind,
                n=n,
                h=1 / n,
                eta=1e-10,
                precision="fp64",
                bulk=bulk,
                bulk_exact=moduli["K_exact"],
                relative_error=bulk / moduli["K_exact"] - 1,
                phase_fractions=fractions.tolist(),
                sampled_core_fraction=fractions[2] / (fractions[1] + fractions[2]),
                sampled_coated_fraction=fractions[1] + fractions[2],
                iterations=result["iterations"],
                max_true_residual=max(a["relative"] for a in result["audits"]),
                execution=result["execution"],
                time_s=elapsed,
                C=C.tolist(),
                input_hashes=dict(
                    index=metadata["index_sha256"], table=metadata["table_sha256"]
                ),
            ),
            indent=1,
        )
        + "\n"
    )


def energy_bounds(target):
    """Diagonal algebraic errors against the dense tensors and the reported bracket.

    For loose tolerances (1e-2 to 1e-4), the error C_aa - C_aa^ex of every load
    is compared with the fresh-residual bracket G0/gamma_+ <= . <= G0/gamma_- that
    CuFHom returns in result['energy_error_bound'] (main Eq. 37), on the
    8x8x8 and 6x8x10 cells of the implementation checks, in FP64 and mixed precision.
    """
    from cufhom.fft.linear.framework import homogenize

    from tests.fft.linear.test_discrete_reference_verification import (
        LENGTHS,
        explicit_problem,
    )

    rows = []
    for kind in ("gani", "hex8"):
        for name in CELLS:
            for shape in ((8, 8, 8), (6, 8, 10)):
                labels, table, c0 = cell(name, shape)
                exact = explicit_problem(kind, labels, table)[2]
                for precision in ("fp64", "mixed"):
                    for eta in (1e-2, 1e-3, 1e-4):
                        with contextlib.redirect_stdout(io.StringIO()):
                            result = homogenize(
                                labels,
                                table,
                                discretization=kind,
                                lengths=LENGTHS,
                                reference=c0,
                                rtol=eta,
                                precision=precision,
                            )
                        assert result["precision"] == precision
                        bound = result["energy_error_bound"]
                        error = np.diag(np.asarray(result["C"], float) - exact)
                        rows.append(
                            dict(
                                discretization=kind,
                                cell=name,
                                shape=list(shape),
                                precision=precision,
                                eta=eta,
                                error=error.tolist(),
                                lower=bound["lower"],
                                upper=bound["upper"],
                                method=bound["method"],
                            )
                        )
    Path(target).write_text(
        json.dumps(
            dict(
                scope="diagonal algebraic error of the returned tensor versus the "
                "dense Schur complement; bracket of main Eq. 37",
                rows=rows,
            ),
            indent=1,
        )
        + "\n"
    )


RECT = {"hex8": (192, 160, 128), "gani": (189, 147, 125)}
RECT_LENGTHS = (1.5, 1.0, 0.7)
PERMUTATIONS = [(0, 1, 2), (1, 2, 0), (2, 1, 0)]
MANDEL = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def mandel_rotation(R):
    """Mandel matrix T with (R e R^T)_Mandel = T e_Mandel for orthogonal R."""

    def basis(a):
        i, j = MANDEL[a]
        E = np.zeros((3, 3))
        E[i, j] = E[j, i] = 1 if i == j else 1 / np.sqrt(2)
        return E

    return np.array(
        [[np.sum(basis(a) * (R @ basis(b) @ R.T)) for b in range(6)] for a in range(6)]
    )


def rectangular(kind, precision, target):
    """Axis-permutation and length-scaling checks on a rectangular GPU cell.

    The two-phase image cropped to RECT[kind] voxels with cell lengths
    RECT_LENGTHS (three different voxel sizes). Permuting the image axes and
    lengths by p must transform the tensor by the corresponding Mandel
    rotation; scaling all lengths by two must leave it unchanged.
    """
    import cupy as cp
    from cufhom.fft import IndexedMaterial, homogenize
    from cufhom.fft.linear.common import isotropic_reference

    from .cases import prepare_case

    shape = RECT[kind]
    index, table, _ = prepare_case("public", max(shape))
    index = np.ascontiguousarray(index[: shape[0], : shape[1], : shape[2]])
    eta = 1e-10 if precision == "fp64" else 1e-6
    rows = []
    variants = [(p, 1.0) for p in PERMUTATIONS] + [((0, 1, 2), 2.0)]
    for perm, scale in variants:
        labels = np.ascontiguousarray(index.transpose(perm))
        lengths = tuple(scale * RECT_LENGTHS[k] for k in perm)
        material = IndexedMaterial(labels, table, dtype="float64")
        reference, _, _ = isotropic_reference(material.stiffness)
        with contextlib.redirect_stdout(io.StringIO()):
            result = homogenize(
                material,
                discretization=kind,
                reference=reference,
                rtol=eta,
                lengths=lengths,
                working="float64" if precision == "fp64" else "float32",
                evaluation="float64" if precision == "fp64" else "df64",
            )
        cp.cuda.Device().synchronize()
        assert all(a["accepted"] for a in result["audits"])
        rows.append(
            dict(
                permutation=list(perm),
                scale=scale,
                shape=list(labels.shape),
                lengths=list(lengths),
                C=np.asarray(result["C"], float).tolist(),
                iterations=result["iterations"],
                execution=result["execution"],
                preconditioner_fft=sorted(
                    {
                        str(a.get("native", {}).get("preconditioner_fft"))
                        for a in result["audits"]
                    }
                ),
            )
        )
    base = np.asarray(rows[0]["C"])
    for row in rows:
        R = np.eye(3)[list(row["permutation"])]  # new axis k is old axis perm[k]
        T = mandel_rotation(R)
        expected = T @ base @ T.T
        row["difference"] = float(
            np.linalg.norm(np.asarray(row["C"]) - expected) / np.linalg.norm(base)
        )
    Path(target).write_text(
        json.dumps(
            dict(
                discretization=kind,
                precision=precision,
                eta=eta,
                shape=list(shape),
                lengths=list(RECT_LENGTHS),
                rows=rows,
            ),
            indent=1,
        )
        + "\n"
    )


def run(args, output):
    """Run the selected tasks sequentially."""
    subprocess.run(
        [sys.executable, "-m", __spec__.name, *args],
        check=True,
        cwd=ROOT,
        env=dict(os.environ, CUFHOM_FUSED_COMPILE="sync"),
    )


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=("implementation", "continuum", "rectangular", "bounds"),
        default=["implementation", "continuum", "rectangular", "bounds"],
    )
    parser.add_argument("--rect", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--bounds", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--path", choices=PATHS, help=argparse.SUPPRESS)
    parser.add_argument("--exact", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--kind", choices=GRIDS, help=argparse.SUPPRESS)
    parser.add_argument("--n", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--target", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.path:
        return implementation(args.path, args.exact, args.target)
    if args.kind:
        return continuum(args.kind, args.n, args.target)
    if args.rect:
        return rectangular(*args.rect, args.target)
    if args.bounds:
        return energy_bounds(args.target)
    if args.output is None:
        parser.error("--output is required")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if "implementation" in args.levels:
        exact = output / "implementation_dense.json"
        if not exact.exists():
            exact_tensors(exact)
        for path in PATHS:
            target = output / f"implementation_{path}.json"
            if not target.exists():
                print("implementation", path, flush=True)
                run(
                    ["--path", path, "--exact", str(exact), "--target", str(target)],
                    output,
                )
    if "continuum" in args.levels:
        for kind, grids in GRIDS.items():
            for n in grids:
                target = output / f"hashin_{kind}_n{n}.json"
                if not target.exists():
                    print("continuum", kind, n, flush=True)
                    run(
                        ["--kind", kind, "--n", str(n), "--target", str(target)], output
                    )
    if "rectangular" in args.levels:
        for kind in RECT:
            for precision in ("fp64", "mixed"):
                target = output / f"rectangular_{kind}_{precision}.json"
                if not target.exists():
                    print("rectangular", kind, precision, flush=True)
                    run(["--rect", kind, precision, "--target", str(target)], output)
    if "bounds" in args.levels and not (output / "energy_bounds.json").exists():
        print("bounds", flush=True)
        run(["--bounds", "--target", str(output / "energy_bounds.json")], output)
    print("done:", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
