"""NGSolve eigenvalue problem generators and knowledge."""


from ..._placeholders import as_float, expression, is_placeholder, setting, value as _v


def _eigenvalue_2d(params: dict) -> str:
    """FORMAT TEMPLATE — every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific problem.

    Eigenvalue problem: Dirichlet Laplace on the rectangle [0, lx] x [0, ly]."""
    order = _v(params, "order")
    n_eigs = _v(params, "n_eigenvalues")                 # number of eigenpairs the problem asks for
    maxh = _v(params, "maxh")
    lx, ly = _v(params, "lx"), _v(params, "ly")          # the rectangle [0, lx] x [0, ly]
    # Settings in the text below (not problem values): 10 extra Krylov vectors (the solver's buffer); the 5 %
    # deviation from the rectangle's analytic spectrum above which the generated script stops as unconverged (a
    # stop of the script, never a verdict).
    return f'''\
"""Eigenvalue problem: Laplace — ArnoldiSolver — NGSolve"""
from ngsolve import *
from netgen.occ import WorkPlane, OCCGeometry
import json, math

shape = (WorkPlane().Line({lx}, name="bottom").Rotate(90).Line({ly}, name="right").Rotate(90)
         .Line({lx}, name="top").Rotate(90).Line({ly}, name="left").Rotate(90).Face())
mesh = Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh={maxh}))
fes = H1(mesh, order={order}, dirichlet="bottom|right|top|left")
u, v = fes.TnT()

a = BilinearForm(grad(u)*grad(v)*dx).Assemble()
m = BilinearForm(u*v*dx).Assemble()

gfu = GridFunction(fes, multidim={n_eigs})
# ArnoldiSolver returns the eigenvalues UNSORTED (Krylov ordering) and the
# tail of the requested window may be unconverged garbage (observed:
# lambda_9 = 218523 vs 167.78 while the sorted spectrum was exact to
# 1e-11, in a stress audit on macOS). Request a buffer of extra Krylov
# vectors, then SORT and report only the leading n_eigs.
n_report = {n_eigs}
n_krylov = {n_eigs} + 10
# With real Krylov vectors NGSolve 6.2.2604 returns the right eigenvalues but leaves vectors that are not
# eigenvectors, and from 6.2.2607 on ArnoldiSolver raises NgException 'BaseVector::Set - illegal combination';
# so they come from the complex twin of fes (a and m stay real) and the real part of each mode is copied
# back into gfu below.
fes_k = H1(mesh, order={order}, dirichlet="bottom|right|top|left", complex=True)
gfu_k = GridFunction(fes_k, multidim=n_krylov)
lam_raw = ArnoldiSolver(a.mat, m.mat, fes.FreeDofs(), list(gfu_k.vecs), shift=0)
order_idx = sorted(range(n_krylov), key=lambda i: float(complex(lam_raw[i]).real))
lam = [float(complex(lam_raw[i]).real) for i in order_idx][:n_report]
for _k, _i in enumerate(order_idx[:n_report]):
    gfu.vecs[_k].FV().NumPy()[:] = gfu_k.vecs[_i].FV().NumPy().real

print(f"First {n_eigs} eigenvalues:")
# Analytic Dirichlet spectrum of [0, {lx}] x [0, {ly}]: pi^2 (i^2/{lx}^2 + j^2/{ly}^2). The first
# n_report of them have i, j <= n_report (each larger index has n_report smaller ones below it).
exact = [math.pi**2*(i**2/{lx}**2+j**2/{ly}**2) for i in range(1,n_report+1) for j in range(1,n_report+1)]
exact.sort()
checked = []
for i, (c, ref) in enumerate(zip(lam, exact[:n_report])):
    err = abs(c - ref) / ref
    checked.append((c, ref, err))
    print(f"  lambda_{{i+1}} = {{c:.6f}} (exact: {{ref:.6f}}, error: {{err:.2e}})")

# Self-check: a mis-ordered or unconverged spectrum must not be reported. SETTING: 0.05 is the relative
# deviation from the analytic spectrum above which this script stops; it decides only that stop, never a verdict.
bad = [i + 1 for i, (_c, _r, e) in enumerate(checked) if e > 0.05]
if bad:
    raise SystemExit(
        f"Eigenvalues {{bad}} deviate >5% from the analytic Dirichlet-Laplace "
        f"sequence — spectrum unconverged; increase order / reduce maxh / "
        f"reduce n_eigenvalues.")

# GridFunction(fes, multidim=N) stores N modes in
# gfu.vecs[0..N-1].  gfu.components is for COMPOUND
# FESpaces (e.g. VectorH1*H1), not multidim — using it
# here raises IndexError 'tuple index out of range'.
# To plot the first mode, copy it into gfu.vec and pass
# gfu itself to VTKOutput.
gfu.vec.data = gfu.vecs[0]
vtk = VTKOutput(mesh, coefs=[gfu], names=["eigenmode_1"],
                filename="result", subdivision=1)
vtk.Do()
# lam is already sorted-real (see above).
summary = {{"eigenvalues": [float(l) for l in lam], "n_dofs": fes.ndof}}
with open("results_summary.json", "w") as _f:
    json.dump(summary, _f, indent=2)
print("Eigenvalue solve complete.")
'''


KNOWLEDGE = {
    "eigenvalue": {
        "description": "Eigenvalue problems via ArnoldiSolver (shift-invert Arnoldi)",
        "spaces": "Any H1 space",
        "solver": "ArnoldiSolver(a.mat, m.mat, freedofs, vecs, shift=target)",
        "pitfalls": [
            "[Numerical] ArnoldiSolver(a.mat, m.mat, fes.FreeDofs(), "
            "vecs, shift=target) uses shift-and-invert: eigenvalues "
            "near 'shift' converge fastest. vecs is "
            "list(GridFunction(fes_c, multidim=n).vecs), with fes_c "
            "the complex twin of fes (the same space built with "
            "complex=True, e.g. H1(mesh, order=2, dirichlet=..., "
            "complex=True)). With real Krylov vectors NGSolve "
            "6.2.2604 returns the right eigenvalues but leaves "
            "vectors that are not eigenvectors (relative residual "
            "near 1), and from 6.2.2607 on ArnoldiSolver raises "
            "NgException 'BaseVector::Set - illegal combination'; "
            "so take them from the complex twin and copy .real of "
            "each mode back into a real GridFunction, which gives "
            "the eigenvectors on 6.2.2604 and 6.2.2608 alike; a and "
            "m stay real. "
            "shift=0 fails for "
            "operators whose kernel is LARGE relative to the "
            "space — the H(curl) curl-curl operator, where the "
            "gradient kernel is a substantial fraction of the "
            "free DOFs — raising NgException 'UmfpackInverse: "
            "Numeric factorization failed.' (same family as "
            "maxwell#5). For Laplace eigenproblems with "
            "Dirichlet BCs the matrix is positive-definite so "
            "shift=0 is safe. REFINEMENT: 'the operator has a "
            "null space' is too coarse a rule and costs you a "
            "usable shift. The NEUMANN Laplacian HAS a null "
            "space — one dimension, the constants — and shift=0 "
            "goes straight through it without complaint, "
            "returning the kernel mode as an ordinary eigenvalue "
            "at round-off. Signal: guard on the EXCEPTION, not "
            "on the warning text. The 'matrix is singular' line "
            "that UMFPACK prints alongside it is written through "
            "C stdio and flushed at process exit, so a capture "
            "placed around the ArnoldiSolver call comes back "
            "EMPTY and an agent reading that capture concludes "
            "nothing happened. Catch NgException, and if you "
            "want the shift=0 case to be safe, move the shift "
            "off zero — a non-zero shift completes on the same "
            "operator, so the failure is specific to shift=0 and "
            "not a bad shift in general. (Verified empirically,"
            " refined on NGSolve 6.2.2604 and 6.2.2608 "
            "— the kernel rule is narrower than stated and the "
            "quoted warning text is not capturable.)",
            "[API] GridFunction(fes, multidim=n) allocates space "
            "for n independent vectors (e.g., n eigenvectors). "
            "Accessed via gfu.vecs[i] (a list-like sequence), "
            "NOT via gfu.mdcomponents (which does not exist as "
            "an attribute). Signal: hasattr(gfu, 'vecs') is True, "
            "len(list(gfu.vecs)) == n; hasattr(gfu, "
            "'mdcomponents') is False. (Verified "
            "empirically.)",
            "[Physics] Exact analytic eigenvalues of the "
            "Dirichlet Laplacian on [0,1]^2 are pi^2*(m^2+n^2) "
            "for m, n >= 1. First few: 2*pi^2, 5*pi^2, 5*pi^2 "
            "(degenerate), 8*pi^2, 10*pi^2... Signal: "
            "ArnoldiSolver result on a maxh<=0.05 mesh with "
            "order>=2 elements should agree with these values "
            "to within ~0.5%; larger discrepancy indicates mesh "
            "too coarse or wrong FE order. Measured on "
            "netgen.occ's unit_square with shift=0 and 10 Krylov "
            "vectors from the complex twin of the space "
            "(eigenvalue#0): maxh=0.05 order=2 gives "
            "relative errors 0.000% / 0.001% / 0.001% / 0.003% / 0.005% "
            "for the five lowest; maxh=0.1 order=2 gives 0.003-0.079%; "
            "maxh=0.2 order=1 gives 7.1% / 16.5% / 17.1% / "
            "27.4% / 30.9% — so P1 on a coarse mesh misses the "
            "0.5% bar by a wide margin and the error grows "
            "rapidly up the spectrum. (Verified empirically"
            " on NGSolve 6.2.2604 and 6.2.2608.)",
            "[Syntax] For the generalized eigenvalue problem "
            "A*x = lambda*M*x, pass BOTH matrices to "
            "ArnoldiSolver as a.mat and m.mat — the signature "
            "requires two, so 'passing only A' is not a "
            "reachable mistake. Passing the SAME matrix twice "
            "does NOT fall back to an identity mass: it forms "
            "the pencil "
            "(A, A), whose exact spectrum is all-ones, so what "
            "comes back is 1.0 plus floating-point noise. "
            "Signal: on netgen.geom2d's unit_square maxh=0.1, "
            "H1(order=2, dirichlet='.*'), shift=0, 8 Krylov vectors "
            "from the complex twin of the space (eigenvalue#0), "
            "ArnoldiSolver(a.mat, a.mat, ...) returns 1.0 among "
            "values of magnitude 1e14 and above, noise whose digits "
            "change from call to call, while the correct (a.mat, "
            "m.mat) call returns 19.7398, 49.3576, 49.3585, 78.9965. "
            "Any eigenvalue "
            "of exactly 1.0 or of magnitude 1e14+ from an "
            "elliptic eigenproblem means you duplicated the "
            "matrix. (Verified empirically on NGSolve 6.2.2604 and "
            "6.2.2608.)",
            "[API] Alternative eigenvalue solver: "
            "ngsolve.solvers.PINVIT (preconditioned inverse "
            "iteration) for the lowest eigenvalues. PINVIT "
            "scales better than ArnoldiSolver on large meshes "
            "because it does NOT need a global factorisation — "
            "only a preconditioner application per iteration. "
            "Signal: PINVIT result on a mesh with > 10^5 dofs "
            "completes in a fraction of the wall time of "
            "ArnoldiSolver; PINVIT's per-iter cost is O(N) "
            "vs ArnoldiSolver's O(N^1.5). (Not verified by execution.)",
        ],
    },
}

GENERATORS = {
    "eigenvalue_2d": _eigenvalue_2d,
}
