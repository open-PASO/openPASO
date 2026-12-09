"""NGSolve mixed Poisson generators and knowledge."""


from ..._placeholders import as_float, expression, is_placeholder, setting, value as _v


def _mixed_poisson_2d(params: dict) -> str:
    """FORMAT TEMPLATE — every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific problem.

    Mixed Poisson with H(div)/L2 (Raviart-Thomas + piecewise constants)."""
    order = _v(params, "order")
    maxh = _v(params, "maxh")
    source = _v(params, "source")
    lx, ly = _v(params, "lx"), _v(params, "ly")          # the rectangle [0, lx] x [0, ly]
    u_boundary = _v(params, "u_boundary")                # the Dirichlet value of u on the boundary
    return f'''\
"""Mixed Poisson: sigma = -grad(u), div(sigma) = f — HDiv/L2 — NGSolve"""
from ngsolve import *
from netgen.occ import WorkPlane, OCCGeometry
import json

shape = (WorkPlane().Line({lx}, name="bottom").Rotate(90).Line({ly}, name="right").Rotate(90)
         .Line({lx}, name="top").Rotate(90).Line({ly}, name="left").Rotate(90).Face())
mesh = Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh={maxh}))

# Raviart-Thomas for flux, L2 for scalar.
# CRITICAL PAIRING (see pitfall #0): RT_k must be paired with
# L2(order=k), NOT L2(order=k-1). HDiv(order=k, RT=True) x
# L2(order=k-1) assembles and solves without any error but does
# NOT converge under refinement. If you prefer the L2(order=k-1)
# partner, drop RT=True (that is BDM_k, which is the stable
# partner for L2(k-1)).
V = HDiv(mesh, order={order}, RT=True)
Q = L2(mesh, order={order})
X = V * Q
(sigma, u), (tau, v) = X.TnT()

n = specialcf.normal(2)
a = BilinearForm(X)
a += (sigma*tau + div(sigma)*v + div(tau)*u)*dx
a.Assemble()

f = LinearForm(X)
f += -{source}*v*dx  # source f={source}
# Dirichlet value u = {u_boundary}: in the mixed form it is natural, the boundary term (u, tau.n)
f += {u_boundary} * (tau.Trace() * n) * ds
f.Assemble()

gfu = GridFunction(X)
gfu.vec.data = a.mat.Inverse(X.FreeDofs()) * f.vec

flux = gfu.components[0]
scalar = gfu.components[1]
max_u = Integrate(scalar, mesh) / Integrate(1, mesh)  # mean value
print(f"Mean u: {{max_u:.6f}}")

vtk = VTKOutput(mesh, coefs=[flux, scalar], names=["flux", "potential"],
                filename="result", subdivision=0)
vtk.Do()
summary = {{"n_dofs": X.ndof, "mean_value": float(max_u)}}
with open("results_summary.json", "w") as _f:
    json.dump(summary, _f, indent=2)
print("Mixed Poisson solve complete.")
'''


KNOWLEDGE = {
    "mixed_poisson": {
        "description": "Mixed Poisson with H(div)/L2 (Raviart-Thomas flux recovery)",
        "spaces": (
            "HDiv(mesh, order=k, RT=True) * L2(mesh, order=k)  "
            "[Raviart-Thomas RT_k]  OR  "
            "HDiv(mesh, order=k) * L2(mesh, order=k-1)  "
            "[BDM_k, the RT=False default]. Do NOT cross the two "
            "pairings — see pitfall #0."
        ),
        "solver": "Direct (saddle-point) or iterative with Schur complement",
        "pitfalls": [
            (
                "[Numerical] RT=True gives Raviart-Thomas RT_k; "
                "RT=False (the DEFAULT) gives BDM_k. They need "
                "DIFFERENT L2 partners and crossing them is the "
                "single worst trap in this physics: "
                "HDiv(order=k, RT=True) * L2(order=k-1) "
                "assembles, factorises and returns a plausible "
                "answer that DOES NOT CONVERGE, while "
                "HDiv(order=k, RT=False) * L2(order=k) is "
                "exactly singular and raises. Measured on "
                "unit_square for -Lap u = 1, u=0: the RT_1 x L2(0) pairing "
                "misses mean(u) at maxh = 0.2 / 0.1 / "
                "0.05 / 0.025 by a 75% error that gets slightly "
                "WORSE under refinement (MMS L2 rates -0.04, "
                "-0.01 for both flux and u). The correct RT_1 x "
                "L2(1) pairing converges (errors 4.8e-05 / 3.3e-06 / 2.4e-07), "
                "and BDM order 1 -- HDiv(order=1, RT=False) -- "
                "x L2(0) gives the identical numbers. "
                "MMS rates with correct pairings: RT_k x L2(k) -> "
                "flux and u both k+1 (measured 1.96/2.09 and "
                "2.11/2.17 at k=1; 3.05/3.25 and 3.16/3.16 at "
                "k=2); BDM_k x L2(k-1) -> flux k+1, u k "
                "(measured 2.04/2.09 and 1.04/1.06 at k=1). "
                "ndof check on unit_square maxh=0.3: order=1 "
                "RT=True 132 vs RT=False 84; order=2 270 vs 198; "
                "at order=0 the flag is a no-op (42 either way). "
                "Signal: refine twice and watch a scalar "
                "functional — a mis-paired mixed system is FLAT "
                "or drifting, not converging. (Verified "
                "empirically on NGSolve 6.2.2604 : the RT_k x L2(k-1) pairing is broken, and 'if a user forgets RT=True the rate matches BDM exactly' does not hold: with the documented L2(k-1) partner, forgetting RT=True is what makes it work.)"
            ),
            (
                "[Numerical] Normal component continuous across "
                "elements; div well-defined, so a normal-flux "
                "jump term is mathematically zero. In practice "
                "you do not get a zero number — you get an "
                "exception: Integrate of "
                "`(gfu*n - gfu.Other()*n)**2 * dx(skeleton=True)` "
                "on an HDiv GridFunction raises NgException. On "
                "NGSolve 6.2.2604 its text is 'other mir not set, pls "
                "report to developers', because "
                ".Other() is only wired up inside a BilinearForm "
                "skeleton assembly, not inside a standalone "
                "Integrate; on 6.2.2608 it is 'Integrate does not "
                "support dx(skeleton=True) (integration over interior "
                "facets)', raised for every skeleton integrand. "
                "Signal: that NgException from Integrate, with either "
                "text. Don't try to measure the jump; rely "
                "on the conformity. (Verified empirically on 6.2.2604 and "
                "6.2.2608: the Integrate raises; the integrand does not come "
                "back as zero.)"
            ),
            (
                "[Numerical] Saddle-point system — use a direct "
                "solver or a block preconditioner. Signal: with "
                "a MIS-PAIRED flux/scalar combination the direct "
                "path is the one that talks: "
                "a.mat.Inverse(X.FreeDofs(), inverse='umfpack') "
                "prints 'UMFPACK V5.7.4 ...: WARNING: matrix is "
                "singular' and then raises "
                "NgException('UmfpackInverse: Numeric "
                "factorization failed.'). NOTE: `KSPSolve: "
                "DIVERGED_INDEFINITE_PC` is a PETSc message and "
                "is NOT emitted anywhere in the NGSolve stack. "
                "(Verified empirically.)"
            ),
        ],
    },
}

GENERATORS = {
    "mixed_poisson_2d": _mixed_poisson_2d,
}
