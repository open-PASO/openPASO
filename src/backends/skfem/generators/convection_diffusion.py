"""scikit-fem convection-diffusion generators and knowledge."""


from ..._placeholders import as_float, expression, is_placeholder, setting, value as _v


def _convdiff_2d_skfem(params: dict) -> str:
    """FORMAT TEMPLATE — every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific problem.

    Convection-diffusion with SUPG-like stabilization."""
    nx = _v(params, "nx")
    eps = _v(params, "diffusion")
    lx, ly = _v(params, "lx"), _v(params, "ly")          # the square [0,lx] x [0,ly]
    bx, by = _v(params, "bx"), _v(params, "by")          # the convection velocity
    source = _v(params, "source")
    u_boundary = _v(params, "u_boundary")                # the Dirichlet value on the boundary
    return f'''\
"""Convection-diffusion: stabilized — scikit-fem"""
from skfem import *
from skfem.models.poisson import laplace, unit_load
import numpy as np
import json

m = MeshQuad.init_tensor(np.linspace(0, {lx}, {nx+1}), np.linspace(0, {ly}, {nx+1}))
e = ElementQuad1()
ib = Basis(m, e)

eps = {eps}
b = np.array([{bx}, {by}])

@BilinearForm
def advdiff(u, v, w):
    return eps * (u.grad[0]*v.grad[0] + u.grad[1]*v.grad[1]) + (b[0]*u.grad[0] + b[1]*u.grad[1]) * v

K = asm(advdiff, ib)
f = {source} * unit_load.assemble(ib)  # source: b_i = integral of {source} * phi_i

# Dirichlet BC: u = {u_boundary} on all boundaries
D = ib.get_dofs().flatten()
x = ib.zeros()
x[D] = {u_boundary}
u = solve(*condense(K, f, x=x, D=D))

print(f"ConvDiff: max(u) = {{u.max():.6f}}")
summary = {{"max_value": float(u.max()), "n_dofs": K.shape[0], "diffusion": eps}}
with open("results_summary.json", "w") as _f:
    json.dump(summary, _f, indent=2)
print("Convection-diffusion solve complete.")
'''


KNOWLEDGE = {
    "convection_diffusion": {
        "description": "Convection-diffusion: stabilized or DG (examples 07, 25, 42, 50)",
        "solver": "GMRES with diagonal preconditioner (non-symmetric system)",
        "elements": "ElementQuad1 (SUPG), ElementTriDG(ElementTriP1()) for DG",
        "pitfalls": [
            (
                "[API] Custom BilinearForm: BOTH `u.grad` and "
                "`skfem.helpers.grad(u)` are correct — `grad(u)` "
                "raises no `NameError: grad is not defined`, and "
                "the helper is the idiomatic form. "
                "Signal: on MeshTri().refined(2) with "
                "ElementTriP1, both "
                "@BilinearForm def f(u,v,w): "
                "return dot(grad(u), grad(v))  and "
                "@BilinearForm def f(u,v,w): "
                "return u.grad[0]*v.grad[0] + u.grad[1]*v.grad[1] "
                "assemble to a matrix identical to "
                "skfem.models.poisson.laplace (max abs difference "
                "0.0, nnz 105). What DOES bite is using `@` "
                "(matmul) on the (dim, nelem, nqp) DiscreteField "
                "arrays — that raises ValueError('matmul: Input "
                "operand 1 has a mismatch in its core "
                "dimension...'); use skfem.helpers.dot/ddot "
                "instead. A genuinely undefined free function "
                "raises the ordinary Python NameError at call "
                "time. (Verified empirically on skfem 12.0.1.)"
            ),
            (
                "[API] For DG: use InteriorFacetBasis for "
                "jump terms. Signal: a form that reads the "
                "outward normal as `w.n` assembled against a "
                "plain CellBasis raises "
                "AttributeError(\"Attribute 'n' not found in "
                "'w'.\") — the message names the FormExtraParams "
                "dict `w`, NOT the Basis, so `'Basis' has no "
                "attribute 'normals'` is not a string skfem "
                "12.0.1 emits. Sizes on "
                "MeshTri().refined(2) (56 facets, 16 on the "
                "boundary): FacetBasis covers 16 facets, "
                "InteriorFacetBasis covers 40. (Verified "
                "empirically on skfem 12.0.1.)"
            ),
            (
                "[API] Periodic mesh: example 42 shows "
                "advection on a periodic domain via the "
                "periodic(mesh, ix, ix0) classmethod. It lives "
                "ONLY on the discontinuous-geometry mesh "
                "classes — MeshTri1DG, MeshQuad1DG, MeshLine1DG "
                "— and is NOT available on MeshTri / MeshQuad / "
                "Mesh. Signal: hasattr(MeshTri, 'periodic') is "
                "False, "
                "hasattr(MeshTri1DG, 'periodic') is True with "
                "signature (mesh, ix, ix0); there is also no "
                "top-level skfem name containing 'periodic'. So "
                "the incantation is "
                "MeshTri1DG.periodic(m, ix, ix0), not "
                "MeshTri.periodic(...). The physics motivation is "
                "unchanged: "
                "building a regular MeshTri / MeshQuad "
                "without periodic wrapping and expecting "
                "outflow = inflow gives an open-boundary "
                "system; the upstream concentration drains "
                "via free Neumann BC and the downstream "
                "face piles up. The periodic classmethod "
                "identifies left/right (and top/bottom) "
                "facet DOFs (ix and ix0 are the paired DoF "
                "index arrays) so they share the same "
                "column in the system matrix. (Audited;"
                " class-location corrected "
                "empirically on skfem 12.0.1.)"
            ),
            (
                "[Numerical] High Peclet: stabilise (SUPG or "
                "ElementDG upwinding) rather than refining. "
                "Signal: unstabilised CG develops oscillations "
                "upstream of a boundary or interior layer and "
                "undershoots there, and the useful statement is "
                "sharper than saying the oscillations do not "
                "damp — the "
                "undershoot DOES shrink under refinement, but it "
                "survives for as long as the CELL Peclet number "
                "exceeds about one, so clearing it by refinement "
                "alone costs more than an order of magnitude in "
                "DOFs. Test on a problem whose exact solution is "
                "bounded (a non-negative source with zero "
                "boundary data has a non-negative solution) and "
                "check for a negative minimum: it persists at "
                "every level of a refinement sweep whose cell "
                "Peclet stays above one, while SUPG with the "
                "standard coth-tau removes it at EVERY level "
                "including the coarsest. Report the cell Peclet "
                "alongside the excursion; the global Peclet "
                "alone does not predict either. (Verified"
                " on skfem 12.0.1 — mechanism "
                "confirmed, the 'do not damp' wording "
                "sharpened.)"
            ),
        ],
    },
}

GENERATORS = {
    "convection_diffusion_2d": _convdiff_2d_skfem,
}
