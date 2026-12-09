"""NGSolve Maxwell equations generators and knowledge."""


from ..._placeholders import as_float, expression, is_placeholder, setting, value as _v


def _maxwell_3d(params: dict) -> str:
    """FORMAT TEMPLATE — every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific problem.

    3D magnetostatics with HCurl (Nedelec) elements."""
    order = _v(params, "order")
    maxh = _v(params, "maxh")
    a_out, a_in = _v(params, "outer_half"), _v(params, "inner_half")   # half-widths of the outer and source boxes
    J_x, J_y, J_z = _v(params, "J_x"), _v(params, "J_y"), _v(params, "J_z")   # the source current density
    A_outer_x, A_outer_y, A_outer_z = _v(params, "A_outer_x"), _v(params, "A_outer_y"), _v(params, "A_outer_z")   # a field whose tangential trace on "outer" is the datum
    reg = _v(params, "reg")                              # the regularization reg/mu0 u.v (a free stabilization parameter)
    return f'''\
"""Magnetostatics: curl-curl equation — HCurl (Nedelec) — NGSolve"""
from ngsolve import *
from netgen.csg import *
import json, math

# Geometry with material region — set for your problem.
# netgen.csg.CSGeometry.Add does NOT accept a 'mat=' kwarg
# (signature: Add(solid, bcmod=[], maxh=..., col=(), ...)).
# Attach material names by calling .mat('name') on the
# Solid itself BEFORE passing it to Add — see pitfall on
# CSG material tagging below.
geo = CSGeometry()
outer = OrthoBrick(Pnt(-{a_out},-{a_out},-{a_out}), Pnt({a_out},{a_out},{a_out})).bc("outer")
inner = OrthoBrick(Pnt(-{a_in},-{a_in},-{a_in}), Pnt({a_in},{a_in},{a_in}))
geo.Add((outer - inner).mat("air"))
geo.Add(inner.mat("source"))
mesh = Mesh(geo.GenerateMesh(maxh={maxh}))

fes = HCurl(mesh, order={order}, dirichlet="outer", nograds=True)
u, v = fes.TnT()

mu0 = 4*math.pi*1e-7
# curl-curl + regularization
a = BilinearForm(fes)
a += 1/mu0 * curl(u)*curl(v)*dx + {reg}/mu0 * u*v*dx
a.Assemble()

# Source current — set for your problem. It enters through Parameters: a zero constant collapses and
# NGSolve refuses it ('Linearform must have TestFunction'); a Parameter assembles every value, 0 included.
# The air carries no current (the material default).
J = mesh.MaterialCF({{"source": CoefficientFunction((Parameter({J_x}), Parameter({J_y}), Parameter({J_z})))}},
                    default=(0, 0, 0))
f = LinearForm(J*v*dx).Assemble()

gfu = GridFunction(fes)
# the tangential trace on "outer" on its dofs, then the correction on the free dofs
gfu.Set(CoefficientFunction(({A_outer_x}, {A_outer_y}, {A_outer_z})), BND)
r = f.vec.CreateVector()
r.data = f.vec - a.mat * gfu.vec
gfu.vec.data += a.mat.Inverse(fes.FreeDofs()) * r

# Magnetic field B = curl(A)
print(f"DOFs: {{fes.ndof}}, Elements: {{mesh.ne}}")
vtk = VTKOutput(mesh, coefs=[gfu, curl(gfu)], names=["A_field", "B_field"],
                filename="result", subdivision=0)
vtk.Do()
summary = {{"n_dofs": fes.ndof, "n_elements": mesh.ne}}
with open("results_summary.json", "w") as _f:
    json.dump(summary, _f, indent=2)
print("Maxwell magnetostatics solve complete.")
'''


KNOWLEDGE = {
    "maxwell": {
        "description": "Maxwell equations with HCurl (Nedelec) edge elements",
        "spaces": "HCurl(mesh, order=k, nograds=True) — tangential continuity",
        "solver": "Direct for small. HCurlAMG preconditioner for large systems",
        "pitfalls": [
            "[API] netgen.csg.CSGeometry.Add does NOT accept a "
            "'mat=' keyword argument — its signature is Add(solid, "
            "bcmod=[], maxh=..., col=(), transparent=False, "
            "layer=1). Calling geo.Add(solid, mat='source') raises "
            "TypeError 'Invoked with: <CSGeometry>, <Solid>; "
            "kwargs: mat=...'. Attach material names by chaining "
            ".mat('name') on the Solid BEFORE passing it to Add: "
            "geo.Add(inner.mat('source')); geo.Add((outer - "
            "inner).mat('air')). Signal: TypeError from "
            "netgen.libngpy._csg.CSGeometry.Add showing the "
            "'mat=' kwarg in the message. (Verified empirically.)",
            "[Numerical] For SOURCE problems (magnetostatics): use "
            "HCurl(..., nograds=True) to remove the gradient kernel, "
            "plus a 1e-8*u*v*dx regularisation. Signal: without "
            "nograds (and without regularisation), BilinearForm."
            "Assemble succeeds but BilinearForm.mat.Inverse raises "
            "NgException 'UmfpackInverse: Numeric factorization "
            "failed. UMFPACK ... WARNING: matrix is singular' "
            "because the gradient kernel of HCurl is in the null "
            "space of curl-curl. (Verified empirically: the "
            "singular-matrix text is real but it is wrapped by "
            "UmfpackInverse; there is no bare 'matrix is singular' "
            "or 'pivot too small' message.)",
            "[Numerical] For EIGENVALUE problems: do NOT use "
            "nograds=True — it degrades accuracy and causes "
            "eigenvalues to converge FROM BELOW. Use the full "
            "HCurl space with ArnoldiSolver(shift=<near expected "
            "eigenvalue>). Signal: ArnoldiSolver eigenvalues "
            "computed with nograds=True are systematically "
            "smaller than analytic cavity eigenvalues "
            "by a LARGE margin, not a few percent. Signal: unit "
            "cube cavity (exact lowest k^2 = 2*pi^2 = 19.7392), "
            "HCurl(order=2, dirichlet='.*'), maxh=0.35, "
            "ArnoldiSolver(shift=15): with nograds=True the "
            "lowest three computed eigenvalues are 15.86 / 16.03 "
            "/ 16.34, i.e. -19.6% / -18.8% / -17.2% BELOW "
            "analytic (ndof 964); with nograds=False they are "
            "19.81 / 19.81 / 19.81, i.e. +0.37% / +0.38% / "
            "+0.38% ABOVE analytic (ndof 1836). Note the cavity "
            "formula k^2 = (m*pi/Lx)^2 + (n*pi/Ly)^2 is the 2-D "
            "one; Maxwell here is 3-D, so use "
            "k^2 = pi^2*(l^2+m^2+n^2). (Verified "
            "empirically on NGSolve 6.2.2604: the shift is "
            "far larger than a few percent.)",
            "[Physics] B = curl(A) — magnetic field is the curl of "
            "the vector potential. Forgetting the curl gives B == A "
            "(vector potential treated as field) and Tesla units "
            "off by order(curl) ~ 1/L. Signal: the post-processed "
            "max_B of the HCurl GridFunction is on the order of "
            "the prescribed Dirichlet value of the A "
            "CoefficientFunction directly (no curl spatial "
            "derivative taken).",
            "[Syntax] Complex-valued for time-harmonic: HCurl("
            "mesh, complex=True). On a real HCurl (complex=False) "
            "space, adding a BilinearForm integrator with an "
            "explicit complex coefficient (e.g. 1j*curl(u)*"
            "curl(v)*dx) raises NgException at BilinearForm."
            "Assemble. Signal: NgException with text 'real "
            "Evaluate called for complex ScaleCF' from 'Assemble "
            "BilinearForm'. (Verified empirically: there is "
            "no 'complex values cannot be assigned to a real "
            "FESpace' in NGSolve 6.2; the emitted string is "
            "the ScaleCF one above.)",
            "[Physics] 3D only — 2D Maxwell reduces to scalar "
            "Helmholtz, NOT to vector HCurl. Defining HCurl(mesh) "
            "on a 2D mesh produces a 1-component space and "
            "curl(u) is a scalar, not a vector. Signal: in 2D, "
            "fes.dim == 1 (scalar) instead of 2 (vector) on an "
            "HCurl space, and BilinearForm += curl(u)*curl(v)*dx "
            "assembles a scalar Helmholtz operator without "
            "warning.",
            "[Numerical] ArnoldiSolver shift: set near expected "
            "eigenvalue range, not near zero. Estimate the lowest "
            "eigenvalue analytically first (k^2 ~ (pi/L)^2 for "
            "cavity); shift=0.5*k^2_expected works well. Signal: "
            "ArnoldiSolver with shift=0.0 on a curl-curl matrix "
            "raises NgException 'UmfpackInverse: Numeric "
            "factorization failed. UMFPACK ... WARNING: matrix "
            "is singular' BEFORE returning any eigenvalues — the "
            "shifted operator A - 0*M = A has the gradient kernel "
            "in its null space, so the direct factorisation of "
            "the shift-and-invert system fails. With a small "
            "non-zero shift away from physical spectrum, the "
            "solver runs but returns eigenvalues clustered near "
            "the shift, missing the physical modes. (Verified "
            "empirically: it does not return eigenvalues near "
            "0; the failure is the factorisation error before "
            "any eigenvalue is returned.)",
            "[API] Eigenvalue solvers return complex values even "
            "for real-symmetric problems — take .real before "
            "comparison. Signal: numpy.array(ArnoldiSolver result) "
            "has dtype complex128; comparing to analytic real "
            "eigenvalues without .real raises TypeError or "
            "produces nan from complex>real.",
            "[Syntax] Applying curl() to a scalar H1 trial "
            "function is rejected, but the message and the catch "
            "site are DIMENSION-DEPENDENT — and Maxwell is a 3-D "
            "physics, which is the bad case. In 2D: "
            "curl(H1(mesh).TrialFunction()) raises "
            "NgException('Operator \"curl\" does not exist for "
            "H1HighOrderFESpace!') at form construction. In 3D "
            "the SAME expression SUCCEEDS — it silently resolves "
            "to the 'boundaryrot' operator and returns a dim-3 "
            "ProxyFunction — and the failure is deferred to "
            "assembly, where it reads NgException('Trialfunction "
            "does not support VOL-forms, maybe a Trace() operator "
            "is missing, type = boundaryrot'). Separately, "
            "curl() on VectorH1 raises "
            "NgException('Operator \"curl\" does not exist for "
            "VectorH1FESpace!') in both dimensions. Signal: grep "
            "for 'boundaryrot' in 3D, 'does not exist for "
            "H1HighOrderFESpace' in 2D. (Verified "
            "empirically on NGSolve 6.2.2604; the 3-D and "
            "the 2-D message differ.)",
            "[Syntax] grad() IS defined on HCurl. On a 3D "
            "HCurl(order=1), grad(u) builds fine and returns a "
            "ProxyFunction with dim=9 / dims=(3,3), and "
            "BilinearForm += InnerProduct(grad(u), grad(v))*dx "
            "ASSEMBLES cleanly (nnz=2712 on unit_cube maxh=0.5). "
            "What actually fails is the literal scalar-Poisson "
            "spelling grad(u)*grad(v)*dx, because '*' on two 3x3 "
            "matrices is a matrix product, not an inner product, "
            "so the integrand is not scalar. Signal: "
            "NgException('SymbolicBFI needs scalar-valued "
            "CoefficientFunction') — the message mentions "
            "neither 'grad' nor 'HCurl', so don't grep for those. "
            "(Verified empirically on NGSolve 6.2.2604.)",
            "[API] LinearForm += f*v*dx where f is a 3-vector "
            "and v is a scalar (H1) test function is a vector-"
            "source on a scalar form. Signal: NgException about "
            "SymbolicLFI requiring 'scalar-valued' integrand; "
            "the same JJ vector that works on HCurl test "
            "functions raises immediately on H1 test functions.",
        ],
    },
}

GENERATORS = {
    "maxwell_3d_magnetostatics": _maxwell_3d,
}
