"""Convection-diffusion (SUPG) generator for FEniCSx/dolfinx.

Variants: 2d
"""


KNOWLEDGE = {
    # ─────────────────────────────────────────────────────────────────
    # _SERVING_STATUS (added 2026-08-03)
    # This dict is SHADOWED and is NOT what an agent receives.
    # fenics/backend.py:get_knowledge() returns
    # src/tools/deep_knowledge.py::_FENICS_KNOWLEDGE['convection_diffusion'] for this
    # physics and never falls through to here. Editing the pitfalls
    # below changes nothing an agent can see. The claims here were NOT
    # re-verified in the 2026-08-03 execution pass for exactly that
    # reason — treat them as unverified history, and make corrections
    # in deep_knowledge.py instead.
    # ─────────────────────────────────────────────────────────────────
    "description": "Convection-diffusion with SUPG stabilization",
    "weak_form": "(eps*grad(u) + b*u, grad(v))*dx + tau*(b\u00b7grad(u), b\u00b7grad(v))*dx = (f, v+tau*b\u00b7grad(v))*dx",
    "function_space": "Lagrange order 1",
    "solver": {"ksp_type": "preonly", "pc_type": "lu"},
    "pitfalls": [
        "[Numerical] Streamline-upwind Petrov-Galerkin (SUPG) "
        "stabilisation needs "
        "tau = h/(2|b|) * (coth(Pe) - 1/Pe), where the local Peclet "
        "number is Pe = |b|*h/(2*eps). Signal: using a constant tau "
        "(e.g. tau = 0.1) in the dolfinx BilinearForm produces "
        "under-stabilisation in cells where Pe > 1 — the Function "
        "shows visible wiggles in the XDMFFile output downstream of "
        "the source. Use the per-cell formula with ufl.CellDiameter "
        "and ufl.sqrt(ufl.dot(b, b)). (Audited.)",
        "[Numerical] Without SUPG / GLS stabilisation, plain "
        "Galerkin in dolfinx develops oscillations for local "
        "Peclet > 1. Signal: a dolfinx LinearProblem solve at Pe=10 "
        "shows oscillations growing geometrically downstream of "
        "boundary layers in the XDMFFile Function; adding the "
        "tau*(b·grad(u), b·grad(v))*dx SUPG term removes them. "
        "(Audited.)",
        "[API] The element size h needed for tau is given by "
        "ufl.CellDiameter(domain) — NOT a global constant. Signal: "
        "computing tau with a hard-coded h = 1/nx (instead of "
        "ufl.CellDiameter) gives wrong stabilisation on non-uniform "
        "meshes; the dolfinx Function output shows residual "
        "oscillations in refined regions. (Audited.)",
        "[Numerical] Pure advection (eps=0) makes the Galerkin "
        "system hyperbolic — SUPG is insufficient. Use DG methods "
        "(jump terms, upwind flux) instead. Signal: setting eps=0 in "
        "the convection-diffusion dolfinx form and running with SUPG "
        "yields NaN within a few NewtonSolver iterations or a "
        "fundamentally wrong Function profile; switching to a DG "
        "discretisation (fem.functionspace with "
        "basix.ufl.element('Discontinuous Lagrange', ...) + upwind "
        "flux) recovers the correct solution. (Audited.)",
    ],
}

VARIANTS = ["2d"]


from ..._placeholders import as_float, setting, value as _v


def generate(variant: str, params: dict) -> str:
    """Dispatch to the appropriate convection-diffusion variant."""
    generators = {
        "2d": _convection_diffusion_2d,
    }
    gen = generators.get(variant)
    if not gen:
        raise ValueError(f"Unknown convection_diffusion variant: {variant!r}. Available: {list(generators)}")
    return gen(params)


def _convection_diffusion_2d(params: dict) -> str:
    """FORMAT TEMPLATE: generates a runnable FEniCSx script.

    All parameter defaults are placeholders. The user/agent must set values
    appropriate to the specific problem being solved.
    """
    nx = _v(params, "nx")
    eps = _v(params, "diffusion")
    degree = _v(params, "degree")
    u_boundary = _v(params, "u_boundary")                # Dirichlet value on the boundary
    bx, by = _v(params, "bx"), _v(params, "by")          # the constant velocity
    source = _v(params, "source")
    tau_supg = _v(params, "tau_supg")                    # the SUPG parameter tau (a free stabilization parameter)
    lx, ly = _v(params, "lx"), _v(params, "ly")          # the rectangle [0, lx] x [0, ly]
    return f'''\
"""Convection-diffusion: SUPG stabilized — FEniCSx"""
from mpi4py import MPI
from dolfinx import mesh, fem, default_scalar_type
from dolfinx.fem.petsc import LinearProblem
import ufl
import numpy as np

domain = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [{lx}, {ly}]], [{nx}, {nx}], mesh.CellType.triangle)
gdim = domain.geometry.dim
tdim = domain.topology.dim
fdim = tdim - 1
domain.topology.create_connectivity(fdim, tdim)

V = fem.functionspace(domain, ("Lagrange", {degree}))

def boundary(x):
    return np.isclose(x[0], 0) | np.isclose(x[0], {lx}) | np.isclose(x[1], 0) | np.isclose(x[1], {ly})
bc_facets = mesh.locate_entities_boundary(domain, fdim, boundary)
bc = fem.dirichletbc(default_scalar_type({u_boundary}),
    fem.locate_dofs_topological(V, fdim, bc_facets), V)

u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
b = ufl.as_vector([{bx}, {by}])
eps = {eps}
f_src = fem.Constant(domain, default_scalar_type({source}))

# Standard Galerkin + SUPG stabilization
h = ufl.CellDiameter(domain)
Pe = ufl.sqrt(ufl.dot(b, b)) * h / (2.0 * eps)
# tau: the SUPG parameter, a free stabilization parameter to set for your problem (a classical choice is
# h / (2 |b|) * (coth(Pe) - 1 / Pe), nodally exact for linear elements in 1-D: Brooks & Hughes 1982)
tau = {tau_supg}

a = (eps * ufl.dot(ufl.grad(u), ufl.grad(v)) + ufl.dot(b, ufl.grad(u)) * v) * ufl.dx
a += tau * ufl.dot(b, ufl.grad(u)) * ufl.dot(b, ufl.grad(v)) * ufl.dx
L = f_src * v * ufl.dx + tau * f_src * ufl.dot(b, ufl.grad(v)) * ufl.dx

problem = LinearProblem(a, L, bcs=[bc],
    petsc_options_prefix="cd",
    petsc_options={{"ksp_type": "preonly", "pc_type": "lu"}})
uh = problem.solve()
uh.name = "concentration"

from dolfinx.io import XDMFFile
with XDMFFile(domain.comm, "result.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(uh)

print(f"max(u) = {{uh.x.array.max():.6f}}")
print("Convection-diffusion solve complete.")
'''
