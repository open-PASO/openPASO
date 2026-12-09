"""Maxwell / curl-curl generator for FEniCSx/dolfinx.

Variants: 2d
"""


KNOWLEDGE = {
    # ─────────────────────────────────────────────────────────────────
    # _SERVING_STATUS (added 2026-08-03)
    # This dict is SHADOWED and is NOT what an agent receives.
    # fenics/backend.py:get_knowledge() returns
    # src/tools/deep_knowledge.py::_FENICS_KNOWLEDGE['maxwell'] for this
    # physics and never falls through to here. Editing the pitfalls
    # below changes nothing an agent can see. The claims here were NOT
    # re-verified in the 2026-08-03 execution pass for exactly that
    # reason — treat them as unverified history, and make corrections
    # in deep_knowledge.py instead.
    # ─────────────────────────────────────────────────────────────────
    "description": "Maxwell curl-curl: ∇×(μ⁻¹ ∇×E) - k₀²εᵣE = J. H(curl) (Nédélec / N1E) elements.",
    "weak_form": "inner(curl(E), curl(v))*dx - k0**2 * eps_r * inner(E, v)*dx = inner(J, v)*dx",
    "function_space": (
        "Nédélec 1st kind (N1E) — H(curl) conforming, tangential "
        "continuity across element interfaces. Build via "
        "basix.ufl.element with family=basix.ElementFamily.N1E."
    ),
    "solver": {
        "real": "GMRES + AMS preconditioner (hypre) for H(curl)",
        "complex": "GMRES + ILU (complex PETSc build required)",
    },
    "pitfalls": [
        "[API] Use Nédélec H(curl), NOT Lagrange. Standard Lagrange P1/P2 "
        "for vector fields gives spurious modes near corners (Maxwell "
        "is unstable on H1). "
        "Signal: solution has parasitic high-frequency oscillations at "
        "geometric corners, growing with mesh refinement instead of decaying.",
        "[Syntax] basix N1E element constructor: basix.ufl.element("
        "basix.ElementFamily.N1E, domain.basix_cell(), order). "
        "Signal: passing 'Nedelec' as a string raises 'unknown family'.",
        "[Numerical] curl-curl is INDEFINITE (like Helmholtz). CG fails. "
        "Use GMRES + AMS (hypre) preconditioner for large problems. "
        "Signal: SolverCG breakdown / oscillating residual on Maxwell.",
        "[Integration] BCs in H(curl): tangential component is "
        "constrained (perfect electric conductor: n × E = 0). Use "
        "fem.locate_dofs_topological on the Nedelec space — Dirichlet "
        "on E projects the tangential component to zero. "
        "Signal: using the wrong dolfinx dirichletbc type (e.g. "
        "fixing all components of the Nedelec Function) produces "
        "an over-constrained solution with wrong eigenmodes.",
        "[Output] Nédélec / H(curl) Functions CANNOT be written "
        "directly to VTX or XDMF for visualization — both writers "
        "raise 'Cannot interpolate function ... to the VTX output "
        "basis' / 'ADIOS2 VTX only supports Lagrange elements' or "
        "the equivalent XDMF check. ParaView/VisIt also can't "
        "render H(curl) DOFs sensibly because they're edge "
        "tangents, not nodal point values. Workaround (canonical, "
        "from cpp/demo/interpolation-io/main.cpp:interpolate_nedelec): "
        "create a vector-valued DISCONTINUOUS Lagrange space of "
        "the SAME OR HIGHER degree, interpolate the Nedelec "
        "Function into it via `u_dg.interpolate(u_nedelec)`, then "
        "VTX/XDMF-write u_dg. The 6th positional arg of "
        "basix.create_element / basix.ufl.element is the "
        "`discontinuous` bool — set True. Example: for N1E degree "
        "2, build a degree-2 vector DG Lagrange space (it contains "
        "N1E degree 2). Signal: opening the resulting .bp file in "
        "ParaView, the tangential component is continuous across "
        "edges while the normal component visibly jumps at "
        "interfaces — that's the correct H(curl) signature, not "
        "a bug. (File walk cpp/demo/interpolation-io/main.cpp.)",
    ],
}

VARIANTS = ["2d"]


from ..._placeholders import as_float, setting, value as _v


def generate(variant: str, params: dict) -> str:
    """Dispatch to the appropriate Maxwell variant."""
    generators = {
        "2d": _maxwell_2d,
    }
    gen = generators.get(variant)
    if not gen:
        raise ValueError(
            f"Unknown Maxwell variant: {variant!r}. "
            f"Available: {list(generators)}")
    return gen(params)


def _maxwell_2d(params: dict) -> str:
    """FORMAT TEMPLATE — Maxwell time-harmonic on a rectangle [0, lx] x [0, ly]
    with PEC (tangential E = 0) on the boundary. Source is a
    centered current density. H(curl) discretization via Nédélec
    first-kind elements. Real-valued (no complex source); for
    complex problems switch scalar_type=np.complex128."""
    nx = _v(params, "nx")
    k0_val = _v(params, "k0")
    degree = _v(params, "degree")
    # source current: J = (exp(-J_a * ((x - J_xc)^2 + (y - J_yc)^2)), J_y)
    J_a, J_xc, J_yc, J_y = _v(params, "J_a"), _v(params, "J_xc"), _v(params, "J_yc"), _v(params, "J_y")
    lx, ly = _v(params, "lx"), _v(params, "ly")          # the rectangle [0, lx] x [0, ly]
    E_boundary_x, E_boundary_y = _v(params, "E_boundary_x"), _v(params, "E_boundary_y")   # a field whose tangential trace is the boundary datum
    return f'''\
"""Maxwell curl-curl — FEniCSx/dolfinx (Nédélec H(curl))"""
from mpi4py import MPI
from dolfinx import mesh, fem, default_scalar_type
from dolfinx.fem.petsc import LinearProblem
import basix
import basix.ufl
import ufl
import numpy as np

domain = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [{lx}, {ly}]], [{nx}, {nx}],
                               mesh.CellType.triangle)

# H(curl) — Nédélec 1st kind, order {degree}
V = fem.functionspace(
    domain,
    basix.ufl.element(basix.ElementFamily.N1E,
                       domain.basix_cell(), {degree}))

k0 = fem.Constant(domain, default_scalar_type({k0_val}))

E = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
x = ufl.SpatialCoordinate(domain)
# Localized current source: J = exp(-r²/sigma²) * e_x
J = ufl.as_vector([
    ufl.exp(-{J_a} * ((x[0] - {J_xc})**2 + (x[1] - {J_yc})**2)),
    {J_y},
])
a = (ufl.inner(ufl.curl(E), ufl.curl(v)) * ufl.dx
     - k0 * k0 * ufl.inner(E, v) * ufl.dx)
L = ufl.inner(J, v) * ufl.dx

# The tangential trace n × E on the boundary is prescribed (n × E = 0 is a perfect conductor)
def boundary(x):
    return (np.isclose(x[0], 0.0) | np.isclose(x[0], {as_float(lx)})
            | np.isclose(x[1], 0.0) | np.isclose(x[1], {as_float(ly)}))
tdim = domain.topology.dim
fdim = tdim - 1
domain.topology.create_connectivity(fdim, tdim)
boundary_facets = mesh.locate_entities_boundary(
    domain, fdim, boundary)
dofs = fem.locate_dofs_topological(V, fdim, boundary_facets)
E_bc = fem.Function(V)
E_bc.interpolate(lambda x: (np.full(x.shape[1], {E_boundary_x}), np.full(x.shape[1], {E_boundary_y})))
bc = fem.dirichletbc(E_bc, dofs)   # its tangential trace on these facets is the datum

problem = LinearProblem(
    a, L, bcs=[bc],
    petsc_options_prefix="maxwell_",
    petsc_options={{"ksp_type": "gmres",
                    "pc_type": "lu",
                    "pc_factor_mat_solver_type": "mumps"}})
Eh = problem.solve()
# --- Write the result where a reader can open it ------------------------------
# This template printed a norm and wrote nothing, so a model that ran it had
# no field to look at, plot or verify. XDMFFile writes P1 functions; the
# openPASO backend converts result.xdmf/.h5 into a standard result.vtu after
# the run (the same route the Poisson template uses). Higher-order or
# non-Lagrange functions are interpolated into P1 for output first.
import json
from dolfinx.io import XDMFFile
_Vvis = fem.functionspace(domain, basix.ufl.element("Lagrange", domain.basix_cell(), 1, shape=(domain.geometry.dim,)))
_E_vis = fem.Function(_Vvis, name="E"); _E_vis.interpolate(Eh)
with XDMFFile(domain.comm, "result.xdmf", "w") as _x:
    _x.write_mesh(domain); _x.write_function(_E_vis)
_l2 = float(np.sqrt(domain.comm.allreduce(fem.assemble_scalar(fem.form(ufl.inner(Eh, Eh) * ufl.dx)))))
with open("results_summary.json", "w") as _f:
    json.dump({{"l2_norm_E": _l2, "n_dofs": V.dofmap.index_map.size_global}}, _f, indent=2)
print(f"||E||_L2 = {{np.sqrt(domain.comm.allreduce(fem.assemble_scalar(fem.form(ufl.inner(Eh, Eh) * ufl.dx))))}}")
'''
