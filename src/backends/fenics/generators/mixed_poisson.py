"""Mixed Poisson / Darcy flow generator for FEniCSx/dolfinx.

Variants: 2d
"""


KNOWLEDGE = {
    "description": (
        "Mixed (dual) Poisson / Darcy flow: solve for the FLUX sigma and the "
        "pressure u at the same time, sigma = -grad(u) with div(sigma) = f. "
        "Discretised with H(div)-conforming Raviart-Thomas flux and "
        "discontinuous pressure, which makes the discrete mass balance hold "
        "cell by cell."
    ),
    "minimal_working_example": (
        ('# COMPLETE script. Darcy flow on a rectangle with a constant\n'
         '# source: prescribed pressure on the left/right walls (a\n'
         '# NATURAL condition in this formulation) and no-flow on top/bottom\n'
         '# (an ESSENTIAL condition on sigma.n). Verified by executing it on\n'
         '# dolfinx 0.10.0.\n'
         '# Its problem values are named placeholders SET_<name>: set each one for your problem, then run it\n'
         '# (a placeholder left unset stops it with a NameError that names it).\n'
         'from mpi4py import MPI\n'
         'from dolfinx import mesh, fem\n'
         'from dolfinx.fem.petsc import (assemble_matrix, assemble_vector,\n'
         '                               apply_lifting, set_bc)\n'
         'from basix.ufl import element, mixed_element\n'
         'from petsc4py import PETSc\n'
         'import ufl\n'
         'import numpy as np\n'
         '\n'
         'k = SET_rt_order\n'
         'domain = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [SET_lx, SET_ly]],\n'
         '                               [SET_nx, SET_ny], mesh.CellType.triangle)\n'
         'fdim = domain.topology.dim - 1\n'
         'domain.topology.create_connectivity(fdim, domain.topology.dim)\n'
         '\n'
         "RT = element('RT', domain.basix_cell(), k)\n"
         "DG = element('DG', domain.basix_cell(), k - 1)\n"
         'W = fem.functionspace(domain, mixed_element([RT, DG]))\n'
         '(sigma, u) = ufl.TrialFunctions(W)\n'
         '(tau, v) = ufl.TestFunctions(W)\n'
         '\n'
         'n = ufl.FacetNormal(domain)\n'
         'f = fem.Constant(domain, SET_source)      # source, div(sigma) = f\n'
         'u_D = fem.Constant(domain, SET_pressure_bc)    # prescribed pressure, natural BC\n'
         '\n'
         '# facet tag 1 = the walls where the PRESSURE is prescribed\n'
         'sides = mesh.locate_entities_boundary(\n'
         '    domain, fdim, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], SET_lx))\n'
         'mt = mesh.meshtags(domain, fdim, np.sort(sides),\n'
         '                   np.full(len(sides), 1, dtype=np.int32))\n'
         "ds = ufl.Measure('ds', domain=domain, subdomain_data=mt)\n"
         '\n'
         'a = (ufl.inner(sigma, tau) - u * ufl.div(tau) + ufl.div(sigma) * v) * ufl.dx\n'
         'L = f * v * ufl.dx - u_D * ufl.dot(tau, n) * ds(1)\n'
         '\n'
         '# essential BC: sigma.n = 0 on the remaining walls\n'
         'flat = mesh.locate_entities_boundary(\n'
         '    domain, fdim, lambda x: np.isclose(x[1], 0.0) | np.isclose(x[1], SET_ly))\n'
         'W0 = W.sub(0)\n'
         'V0, _ = W0.collapse()\n'
         'g = fem.Function(V0)\n'
         'g.interpolate(lambda x: (np.zeros_like(x[0]), np.where(x[1] < 0.5 * SET_ly, -1.0, 1.0) * SET_sigma_n_wall))\n'
         'bc = fem.dirichletbc(g, fem.locate_dofs_topological((W0, V0), fdim, flat), W0)\n'
         '\n'
         'a_form, L_form = fem.form(a), fem.form(L)\n'
         'A = assemble_matrix(a_form, bcs=[bc])\n'
         'A.assemble()\n'
         'b = assemble_vector(L_form)\n'
         'apply_lifting(b, [a_form], bcs=[[bc]])\n'
         'b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)\n'
         'set_bc(b, [bc])\n'
         '\n'
         'opts = PETSc.Options()\n'
         "opts['mat_mumps_icntl_14'] = 200   # MUMPS working-space headroom\n"
         'ksp = PETSc.KSP().create(domain.comm)\n'
         'ksp.setOperators(A)\n'
         "ksp.setType('preonly')\n"
         "ksp.getPC().setType('lu')\n"
         "ksp.getPC().setFactorSolverType('mumps')\n"
         'ksp.setFromOptions()\n'
         'ksp.getPC().setFromOptions()\n'
         'wh = fem.Function(W)\n'
         'ksp.solve(b, wh.x.petsc_vec)\n'
         'wh.x.scatter_forward()\n'
         'if ksp.getConvergedReason() <= 0:\n'
         "    raise RuntimeError(f'KSP failed, reason {ksp.getConvergedReason()}')\n"
         '\n'
         '# physical check: cellwise mass balance div(sigma_h) == f\n'
         'sig_h, u_h = wh.sub(0), wh.sub(1)\n'
         'res = np.sqrt(domain.comm.allreduce(fem.assemble_scalar(\n'
         '    fem.form((ufl.div(sig_h) - f) ** 2 * ufl.dx)), op=MPI.SUM))\n'
         'scale = np.sqrt(domain.comm.allreduce(fem.assemble_scalar(\n'
         '    fem.form(f ** 2 * ufl.dx)), op=MPI.SUM))\n'
         "print('relative mass-balance residual:', res / scale)\n"
         'p = wh.sub(1).collapse().x.array\n'
         "print('pressure range:', p.min(), p.max())\n")
    ),
    "function_space": {
        "REQUIRED": (
            "from basix.ufl import element, mixed_element\n"
            "RT = element('RT', domain.basix_cell(), k)       # flux,  H(div)\n"
            "DG = element('DG', domain.basix_cell(), k - 1)   # pressure, L2\n"
            "W = fem.functionspace(domain, mixed_element([RT, DG]))\n"
            "(sigma, u) = ufl.TrialFunctions(W)\n"
            "(tau, v) = ufl.TestFunctions(W)"
        ),
        "OPTIONAL": (
            "k = 1, 2, 3 (all verified on triangles and quadrilaterals). "
            "'BDM' may replace 'RT' — same stability, more DoFs, one order "
            "higher in the flux. fem.functionspace(domain, ('RT', k)) builds "
            "the same space as the basix.ufl.element spelling."
        ),
        "explanation": (
            "REQUIRED pairing: the pressure degree must be exactly one lower "
            "than the flux degree. RT(k) with DG(k) is not inf-sup stable."
        ),
        "pitfalls": [
            "[Numerical] Pair RT(k) strictly with DG(k-1). Signal: with "
            "RT(k)+DG(k) the assembled saddle-point matrix acquires extra "
            "numerical null vectors and the LU factorisation reports a zero "
            "pivot.",
        ],
    },
    "weak_form": {
        "REQUIRED": (
            "a = (ufl.inner(sigma, tau) - u * ufl.div(tau)\n"
            "     + ufl.div(sigma) * v) * ufl.dx\n"
            "L = f * v * ufl.dx - u_D * ufl.dot(tau, n) * ds(pressure_tag)"
        ),
        "OPTIONAL": (
            "Heterogeneous permeability: weight the first term, "
            "ufl.inner(Kinv * sigma, tau), where Kinv is a fem.Function or a "
            "ufl expression for 1/K."
        ),
        "explanation": (
            "This is sigma = -grad(u) with div(sigma) = f. The pressure "
            "boundary value u_D enters the RIGHT-HAND SIDE as a facet "
            "integral against tau.n — it is a NATURAL condition here, the "
            "reverse of the primal formulation."
        ),
    },
    "boundary_conditions": {
        "REQUIRED": (
            "# ESSENTIAL: prescribed normal flux sigma.n, on the flux subspace\n"
            "W0 = W.sub(0)\n"
            "V0, _ = W0.collapse()\n"
            "g = fem.Function(V0)          # a Function on the COLLAPSED space\n"
            "g.interpolate(SET_sigma_bc)   # a field whose normal component on these facets is the prescribed sigma.n\n"
            "bc = fem.dirichletbc(g, fem.locate_dofs_topological((W0, V0), fdim, facets), W0)\n"
            "\n"
            "# NATURAL: prescribed pressure, a term in L, NOT a dirichletbc\n"
            "L = f * v * ufl.dx - u_D * ufl.dot(tau, n) * ds(pressure_tag)"
        ),
        "OPTIONAL": (
            "Non-zero flux: interpolate the wanted vector field into g "
            "instead of zeroing it."
        ),
        "explanation": (
            "REQUIRED: at least part of the boundary must carry the natural "
            "pressure condition. Prescribing sigma.n on the WHOLE boundary "
            "leaves the pressure undetermined up to a constant and, unless "
            "the prescribed fluxes happen to balance the source exactly, "
            "makes the problem unsolvable."
        ),
        "pitfalls": [
            "[Numerical] Do not put sigma.n on the whole boundary. Signal: "
            "the run exits 0 but reports min(p) == max(p) at magnitude ~1e13 "
            "— a constant garbage pressure from an LU solve of a singular "
            "system.",
            "[API] The essential BC value must be a Function on the "
            "COLLAPSED flux subspace. Signal: passing a raw constant with "
            "the (W0, V0) dof tuple raises TypeError: __init__(): "
            "incompatible function arguments.",
        ],
    },
    "solver": {
        "REQUIRED": (
            "opts = PETSc.Options()\n"
            "opts['mat_mumps_icntl_14'] = 200\n"
            "ksp = PETSc.KSP().create(domain.comm)\n"
            "ksp.setOperators(A)\n"
            "ksp.setType('preonly')\n"
            "ksp.getPC().setType('lu')\n"
            "ksp.getPC().setFactorSolverType('mumps')\n"
            "ksp.setFromOptions(); ksp.getPC().setFromOptions()\n"
            "ksp.solve(b, wh.x.petsc_vec)\n"
            "if ksp.getConvergedReason() <= 0:            # REQUIRED check\n"
            "    raise RuntimeError(ksp.getConvergedReason())"
        ),
        "OPTIONAL": (
            "'umfpack' is the alternative factor solver that was clean on "
            "every (cell type, degree, mesh) combination tried here. "
            "'superlu_dist' is NOT a safe blind fallback — see the pitfall "
            "below. At scale, replace the direct solve with a fieldsplit "
            "Schur-complement preconditioner."
        ),
        "explanation": (
            "The system is INDEFINITE (a saddle point), so Krylov methods "
            "that assume positive definiteness fail on it. BOTH checks are "
            "REQUIRED: the converged reason catches a failed factorisation "
            "(which otherwise leaves inf in the solution while the script "
            "exits 0), and the mass-balance check catches a factorisation "
            "that reports success and returns a wrong answer."
        ),
        "pitfalls": [
            "[Numerical] Always test ksp.getConvergedReason() > 0. Signal: "
            "reason -11 (KSP_DIVERGED_PC_FAILED) with the solution vector "
            "full of inf, while the process exit status is still 0.",
            "[Numerical] The converged reason is NOT sufficient on its own. "
            "Signal: superlu_dist returns reason 4 (converged) on this "
            "saddle point while ||div(sigma_h) - f|| / ||f|| comes back at "
            "order 1-100 instead of machine epsilon. Only the mass-balance "
            "check catches it.",
            "[Numerical] MUMPS can run out of factorisation workspace on "
            "some meshes. Signal: 'MUMPS error in numerical factorization: "
            "INFOG(1)=-9'. Setting mat_mumps_icntl_14 to a few hundred "
            "recovers those cases.",
        ],
    },
    "verification": (
        "The mixed method is locally conservative by construction: when the "
        "source lies in the pressure space (e.g. a constant f with DG0), "
        "div(sigma_h) equals f to machine precision. Assemble "
        "((div(sigma_h) - f)**2 * dx)**0.5 and compare it against the norm of "
        "f. A relative residual near machine epsilon is a genuine physical "
        "check that needs no reference solution; O(1) means the solve failed."
    ),
    "pitfalls": [
        "[Numerical] Prescribing sigma.n on the ENTIRE boundary is not a "
        "well-posed problem. The pressure is then determined only up to a "
        "constant, and unless the prescribed normal fluxes integrate to "
        "exactly the source, no solution exists at all. Signal: the script "
        "exits 0 and prints a single constant pressure of enormous magnitude "
        "— min(p) == max(p) at order 1e13 — because LU on the singular "
        "saddle-point system returns garbage rather than failing. Fix: leave "
        "part of the boundary to the NATURAL pressure condition "
        "(- u_D * dot(tau, n) * ds(tag) in L), or, if the flux really is "
        "prescribed everywhere, attach a constant nullspace to the pressure "
        "block and make the data compatible. (Verified by execution on dolfinx 0.10.0.)",
        "[Numerical] A direct solve of this saddle point can fail while the "
        "script still exits 0. Signal: ksp.getConvergedReason() returns -11 "
        "(KSP_DIVERGED_PC_FAILED) and the solution vector is filled with "
        "inf, but nothing is printed and the return code is 0. Setting "
        "ksp.setErrorIfNotConverged(True) surfaces the underlying cause: "
        "'MUMPS error in numerical factorization: INFOG(1)=-9' for the MUMPS "
        "factoriser, and '[0] Zero pivot row 0 value 0. tolerance "
        "2.22045e-14' for PETSc's built-in LU. ALWAYS test "
        "getConvergedReason() > 0 — and do not stop there, because a "
        "converged reason is not proof of a correct answer here (next "
        "pitfall). (Verified by execution.)",
        "[Numerical] No direct solver was robust across every "
        "(cell type, RT degree, mesh size) combination here, and the "
        "failures are SPORADIC — they do not follow a monotone rule in "
        "degree or mesh size, so you cannot predict them, you have to check "
        "for them. Signal: over a clean-process sweep of triangles and "
        "quadrilaterals at RT degree 1/2/3 and several mesh sizes, MUMPS "
        "returned KSPConvergedReason -11 on a few isolated triangle cases "
        "(underlying cause 'MUMPS error in numerical factorization: "
        "INFOG(1)=-9', a workspace shortage, which setting "
        "mat_mumps_icntl_14 to a few hundred fixed on exactly those cases); "
        "superlu_dist returned -11 on a different, non-overlapping set; and "
        "umfpack was clean on all of them but is sequential. WORST CASE, and "
        "the reason the mass-balance check is mandatory: superlu_dist also "
        "produced several quadrilateral cases with KSPConvergedReason 4 "
        "(converged) and a mass-balance residual of order 1-100 with a "
        "visibly wrong pressure range — a silent wrong answer that no solver "
        "status reveals. Do not use superlu_dist as a blind fallback. "
        "(Verified by execution, each configuration in its own "
        "process. NOTE: a sweep over different mesh sizes can see MUMPS succeed everywhere and suggest the workspace option is inert — it is not inert, it is only exercised on the "
        "configurations that fail, which is the point of this pitfall.)",
        "[Numerical] The system is INDEFINITE (saddle point): use a direct "
        "solver or a Schur-complement block preconditioner. Signal: PETSc CG "
        "returns KSP_DIVERGED_INDEFINITE_PC and GMRES stagnates with the "
        "residual failing to drop, while the same matrix factorises fine "
        "under LU. (Audited.)",
        "[Numerical] RT(k) pairs with DG(k-1), never DG(k). Signal: count "
        "the DoFs first - DG(k) carries more pressure DoFs than the RT(k) "
        "flux space can constrain, so the divergence block cannot have full "
        "row rank, and the assembled saddle-point matrix then has extra "
        "numerical null vectors (measure the numerical null dimension of "
        "the assembled matrix; RT(k)+DG(k-1) does not have them). Two facts about diagnosing it. First, 'the "
        "pressure error does not converge under refinement' is NOT "
        "observable: the system is singular, so there is no solution to "
        "take an error from and no rate to plot - do not wait for a bad "
        "convergence order, it never arrives. Second, a zero pivot only "
        "discriminates under a PIVOTING factorisation (a dense LAPACK LU "
        "of the same matrix stops with 'Zero pivot in LU factorization'); "
        "PETSc's SPARSE LU does no pivoting and trips over the zero "
        "pressure block of BOTH pairs, so a zero-pivot failure from the "
        "default sparse direct solver tells you nothing about which pair "
        "you used. (Verified by execution on dolfinx 0.10.0.)",
        "[Numerical] BDM(k) + DG(k-1) is the alternative H(div) pair, with "
        "the FULL polynomial space rather than RT's subspace. Signal: BDM "
        "gives the same inf-sup stability at roughly twice the k=1 flux DoF "
        "count in 2D, and buys one extra order in the flux, not in the "
        "pressure — choosing BDM while measuring only the pressure error "
        "shows the same rate as RT at higher cost. (Audited.)",
        "[API] The essential condition is on sigma.n (the flux), NOT on the "
        "pressure — the pressure is the NATURAL one here, imposed by the "
        "facet term - u_D * dot(tau, n) * ds(tag) in the linear form. "
        "Signal: putting a dolfinx dirichletbc on the pressure subspace "
        "instead constrains the discontinuous pressure DoFs directly, giving "
        "a pressure that is pinned to the prescribed value only in the cells "
        "touching the wall and a normal flux that does not respond to the "
        "imposed pressure difference at all. (Audited.)",
        "[Numerical] For heterogeneous permeability K(x), weight the flux "
        "term by K^-1: ufl.inner(Kinv * sigma, tau) * dx. Signal: with the "
        "weighting omitted in a layered domain the computed flux is "
        "continuous across the layer interface instead of jumping with the "
        "permeability contrast, and the mass-balance residual at the "
        "interface is O(1). Putting K only into a post-processed "
        "sigma = -K grad(p) does not fix the solve. (Audited.)",
        "[API] Both spellings work for Raviart-Thomas: "
        "basix.ufl.element('RT', domain.basix_cell(), k) and the tuple "
        "shorthand fem.functionspace(domain, ('RT', k)) build the SAME "
        "space. Signal: both give identical global dof counts at k=1 on the "
        "same mesh and neither raises. The signal (AttributeError: module 'dolfinx.fem' has no attribute 'FiniteElement' from passing 'RT' to FunctionSpace) does not occur — 'RT' IS the registered basix family name. The "
        "names that DO raise ValueError 'Unknown element family: ...' are "
        "the old DOLFIN degree-suffixed spellings such as 'P1'; and "
        "ufl.FiniteElement itself no longer exists at all (AttributeError on "
        "the ufl module). (Verified by execution.)",
    ],
    "materials": {
        "permeability": {"range": [1e-15, 1.0], "unit": "m^2 (Darcy permeability)"},
    },
}

VARIANTS = ["2d"]


from ..._placeholders import as_float, is_placeholder, setting, value as _v


def generate(variant: str, params: dict) -> str:
    """Dispatch to the appropriate mixed Poisson variant."""
    generators = {
        "2d": _mixed_poisson_2d,
    }
    gen = generators.get(variant)
    if not gen:
        raise ValueError(f"Unknown mixed_poisson variant: {variant!r}. Available: {list(generators)}")
    return gen(params)


def _mixed_poisson_2d(params: dict) -> str:
    """FORMAT TEMPLATE: generates a runnable script. All parameter defaults are placeholders. The user/agent must set values appropriate to the specific problem being solved."""
    nx = _v(params, "nx")
    ny = _v(params, "ny")
    rt_order = _v(params, "rt_order")
    source = _v(params, "source")
    pressure_bc = _v(params, "pressure_bc")
    # The generated script's mass-balance stop is derived (batch 10G, K4): the pressure rows of the solved
    # system (the mass balance) must hold within the normwise backward error of a backward-stable solve,
    # REL_FLOOR (||A|| ||x|| + ||b||) in the infinity norm. Setting in the
    # text below (not a problem value; it decides only whether the script stops, never a verdict):
    # 1e-14 x max(max|p|, 1), the pressure range below which it stops as undetermined.
    lx, ly = _v(params, "lx"), _v(params, "ly")          # the rectangle [0, lx] x [0, ly]
    sigma_n_wall = _v(params, "sigma_n_wall")            # the outward normal flux sigma.n on the walls y = 0, y = ly
    return f'''\
"""Mixed Poisson / Darcy: Raviart-Thomas flux + DG pressure — FEniCSx/dolfinx

    sigma = -grad(u)        (Darcy law, flux)
    div(sigma) = f          (mass balance)
    sigma in H(div), u in L2.

BOUNDARY CONDITIONS — the part that decides well-posedness:
  * ESSENTIAL here is the NORMAL FLUX sigma.n, imposed with a dirichletbc on
    the flux subspace: sigma.n = {sigma_n_wall} on y=0 and y={ly} (the walls).
  * NATURAL here is the PRESSURE, imposed by the facet term
    -u_D*dot(tau, n)*ds(1) in the linear form.  Applied on x=0 and x={lx}.
  Prescribing sigma.n on the WHOLE boundary is NOT well posed: the pressure
  is then fixed only up to a constant, and unless the fluxes balance the
  source exactly there is no solution at all — LU returns a constant garbage
  pressure of order 1e13 and the script still exits 0.

The run is checked by its mass balance: the pressure rows of the solved system,
(div(sigma_h), q) = (f, q) for every pressure test function q, must hold within
the backward error of a backward-stable solve, for any source.
"""
from mpi4py import MPI
from dolfinx import mesh, fem, default_scalar_type
import ufl
import numpy as np
from basix.ufl import element, mixed_element
from petsc4py import PETSc

# Mesh
domain = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [{lx}, {ly}]], [{nx}, {ny}], mesh.CellType.triangle)
tdim = domain.topology.dim
fdim = tdim - 1
domain.topology.create_connectivity(fdim, tdim)

# Mixed function space: Raviart-Thomas flux + one-degree-lower DG pressure
RT = element("RT", domain.basix_cell(), {rt_order})
DG = element("DG", domain.basix_cell(), {rt_order - 1})
W = fem.functionspace(domain, mixed_element([RT, DG]))

(sigma, u) = ufl.TrialFunctions(W)
(tau, v) = ufl.TestFunctions(W)

n = ufl.FacetNormal(domain)
f = fem.Constant(domain, default_scalar_type({source}))        # source term
u_D = fem.Constant(domain, default_scalar_type({pressure_bc}))  # prescribed pressure

# Facet tag 1 = the walls carrying the natural (pressure) condition
pressure_facets = mesh.locate_entities_boundary(
    domain, fdim, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], {as_float(lx)}))
marker = mesh.meshtags(domain, fdim, np.sort(pressure_facets),
                       np.full(len(pressure_facets), 1, dtype=np.int32))
ds = ufl.Measure("ds", domain=domain, subdomain_data=marker)

# Weak form for sigma = -grad(u), div(sigma) = f
a = (ufl.inner(sigma, tau) - u * ufl.div(tau) + ufl.div(sigma) * v) * ufl.dx
L = f * v * ufl.dx - u_D * ufl.dot(tau, n) * ds(1)

# Essential BC: sigma.n = {sigma_n_wall} on the walls (flux subspace, collapsed Function)
noflow_facets = mesh.locate_entities_boundary(
    domain, fdim, lambda x: np.isclose(x[1], 0.0) | np.isclose(x[1], {as_float(ly)}))
W0 = W.sub(0)
V0, _ = W0.collapse()
sigma_bc = fem.Function(V0)
# a field whose outward normal component on both walls is the datum (the RT dofs there carry only sigma.n;
# the x component is not used)
sigma_bc.interpolate(lambda x: (np.zeros_like(x[0]), np.where(x[1] < 0.5 * {ly}, -1.0, 1.0) * {sigma_n_wall}))
bc = fem.dirichletbc(sigma_bc,
                     fem.locate_dofs_topological((W0, V0), fdim, noflow_facets), W0)

# Assemble
a_form = fem.form(a)
L_form = fem.form(L)
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, apply_lifting, set_bc

A = assemble_matrix(a_form, bcs=[bc])
A.assemble()
b = assemble_vector(L_form)
apply_lifting(b, [a_form], bcs=[[bc]])
b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
set_bc(b, [bc])

# Solve — the system is INDEFINITE (saddle point), so use a direct solver.
# mat_mumps_icntl_14 raises MUMPS' working-space headroom; without it the
# factorisation of higher-order RT systems aborts with INFOG(1)=-9 and the
# KSP returns reason -11 while the script still exits 0.
opts = PETSc.Options()
opts["mat_mumps_icntl_14"] = 200
solver = PETSc.KSP().create(domain.comm)
solver.setOperators(A)
solver.setType(PETSc.KSP.Type.PREONLY)
solver.getPC().setType(PETSc.PC.Type.LU)
solver.getPC().setFactorSolverType("mumps")
solver.setFromOptions()
solver.getPC().setFromOptions()

wh = fem.Function(W)
solver.solve(b, wh.x.petsc_vec)
wh.x.scatter_forward()

reason = solver.getConvergedReason()
if reason <= 0:
    raise RuntimeError(
        f"KSP failed with KSPConvergedReason={{reason}} (-11 = "
        f"DIVERGED_PC_FAILED). Try a larger mat_mumps_icntl_14, or "
        f"setFactorSolverType('superlu_dist') / ('umfpack').")

# ---- physical check: the mass balance, no reference solution needed ---------
# The mass-balance equations are the pressure rows q of the solved system A x = b. A backward-stable solve
# returns the exact solution of a nearby system: its normwise backward error
#     max_q |(A x - b)_q| / (||A|| ||x|| + ||b||)      (infinity norms)
# is of the order of the unit roundoff (Rigal & Gaches 1967; Higham 2002, Thm 7.1), read here at REL_FLOOR =
# 1e-14, openPASO's stated floating-point zero. (An LU solve is normwise, not componentwise, backward stable.)
# A larger residual is a wrong answer the solver did not report. The bound holds for any source; the
# L2 balance ||div(sigma_h) - f|| / ||f|| printed below is zero only for a source in the pressure space.
REL_FLOOR = 1e-14
x_vec = wh.x.petsc_vec
r_vec = b.duplicate()
A.mult(x_vec, r_vec)
r_vec.axpy(-1.0, b)                                  # A x - b
_ai, _aj, _av = A.getValuesCSR()
A_abs = A.duplicate()
A_abs.setValuesCSR(_ai, _aj, np.abs(_av))
A_abs.assemble()
_ones = x_vec.duplicate()
_ones.set(1.0)
_row_sums = b.duplicate()
A_abs.mult(_ones, _row_sums)
A_norm = _row_sums.max()[1]                          # ||A||_inf, the largest absolute row sum
x_norm = x_vec.norm(PETSc.NormType.INFINITY)
b_norm = b.norm(PETSc.NormType.INFINITY)
_, p_rows = W.sub(1).collapse()
n_owned = W.dofmap.index_map.size_local * W.dofmap.index_map_bs
p_rows = np.asarray([i for i in p_rows if i < n_owned], dtype=np.int64)
r_max = domain.comm.allreduce(float(np.max(np.abs(r_vec.getArray()[p_rows]))) if p_rows.size else 0.0,
                              op=MPI.MAX)
n_rows = domain.comm.allreduce(int(p_rows.size), op=MPI.SUM)
balance_bound = REL_FLOOR * (A_norm * x_norm + b_norm)
backward_error = r_max / (A_norm * x_norm + b_norm) if A_norm * x_norm + b_norm > 0 else 0.0
sigma_h = wh.sub(0)
u_h = wh.sub(1)
res = np.sqrt(domain.comm.allreduce(
    fem.assemble_scalar(fem.form((ufl.div(sigma_h) - f) ** 2 * ufl.dx)), op=MPI.SUM))
scale = np.sqrt(domain.comm.allreduce(
    fem.assemble_scalar(fem.form(f ** 2 * ufl.dx)), op=MPI.SUM))
rel_balance = res / scale if scale > 0 else float('nan')     # undefined for f = 0

p_arr = wh.sub(1).collapse().x.array
if not np.all(np.isfinite(p_arr)):
    raise RuntimeError("pressure contains non-finite values — the solve failed")
# A residual above that bound means the factorisation returned a wrong answer WITHOUT reporting it: the
# converged reason alone does not catch that (superlu_dist has been observed returning reason 4 with a
# mass-balance residual of order 1-100 on this system).
if not r_max <= balance_bound:
    raise RuntimeError(
        f"mass balance violated: the largest mass-balance residual {{r_max:.3e}} exceeds REL_FLOOR (||A|| ||x|| + "
        f"||b||) = {{balance_bound:.3e}} (normwise backward error {{backward_error:.3e}}). KSPConvergedReason was {{reason}}, so the "
        f"solver did not report the failure. Try another setFactorSolverType(...) — 'umfpack' was clean "
        f"on every case tested.")
# A SETTING, not a derived bound: 1e-14 x max(max|p|, 1) is the pressure range below which this script stops as
# undetermined; it decides only whether the script stops, never a verdict. It can also stop a valid constant
# pressure (f = 0 with a constant pressure datum), whose range is round-off of the same size.
if p_arr.max() - p_arr.min() < 1e-14 * max(abs(p_arr).max(), 1.0):
    raise RuntimeError(
        "pressure is constant to round-off: the flux BCs probably cover the "
        "whole boundary, leaving the pressure undetermined.")

# Export pressure (interpolate the DG field to P1 for XDMF)
P_out = fem.functionspace(domain, ("Lagrange", 1))
p_out = fem.Function(P_out, name="pressure")
p_out.interpolate(wh.sub(1).collapse())

from dolfinx.io import XDMFFile
with XDMFFile(domain.comm, "pressure.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(p_out)

print(f"Mixed Poisson solved (KSPConvergedReason={{reason}})")
print(f"pressure: min={{p_arr.min():.6e}}, max={{p_arr.max():.6e}}")
print(f"mass balance over {{n_rows}} rows: normwise backward error {{backward_error:.3e}} (stops above REL_FLOOR = {{REL_FLOOR:.0e}})")
print(f"relative mass-balance residual ||div(sigma_h)-f||/||f||: {{rel_balance:.3e}}")
print(f"DOFs: {{W.dofmap.index_map.size_global}}")
'''
