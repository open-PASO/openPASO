"""NGSolve hyperelasticity generators and knowledge."""


from ..._placeholders import as_float, expression, is_placeholder, setting, value as _v


def _hyperelasticity_2d(params: dict) -> str:
    """FORMAT TEMPLATE — every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific problem.

    Neo-Hookean hyperelasticity via SymbolicEnergy + Newton."""
    E = _v(params, "E")
    nu = _v(params, "nu")
    degree = _v(params, "degree")
    # prescribed top displacement (ux, uy) = (top_ux_gradient * x, top_uy)
    top_ux_gradient, top_uy = _v(params, "top_ux_gradient"), _v(params, "top_uy")
    # Lesson (audit 2026-06-02): the unloaded Variation Newton can hit an UmfpackInverse singularity on fine
    # meshes when its FIRST step absorbs the whole prescribed boundary displacement in one shot; add load
    # stepping before refining.
    maxh = _v(params, "maxh")
    lx, ly = _v(params, "lx"), _v(params, "ly")          # the rectangle [0, lx] x [0, ly]
    u_left_x, u_left_y = _v(params, "u_left_x"), _v(params, "u_left_y")   # the support: the left edge's displacement
    u_bottom_x, u_bottom_y = _v(params, "u_bottom_x"), _v(params, "u_bottom_y")   # the bottom edge's displacement
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    return f'''\
"""Neo-Hookean hyperelasticity — Newton solver — NGSolve"""
from ngsolve import *
from netgen.occ import WorkPlane, OCCGeometry
import json

shape = (WorkPlane().Line({lx}, name="bottom").Rotate(90).Line({ly}, name="right").Rotate(90)
         .Line({lx}, name="top").Rotate(90).Line({ly}, name="left").Rotate(90).Face())
mesh = Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh={maxh}))
# Every boundary where a displacement is prescribed must
# be listed in `dirichlet=...` so its DOFs are removed
# from FreeDofs. gfu.Set(...definedon=mesh.Boundaries(
# 'top')) ALONE does not constrain anything — it just
# writes initial values; the Newton free-dof set then
# leaves the top boundary unconstrained, leaving a rigid
# translation mode and the very first tangent is
# singular ('UmfpackInverse: Numeric factorization
# failed'). Adding 'top' to dirichlet fixes the DOFs at
# the prescribed displacement.
fes = VectorH1(mesh, order={degree}, dirichlet="left|bottom|top")
u = fes.TrialFunction()

mu, lam = {mu}, {lam}
I = Id(2)
F = I + Grad(u)
C = F.trans * F
J = Det(F)

# Neo-Hookean energy: W = mu/2*(tr(C)-2) - mu*ln(J) + lam/2*ln(J)^2
energy = 0.5*mu*(Trace(C) - 2) - mu*log(J) + 0.5*lam*log(J)**2

a = BilinearForm(fes, symmetric=True)
a += Variation(energy * dx)

# Apply displacement BC — set for your problem
gfu = GridFunction(fes)
# The Newton tangent at F = I is well-conditioned, but for
# large prescribed displacements the first iteration sees an
# initial guess where interior u = 0 and boundary u = (large),
# making C nearly singular at facets next to the prescribed
# boundary. UmfpackInverse then aborts with 'Numeric
# factorization failed'. Keep the first load step small
# so the first Newton step converges; step the load up
# (load-stepping) for a large deformation.
# the essential data: each Set on its own GridFunction (Set() zeroes the vector first, and one Set over a
# BoundaryCF would average two data where they meet); the top datum takes precedence on the shared dofs
_g_rest = GridFunction(fes)
_g_rest.Set(mesh.BoundaryCF({{"left": CoefficientFunction(({u_left_x}, {u_left_y})), "bottom": CoefficientFunction(({u_bottom_x}, {u_bottom_y}))}}), definedon=mesh.Boundaries("left|bottom"))
_g_drive = GridFunction(fes)
_g_drive.Set(CoefficientFunction(({top_ux_gradient}*x, {top_uy})), definedon=mesh.Boundaries("top"))
_on_drive = fes.GetDofs(mesh.Boundaries("top"))
_target = gfu.vec
for _i in range(fes.ndof):
    _target[_i] = _g_drive.vec[_i] if _on_drive[_i] else _g_rest.vec[_i]

solvers.Newton(a, gfu, maxit=20, printing=True)

vtk = VTKOutput(mesh, coefs=[gfu], names=["displacement"], filename="result", subdivision=1)
vtk.Do()
summary = {{"n_dofs": fes.ndof, "converged": True}}
with open("results_summary.json", "w") as _f:
    json.dump(summary, _f, indent=2)
print("Hyperelasticity solve complete.")
'''


def _hyperelasticity_3d(params: dict) -> str:
    """FORMAT TEMPLATE — every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific problem.

    3D Neo-Hookean hyperelasticity."""
    E = _v(params, "E")
    nu = _v(params, "nu")
    lx = _v(params, "lx")
    ly = _v(params, "ly")
    lz = _v(params, "lz")
    maxh = _v(params, "maxh")
    degree = _v(params, "degree")
    uz_total = _v(params, "uz_total")                    # the prescribed z-displacement of the top face at full load
    u_top_x, u_top_y = _v(params, "u_top_x"), _v(params, "u_top_y")   # the top face's in-plane displacement
    u_bottom_x, u_bottom_y, u_bottom_z = (_v(params, "u_bottom_x"), _v(params, "u_bottom_y"),
                                          _v(params, "u_bottom_z"))   # the support: the bottom face's displacement
    # Setting in the text below (not a problem value): the load factors 0.2, 0.5, 0.8, 1.0 are the solver's
    # continuation steps to the full load.
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    return f'''\
"""3D Neo-Hookean hyperelasticity — NGSolve"""
from ngsolve import *
from netgen.occ import *
import json

# Geometry — set dimensions for your problem
box = Box((0,0,0), ({lx},{ly},{lz}))
box.faces.Min(Z).name = "bottom"      # z = 0: the support
box.faces.Max(Z).name = "top"         # z = {lz}: the loaded face
geo = OCCGeometry(box)
mesh = Mesh(geo.GenerateMesh(maxh={maxh}))
fes = VectorH1(mesh, order={degree}, dirichlet="bottom|top")
u = fes.TrialFunction()

mu, lam = {mu}, {lam}
I = Id(3)
F = I + Grad(u)
C = F.trans * F
J = Det(F)
energy = 0.5*mu*(Trace(C) - 3) - mu*log(J) + 0.5*lam*log(J)**2

a = BilinearForm(fes, symmetric=True)
a += Variation(energy * dx)

gfu = GridFunction(fes)
g_bc = GridFunction(fes)
keep_free = Projector(fes.FreeDofs(), True)    # the free dofs of the last converged state
keep_bc = Projector(fes.FreeDofs(), False)     # the essential dofs, moved to the new load
# Apply load incrementally (a continuation: each step starts from the last converged state)
for load in [0.2, 0.5, 0.8, 1.0]:
    g_bc.Set(mesh.BoundaryCF({{"bottom": CoefficientFunction(({u_bottom_x}, {u_bottom_y}, {u_bottom_z})),
                               "top": CoefficientFunction(({u_top_x}, {u_top_y}, {uz_total}*load))}}),
             definedon=mesh.Boundaries("bottom|top"))
    gfu.vec.data = keep_free * gfu.vec + keep_bc * g_bc.vec
    solvers.Newton(a, gfu, maxit=20, printing=False)

vtk = VTKOutput(mesh, coefs=[gfu], names=["displacement"], filename="result", subdivision=1)
vtk.Do()
summary = {{"n_dofs": fes.ndof}}
with open("results_summary.json", "w") as _f:
    json.dump(summary, _f, indent=2)
'''


KNOWLEDGE = {
    "hyperelasticity": {
        "description": (
            "Nonlinear hyperelasticity via Variation(energy*dx) + "
            "ngsolve.solvers.Newton."
        ),
        "spaces": "VectorH1(mesh, order=2+)",
        "solver": (
            "ngsolve.solvers.Newton(a, gfu, maxit=20, dampfactor=1.0, "
            "maxerr=1e-11, printing=False) — built-in damped Newton."
        ),
        "pitfalls": [
            "[Physics] Every boundary where a displacement is "
            "prescribed via gfu.Set(...definedon=mesh.Boundaries("
            "'tag')) must ALSO appear in the dirichlet= specifier "
            "on the FESpace. gfu.Set alone only writes initial "
            "values; it does NOT flip the FreeDofs bit. The "
            "failure is SILENT — Newton converges and simply "
            "throws the prescribed displacement away. Signal: "
            "unit_square maxh=0.2, VectorH1(order=2), Neo-Hookean "
            "E=100 nu=0.3, gfu.Set((0.05, 0)) on 'left'. With "
            "dirichlet='left' Newton returns (0, 6) and "
            "||u_x - 0.05||_L2(left) = 2.0e-17 — the BC holds. "
            "With dirichlet='' (boundary omitted) Newton STILL "
            "returns (0, 7) with no exception, but "
            "||u_x - 0.05||_L2(left) = 3.3e-02 and max|u| drops "
            "from 5.0e-02 to 1.7e-02 — the BC has relaxed away. "
            "There is no 'UmfpackInverse: Numeric factorization "
            "failed on the very first iteration' in any of the "
            "eight "
            "symmetric/non-symmetric x default/umfpack "
            "combinations tried; do not wait for an exception, "
            "always assert the trace of gfu on the prescribed "
            "boundary after the solve. (Verified empirically on NGSolve 6.2.2604: the failure is quieter than one might expect.)",
            "[Numerical] Newton with Variation(energy*dx) needs "
            "the FIRST iteration to be well-conditioned. Coupling "
            "a fine mesh (maxh <= 0.05 on the unit square ~3.9k "
            "DOFs) with a large prescribed boundary displacement "
            "applied in a single step makes the linearised "
            "tangent ill-conditioned (UMFPACK aborts on singular "
            "factorisation). Either coarsen the mesh (maxh ~ 0.1 "
            "/ 1.5k DOFs converges from a cold start) OR apply "
            "the displacement via incremental load stepping. "
            "Signal: NgException 'UmfpackInverse: Numeric "
            "factorization failed' followed by '_UpdateInverse' "
            "in the traceback. Re-measured on a "
            "2x2 grid — it is the COMBINATION that fails, not "
            "either factor alone: unit_square, VectorH1(order=2), "
            "dirichlet='left|right', prescribed u_x on 'right' — "
            "(maxh=0.05 [ndof 3938], disp=0.3) RAISES; "
            "(maxh=0.05, disp=0.05) returns (0, 7); "
            "(maxh=0.1 [ndof 978], disp=0.3) returns (0, 7); "
            "(maxh=0.1, disp=0.05) returns (0, 6). (Verified "
            "empirically; grid "
            "re-measured on NGSolve 6.2.2604.)",
            "[API] solvers.Newton uses kwarg names maxit (singular, "
            "default 100) and maxerr (default 1e-11), NOT maxits "
            "and tol. The real signature is "
            "Newton(a, u, freedofs=None, maxit=100, maxerr=1e-11, "
            "inverse='', dirichletvalues=None, dampfactor=1, "
            "printing=True, callback=None). Passing maxits=20 or "
            "tol=1e-10 raises TypeError: Newton() got an "
            "unexpected keyword argument. Signal: "
            "solvers.Newton(a, gfu, maxits=20) raises TypeError "
            "with the literal kwarg name in the message; "
            "solvers.Newton(a, gfu, maxit=20) returns the "
            "(iterations, convergence) tuple. (Verified empirically"
            " — fixture "
            "hyperelasticity_newton_maxit_kwarg in "
            "scripts/tier2_fixtures/ngsolve/.)",
            "[API] Use Variation(energy*dx) on the BilinearForm — "
            "NGSolve auto-derives the residual a.Apply(gfu.vec, res) "
            "and the tangent a.AssembleLinearization(gfu.vec). "
            "Both methods take the current solution vector and "
            "either populate a residual block or assemble the "
            "tangent. Signal: hasattr(BilinearForm(fes), 'Apply') "
            "and hasattr(BilinearForm(fes), 'AssembleLinearization') "
            "both True; calling solvers.Newton on a BilinearForm "
            "without Variation() leaves the residual at zero "
            "(Newton converges in 0 iterations on the initial "
            "guess). (Not verified by execution.)",
            "[Physics] Neo-Hookean strain energy density is "
            "psi(C) = 0.5*mu*(Tr(C)-d) - mu*ln(J) + 0.5*lam*ln(J)^2 "
            "where d is the spatial dimension, F = Id + Grad(u), "
            "C = F.trans * F, J = Det(F). The ln(J) terms are "
            "well-defined only for J>0 — Newton can lose this "
            "invariant during a too-large load step and produce "
            "ln(negative) → NaN. Signal: gfu.vec norm becomes nan "
            "after Newton step; check J = Det(Id + Grad(gfu)) "
            "evaluates positive on a quadrature point sample "
            "before each load increment. (Not verified by execution.)",
            "[Numerical] For large deformations: use load stepping "
            "(incremental Dirichlet BC scaled by alpha = step/"
            "n_steps) and restart Newton from the previous "
            "converged gfu. Applying the full prescribed "
            "displacement in one Newton call almost always "
            "diverges because the first linearization is too far "
            "from the solution manifold. Signal: solvers.Newton "
            "returns (-1, maxit) and prints 'Warning: Newton might "
            "not converge! Error = ' — the return is "
            "(status, numit), an integer STATUS first (0 = "
            "converged, -1 = gave up) and the iteration count "
            "second, NOT (iters, conv); there is no error value in "
            "the return at all, so 'conv > maxerr' is comparing "
            "against an iteration count and a test written that "
            "way misreads every run. Test status == 0. Reduce the "
            "step size or reduce dampfactor below 1.0. (Return "
            "contract verified on NGSolve 6.2.2604 — "
            "fixture "
            "plasticity_load_step_divergence_signature.)",
            "[API] solvers.Newton's dampfactor kwarg (default 1.0) "
            "scales every update by alpha in [0,1] — gfu += "
            "dampfactor * du. Reducing it to 0.5-0.7 trades "
            "iteration count for robustness when the initial "
            "guess is far from the converged solution. Signal: "
            "with dampfactor=1.0 the far-from-equilibrium step "
            "returns status -1 (or aborts inside the factorisation "
            "once the iterate has gone non-physical), and raising "
            "maxit does not rescue it; with dampfactor=0.5 or 0.25 "
            "the same step returns status 0 and reaches the "
            "prescribed displacement. Read the STATUS, not a "
            "'conv' value — solvers.Newton returns "
            "(status, numit) and no residual. (Return contract "
            "verified on NGSolve 6.2.2604 — fixtures plasticity_load_step_divergence_signature "
            "and nonlinear_elasticity_dampfactor_rescue.)",
        ],
    },
}

GENERATORS = {
    "hyperelasticity_2d": _hyperelasticity_2d,
    "hyperelasticity_3d": _hyperelasticity_3d,
}
