"""NGSolve Navier-Stokes generators and knowledge."""


from ..._placeholders import as_float, count, expression, is_placeholder, setting, value as _v


def _navier_stokes_2d(params: dict) -> str:
    """FORMAT TEMPLATE — every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific problem.

    Incompressible Navier-Stokes with IMEX time-stepping."""
    Re = _v(params, "Re")
    nx = _v(params, "nx")
    dt = _v(params, "dt")
    T_end = _v(params, "T_end")
    nu = 1.0 / Re
    lx, ly = _v(params, "lx"), _v(params, "ly")          # the rectangle [0, lx] x [0, ly]
    maxh = lx / nx
    u_lid_x, u_lid_y = _v(params, "u_lid_x"), _v(params, "u_lid_y")   # the lid velocity (x along the lid)
    u_wall_x, u_wall_y = _v(params, "u_wall_x"), _v(params, "u_wall_y")   # the wall velocity (left, right, bottom)
    k = _v(params, "degree", count)                         # Taylor-Hood: velocity degree k, pressure k - 1
    if not is_placeholder(k) and k < 2:
        raise ValueError(f"Taylor-Hood takes degree >= 2 (velocity P{k}, pressure P{k - 1}); got {k}")
    u_init_x, u_init_y = _v(params, "u_init_x"), _v(params, "u_init_y")   # the initial velocity (t = 0) where no essential datum holds
    return f'''\
"""Navier-Stokes — IMEX time-stepping — NGSolve"""
from ngsolve import *
from netgen.occ import WorkPlane, OCCGeometry
import json

shape = (WorkPlane().Line({lx}, name="bottom").Rotate(90).Line({ly}, name="right").Rotate(90)
         .Line({lx}, name="top").Rotate(90).Line({ly}, name="left").Rotate(90).Face())
mesh = Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh={maxh}))
V = VectorH1(mesh, order={k}, dirichlet="bottom|right|top|left")
Q = H1(mesh, order={k - 1})
X = V * Q
(u, p), (v, q) = X.TnT()

nu = {nu}
dt = {dt}
# Stokes part (implicit)
stokes = nu*InnerProduct(Grad(u), Grad(v))*dx + div(u)*q*dx + div(v)*p*dx
# Mass
mass = InnerProduct(u, v)*dx
mstar = BilinearForm(X)
mstar += mass + dt*stokes
mstar.Assemble()
a = BilinearForm(X)
a += stokes
a.Assemble()

gfu = GridFunction(X)
# the essential data: each Set on its own GridFunction (Set() zeroes the vector first, and one Set over a
# BoundaryCF would average two data where they meet); the top datum takes precedence on the shared dofs
_g_rest = GridFunction(V)
_g_rest.Set(CoefficientFunction(({u_wall_x}, {u_wall_y})), definedon=mesh.Boundaries("bottom|right|left"))
_g_drive = GridFunction(V)
_g_drive.Set(CoefficientFunction(({u_lid_x}, {u_lid_y})), definedon=mesh.Boundaries("top"))
_g_init = GridFunction(V)
_g_init.Set(CoefficientFunction(({u_init_x}, {u_init_y})))   # the initial velocity (t = 0) on every other dof
_on_drive = V.GetDofs(mesh.Boundaries("top"))
_on_rest = V.GetDofs(mesh.Boundaries("bottom|right|left"))
_target = gfu.components[0].vec
for _i in range(V.ndof):
    _target[_i] = (_g_drive.vec[_i] if _on_drive[_i] else _g_rest.vec[_i] if _on_rest[_i] else _g_init.vec[_i])

velocity = gfu.components[0]

inv = mstar.mat.Inverse(X.FreeDofs(), "umfpack")

t = 0.0
# a whole number of steps of the given dt to the given T_end, or a refusal naming them (a given value is
# never shortened or stretched silently); 1e-14 is REL_FLOOR, openPASO's floating-point zero
n_steps = round({T_end} / dt)
if n_steps < 1 or abs({T_end} / dt - n_steps) > 1e-14 * ({T_end} / dt):
    raise SystemExit(f"T_end / dt = {{{T_end} / dt!r}} is not a whole number of steps: set T_end and dt so that it is")
for step in range(n_steps):
    # Convection (explicit)
    conv = LinearForm(X)
    conv += InnerProduct(Grad(velocity)*velocity, v)*dx
    conv.Assemble()

    # (mass + dt*stokes) u_new = mass u - dt*conv, solved for the correction u_new - u: an Inverse on the free dofs
    # writes zero into the held ones, so a correction keeps the boundary data the iterate holds where u_new itself
    # would lose them
    res = gfu.vec.CreateVector()
    res.data = a.mat * gfu.vec + conv.vec
    gfu.vec.data -= dt * inv * res
    t += dt

print(f"t={{t:.4f}}, Re={Re}")
vtk = VTKOutput(mesh, coefs=[gfu.components[0], gfu.components[1]],
                names=["velocity", "pressure"], filename="result", subdivision=1)
vtk.Do()
summary = {{"Re": {Re}, "time": t, "n_dofs": X.ndof}}
with open("results_summary.json", "w") as _f:
    json.dump(summary, _f, indent=2)
print("Navier-Stokes solve complete.")
'''


KNOWLEDGE = {
    "navier_stokes": {
        "description": ("Incompressible Navier-Stokes with IMEX (convection explicit, Stokes implicit). A STEADY "
                        "problem has no template here: its equations are nonlinear in the velocity, and they are "
                        "solved by Newton's method (ngsolve.solvers.Newton) on the free dofs, with the pressure's "
                        "mean held at zero by a NumberSpace multiplier in the product space: with (u, p, lam), "
                        "(v, q, mu) = X.TnT() its terms are lam * q * dx + mu * p * dx, one trial and one test "
                        "function in each (lam * p * dx and mu * q * dx assemble nothing, as the pitfalls say). "
                        "WITHOUT THAT GAUGE the pressure's constant is free and the Jacobian "
                        "singular, and what solvers.Newton returns says nothing about the velocity. Measured on "
                        "this install (NGSolve 6.2.2604; a steady flow on the unit square, "
                        "every side held, MakeStructured2DMesh(quads=False) of 4, 8, 12 and 16 squares a side; "
                        "solvers.Newton with maxit=30, maxerr=1e-13, inverse='umfpack'): gauged, it returned "
                        "(0, 6) on every mesh, its error ending near 2e-15. Without the gauge its error did not "
                        "settle from the fifth step on and it returned (-1, 30), on 8 x 8 and "
                        "12 x 12 with the gauged velocity to 2e-13, on 16 x 16 with its error risen by orders of "
                        "magnitude and the velocity lost; on 4 x 4 the factorization stopped with 'UmfpackInverse: Numeric "
                        "factorization failed.'. The multiplier written lam * p * dx + mu * q * dx stopped the first step "
                        "with that error on every mesh. The Jacobian is not "
                        "symmetric: invert it with "
                        "inverse='umfpack' (or the default), not 'sparsecholesky' (measured: Newton then diverged "
                        "without an error)"),
        "spaces": "VectorH1(order=2) * H1(order=1)",
        "solver": "IMEX: factor Stokes operator once, explicit convection each step",
        "pitfalls": [
            (
                "[Numerical] CFL condition for explicit "
                "convection: dt < h / max(velocity). Signal: "
                "the VectorH1 GridFunction velocity field "
                "reaches NaN within the first 10 steps when "
                "violation_ratio dt*max|u|/h > ~0.5; per-step "
                "max_u of the gfu diverges geometrically. "
                "(Audited.)"
            ),
            # measured by tests/test_the_ngsolve_skew_symmetric_convection_is_served_as_measured.py
            (
                "[Numerical] Convection term: Grad(velocity)*velocity for "
                "standard, or the skew-symmetric form "
                "0.5*(InnerProduct(Grad(velocity)*velocity, v) - "
                "InnerProduct(Grad(v)*velocity, velocity)). What the "
                "skew-symmetric form keeps is its work on the velocity it is "
                "tested with, zero at every velocity; it does not keep a "
                "marched run's kinetic energy to machine precision, which an "
                "explicit convection step changes, over a fixed time, by an "
                "amount of first order in dt. Grad(velocity)*velocity does work "
                "on the velocity, a Taylor-Hood velocity's divergence being "
                "zero only against the pressure space. Measured on this install "
                "(NGSolve 6.2.2604; a closed periodic box, the unit square of "
                "MakeStructured2DMesh(quads=False, nx=16, ny=16, "
                "periodic_x=True, periodic_y=True) with "
                "Periodic(VectorH1(order=2)) * Periodic(H1(order=1)) and one "
                "pressure dof held, no viscosity, the velocity (sin 2 pi x "
                "cos 2 pi y + cos 4 pi y, -cos 2 pi x sin 2 pi y) projected onto "
                "the discretely divergence-free fields, the template's IMEX step "
                "with the convection assembled at the current velocity): the "
                "skew-symmetric form's work on the velocity stayed within two "
                "units of roundoff (2.2e-16) of the integral of "
                "|Grad(velocity)*velocity . velocity| at every step, and the "
                "kinetic energy rose by 6.8e-05 of itself "
                "over 1000 steps of dt = 1e-4 and by 3.4e-05 over 2000 steps of "
                "dt = 5e-5; with Grad(velocity)*velocity the work reached "
                "5.4e-03 of that integral and the energy fell by 2.6e-03 of "
                "itself over both. Signal: a kinetic energy whose change over a "
                "fixed time stays when dt is halved comes from the form; one "
                "that halves comes from the step."
            ),
            (
                "[Numerical] Re > ~500 needs finer mesh or "
                "stabilization (SUPG). Signal: spurious "
                "wiggles in the GridFunction velocity "
                "upstream of obstacles; energy spectrum has "
                "high-frequency content not present in a "
                "reference DNS; on a channel-with-cylinder "
                "case the drag coefficient computed via "
                "BilinearForm boundary integrals differs by "
                "more than 10% from the published reference "
                "YOU RETRIEVED for that geometry and Re. "
                "(Audited.)"
            ),
            (
                "[Validation] HOW TO TAKE DRAG AND LIFT ON A "
                "CYLINDER IN NGSOLVE: with a Taylor-Hood "
                "VectorH1 + H1 discretisation, integrate via "
                "Integrate over the BoundaryFromVolumeCF / "
                "BND patch on the cylinder -- getting the "
                "patch wrong is the usual reason a converged "
                "solve reports a wrong force. Retrieve the "
                "published envelope for your geometry and Re "
                "and compare against that; a value outside it "
                "exposes a pressure-pin error, a boundary-"
                "condition error, or insufficient mesh "
                "refinement around the cylinder, in that "
                "order of likelihood. The reference numbers "
                "are deliberately not reproduced here: they "
                "are the answer, and an answer is only "
                "evidence when you fetched it yourself and "
                "can say where it came from. Signal: a force that is "
                "smooth, steady and plainly wrong -- taking the integral "
                "over the wrong BND patch gives a clean number from the "
                "wrong surface, with nothing in the solve to flag it. "
                "(Audited.)"
            ),
            (
                "[Input] THE DFG CYLINDER CASES ARE "
                "NON-DIMENSIONALISED ON THE MEAN INLET "
                "SPEED, NOT THE PEAK, and getting that wrong "
                "puts you at the wrong Reynolds number while "
                "every line of your setup looks right. "
                "THE MEAN-TO-PEAK FACTOR IS NOT THE SAME IN "
                "2-D AND 3-D, which is the trap inside the "
                "trap. For the 2-D parabolic inlet "
                "4*Um*y*(H-y)/H^2 the mean is TWO THIRDS of "
                "the peak, so a peak of 1.5 gives a mean of "
                "1.0. For the 3-D inlet "
                "16*Um*y*z*(H-y)*(H-z)/H^4 used by the 3D-1Z "
                "and 3D-2Z cases the peak is still Um but the "
                "mean is FOUR NINTHS of it, not two thirds -- "
                "integrate the profile over the cross-section "
                "and see. Carrying the 2-D factor into a 3-D "
                "case puts you 50% off in Re. Re = Ubar*D/nu "
                "with D the cylinder diameter. Check which convention "
                "the source you are comparing against used "
                "before you conclude anything from a "
                "mismatch. Signal: a run whose forces are wrong by a "
                "consistent factor with no other symptom -- the peak/mean "
                "confusion is a factor of 3/2 in the speed and so 9/4 in "
                "anything quadratic in it."
            ),
            (
                "[Validation] A REFERENCE VALUE BELONGS TO A "
                "GEOMETRY, AND 'FLOW PAST A CYLINDER AT "
                "Re=100' NAMES AT LEAST TWO DIFFERENT "
                "PROBLEMS. A cylinder confined in a channel "
                "and a cylinder in an unbounded stream shed "
                "at substantially different Strouhal "
                "numbers at the same Reynolds number, "
                "because blockage changes the wake. Signal: "
                "a correct run reported as a large error, or "
                "a wrong run reported as agreement, because "
                "the value it was compared against came from "
                "the other configuration. Before you compare "
                "anything, establish WHICH geometry your "
                "retrieved reference describes -- its "
                "blockage ratio, and whether the walls are "
                "there at all -- and say so when you report "
                "the comparison."
            ),
            (
                "[Numerical] ON DFG 2D-2 THE STROUHAL NUMBER "
                "CONVERGES MUCH FASTER THAN THE DRAG, so one "
                "quantity landing inside its published band "
                "is not evidence the run is resolved. "
                "Measured on this install with Taylor-Hood "
                "P2/P1 and IMEX: across a refinement "
                "sequence the shedding frequency entered its "
                "published band while the drag was still "
                "more than twenty per cent short of its own, "
                "and kept moving under further refinement. "
                "Signal: a report that cites agreement on "
                "one quantity as proof of mesh independence. "
                "Run your own ladder and check EVERY "
                "quantity you intend to report against "
                "refinement, not the one that agreed first. "
                "(Measured; the numbers are not "
                "reproduced because a resolution study is "
                "only evidence when the numbers are yours.)"
            ),
            (
                "[Numerical] AN EXPLICIT-CONVECTION IMEX STEP "
                "THAT IS STABLE ON A COARSE MESH DIVERGES "
                "WHEN THE MESH IS REFINED, because the CFL "
                "limit follows the smallest cell, which on "
                "a graded mesh is the one hugging the "
                "obstacle and not the one you sized. "
                "Measured on this install: halving the "
                "spacing around the cylinder turned a run "
                "that completed into one that blew up "
                "part-way through, at an unchanged time "
                "step. Signal: a run that worked at one "
                "refinement returning NaN or non-finite "
                "forces at the next. Reduce dt with the "
                "mesh -- roughly in proportion to the "
                "smallest cell -- or use an implicit "
                "treatment of the convective term. "
                "(Measured.)"
            ),
            # The three entries below: measured on this install by
            # tests/test_the_ngsolve_navier_stokes_facts_are_measured.py,
            # which re-runs the measurements and compares them with the
            # numbers served here.
            (
                "[API] A BilinearForm term holding two trial functions "
                "(lam * p * dx) or two test functions (mu * q * dx) is "
                "accepted by += and Assemble without a word and assembles "
                "nothing. Measured on this install (NGSolve 6.2.2604, "
                "VectorH1(order=2) * H1(order=1) * NumberSpace on the unit "
                "square, a Stokes operator plus such terms): no matrix entry "
                "changed, and the NumberSpace multiplier's row and column "
                "stayed empty. Signal: a.mat.Inverse(freedofs, "
                "inverse='umfpack') raises 'UmfpackInverse: Numeric "
                "factorization failed.' after UMFPACK prints 'WARNING: "
                "matrix is singular'."
            ),
            (
                "[API] AN ORDER-2 FIELD AT ITS NODES: the vertex dofs of an "
                "H1(order=2) or VectorH1(order=2) GridFunction hold its "
                "values at the vertices, but its edge dofs are coefficients "
                "of NGSolve's hierarchical basis, not its values at the edge "
                "midpoints. VectorH1's GetDofNrs(node) lists one dof per "
                "component, the second offset by the scalar space's ndof. "
                "Measured on this install (NGSolve 6.2.2604, a quadratic "
                "field between -0.5 and 3.5 Set on order-2 triangles of the "
                "unit square): the vertex dofs matched it to 1e-14, and the "
                "edge dofs missed its midpoint values by up to 3.53 where the "
                "field evaluated at the midpoints matched them to 1e-14. "
                "Signal: a dump of gfu.vec as node values, right at every "
                "vertex and wrong at the edge midpoints."
            ),
            (
                "[API] An NGSolve triangle's edges el.edges join its "
                "vertices el.vertices (0, 2), (1, 2), (0, 1), in that order, "
                "so a 6-node cell in VTK order (the three vertices, then the "
                "midpoints of 0-1, 1-2, 2-0) takes el.edges[2], el.edges[1], "
                "el.edges[0]. Measured on this install (NGSolve 6.2.2604, "
                "every triangle of a netgen and of a MakeStructured2DMesh "
                "mesh of the unit square). Signal: midpoints listed in "
                "el.edges order make a cell openPASO's cell reader takes for "
                "a curved one, without an error: on a right triangle of "
                "area 0.5 its nodal weights summed to 0.389."
            ),
            # measured by tests/test_the_ngsolve_newton_correction_is_served_as_measured.py
            (
                "[Numerical] A NEWTON LOOP OF YOUR OWN SOLVES FOR A "
                "CORRECTION OF THE ITERATE, NOT FOR THE NEXT ITERATE. With "
                "R(u_k) the residual of the whole form at "
                "the iterate u_k (every term: the viscous, convective, "
                "pressure and gauge terms and the source's, the one form "
                "solvers.Newton takes) and J(u_k) its Jacobian, a step solves "
                "J(u_k) du = R(u_k) on the free dofs and sets "
                "gfu.vec.data -= du, and its stop test reads R at the new "
                "iterate on the free dofs; the residual of the linear solve "
                "just made vanishes by construction and tests nothing. Before "
                "the first step the iterate holds the boundary data, "
                "gfu.components[0].Set(g, BND) (definedon=mesh.Boundaries(...) "
                "for some sides): du is solved on the free dofs and is zero on "
                "the held ones, so the iterate ends with the boundary values it "
                "started with, and one started at zero solves the problem with "
                "zero data. The "
                "Stokes operator solved with the load less the convection at "
                "the iterate, F - N(u_k), gives the next iterate itself, not "
                "a correction: added to the iterate, it accumulates. Measured "
                "on this install (NGSolve 6.2.2604, a steady flow on the unit "
                "square, every side held at zero, viscosity 0.05, "
                "MakeStructured2DMesh(quads=False) of 8 x 8 squares, "
                "Taylor-Hood with the gauge, the iterate started at zero, "
                "which holds those data): "
                "the correction loop's test fell 3.1e-01, 5.6e-03, 2.0e-06, "
                "then below 1e-11 and below 1e-15 in five steps, its velocity "
                "solvers.Newton's to 1e-14; the Stokes operator's solution "
                "with F - N(u_k), added to the iterate, held 2.0 times the "
                "velocity after two steps and 3.9 times after four, the test "
                "of every term at it rising 0.31, 1.3, 2.4, 4.5. Started at "
                "zero where the data are not zero, the loop on a lid-driven "
                "cavity (the lid held at 1, no source, viscosity 0.01, 16 x 16 "
                "squares) stopped after one step with its test 0.0 and the "
                "velocity 0, and with the lid set first its test fell below "
                "1e-12 in five steps; on the flow u = (cos y, sin x), p = x - "
                "1/2 with the source made for them (viscosity 0.05), its test "
                "fell below 1e-12 in two steps with the velocity's L2 error "
                "0.9993, the velocity's L2 norm being 1, and set to the data "
                "first its errors were 1.2e-05 and 1.4e-06 on 8 x 8 and 16 x 16 "
                "squares, an order of 3.0. Signal: a "
                "loop that reports convergence after a step or two while its "
                "field is a multiple of the solution, zero, or off by about its "
                "own size, or whose test of every term rises from step to step."
            ),
        ],
    },
}

GENERATORS = {
    # ONE NAME PER DATUM, AND IT NAMES WHAT IT SERVES (development round 1, 15 Nov 2026; the key "navier_stokes_2d"
    # retired before the freeze, 19 Nov 2026, the Christian reviewer on batch 13B): the IMEX template marches in time,
    # and "2d" named no time (a variant whose name names no time is a steady one) and was served to a steady request.
    # A steady request is told that no variant provides it: the steady solve is no served template (spec 1.5: no
    # served solve), and the knowledge states the steady facts in words
    "navier_stokes_2d_transient": _navier_stokes_2d,
}
