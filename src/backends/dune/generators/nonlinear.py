"""DUNE-fem nonlinear PDE generators and knowledge."""

from ..._placeholders import as_float, setting, value as _v


def _nonlinear_2d(params: dict) -> str:
    """FORMAT TEMPLATE — every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific problem.

    Nonlinear PDE via Newton iteration — DUNE-fem."""
    nx = _v(params, "nx")
    lx, ly = _v(params, "lx"), _v(params, "ly")          # domain [0, lx] x [0, ly]
    degree = _v(params, "degree")
    source = _v(params, "source")
    u_boundary = _v(params, "u_boundary")                # Dirichlet value on the boundary
    return f'''\
"""Nonlinear PDE: -div((1+u^2)*grad(u)) = {source:g} — Newton — DUNE-fem"""
from dune.grid import structuredGrid
from dune.fem.space import lagrange
from dune.fem.scheme import galerkin
from dune.ufl import DirichletBC
from ufl import TrialFunction, TestFunction, dot, grad, dx
import numpy as np
import json

gridView = structuredGrid([0, 0], [{lx}, {ly}], [{nx}, {nx}])
space = lagrange(gridView, order={degree})
u = TrialFunction(space)
v = TestFunction(space)

# Nonlinear form: -div((1+u^2)*grad(u)) = f
# Write the NONLINEARITY IN THE TRIAL FUNCTION. dune-fem differentiates
# the form symbolically to build the Jacobian and runs Newton inside
# scheme.solve(); a form written with the discrete function instead has
# only ONE argument and is rejected with
#   ValueError: Integrands model requires form with at least two arguments.
uh = space.interpolate(0, name="solution")
a = (1 + u**2) * dot(grad(u), grad(v)) * dx
b = {source} * v * dx

dbc = DirichletBC(space, {u_boundary})
scheme = galerkin([a == b, dbc], solver="cg")

# Newton iteration is internal to galerkin scheme
info = scheme.solve(target=uh)
vals = np.array(uh.as_numpy)
print(f"Nonlinear PDE: max={{vals.max():.6f}}")
gridView.writeVTK("result", pointdata={{"solution": uh}})
summary = {{"max_value": float(vals.max()), "n_dofs": len(vals)}}
with open("results_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("DUNE_TEMPLATE_COMPLETE")
'''


KNOWLEDGE = {
    "nonlinear": {
        "description": "Nonlinear PDEs solved via built-in Newton iteration",
        "solver": (
            "galerkin scheme handles Newton automatically when the "
            "form is NONLINEAR IN THE TRIAL FUNCTION; scheme.solve() "
            "returns info['iterations'] = the Newton count"),
        "required_vs_optional": {
            "REQUIRED": [
                "the residual written in the TRIAL function — dune-fem "
                "differentiates the UFL form to build the tangent",
                "galerkin([res == 0, bc]) with res holding BOTH a "
                "trial and a test function",
                "a Krylov method that tolerates non-symmetry "
                "(bicgstab or gmres) unless you know the tangent is "
                "SPD",
            ],
            "OPTIONAL": [
                "parameters={'nonlinear.tolerance': ..., "
                "'nonlinear.maxiterations': ...}",
                "'nonlinear.linesearch' — only when the initial guess "
                "is poor",
                "a better initial guess via space.interpolate(...)",
            ],
        },
        "verification_you_can_run": (
            "Read info['iterations'] (Newton steps) and "
            "info['converged'] from scheme.solve. A correct tangent "
            "gives quadratic convergence: a handful of iterations, and "
            "the count barely grows with mesh size. Double-digit "
            "iteration counts, or a count that grows with refinement, "
            "mean the Jacobian does not match the residual — which on "
            "dune-fem almost always means the residual was written in "
            "the current iterate instead of the trial function."),
        "pitfalls": [
            (
                "[API] DUNE-fem LINEARIZES AND APPLIES "
                "NEWTON INTERNALLY — no manual Newton loop "
                "needed. Signal: writing a manual "
                "while-not-converged loop with explicit "
                "Jacobian assembly works but is "
                "redundant; scheme.solve() handles "
                "Newton-Krylov natively, and the returned "
                "info dict carries 'iterations' (Newton) "
                "alongside 'linear_iterations'. (Audited;"
                " confirmed by execution"
                " — a 2D "
                "-div((1+u^2) grad u) = 1 problem "
                "converged with iterations=2, "
                "linear_iterations=19.)"
            ),
            (
                "[API] Write the nonlinearity in the "
                "TRIAL FUNCTION, not in the discrete "
                "solution function. dune-fem differentiates "
                "the UFL form symbolically to build the "
                "Jacobian, so it needs a form with TWO "
                "arguments (trial and test). Signal: "
                "a = (1 + uh**2)*dot(grad(uh), grad(v))*dx "
                "— the natural spelling, with the residual "
                "written in the current iterate — is rejected "
                "at scheme construction with ValueError: "
                "'Integrands model requires form with at "
                "least two arguments.' The working forms "
                "are a = (1 + u**2)*dot(grad(u), "
                "grad(v))*dx with a == b, or the residual "
                "F = ((1 + u**2)*dot(grad(u), grad(v)) - "
                "f*v)*dx with F == 0; both use u = "
                "TrialFunction(space) and both converged "
                "to the identical solution (max 0.07446243 "
                "on an 8x8 grid, 2 Newton iterations). "
                "(Executed on dune-fem 2.12.0.2: the form need not be written with u_h rather than TrialFunction. The shipped nonlinear_2d and hyperelasticity_2d templates run, the latter in 4 Newton iterations, converged. Note its "
                "finite-strain tangent is not symmetric, "
                "so cg is the wrong Krylov method for it; "
                "bicgstab or gmres.)"
            ),
            (
                "[Numerical] For DIFFICULT nonlinear "
                "problems: use load stepping or "
                "continuation. Signal: read the DICT that "
                "scheme.solve() returns — measured,"
                " it is a plain dict with keys "
                "['converged', 'iterations', "
                "'linear_iterations', 'timing'], so the "
                "detector is info['converged'] is False "
                "with info['iterations'] sitting at the "
                "Newton cap, on a problem with strong "
                "nonlinearity (D(u) = u^3, large "
                "deformation); solving a sequence of "
                "problems with a continuation parameter "
                "from easy to hard, each starting from the "
                "previous solution, succeeds. There is no 'Newton did not converge' from solve(). It returns no string at all — that "
                "message occurs nowhere under "
                "site-packages/dune or include/dune — so a "
                "reader watching for it would watch "
                "forever. (Audited; Signal "
                "re-measured.)"
            ),
            (
                "[Input] Convergence is controlled by "
                "scheme parameters, and the key PREFIX "
                "changed: use 'nonlinear.*', not "
                "'newton.*'. Signal: scheme = galerkin("
                "[...], solver='gmres', parameters={"
                "'nonlinear.tolerance': 1e-8, "
                "'nonlinear.maxiterations': 50, "
                "'linear.tolerance': 1e-10}) tunes Newton "
                "and its inner Krylov solve. The old "
                "'newton.tolerance' spelling still runs "
                "but emits UserWarning \"the parameter key "
                "'newton' is deprecated. Replace with "
                "'nonlinear'\" and is silently rewritten "
                "to 'nonlinear.tolerance'; the nested "
                "'newton.linear.*' form is deprecated in "
                "favour of plain 'linear.*'. Note also "
                "that the Newton iteration cap is "
                "'maxiterations', not 'maxiter': an "
                "unrecognised key is accepted with no "
                "exception and no warning, so a typo "
                "silently leaves the default in place "
                "(measured — parameters={'nonlinear."
                "maxiter': 3, 'totally.bogus.key': 42} "
                "ran to the normal answer with an empty "
                "warning list). (Audited; the "
                "newton->nonlinear rewrite and its warning "
                "verified by execution on "
                "dune-fem 2.12.0.2, where scheme.parameters "
                "came back as {'nonlinear.tolerance': "
                "1e-10, 'linear.method': 'cg'}.)"
            ),
        ],
    },
}

GENERATORS = {
    "nonlinear_2d": _nonlinear_2d,
}
