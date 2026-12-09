"""DUNE-fem heat conduction generators and knowledge."""

from ..._placeholders import as_float, setting, value as _v


def _heat_2d(params: dict) -> str:
    """FORMAT TEMPLATE — every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific problem.

    Heat conduction on [0,lx] x [0,ly] — DUNE-fem."""
    nx = _v(params, "nx")
    lx, ly = _v(params, "lx"), _v(params, "ly")          # domain [0, lx] x [0, ly]
    degree = _v(params, "degree")
    source = _v(params, "source")
    T_left = _v(params, "T_left")
    T_right = _v(params, "T_right")
    T_other = _v(params, "T_other")                       # Dirichlet value on the remaining edges
    return f'''\
"""Heat conduction on [0,{lx}] x [0,{ly}] — DUNE-fem"""
from dune.grid import structuredGrid
from dune.fem.space import lagrange
from dune.fem.scheme import galerkin
from dune.ufl import DirichletBC, Constant
from ufl import TrialFunction, TestFunction, SpatialCoordinate, dot, grad, dx, conditional, lt
import numpy as np
import json

gridView = structuredGrid([0, 0], [{lx}, {ly}], [{nx}, {nx}])
space = lagrange(gridView, order={degree})
x = SpatialCoordinate(space)
u = TrialFunction(space)
v = TestFunction(space)

a = dot(grad(u), grad(v)) * dx
# The source wrapped in a UFL Constant: a bare `0 * v * dx` folds to a domainless
# Zero ("integral is missing an integration domain"); a symbolic Constant keeps
# the measure/domain.
b = Constant({source}) * v * dx

# Dirichlet BCs — set for your problem
bc_expr = conditional(lt(x[0], 0.01), {T_left}, conditional(lt({as_float(lx)} - x[0], 0.01), {T_right}, {T_other}))
dbc = DirichletBC(space, bc_expr)

scheme = galerkin([a == b, dbc], solver="cg")
uh = space.interpolate(0, name="temperature")
scheme.solve(target=uh)

vals = np.array(uh.as_numpy)
print(f"Temperature: max={{vals.max():.6f}}")

gridView.writeVTK("result", pointdata={{"temperature": uh}})

summary = {{"max_value": float(vals.max()), "n_dofs": len(vals)}}
with open("results_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("DUNE_TEMPLATE_COMPLETE")
'''


KNOWLEDGE = {
    "heat": {
        "description": "Heat conduction: steady and transient (backward Euler, Crank-Nicolson)",
        "solver": "Same galerkin scheme; for transient, use time-stepping loop",
        "time_stepping": "Backward Euler, Crank-Nicolson, DIRK23, DIRK34, SDIRK22, Heun",
        "required_vs_optional": {
            "REQUIRED": [
                "a mass term u*v/dt on the LEFT and the old solution "
                "u_n*v/dt on the RIGHT — a steady form with a time "
                "loop around it just re-solves the steady problem",
                "ONE scheme built OUTSIDE the loop; rebuilding it "
                "inside costs a C++ compile per step",
                "solve into a function that is NOT the one appearing "
                "in the right-hand side, then copy back",
            ],
            "OPTIONAL": [
                "dune.ufl.Constant for dt — then changing dt does NOT "
                "trigger a JIT rebuild, whereas a bare float literal "
                "in the form does",
                "solver='cg' — the implicit-Euler heat matrix is SPD",
            ],
            "NOT AVAILABLE": [
                "the DIRK/SDIRK/SSP-RK families: they live in dune-fem-dg, which is NOT "
                "importable from a plain dune-fem install (executed)."
                " Write the stepper yourself.",
            ],
        },
        "verification_you_can_run": (
            "Implicit Euler is unconditionally stable and first order "
            "in time. Two checks that need no reference solution: with "
            "zero source and zero Dirichlet data the maximum must "
            "DECAY monotonically and never change sign; and halving dt "
            "must change the answer by about half as much again. If "
            "the answer does not move at all when you change dt, the "
            "mass term is missing."),
        "pitfalls": [
            (
                "[API] Non-homogeneous Dirichlet via "
                "conditional() in UFL expression. Signal: "
                "writing DirichletBC(space, T_fixed) with "
                "a constant fails to apply different "
                "values per boundary segment; the canonical "
                "DUNE pattern is "
                "DirichletBC(space, conditional(x[0] < eps, "
                "T_left, T_right)) — the UFL conditional "
                "selects values based on coordinate. "
                "(Audited.)"
            ),
            (
                "[Numerical] Transient: assemble mass matrix "
                "M + dt * stiffness matrix K per step. "
                "Signal: assembling only K (forgetting the "
                "mass contribution) gives a steady-state "
                "solution at every time step regardless of "
                "dt — the heat-front transient is missing. "
                "The galerkin scheme handles this when the "
                "form includes (u - u_old)/dt * v * dx + "
                "k * dot(grad(u), grad(v)) * dx. (Audited.)"
            ),
            (
                "[Performance] DUNE caches compiled code — "
                "FIRST step slow (~30-60s), rest fast. "
                "Signal: a 10-step transient with first-"
                "step time of 35s and subsequent steps "
                "of 0.1s each shows the JIT cost; if "
                "every step is slow, the form is "
                "regenerating each step (form parameters "
                "changing in unintended ways forcing "
                "re-JIT). Keep form structure constant. "
                "(Audited.)"
            ),
        ],
    },
}

GENERATORS = {
    "heat_2d": _heat_2d,
}
