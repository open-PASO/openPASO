"""DUNE-fem reaction-diffusion generators and knowledge."""

from ..._placeholders import as_float, setting, value as _v


def _reaction_diffusion_2d(params: dict) -> str:
    """FORMAT TEMPLATE — every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific problem.

    Reaction-diffusion with time-stepping — DUNE-fem."""
    nx = _v(params, "nx")
    lx, ly = _v(params, "lx"), _v(params, "ly")          # domain [0, lx] x [0, ly]
    degree = _v(params, "degree")
    dt = _v(params, "dt")
    T_end = _v(params, "T_end")
    D = _v(params, "D")                                   # diffusion coefficient
    u_boundary = _v(params, "u_boundary")                # Dirichlet value on the boundary
    # initial value: u0_in inside the disc |x - (u0_xc, u0_yc)|^2 < u0_r2, u0_out outside
    u0_xc, u0_yc, u0_r2 = _v(params, "u0_xc"), _v(params, "u0_yc"), _v(params, "u0_r2")
    u0_in, u0_out = _v(params, "u0_in"), _v(params, "u0_out")
    return f'''\
"""Reaction-diffusion: Fisher-KPP equation — DUNE-fem"""
from dune.grid import structuredGrid
from dune.fem.space import lagrange
from dune.fem.scheme import galerkin
from dune.ufl import DirichletBC
from ufl import TrialFunction, TestFunction, SpatialCoordinate, dot, grad, dx, conditional, lt
import numpy as np
import json

gridView = structuredGrid([0, 0], [{lx}, {ly}], [{nx}, {nx}])
space = lagrange(gridView, order={degree})
x = SpatialCoordinate(space)

u_n = space.interpolate(conditional(lt((x[0]-{u0_xc})**2 + (x[1]-{u0_yc})**2, {u0_r2}), {u0_in}, {u0_out}), name="u")

u = TrialFunction(space)
v = TestFunction(space)
dt = {dt}
D = {D}

# Implicit Euler: (u - u_n)/dt - D*laplacian(u) + u*(u-1) = 0
# Linearized: (u/dt + D*grad(u)*grad(v)) = u_n/dt + source
a = (u * v / dt + D * dot(grad(u), grad(v))) * dx
b = (u_n * v / dt + u_n * (1.0 - u_n) * v) * dx

dbc = DirichletBC(space, {u_boundary})
scheme = galerkin([a == b, dbc], solver="cg")

t = 0.0
# a whole number of steps of the given dt to the given T_end, or a refusal naming them (a given value is
# never shortened or stretched silently); 1e-14 is REL_FLOOR, openPASO's floating-point zero
n_steps = round({T_end} / dt)
if n_steps < 1 or abs({T_end} / dt - n_steps) > 1e-14 * ({T_end} / dt):
    raise SystemExit(f"T_end / dt = {{{T_end} / dt!r}} is not a whole number of steps: set T_end and dt so that it is")
for step in range(n_steps):
    scheme.solve(target=u_n)
    t += dt

vals = np.array(u_n.as_numpy)
print(f"Reaction-diffusion: t={{t:.4f}}, max={{vals.max():.6f}}")
gridView.writeVTK("result", pointdata={{"concentration": u_n}})
summary = {{"time": t, "max_value": float(vals.max()), "n_dofs": len(vals)}}
with open("results_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("DUNE_TEMPLATE_COMPLETE")
'''


KNOWLEDGE = {
    "reaction_diffusion": {
        "description": "Reaction-diffusion (Fisher-KPP and other reaction-diffusion systems)",
        "solver": "Implicit Euler time-stepping with Newton linearization",
        "pitfalls": [
            (
                "[API] Nonlinear reaction term is "
                "AUTOMATICALLY linearised by the dune.fem "
                "galerkin scheme's internal Newton solver. "
                "Signal: writing the form with explicit "
                "u^n+1 inside R(u) (e.g. R(u) = u*(1-u)) "
                "is accepted by the dune.fem lagrange-"
                "space galerkin scheme; UFL automatic "
                "differentiation builds the Jacobian and "
                "Newton iterates per time step. Manual "
                "linearisation is not needed. (Audited.)"
            ),
            (
                "[Numerical] For STIFF reactions: use "
                "IMPLICIT time stepping (backward Euler or "
                "DIRK). Signal: explicit time stepping at "
                "dt > 2/lambda_max (where lambda_max ~ "
                "reaction rate) gives NaN within ~10 "
                "steps; for Da > 100 the explicit dt is "
                "infeasibly small. Switch to an implicit "
                "scheme via the time-stepper selection. The "
                "accepted names are exactly ImplicitEuler, "
                "CrankNicolson, DIRK23, DIRK34 and SDIRK22 "
                "-- the std::string array in dune/fem/solver/"
                "rungekutta/timestepcontrol.hh:154. There is no DIRK22 scheme beside SDIRK22: it appears in no dune header. (Audited;"
                " names read from the installed "
                "headers.)"
            ),
            (
                "[API] Multi-component systems (e.g. "
                "spiral waves) require 2+ COUPLED fields. "
                "Signal: a Schnakenberg / Gray-Scott "
                "implementation written as a single "
                "scalar problem ignores the cross-"
                "diffusion; use lagrange(gridView, order=k"
                ", dimRange=2) for a 2-species mixed "
                "space, with the reaction terms coupling "
                "the components inside the UFL form. "
                "(Audited.)"
            ),
        ],
    },
}

GENERATORS = {
    "reaction_diffusion_2d": _reaction_diffusion_2d,
}
