"""Transient thermal MMS generator for 4C — temporal convergence measurement.

Unsteady heat conduction (PROBLEMTYPE "Thermo", One-Step-Theta) with a
manufactured time-and-space-dependent solution u*(x,t), a matching
volumetric heat source q = rho*c*du*/dt - kappa*lap(u*) as a
SYMBOLIC_FUNCTION_OF_SPACE_TIME body load, time-dependent Dirichlet u*
on the whole boundary, and initial field u*(x,0). On a fixed fine mesh
a dt-halving study measures the temporal order of the time integrator:
theoretical order 2 for theta = 0.5 (Crank-Nicolson), 1 for theta = 1
(backward Euler). The order a given study attains is an OUTPUT of that
study — compute it from the emitted errors, do not assume it.

The 4C-behaviour claims below (which sections are honoured, what is
silently dropped, what the parser accepts) were checked live against a
built 4C binary rather than read off the documentation.
"""

from __future__ import annotations
from typing import Any
from .base import BaseGenerator


class ThermoTransientMMSGenerator(BaseGenerator):
    """Generator for transient thermo MMS temporal-convergence decks."""

    module_key = "thermo_transient_mms"
    display_name = "Transient Thermal MMS (Temporal Convergence)"
    problem_type = "Thermo"

    def get_knowledge(self) -> dict[str, Any]:
        return {
            "description": (
                "Method-of-manufactured-solutions transient heat "
                "conduction on [0,lx]x[0,ly]: u* = temp_offset + "
                "(amp*sin(kx x)*sin(ky y) + grad_amp*x/lx)*f(t) with "
                "f(t) = cos(omega t) or exp(-omega t). The exact "
                "volumetric source rho*c*du*/dt - kappa*lap(u*) is "
                "applied as a space-time function body load, u* as "
                "time-dependent Dirichlet on the whole boundary and "
                "as the initial field. Fixed mesh + dt-halving measures "
                "the TEMPORAL order of One-Step-Theta: ~2 for "
                "theta=0.5, ~1 for theta=1."
            ),
            "yaml_section": "THERMAL DYNAMIC",
            "elements": {"2D": ["THERMO QUAD4"]},
            "time_integration": {
                "OneStepTheta": (
                    "THERMAL DYNAMIC/ONESTEPTHETA THETA in (0,1] "
                    "(4C throws 'theta out of range' otherwise, "
                    "4C_thermo_timint_ost.cpp:20). The OST residual "
                    "theta-weights internal AND external forces "
                    "between t_n and t_n+1 (trapezoid quadrature of "
                    "the source) and consistent initial temperature "
                    "rates are computed at t=0, so theta=0.5 is "
                    "genuinely 2nd-order in time and theta=1.0 is "
                    "1st-order. Confirm on YOUR case with a dt-halving "
                    "study; see the spatial-floor pitfall for how to "
                    "measure it correctly."
                ),
            },
            "materials": {
                "MAT_Fourier": {
                    "parameters": {
                        "CAPA": "VOLUMETRIC heat capacity rho*c "
                                "[J/(m^3 K)] — the generator computes "
                                "it as rho*c from the two inputs",
                        "CONDUCT": "tensor-typed: wrap as "
                                   "'constant: [kappa]'",
                    },
                },
            },
            "output_extraction": (
                "THERMAL DYNAMIC/RUNTIME VTK OUTPUT (OUTPUT_THERMO: "
                "true, TEMPERATURE: true) plus IO/RUNTIME VTK OUTPUT "
                "(INTERVAL_STEPS: NUMSTEP) writes "
                "<prefix>-vtk-files/thermo-<step>-<proc>.vtu with "
                "nodal point_data key 'temperature' (plus a "
                "<prefix>-thermo.pvd collection). Step 0 and the "
                "final step are written; meshio reads the .vtu "
                "directly. Verified: step-0 field reproduces "
                "u*(x,0) exactly (initial field by function)."
            ),
            "pitfalls": [
                "[Syntax] A volumetric heat source in standalone "
                "Thermo must use the PLAIN Neumann sections "
                "('DESIGN SURF NEUMANN CONDITIONS' in 2D, "
                "'DESIGN VOL NEUMANN CONDITIONS' in 3D). The "
                "THERMO-prefixed 'DESIGN SURF/VOL THERMO NEUMANN "
                "CONDITIONS' are registered under condition names "
                "'ThermoSurfaceNeumann'/'ThermoVolumeNeumann' "
                "(4C_global_legacy_module_validconditions.cpp:112-"
                "124) and are matched NEITHER by Core::FE::"
                "Discretization::evaluate_neumann (loops only "
                "'PointNeumann/LineNeumann/SurfaceNeumann/"
                "VolumeNeumann') NOR by the thermo body-load lookup "
                "TemperImpl::radiation() (find_element_conditions "
                "with the plain names, 4C_thermo_ele_impl.cpp:"
                "2516-2525). The run finishes rc=0 with NO warning "
                "and the source is silently dropped. Signal: the run "
                "finishes rc=0 with no warning while the field "
                "converges (in dt) to the SOURCE-FREE solution — the "
                "error against the MMS solution is O(1) relative and "
                "refuses to shrink under dt refinement, whereas the "
                "same deck with the plain section converges "
                "normally. The THERMO-prefixed sections are for the "
                "TSI condition-transfer machinery, not standalone "
                "Thermo. (Verified.)",
                "[Syntax] In a 2D Thermo discretization the plain "
                "'DESIGN SURF NEUMANN CONDITIONS' on a DSURF "
                "covering all nodes IS the body load: the condition "
                "geometry is the QUAD4 elements themselves and "
                "TemperImpl::radiation() integrates ONOFF*VAL*"
                "FUNCT(x,t) over each element (FunctionOfSpaceTime "
                "at Gauss points, reference coordinates). "
                "Constraints from the code: exactly ONE such "
                "condition may touch an element — a real "
                "FOUR_C_THROW, raised during element evaluation "
                "after the discretisation is already built, not at "
                "input read. The 'FUNCT must have exactly one "
                "entry' rule next to it is a FOUR_C_ASSERT and is "
                "therefore compiled out of a Release build: a "
                "longer FUNCT array is silently ignored there and "
                "gives bit-identical results, so do not rely on it "
                "being caught. Signal: overlapping conditions abort "
                "with 'more than one VolumeNeumann cond on one "
                "node' from 4C_thermo_ele_impl.cpp; a MISSING body "
                "load, by contrast, draws no diagnostic whatsoever "
                "and shows up only as a wrong field. (Verified by "
                "execution.)",
                "[Syntax] Initial condition by function: THERMAL "
                "DYNAMIC INITIALFIELD 'field_by_function' + "
                "INITFUNCNO <id>; the referenced "
                "SYMBOLIC_FUNCTION_OF_SPACE_TIME is evaluated at "
                "t=0 at the nodes. Signal: the step-0 VTK file "
                "equals u*(x,0) to machine precision when the "
                "initial field is applied; a "
                "zero_field default shows up as an O(amplitude) "
                "error at step 0 that decays over the first steps.",
                "[Syntax] Time-dependent Dirichlet: plain 'DESIGN "
                "LINE DIRICH CONDITIONS' with VAL [1.0] and FUNCT "
                "[<id>] evaluates the space-time function at node "
                "coordinates and CURRENT time each step "
                "(effective value = VAL * f(x,t)). Works on the "
                "whole boundary of a pure Thermo problem; the "
                "THERMO-prefixed DIRICH sections are not needed. "
                "Signal: boundary nodes track "
                "u*(x,t) exactly at every step when wired correctly "
                "(verified). If FUNCT is omitted the "
                "boundary is frozen at VAL ITSELF — a single "
                "constant, the same at every boundary node and at "
                "every step — NOT at the t=0 trace of the intended "
                "solution. Check against VAL, not against u*(x,0): "
                "the frozen value does not equal the t=0 trace, and checking for that would conclude the boundary condition is correctly wired. (Verified by execution.)",
                "[Numerics] On a fixed mesh the error vs the exact "
                "MMS solution saturates at the SPATIAL (Q1) floor, so "
                "the small-dt entries of an error-vs-exact table "
                "flatten out and a naive fit reports a temporal order "
                "far below the theoretical one. Grade the temporal "
                "order from Richardson differences "
                "||u_dt - u_dt/2|| of consecutive-dt solutions on "
                "the SAME mesh instead — the spatial floor cancels "
                "exactly. Signal: an error-vs-exact dt series whose "
                "successive ratios decay toward 1 while the "
                "Richardson ratios stay near 2^p is the spatial "
                "floor, not a solver defect; refine the mesh (or use "
                "Richardson) before concluding anything about the "
                "time integrator.",
                "[Numerics] The symbolic expression parser knows "
                "'pi' (4C_utils_symbolic_expression.cpp:479); the "
                "generator nevertheless bakes kx, ky, omega and all "
                "coefficients in as numeric literals (:.16g) to "
                "avoid precedence surprises. Signal: a malformed "
                "symbolic expression fails at input read with a "
                "4C parser error naming the expression; a silently "
                "mis-parsed one shows as an initial field that does "
                "not match u*(x,0) in the step-0 VTK.",
                "[Physics] Choose omega and T_end so the temporal "
                "error dominates: temporal error ~ (dt*omega)^p * "
                "amplitude. If MAXTIME is not an integer multiple "
                "of TIMESTEP the generator rounds NUMSTEP = "
                "round(T_end/dt) and sets MAXTIME = NUMSTEP*dt — "
                "compare solutions at the SAME final time across "
                "the dt series (use dt-halving from a dt that "
                "divides T_end exactly). Signal: mismatched final "
                "times across a dt series produce error ratios that "
                "wander instead of approaching 2^p — check the "
                "actual MAXTIME/NUMSTEP echoed in the 4C stdout "
                "header before fitting the order.",
            ],
        }

    def list_variants(self) -> list[dict[str, str]]:
        return [{
            "name": "temporal_mms_2d",
            "description": (
                "2D transient heat conduction MMS on a fixed QUAD4 "
                "mesh for dt-halving temporal-order studies "
                "(One-Step-Theta, exact space-time source + "
                "time-dependent Dirichlet + initial field)"),
        }]

    def get_template(self, variant: str = "temporal_mms_2d") -> str:
        from ..inline_mesh import matched_thermo_transient_mms_input
        if variant in ("temporal_mms_2d", "default"):
            return matched_thermo_transient_mms_input()
        raise ValueError(f"Unknown variant {variant!r}")

