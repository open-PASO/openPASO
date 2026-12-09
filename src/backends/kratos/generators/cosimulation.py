"""Kratos cosimulation generators and knowledge."""


from ._convdiff_real import real_convdiff_script
from ._structural_real import real_structural_script
from ..._placeholders import setting, value as _v


_DRIVER = '''\
"""Thermal -> structural weak coupling, BOTH FIELDS SOLVED BY KRATOS.

Two real Kratos solves per coupling step -- ConvectionDiffusionApplication for
the temperature, StructuralMechanicsApplication for the displacement -- with
the thermal field driving a thermal-expansion load. A template that solves both fields with a numpy/scipy assembly and never imports KratosMultiphysics builds a coupled result that can be attributed to neither participant.

FOR A REAL TWO-CODE COUPLING, DRIVE IT WITH openPASO's `couple` TOOL rather than
the loop below: write one participant script per subdomain, have each read
imports.json and write exports.json, and let the driver run the fixed-point
iteration, the relaxation and the responsiveness checks (couple_levels judges
the interface conditions over the mesh levels). The
loop here is a single-process demonstration of the data flow, not a
partitioned coupling, and it says so.

CAPTURE EACH SOLVER'S OWN CONSOLE OUTPUT into that participant's log. Kratos
prints through C++ streams: an in-process redirect of Python's stdout captures
ZERO bytes (measured), so run the solve in a SUBPROCESS if the log has to show
which code produced the numbers.
"""
import json
import subprocess
import sys

import numpy as np

N_COUPLING = {n_coupling}
ALPHA_T = {alpha_t}

# each field is a standalone, runnable Kratos script; run them as subprocesses
# so their telemetry is captured and attributable
open("thermal_step.py", "w").write(THERMAL_SCRIPT)
open("structural_step.py", "w").write(STRUCTURAL_SCRIPT)

history = []
for step in range(1, N_COUPLING + 1):
    t = subprocess.run([sys.executable, "thermal_step.py"],
                       capture_output=True, text=True, timeout=1800)
    open(f"thermal_step{{step}}.log", "w").write(t.stdout + t.stderr)
    if t.returncode != 0:
        raise SystemExit("Kratos thermal step failed:\\n" + t.stdout + t.stderr)
    T = np.loadtxt("solution.csv", delimiter=",", skiprows=1)

    s = subprocess.run([sys.executable, "structural_step.py"],
                       capture_output=True, text=True, timeout=1800)
    open(f"structural_step{{step}}.log", "w").write(s.stdout + s.stderr)
    if s.returncode != 0:
        raise SystemExit("Kratos structural step failed:\\n" + s.stdout + s.stderr)
    U = np.loadtxt("solution.csv", delimiter=",", skiprows=1)

    mag = float(np.abs(U[:, 2:]).max())
    history.append({{"step": step, "max_abs_displacement": mag,
                    "max_abs_temperature": float(np.abs(T[:, 2]).max())}})
    print(f"coupling step {{step}}: max|T|={{history[-1]['max_abs_temperature']:.6e}} "
          f"max|u|={{mag:.6e}}")

json.dump({{"history": history, "alpha_T": ALPHA_T,
           "thermal_solver": "Kratos ConvectionDiffusionApplication",
           "structural_solver": "Kratos StructuralMechanicsApplication",
           "note": ("single-process demonstration of the data flow; use the "
                    "`couple` tool for a partitioned two-code coupling")}},
          open("results_summary.json", "w"), indent=2)
print("Kratos co-simulation complete.")
'''


def _cosimulation_2d_kratos(params: dict) -> str:
    """FORMAT TEMPLATE - every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific problem.

    Thermal -> structural weak coupling in which BOTH fields are solved by
    Kratos: ConvectionDiffusionApplication for the temperature and
    StructuralMechanicsApplication for the displacement, each run as a real
    subprocess so its console output is captured and attributable.
    """
    nx = _v(params, "nx")
    ny = _v(params, "ny")
    lx, ly = _v(params, "lx"), _v(params, "ly")          # the body [0, lx] x [0, ly], for both fields
    thermal = real_convdiff_script(
        title="Thermal field of the co-simulation step, Kratos",
        nx=nx, ny=ny, k=_v(params, "k"),
        f_expr=str(_v(params, "f")),
        g_expr=(f"{_v(params, 'T_left')} if x <= X0 + 1e-12 "
                f"else {_v(params, 'T_right')}"),
        x0=0.0, x1=lx, y0=0.0, y1=ly)
    structural = real_structural_script(
        title="Structural field of the co-simulation step, Kratos",
        nx=nx, ny=ny, lx=lx, ly=ly,
        young=_v(params, "E"), nu=_v(params, "nu"),
        rho=_v(params, "rho"),
        traction=_v(params, "traction"),                  # [tx, ty] per unit length on the right edge
        thickness=_v(params, "thickness"),
        u_left=(_v(params, "u_left_x"), _v(params, "u_left_y")),   # the support: the left edge's displacement
        plane=params.get("plane", "strain"))
    # setting (not a problem value): the number of passes of the demonstration coupling loop; it decides
    # when the loop stops
    n_coupling = setting(params, "n_coupling_steps", 5)
    body = _DRIVER.format(n_coupling=n_coupling,
                          alpha_t=_v(params, "thermal_expansion"))
    # THE CHILD SCRIPTS ARE EMITTED AS repr() LITERALS, ABOVE THE DRIVER.
    #
    # Two things forced this. They must come FIRST, because module-level code
    # runs top to bottom and the driver writes them out before its loop -- put
    # after, and the emitted program dies on NameError at line 1 of its work.
    # And they must be repr(), not embedded in a triple-quoted block: each
    # child script carries its OWN docstring, whose closing triple quote ends
    # the outer literal early and leaves a file that does not even parse.
    return ("THERMAL_SCRIPT = " + repr(thermal) + "\n"
            + "STRUCTURAL_SCRIPT = " + repr(structural) + "\n\n"
            + body)



KNOWLEDGE = {
    "cosimulation": {
        "description": "CoSimulation framework for multi-solver coupling (CoSimulationApplication)",
        "application": "CoSimulationApplication (pip install KratosCoSimulationApplication)",
        "coupling_schemes": {
            "weak": ["Gauss-Seidel (sequential)", "Jacobi (parallel)"],
            "strong": ["Gauss-Seidel with convergence check", "Jacobi with convergence check"],
        },
        # Real names (file stems in
        # KratosMultiphysics/CoSimulationApplication/
        # convergence_accelerators/). Verified empirically
        # 2026-06-01.
        "convergence_accelerators": [
            "constant_relaxation (omega=0.5-0.8 typical)",
            "aitken (adaptive relaxation, good starting point)",
            "mvqn (Multi-Vector Quasi-Newton, fastest convergence)",
            "block_mvqn (block-MVQN, partitioned variant)",
            # 'ibqn' alone is NOT a registered key — see pitfall #0.
            "block_ibqnls (block Interface Block Quasi-Newton Least Squares)",
            "iqnils (Interface Quasi-Newton Inverse Least Squares)",
            "anderson (Anderson acceleration)",
        ],
        # Real mapper type names from libKratosMappingCore.so
        # binary scan.
        "data_transfer": [
            "nearest_neighbor",
            "nearest_element",
            "barycentric",
            "coupling_geometry",
            "radial_basis_function",
            # 'kratos_mapping' is the *python wrapper module* name
            # under CoSim/data_transfer_operators/, not a mapper
            # *type*. 'empire_mapping' is NOT registered anywhere
            # in KratosMappingApplication 10.4.2.
        ],
        "solver_wrappers": {
            "internal": "KratosMultiphysics solvers (fluid, structural, thermal, etc.)",
            "external": "CoSimIO for coupling with external codes (C/C++/Python/Fortran API)",
        },
        "pitfalls": [
            "[API] Two names that look like Kratos's are not:\n  (a) Convergence accelerator \"ibqn\" \u2014 NOT a registered name. The real file under KratosMultiphysics/CoSimulationApplication/convergence_accelerators/ is block_ibqnls.py (or iqnils.py for the inverse-least-squares variant). Other registered names: aitken, anderson, constant_relaxation, mvqn, block_mvqn.\n  (b) Mapper type \"empire_mapping\" does NOT exist in libKratosMappingCore.so (empire substring 0 hits). Real mapper types include nearest_neighbor, nearest_element, barycentric, coupling_geometry, radial_basis_function. Also: \"kratos_mapping\" is the python wrapper module name, not a mapper *type*. Signal: convergence_accelerator type \"ibqn\" in a CoSim parameters JSON raises a Kratos factory ImportError finding \"ibqn.py\" in convergence_accelerators/; similarly mapping with \"empire_mapping\" raises a MapperFactory unknown-mapper error. (Verified empirically \u2014 fixture cosimulation_accelerator_mapper_names in scripts/tier2_fixtures/kratos/. KratosCoSimulationApplication was also missing from the .venv \u2014 install via \"pip install KratosCoSimulationApplication\" before any CoSim catalog usage.)",
        ],
        "guidance": [
            "[Numerical] Weak coupling: one pass per time step (fast but may be inaccurate for strong interactions)",
            "[Numerical] Strong coupling: iterate until interface convergence (required for added-mass instability)",
            "[Numerical] Aitken relaxation: good default, but MVQN converges faster for large interface problems",
            "[Numerical] Data mapping: non-matching meshes require interpolation (use RBF for smooth fields)",
            "[Numerical] CoSimIO: standalone library for coupling Kratos with any external solver",
        ]
    },
}

GENERATORS = {
    "cosimulation_2d": _cosimulation_2d_kratos,
}
