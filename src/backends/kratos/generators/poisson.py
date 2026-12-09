"""Kratos Poisson equation generators and knowledge."""


from ._convdiff_real import CROSS_CHECK_NOTE, real_convdiff_script
from ..._placeholders import value as _v


def _g(v):
    """A value for a comment: a number in %g form (1.0 -> 1); a placeholder or an expression string as it is."""
    return v if isinstance(v, str) else f"{v:g}"


def _poisson_2d_kratos(params: dict) -> str:
    """FORMAT TEMPLATE - every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific problem.

    Poisson -div(k grad u) = f on a box, u = g on the boundary, solved BY
    KRATOS (ConvectionDiffusionApplication, LaplacianElement2D3N).

    This used to emit a numpy/scipy assembly with no `import
    KratosMultiphysics` in it. It was labelled "(manual assembly)", which was
    honest but still the wrong artefact: an agent told to solve with Kratos got
    a script that cannot run Kratos, and its output cannot be attributed to
    the code the task named. Measured consequence -- a coupled 4C+Kratos task
    got numerically right answers from a run whose two participants were both
    this template, having invoked neither code.
    """
    nx = _v(params, "nx")
    ny = _v(params, "ny")
    f_val = _v(params, "f")
    u_boundary = _v(params, "u_boundary")                 # Dirichlet value on the whole boundary
    return real_convdiff_script(
        title=f"Poisson -div(k grad u) = {f_val} on a box, u = {_g(u_boundary)} on the boundary",
        nx=nx, ny=ny, k=_v(params, "k"),
        f_expr=f"{f_val}", g_expr=f"{u_boundary}",
        x0=_v(params, "x0"), x1=_v(params, "x1"),          # box [x0, x1] x [y0, y1]
        y0=_v(params, "y0"), y1=_v(params, "y1"))


KNOWLEDGE = {
    "poisson": {
        "description": "Poisson/diffusion via Kratos ConvectionDiffusionApplication",
        "application": "ConvectionDiffusionApplication (pip install KratosConvectionDiffusionApplication)",
        "elements": ["LaplacianElement2D3N/3D4N/3D8N (steady Laplace only)",
                     "LaplacianElement2D9N / LaplacianElement3D27N (Q2; only in a Kratos built with openPASO's "
                     "Q2 patch, see pitfalls)",
                     "EulerianConvDiff2D3N/3D4N (convection-diffusion, transient)"],
        "solver_types": ["stationary", "transient (theta scheme: 0=FE, 0.5=CN, 1=BE)"],
        "variables": {
            "unknown": "TEMPERATURE",
            "diffusion": "CONDUCTIVITY (read from the NODES through ConvectionDiffusionSettings; Properties ignored)",
            "source": "HEAT_FLUX (nodal solution step variable)",
            "reaction": "REACTION_FLUX",
            "convection": "CONVECTION_VELOCITY (for transport problems)",
        },
        "settings_object": "ConvectionDiffusionSettings — must be set on ProcessInfo, maps variable names",
        "pitfalls": [
            "[Numerical] QUADRATIC (Q2) ELEMENTS NEED A PATCHED KRATOS. The pip KratosMultiphysics / "
            "KratosConvectionDiffusionApplication 10.3.0 registers no LaplacianElement2D9N (CreateNewElement raises "
            "'is not registered'), and its LaplacianElement3D27N and 3D8N integrate the stiffness with ONE Gauss "
            "point whatever the geometry: the 27-node element matrix has rank 3 instead of 26 and the solve returns "
            "a wrong field with no error (measured: field error 0.63 on a Q2-exact problem). openPASO's Q2 build "
            "(Kratos v10.3.0 + kratos_q2.patch, scripts/kratos_q2/build_kratos_q2.sh) integrates LaplacianElement with its geometry's default rule (3 x 3 "
            "(x 3) on Q2 cells, the linear simplices unchanged) and registers LaplacianElement2D9N, FluxCondition2D3N "
            "(Line2D3: end, end, midpoint) and FluxCondition3D9N (Quadrilateral3D9), the quadratic faces integrated "
            "with the exact-mass rule. Measured there: fields converge at order 3, the own-element boundary flux at "
            "order 2, in 2-D and 3-D, Dirichlet or flux boundary. Node orders: Quadrilateral2D9 corners "
            "counter-clockwise, then the edge midpoints (edge 0-1, 1-2, 2-3, 3-0), then the centre; Hexahedra3D27 "
            "8 corners, 12 edge midpoints, 6 face centres, centre (read them from geometry.GlobalCoordinates). "
            "Signal: CreateNewCondition('FluxCondition3D9N', ...) succeeds only on the patched build.",
            "[API] ConvectionDiffusionApplication element names \u2014 LaplacianElement2D3N / LaplacianElement3D4N / EulerianConvDiff2D3N / EulerianConvDiff3D4N \u2014 are C++-registered Kratos elements accessible ONLY through the string-typed factory call: model_part.CreateNewElement(\"LaplacianElement2D3N\", id, node_id_list, properties). They are NOT exposed as Python attributes on KratosMultiphysics.ConvectionDiffusionApplication, so CDA.LaplacianElement2D3N raises AttributeError. Wrong-named strings (e.g. \"ConvDiff2D3N\" without the \"Eulerian\" prefix) are rejected at CreateNewElement with \"The Element 'X' is not registered!\". Also: in a fresh install of KratosMultiphysics 10.4.2 the CDA sub-application is NOT included by default \u2014 pip install KratosConvectionDiffusionApplication is the separate package needed before this element family is usable. Signal: hasattr(CDA, \"LaplacianElement2D3N\") is False; mp.CreateNewElement(\"LaplacianElement2D3N\", ...) returns a Kratos Element; mp.CreateNewElement(\"ConvDiff2D3N\", ...) raises with \"is not registered\". (Verified empirically \u2014 fixture poisson_cda_element_string_factory in scripts/tier2_fixtures/kratos/.)",
            "[Numerical] LaplacianElement2D3N / LaplacianElement3D4N DO assemble the HEAT_FLUX volumetric source term when the ConvectionDiffusionSettings on ProcessInfo declares HEAT_FLUX as the VolumeSourceVariable. On a P1 unit-right triangle, LaplacianElement2D3N.CalculateRightHandSide with HEAT_FLUX=10 set on all 3 nodes returns the consistent load RHS_i = 10 * area / 3 = 1.66667 on every node \u2014 classic linear-shape-function integration of a constant source. (Verified empirically \u2014 fixture poisson_laplacian_element_assembles_heat_flux.) Signal: with ConvectionDiffusionSettings.SetVolumeSourceVariable(HEAT_FLUX) and HEAT_FLUX set on nodes, RHS node values equal source * triangle_area / 3 for LaplacianElement2D3N; with HEAT_FLUX=0 the RHS is exactly zero.",
            "[Numerical] LaplacianElement2D3N and EulerianConvDiff2D3N are NOT interchangeable, not even with zero velocity in a stationary solve \u2014 swapping them silently destroys the solution. Both assemble the same HEAT_FLUX volume source, but only LaplacianElement assembles a DIFFUSION stiffness. Measured element-level on a unit right triangle (nodal and Properties CONDUCTIVITY = 1, zero velocity, DELTA_TIME = 1): LaplacianElement2D3N LHS = [[1,-0.5,-0.5],[-0.5,0.5,0],[-0.5,0,0.5]] (the P1 stiffness matrix), EulerianConvDiff2D3N LHS = [[0.0833,0.0417,0.0417],[...]] = the consistent MASS matrix with NO conductivity term; both RHS = 1.6667. Consequence at system level, 12x12 P1 unit square, f = 2*pi^2*sin(pi x)sin(pi y), u = 0 on the boundary, ResidualBasedLinearStrategy: LaplacianElement2D3N gives max T within a few percent of the exact maximum, while EulerianConvDiff2D3N returns a field with NO diffusion in it. WHAT that wrong field looks like depends on DELTA_TIME, so do NOT use \"all zeros\" as the test: with DELTA_TIME = 1.0 the same case gives max T = 19.7392 = 2*pi^2, i.e. T reproduces the SOURCE field (LHS = M/dt, so T = M^-1 M f = f); with DELTA_TIME = 0 (easy to hit by setting ProcessInfo[TIME] and then calling CloneTimeStep with the same value) the system degenerates, Kratos prints \"[WARNING] ResidualBasedBlockBuilderAndSolver: ATTENTION! setting the RHS to zero!\" and T comes out 0.0 everywhere. Use EulerianConvDiff only inside a TRANSIENT convection-diffusion solver that supplies the time-integration context it expects. Signal: check the ELEMENT, not the field \u2014 CalculateLocalSystem on one triangle returns the consistent mass matrix (0.0833/0.0417 for a unit right triangle) instead of the P1 stiffness (1/-0.5), and the LHS scales with 1/dt instead of being dt-independent. (Verified by execution on Kratos 10.4.0: with zero convection the two elements do not agree to 1e-12, and the all-zero field is the DELTA_TIME = 0 case, which prints the warning above.)",
            "[Integration] ConvectionDiffusionSettings MUST be set on ProcessInfo before solve Signal: the omission is SILENT, not an exception. On a ModelPart that never had the settings assigned, ProcessInfo[CONVECTION_DIFFUSION_SETTINGS] returns None instead of raising \u2014 and that read itself inserts the key, so a subsequent ProcessInfo.Has(...) reports True. Guarding with Has() after a read therefore passes on a model that has no settings.",
            "[Numerical] CONDUCTIVITY for LaplacianElement2D3N is read NODALLY (via ConvectionDiffusionSettings.GetDiffusionVariable), NOT from the Properties object. Swap test on a unit right triangle, reading LHS[0][0]: nodal 1 + Properties 1 -> 1.0; nodal 1 + Properties 999 -> 1.0 (Properties IGNORED); nodal 999 + Properties 1 -> 999.0. So SetSolutionStepValue(CONDUCTIVITY, k) on every node is mandatory; setting it only on Properties gives a zero-diffusivity (singular) system. DENSITY / SPECIFIC_HEAT follow the same settings-driven lookup. Signal: the solution scales with the nodal value and is unaffected by the Properties value. (Verified by execution on Kratos 10.4.0: for this element CONDUCTIVITY, DENSITY and SPECIFIC_HEAT go on the nodes, not on the Properties object, as KNOWLEDGE['curved_mms'] pitfall #1 says.)",
            "[Integration] Material properties assigned via Begin Properties block in .mdpa OR via Materials.json Signal: which route is authoritative is ELEMENT-dependent, and the mismatch is silent: LaplacianElement2D3N ignores the CONDUCTIVITY on the Properties object entirely and reads the diffusion variable nominated by ConvectionDiffusionSettings off the NODES, so a Properties-only or Materials.json-only assignment yields a zero-diffusivity system with no error.",
            "[Integration] VTK output: add vtk_output_process to output_processes in ProjectParameters.json Signal: the output block resolves the core module KratosMultiphysics.vtk_output_process and its Factory, wrapping the core KM.VtkOutput class \u2014 neither is an attribute of ConvectionDiffusionApplication. A wrong module name in output_processes fails at process construction, before the solve.",
        ],
    },
}

GENERATORS = {
    "poisson_2d": _poisson_2d_kratos,
}
