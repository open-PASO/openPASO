"""Beam element generator for 4C.

Covers Reissner (BEAM3R), Euler-Bernoulli (BEAM3EB), and Kirchhoff (BEAM3K)
beam formulations.  All beam problems in 4C use inline mesh format
(NODE COORDS + STRUCTURE ELEMENTS), not Exodus files.
"""

from __future__ import annotations

import math
import textwrap
from typing import Any

from .base import BaseGenerator


# ── Cross-section helpers ─────────────────────────────────────────────


def circular_cross_section(radius: float) -> dict[str, float]:
    """Compute beam cross-section properties for a circular section.

    Parameters
    ----------
    radius : float
        Radius of the circular cross-section.

    Returns
    -------
    dict
        Keys: CROSSAREA, MOMINPOL (polar moment), MOMIN2 (I_yy),
        MOMIN3 (I_zz), SHEARCORR (shear correction factor for circle).
    """
    r = radius
    A = math.pi * r ** 2
    I = math.pi * r ** 4 / 4.0       # I_yy = I_zz (symmetric)
    J = math.pi * r ** 4 / 2.0       # polar moment of inertia
    return {
        "CROSSAREA": A,
        "MOMINPOL": J,
        "MOMIN2": I,
        "MOMIN3": I,
        "SHEARCORR": 6.0 / 7.0,       # Cowper (1966) for circular sections
    }


def rectangular_cross_section(
    width: float, height: float
) -> dict[str, float]:
    """Compute beam cross-section properties for a rectangular section.

    Parameters
    ----------
    width : float
        Section width (b), dimension along local y-axis.
    height : float
        Section height (h), dimension along local z-axis.

    Returns
    -------
    dict
        Keys: CROSSAREA, MOMINPOL, MOMIN2 (about y), MOMIN3 (about z),
        SHEARCORR (5/6 for rectangle).
    """
    b, h = width, height
    A = b * h
    I2 = b * h ** 3 / 12.0           # I about y-axis (bending in z)
    I3 = h * b ** 3 / 12.0           # I about z-axis (bending in y)
    # Torsional constant (exact series, leading term approximation)
    a, b_ = max(b, h) / 2.0, min(b, h) / 2.0
    J = a * b_ ** 3 * (16.0 / 3.0 - 3.36 * b_ / a * (1.0 - b_ ** 4 / (12.0 * a ** 4)))
    return {
        "CROSSAREA": A,
        "MOMINPOL": J,
        "MOMIN2": I2,
        "MOMIN3": I3,
        "SHEARCORR": 5.0 / 6.0,      # Timoshenko for rectangle
    }


# ── Generator class ───────────────────────────────────────────────────


class BeamsGenerator(BaseGenerator):
    """Generator for beam element problems in 4C.

    Covers BEAM3R (Reissner), BEAM3EB (Euler-Bernoulli), and BEAM3K
    (Kirchhoff) formulations.
    """

    module_key = "beams"
    display_name = "Beam Elements (Reissner / Euler-Bernoulli / Kirchhoff)"
    problem_type = "Structure"

    # ── Knowledge ─────────────────────────────────────────────────────

    def get_knowledge(self) -> dict[str, Any]:
        return {
            "description": (
                "Geometrically exact beam elements for slender structures.  "
                "4C provides three formulations: BEAM3R (Reissner, shear-"
                "deformable), BEAM3EB (Euler-Bernoulli, torsion-free, "
                "inextensible), and BEAM3K (Kirchhoff, with torsion).  "
                "All beam elements MUST use inline mesh format (NODE COORDS "
                "+ STRUCTURE ELEMENTS), NOT Exodus files."
            ),
            "required_sections": [
                "PROBLEM TYPE",
                "PROBLEM SIZE",
                "STRUCTURAL DYNAMIC",
                "SOLVER 1",
                "MATERIALS",
                "NODE COORDS",
                "STRUCTURE ELEMENTS",
                "DNODE-NODE TOPOLOGY",
                "DLINE-NODE TOPOLOGY",
            ],
            "optional_sections": [
                "STRUCTURAL DYNAMIC/GENALPHA",
                "IO/RUNTIME VTK OUTPUT",
                "IO/RUNTIME VTK OUTPUT/BEAMS",
            ],
            "beam_types": {
                "BEAM3R": {
                    "name": "Reissner beam (shear-deformable)",
                    "topologies": ["LINE2", "LINE3", "LINE4", "LINE5"],
                    "dofs_per_node": "6 (standard) or 9 (with HERMITE_CENTERLINE)",
                    "features": [
                        "Full shear deformation",
                        "Finite rotations (multiplicative update)",
                        "TRIADS keyword for initial orientation",
                        "HERMITE_CENTERLINE true for C1-continuous centerline",
                    ],
                    "element_format": (
                        "<id> BEAM3R <topology> <node1> <node2> [<mid>] "
                        "MAT <mat_id> TRIADS <9 or 6 angles> "
                        "[HERMITE_CENTERLINE true]"
                    ),
                },
                "BEAM3EB": {
                    "name": "Euler-Bernoulli beam (torsion-free)",
                    "topologies": ["LINE2"],
                    "dofs_per_node": "6",
                    "features": [
                        "No shear deformation (Kirchhoff constraint)",
                        "Torsion-free assumption",
                        "Simpler material: only YOUNG, DENS, CROSSAREA, MOMIN",
                    ],
                    "element_format": (
                        "<id> BEAM3EB LINE2 <node1> <node2> MAT <mat_id>"
                    ),
                },
                "BEAM3K": {
                    "name": "Kirchhoff beam (with torsion)",
                    "topologies": ["LINE2", "LINE3", "LINE4"],
                    "dofs_per_node": "6 or 7 (with twist DOF)",
                    "features": [
                        "No shear deformation",
                        "Full torsion support",
                        "Higher regularity than Reissner",
                    ],
                    "element_format": (
                        "<id> BEAM3K <topology> <nodes> MAT <mat_id> "
                        "TRIADS <angles>"
                    ),
                },
            },
            "materials": {
                "MAT_BeamReissnerElastHyper": {
                    "description": (
                        "Hyperelastic Reissner beam material.  Requires "
                        "full cross-section property specification."
                    ),
                    "parameters": {
                        "YOUNG": {
                            "description": "Young's modulus [Pa]",
                            "range": "> 0",
                        },
                        "SHEARMOD": {
                            "description": "Shear modulus G = E / (2(1+nu)) [Pa]",
                            "range": "> 0 (if omitted, use POISSONRATIO)",
                        },
                        "POISSONRATIO": {
                            "description": "Poisson's ratio (alternative to SHEARMOD)",
                            "range": "[0, 0.5)",
                        },
                        "DENS": {
                            "description": "Mass density per unit volume [kg/m^3]",
                            "range": ">= 0",
                        },
                        "CROSSAREA": {
                            "description": "Cross-sectional area A [m^2]",
                            "range": "> 0",
                        },
                        "SHEARCORR": {
                            "description": (
                                "Shear correction factor kappa "
                                "(circle: 6/7, rectangle: 5/6)"
                            ),
                            "range": "> 0 (typically 0.8--1.1)",
                        },
                        "MOMINPOL": {
                            "description": "Polar moment of inertia J [m^4]",
                            "range": "> 0",
                        },
                        "MOMIN2": {
                            "description": "Second moment of area I_yy [m^4]",
                            "range": "> 0",
                        },
                        "MOMIN3": {
                            "description": "Second moment of area I_zz [m^4]",
                            "range": "> 0",
                        },
                    },
                },
                "MAT_BeamKirchhoffTorsionFreeElastHyper": {
                    "description": (
                        "Kirchhoff torsion-free beam material for BEAM3EB.  "
                        "Simplified parameter set (no shear or torsion)."
                    ),
                    "parameters": {
                        "YOUNG": {
                            "description": "Young's modulus [Pa]",
                            "range": "> 0",
                        },
                        "DENS": {
                            "description": "Mass density per unit volume [kg/m^3]",
                            "range": ">= 0",
                        },
                        "CROSSAREA": {
                            "description": "Cross-sectional area A [m^2]",
                            "range": "> 0",
                        },
                        "MOMIN": {
                            "description": "Second moment of area I [m^4]",
                            "range": "> 0",
                        },
                    },
                },
            },
            "dynamics": {
                "statics": {
                    "DYNAMICTYPE": "Statics",
                    "notes": "Quasi-static loading via load steps.",
                },
                "dynamics_lie_group": {
                    "DYNAMICTYPE": "GenAlphaLieGroup",
                    "notes": (
                        "Recommended for beam dynamics.  Lie-group time "
                        "integrator handles finite rotations correctly."
                    ),
                    "key_settings": {
                        "MASSLIN": "rotations (linearise mass matrix wrt rotations)",
                        "MAXITER": "40--80 (beams need more Newton iterations)",
                        "TOLDISP": "1e-8 to 1e-11",
                        "TOLRES": "1e-6 to 1e-8",
                    },
                },
            },
            "mesh_format": {
                "important": (
                    "Beam elements MUST use inline mesh format.  "
                    "They CANNOT use Exodus (.e) files."
                ),
                "node_coords": (
                    'NODE COORDS: list of "NODE <id> COORD <x> <y> <z>"'
                ),
                "elements": (
                    'STRUCTURE ELEMENTS: list of "<id> BEAM3R LINE3 '
                    '<n1> <n3> <n2> MAT <mid> TRIADS 0 0 0 0 0 0 0 0 0"'
                ),
                "topology": (
                    "DNODE-NODE TOPOLOGY maps design nodes to mesh nodes "
                    "(for point BCs).  DLINE-NODE TOPOLOGY maps design "
                    "lines to mesh nodes (for distributed loads)."
                ),
            },
            "pitfalls": [
                (
                    "[Input] Beams CAN be read from an external mesh file -- inline NODE COORDS + STRUCTURE ELEMENTS is not the only path. A STRUCTURE GEOMETRY: FILE: block with an ELEMENT_BLOCKS entry "
                    "naming BEAM3R/LINE2 runs to completion; the Exodus reader maps the BAR2 "
                    "and BAR3 cell shapes onto line2 and line3, which is what beams need, and "
                    "node sets drive the conditions via ENTITY_TYPE: node_set_id. What the "
                    "mesh file cannot supply is the TRIAD FIELD: the reader loads "
                    "coordinates, cell blocks and node sets and no nodal or cell variables, "
                    "so NODAL_ROTATION_VECTORS pointed at a mesh field aborts. Signal: \"The "
                    "cell data does not contain the key 'TRIADS'.\" from 4C_io_mesh.hpp; "
                    "leaving out the triad source altogether instead fails the element spec "
                    "with 'Could not match this input'. Put a literal TRIADS inside the "
                    "element block, and remember it is one triad set shared by every element "
                    "of that block -- fine for a straight beam, wrong for a curved one. The "
                    "older quote 'beam element type not supported in Exodus' is in no 4C "
                    "source file. (Executed.) "
                ),
                (
                    "[Input] NUMDOF must match the element type: 6 for standard BEAM3R LINE3 "
                    "(without Hermite), 9 for BEAM3R LINE3 with HERMITE_CENTERLINE: true. "
                    "Signal: a wrong NUMDOF is caught by the DOF-count check in "
                    "core/fem/src/discretization/4C_fem_discretization_utils_dbc.cpp, "
                    "which throws a message of the form <given> DOFs given but "
                    "<expected> expected in <condition name> -- for example 3 DOFs "
                    "given but 6 expected in Point Dirichlet boundary condition. Every "
                    "one of the three fields is substituted at run time, so the only "
                    "literal in the source is the format string itself and there is "
                    "nothing in that line long enough to grep for. Verified by "
                    "execution on a BEAM3R LINE2 deck; 'inconsistent DOF count for beam element' does not exist in the binary. Always "
                    "match NUMDOF to the BEAM3R configuration. (Audited.) "
                ),
                (
                    "[Input] TRIADS (or NODAL_ROTATION_VECTORS) is REQUIRED on every BEAM3R "
                    "element line -- the element spec is all_of({MAT, one_of({TRIADS, "
                    "NODAL_ROTATION_VECTORS}), USE_FAD, HERMITE_CENTERLINE}). Omitting it "
                    "does NOT give a zero initial rotation reference or a drifting first load "
                    "step; the deck never reaches a time step. Signal: 'Required 'one_of' not "
                    "found in input line' from 4C_io_input_spec_builders.cpp, raised inside "
                    "ElementReader::get_and_distribute_elements. The diagnostic names neither "
                    "TRIADS nor BEAM3R, so grepping the error for the keyword you forgot "
                    "returns nothing. For a beam aligned with the x-axis all TRIADS values "
                    "are 0. (Executed.) "
                ),
                (
                    "[Input] For LINE3 beam elements the node order is endpoint1 endpoint2 "
                    "midpoint, NOT sequential along the beam. Writing them sequentially is "
                    "accepted in full silence: no parse error, no warning, Newton converges "
                    "and every load step is finalised. Signal: nothing at run time -- only a "
                    "RESULT DESCRIPTION catches it, as a tip displacement that has shifted by "
                    "a few per cent. To say the element length is halved and the stiffness wrong by a factor 2-4 overstates it; the error is small "
                    "enough to survive an eyeball check, which is exactly why the ordering "
                    "has to be got right by construction. (Executed.) "
                ),
                (
                    "[Input] HERMITE_CENTERLINE: true adds three tangent DOFs per node, so a "
                    "BEAM3R node carries 9 instead of 6, and every DESIGN ... DIRICH/NEUMANN "
                    "block on that node must use NUMDOF 9 with nine-entry ONOFF/VAL/FUNCT "
                    "vectors. Getting it wrong is not silent and does not produce spurious "
                    "tangent growth: the DBC reader compares the condition against the DOFs "
                    "the node actually has and aborts before the first step. Signal: the "
                    "DOF-count throw in 4C_fem_discretization_utils_dbc.cpp, reading 6 "
                    "DOFs given but 9 expected in Point Dirichlet boundary condition -- "
                    "all three fields substituted at run time. (Executed.) "
                ),
                (
                    "[Numerical] Use DYNAMICTYPE GenAlphaLieGroup for beam3r dynamics. You "
                    "will never observe the classical-GenAlpha failure mode described "
                    "elsewhere as growing angular momentum, because 4C refuses to run that "
                    "combination at all. Signal: with the MASSLIN: rotations that beam3r "
                    "requires, classical GenAlpha aborts at post_setup with "
                    "'MASSLIN=ml_rotations is not supported by classical GenAlpha! Choose "
                    "GenAlphaLieGroup instead!' from 4C_structure_new_impl_genalpha.cpp; and "
                    "dropping MASSLIN to none so that GenAlpha accepts the deck segfaults "
                    "inside Beam3r::calc_inertia_force_and_mass_matrix instead, since beam3r "
                    "keeps its rotational state inside the element. Neither route reaches a "
                    "single time step. (Executed.) "
                ),
                (
                    "[Input] MASSLIN: rotations is REQUIRED alongside DYNAMICTYPE "
                    "GenAlphaLieGroup for beam3r. MASSLIN defaults to 'none' and the input "
                    "layer accepts that combination without comment. Signal: there is NO "
                    "diagnostic -- the process dies of SIGSEGV during "
                    "GenAlphaLieGroup::post_setup -> compute_mass_matrix_and_init_acc -> "
                    "Beam3r::calc_inertia_force_and_mass_matrix, with zero 'PROC 0 ERROR' "
                    "lines and no time step taken. A crash with a clean log on a beam "
                    "dynamics deck means this key. The wording 'inconsistent mass "
                    "linearisation for Lie-group integrator' is in no 4C source file. "
                    "(Executed.) "
                ),
                (
                    "[Input] Cross-section properties of MAT_BeamReissnerElastHyper -- "
                    "CROSSAREA, MOMIN2, MOMIN3, MOMINPOL -- are four INDEPENDENT inputs and "
                    "4C never checks that they describe the same section. Signal: none "
                    "whatsoever; a deck whose area belongs to one section and whose second "
                    "moments belong to another parses, converges and finishes with no "
                    "warning. The consequence is asymmetric: the axial response follows the "
                    "area while the bending response is untouched, so a bending-only sanity "
                    "check will not catch it and the axial displacement can even change sign. "
                    "Derive all four from one geometry -- for a solid circle A = pi r^2, Iyy "
                    "= Izz = pi r^4/4, J = pi r^4/2 -- with the helper functions "
                    "circular_cross_section() or rectangular_cross_section(). (Executed.) "
                ),
                (
                    "[Input] DNODE-NODE TOPOLOGY entries are needed for point Dirichlet and "
                    "Neumann conditions; DLINE-NODE TOPOLOGY entries for distributed LINE "
                    "loads. Signal: omitting the block gives 'DPoint 1 not in range [0:0[' "
                    "followed on the next line by 'DPoint condition on non existent DPoint?' "
                    "and 'Could not read set from entity type.' — two adjacent C++ string "
                    "literals at 4C_fem_condition.cpp:109-110 that the compiler joins with "
                    "no separator, so the run prints them butted together and no file on "
                    "disk holds the joined form. Two parts of that message "
                    "mislead: the bracket is the SIZE of the design-point list, so [0:0[ "
                    "means the list is empty, and the index is zero-based, so a condition "
                    "written 'E: 2' is reported as DPoint 1. The older quote 'no design "
                    "nodes found' does not exist in 4C, and neither the message nor the "
                    "DPoint reader is in 4C_io_input_file.cpp. (Executed.) "
                ),
                (
                    "[API] Beam material names use CamelCase WITHOUT inner underscores: "
                    "MAT_BeamReissnerElastHyper (NOT MAT_Beam_Reissner_ElastHyper), "
                    "MAT_BeamKirchhoffElastHyper, MAT_BeamKirchhoffTorsionFreeElastHyper, "
                    "MAT_BeamReissnerElastPlastic, and four '_ByModes' parameterization "
                    "variants. "
                    "Signal: invalid material name fails at YAML parse with "
                    "input_spec_builders.cpp 'Could not match this input'. Verified against "
                    "4C 2026.3 MATERIALS schema. "
                ),
                (
                    "[API] BEAM3R supports LINE2/LINE3/LINE4/LINE5; BEAM3K supports "
                    "LINE2/LINE3/LINE4; BEAM3EB supports LINE2 only. Signal: an unsupported "
                    "combination is rejected by the generic element-definition table, "
                    "\"Element 'BEAM3R' does not seem to know cell type 'line6'.\" from "
                    "4C_fem_general_element_definition.cpp -- note the cell type is echoed in "
                    "LOWER CASE, so grepping the log for the LINE6 you wrote finds nothing. "
                    "The message only appears once the element line carries the right NUMBER "
                    "of node ids; with too few the value parser fails first with an unrelated "
                    "complaint about 'MAT'. LINE6 is a valid 4C cell type, it is simply not "
                    "registered for beams. The earlier quote 'Unknown beam element cell type' "
                    "and the file beam_factory.cpp do not exist. (Executed.) "
                ),
            ],
            "typical_experiments": [
                {
                    "name": "cantilever_reissner",
                    "description": (
                        "Cantilever beam under tip load.  Classic benchmark "
                        "for beam element verification.  Fixed at x=0, "
                        "transverse force or moment at x=L."
                    ),
                },
                {
                    "name": "dynamic_beam",
                    "description": (
                        "Dynamic cantilever under sinusoidal distributed "
                        "load.  Tests GenAlphaLieGroup integrator, energy "
                        "conservation, and large-rotation dynamics."
                    ),
                },
            ],
            "cross_section_helpers": {
                "circular_cross_section(radius)": (
                    "Returns CROSSAREA, MOMINPOL, MOMIN2, MOMIN3, SHEARCORR "
                    "for a circular cross-section."
                ),
                "rectangular_cross_section(width, height)": (
                    "Returns CROSSAREA, MOMINPOL, MOMIN2, MOMIN3, SHEARCORR "
                    "for a rectangular cross-section."
                ),
            },
        }

    # ── Variants ──────────────────────────────────────────────────────

    def list_variants(self) -> list[dict[str, str]]:
        return [
            {
                "name": "cantilever_static",
                "description": (
                    "Static cantilever beam (Reissner elements, LINE2).  "
                    "Fixed at x=0, tip force in z-direction.  UMFPACK solver."
                ),
            },
            {
                "name": "cantilever_dynamic",
                "description": (
                    "Dynamic cantilever beam (Reissner elements, LINE3 "
                    "with Hermite centerline).  GenAlphaLieGroup time "
                    "integration.  Tip moment loading with ramp."
                ),
            },
        ]

    # ── Templates ─────────────────────────────────────────────────────

    def get_template(self, variant: str = "cantilever_static") -> str:
        templates = {
            "cantilever_static": self._template_cantilever_static,
            "cantilever_dynamic": self._template_cantilever_dynamic,
        }
        if variant not in templates:
            available = ", ".join(sorted(templates))
            raise ValueError(
                f"Unknown variant {variant!r}. Available: {available}"
            )
        return templates[variant]()

    @staticmethod
    def _template_cantilever_static() -> str:
        """Static cantilever with <number_of_elements> LINE2 Reissner beam elements on [0, <length>].

        The mesh follows from the values: node i at x = (i - 1)*<length>/<number_of_elements>,
        i = 1 .. <number_of_elements> + 1; the tip is node <number_of_elements> + 1. The mesh sections are
        placeholders under that rule (a template takes no values), as are the clamped end's six values.
        """
        header = textwrap.dedent(f"""\
            # FORMAT TEMPLATE — all numerical values are placeholders.
            # ---------------------------------------------------------------
            # Static Cantilever Beam -- Reissner LINE2 Elements
            #
            # Geometry: length <length> in <number_of_elements> elements (the mesh rule below), circular cross-section of radius r (it sets CROSSAREA and MOMIN*)
            # Clamped at x = 0 (DNODE 1 = node 1)
            # Tip force F_z at x = <length> (DNODE 2 = node <number_of_elements> + 1)
            # ---------------------------------------------------------------
            TITLE:
              - "Static cantilever beam -- Reissner BEAM3R LINE2"
            PROBLEM SIZE:
              DIM: 3
            PROBLEM TYPE:
              PROBLEMTYPE: "Structure"
            IO:
              VERBOSITY: "Standard"
            IO/RUNTIME VTK OUTPUT:
              INTERVAL_STEPS: <output_interval_steps>
            IO/RUNTIME VTK OUTPUT/BEAMS:
              OUTPUT_BEAMS: true
              DISPLACEMENT: true
              STRAINS_GAUSSPOINT: true

            # -- Structural dynamics (static) ------------------------------
            STRUCTURAL DYNAMIC:
              DYNAMICTYPE: "Statics"
              TIMESTEP: <load_step_size>
              NUMSTEP: <number_of_load_steps>
              MAXTIME: <end_time>
              PREDICT: "TangDis"
              LINEAR_SOLVER: 1
            STRUCT NOX/Printing:
              Error: true
              Details: true

            # -- Solver ----------------------------------------------------
            SOLVER 1:
              SOLVER: "UMFPACK"
              NAME: "Structure_Solver"

            # -- Material (cross-section properties) -----------------------
            MATERIALS:
              - MAT: 1
                MAT_BeamReissnerElastHyper:
                  YOUNG: <Young_modulus>
                  POISSONRATIO: <Poisson_ratio>
                  DENS: <density>
                  CROSSAREA: <cross_section_area>
                  SHEARCORR: <shear_correction_factor>
                  MOMINPOL: <polar_moment_of_inertia>
                  MOMIN2: <second_moment_of_area_Iyy>
                  MOMIN3: <second_moment_of_area_Izz>

            # -- Boundary conditions ---------------------------------------
            # DNODE 1 = clamped end (node 1): all 6 DOFs held at the clamped values
            DESIGN POINT DIRICH CONDITIONS:
              - E: 1
                NUMDOF: 6
                ONOFF: [1, 1, 1, 1, 1, 1]
                VAL: [<clamped_displacement_x>, <clamped_displacement_y>, <clamped_displacement_z>, <clamped_rotation_x>, <clamped_rotation_y>, <clamped_rotation_z>]
                FUNCT: [0, 0, 0, 0, 0, 0]

            # DNODE 2 = tip (node <number_of_elements> + 1): transverse force in z
            DESIGN POINT NEUMANN CONDITIONS:
              - E: 2
                NUMDOF: 6
                ONOFF: [0, 0, 1, 0, 0, 0]
                VAL: [0, 0, <tip_force_z>, 0, 0, 0]
                FUNCT: [0, 0, 1, 0, 0, 0]

            # Load ramp: f(t) = t, linear in time (the load at time t is t * VAL)
            FUNCT1:
              - SYMBOLIC_FUNCTION_OF_TIME: "t"

            # -- Topology (design nodes/lines -> mesh nodes) ---------------
            DNODE-NODE TOPOLOGY:
              - "NODE 1 DNODE 1"
              - "NODE (<number_of_elements> + 1) DNODE 2"
            DLINE-NODE TOPOLOGY:
        """)

        footer = textwrap.dedent("""\
              # one line per node, "NODE i DLINE 1", i = 1 .. <number_of_elements> + 1
              <dline_node_topology>
            # -- Inline mesh -----------------------------------------------
            NODE COORDS:
              # one line per node, "NODE i COORD x 0.0 0.0": x = (i - 1)*<length>/<number_of_elements>, i = 1 .. <number_of_elements> + 1
              <node_coordinates>
            STRUCTURE ELEMENTS:
              # one line per element, "e BEAM3R LINE2 e e+1 MAT 1 TRIADS 0.0 0.0 0.0 0.0 0.0 0.0", e = 1 .. <number_of_elements>
              <structure_elements>
        """)

        return header + footer

    @staticmethod
    def _template_cantilever_dynamic() -> str:
        """Dynamic cantilever with <number_of_elements> LINE3 Reissner beam elements + Hermite on [0, <length>].

        LINE3 (quadratic): 2*<number_of_elements> + 1 nodes, node i at x = (i - 1)*<length>/(2*<number_of_elements>);
        the tip is node 2*<number_of_elements> + 1. HERMITE_CENTERLINE true -> 9 DOFs per node.
        GenAlphaLieGroup time integration. Tip moment loading with smooth ramp. The mesh sections are
        placeholders under that rule (a template takes no values), as are the clamped end's six values.
        """
        header = textwrap.dedent(f"""\
            # FORMAT TEMPLATE — all numerical values are placeholders.
            # ---------------------------------------------------------------
            # Dynamic Cantilever Beam -- Reissner LINE3 Elements
            #
            # Geometry: length <length> in <number_of_elements> elements (the mesh rule below), circular cross-section of radius r (it sets CROSSAREA and MOMIN*)
            # Clamped at x = 0 (DNODE 1 = node 1)
            # Tip moment M_x at x = <length> (DNODE 2 = node 2*<number_of_elements> + 1)
            # GenAlphaLieGroup time integration (finite rotations)
            # ---------------------------------------------------------------
            TITLE:
              - "Dynamic cantilever beam -- Reissner BEAM3R LINE3 + Hermite"
            PROBLEM SIZE:
              DIM: 3
            PROBLEM TYPE:
              PROBLEMTYPE: "Structure"
            IO:
              VERBOSITY: "Standard"
            IO/RUNTIME VTK OUTPUT:
              INTERVAL_STEPS: <output_interval_steps>
            IO/RUNTIME VTK OUTPUT/BEAMS:
              OUTPUT_BEAMS: true
              DISPLACEMENT: true
              TRIAD_VISUALIZATIONPOINT: true
              STRAINS_GAUSSPOINT: true
              INTERNAL_ENERGY_ELEMENT: true
              KINETIC_ENERGY_ELEMENT: true

            # -- Structural dynamics (Lie group generalized-alpha) ---------
            # The beam starts at its reference geometry (the node coordinates and TRIADS, values) at rest: a
            # Reissner beam's rotations have no initial-field form and a Velocity initial field would act on
            # the rotation dofs of HERMITE_CENTERLINE's internal nodes.
            STRUCTURAL DYNAMIC:
              DYNAMICTYPE: "GenAlphaLieGroup"
              TIMESTEP: <timestep>
              NUMSTEP: <number_of_steps>
              MAXTIME: <end_time>
              TOLDISP: <displacement_tolerance>
              TOLRES: <residual_tolerance>
              MAXITER: <max_iterations>
              MASSLIN: "rotations"
              RESTARTEVERY: <restart_interval>
              LINEAR_SOLVER: 1
            STRUCTURAL DYNAMIC/GENALPHA:
              RHO_INF: <spectral_radius_rho_inf>
            STRUCT NOX/Printing:
              Inner Iteration: false
              Outer Iteration StatusTest: false

            # -- Solver ----------------------------------------------------
            SOLVER 1:
              SOLVER: "UMFPACK"
              NAME: "Structure_Solver"

            # -- Material (cross-section properties) -----------------------
            MATERIALS:
              - MAT: 1
                MAT_BeamReissnerElastHyper:
                  YOUNG: <Young_modulus>
                  SHEARMOD: <shear_modulus>
                  DENS: <density>
                  CROSSAREA: <cross_section_area>
                  SHEARCORR: <shear_correction_factor>
                  MOMINPOL: <polar_moment_of_inertia>
                  MOMIN2: <second_moment_of_area_Iyy>
                  MOMIN3: <second_moment_of_area_Izz>

            # -- Boundary conditions ---------------------------------------
            # DNODE 1 = clamped end (node 1): the 6 standard DOFs held at the clamped values
            #   (the 3 Hermite tangent DOFs carry ONOFF 0)
            DESIGN POINT DIRICH CONDITIONS:
              - E: 1
                NUMDOF: 9
                ONOFF: [1, 1, 1, 1, 1, 1, 0, 0, 0]
                VAL: [<clamped_displacement_x>, <clamped_displacement_y>, <clamped_displacement_z>, <clamped_rotation_x>, <clamped_rotation_y>, <clamped_rotation_z>, 0, 0, 0]
                FUNCT: [0, 0, 0, 0, 0, 0, 0, 0, 0]

            # DNODE 2 = tip (node 2*<number_of_elements> + 1): twist moment M_x
            DESIGN POINT NEUMANN CONDITIONS:
              - E: 2
                NUMDOF: 9
                ONOFF: [0, 0, 0, 1, 0, 0, 0, 0, 0]
                VAL: [0, 0, 0, <tip_moment_x>, 0, 0, 0, 0, 0]
                FUNCT: [0, 0, 0, 1, 0, 0, 0, 0, 0]

            # Smooth ramp: increases from 0 to peak over ramp-up, then zero
            FUNCT1:
              - COMPONENT: 0
                SYMBOLIC_FUNCTION_OF_SPACE_TIME: "<load_function_expression>"
              - VARIABLE: 0
                NAME: "a"
                TYPE: "linearinterpolation"
                NUMPOINTS: <number_of_interpolation_points>
                TIMES: [<interpolation_times>]
                VALUES: [<interpolation_values>]

            # -- Topology (design nodes/lines -> mesh nodes) ---------------
            DNODE-NODE TOPOLOGY:
              - "NODE 1 DNODE 1"
              - "NODE (2*<number_of_elements> + 1) DNODE 2"
            DLINE-NODE TOPOLOGY:
        """)

        footer = textwrap.dedent("""\
              # one line per node, "NODE i DLINE 1", i = 1 .. 2*<number_of_elements> + 1
              <dline_node_topology>
            # -- Inline mesh -----------------------------------------------
            NODE COORDS:
              # one line per node, "NODE i COORD x 0.0 0.0": x = (i - 1)*<length>/(2*<number_of_elements>), i = 1 .. 2*<number_of_elements> + 1
              <node_coordinates>
            STRUCTURE ELEMENTS:
              # one line per element, "e BEAM3R LINE3 2e-1 2e+1 2e MAT 1 TRIADS 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 HERMITE_CENTERLINE true" (end node, end node, midpoint), e = 1 .. <number_of_elements>
              <structure_elements>
        """)

        return header + footer

    # ── Validation ────────────────────────────────────────────────────

