"""Kratos linear elasticity generators and knowledge."""


from ._structural_real import real_structural_script
from ..._placeholders import value as _v


def _elasticity_2d_kratos(params: dict) -> str:
    """FORMAT TEMPLATE - every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific problem.

    Linear elasticity on a rectangle, clamped left edge, traction on the right,
    solved BY KRATOS (StructuralMechanicsApplication,
    SmallDisplacementElement2D4N + LinearElasticPlaneStrain/Stress2DLaw).

    The previous body emitted a numpy/scipy assembly whose own first line read
    "Linear elasticity: rectangular domain, fixed left - Kratos (manual
    assembly)" and which never imported KratosMultiphysics. A result from
    it cannot be attributed to Kratos, which fails any task that names the
    code -- and every coupled task does. See _structural_real for the API
    facts, each of which was a corrected first guess.

    Verified by execution on a slender cantilever at about 10:1: bilinear
    quads come in a couple of per cent UNDER the Euler-Bernoulli slender
    estimate P L^3/(3 E I), and further still under Timoshenko.

    THAT DEFICIT IS THE ELEMENT BEING TOO STIFF -- shear locking -- AND IT
    IS NOT SHEAR FLEXIBILITY. An earlier version of this entry said it was,
    which is backwards: shear flexibility ADDS deflection. Timoshenko is
    Euler-Bernoulli PLUS a shear term, so a result below Euler-Bernoulli is
    even further below Timoshenko, and nothing that adds compliance can
    explain it. Measured on the verified case: Euler-Bernoulli 4.0000e-02,
    Timoshenko 4.0312e-02 (shear adds 3.1e-04), quad4 result 3.9010e-02 --
    2.5% under the first and 3.2% under the second.

    The practical consequence is the opposite of the old advice: a few per
    cent under is the ordinary locking of a bilinear quad at this aspect
    ratio and is tolerable, but it is an ERROR SOURCE and it gets worse as
    the element gets thinner, not better. Refining in-plane barely helps;
    the cure is a quadratic element. structural_dynamics.py carries the
    measured recovery curve and reaches the same conclusion, which this
    entry used to contradict.

    Derive the slender estimate for your own L, E, I and P and compare, and
    compute Timoshenko too if the beam is not slender -- the gap between the
    two tells you whether shear matters at all for your geometry.
    """
    nx = _v(params, "nx")
    return real_structural_script(
        title="Linear elasticity: rectangle, clamped left, traction right",
        nx=nx, ny=_v(params, "ny"),
        lx=_v(params, "lx"), ly=_v(params, "ly"),
        young=_v(params, "E"), nu=_v(params, "nu"),
        rho=_v(params, "rho"),
        traction=_v(params, "traction"),                  # [tx, ty] per unit length on the right edge
        thickness=_v(params, "thickness"),
        u_left=(_v(params, "u_left_x"), _v(params, "u_left_y")),   # the support: the left edge's displacement
        plane=params.get("plane", "strain"))


def _elasticity_nonlinear_kratos(params: dict) -> str:
    """NOT A RUNNABLE INPUT on this install - the route is not established.

    This variant used to emit a hand-written Total-Lagrangian solver
    (numpy/scipy, no `import KratosMultiphysics`). Replacing it with the real
    Kratos route was attempted and DOES NOT CONVERGE here, so no template is
    served rather than one that returns a confidently wrong number.

    What was measured, 2026-09-02, Kratos 10.3.0:
      * TotalLagrangianElement2D3N + CLA.KirchhoffSaintVenantPlaneStrain2DLaw
        builds and runs. The St-Venant-Kirchhoff and HyperElastic laws are in
        ConstitutiveLawsApplication, NOT StructuralMechanicsApplication, which
        carries only the linear ones.
      * driven by ResidualBasedNewtonRaphsonStrategy over 5 load steps with
        DisplacementCriteria(1e-9, 1e-12) and 30 max iterations, it hits MAX
        ITERATIONS on ALL FIVE steps - 150 criterion evaluations - and the
        displacement ratio plateaus near 1.11e-02, falling about 1% per
        iteration and never approaching the tolerance. A ratio that creeps
        instead of dropping is a wrong tangent, not a tolerance set too tight.
      * so the returned iterate is not a solution, and it is visibly wrong: at
        E = 1e5, nu = 0.3, L = 10, h = 1, traction 1 - a load small enough
        that the finite-strain and small-strain answers must agree to a few
        percent - it reports tip uy = -2.2917e+00 against the verified linear
        answer 3.3040e-02 on the same mesh and load, a factor of 69.

    Use the LINEAR route, which is verified: `linear_elasticity/2d` emits
    SmallDisplacementElement2D4N with LinearElasticPlaneStrain2DLaw and
    reproduces a slender cantilever tip deflection to within a few per cent
    of the Euler-Bernoulli estimate. For genuinely large deformation on this install,
    4C's SOLID/WALL elements with KINEM nonlinear are the established path.
    """
    return (
        "# =====================================================\n"
        "# Kratos reference entry: linear_elasticity / 2d_nonlinear\n"
        "# NOT a runnable input - the route is not established here.\n"
        "# =====================================================\n"
        "# Attempted and measured on Kratos 10.3.0:\n"
        "#   TotalLagrangianElement2D3N with\n"
        "#   ConstitutiveLawsApplication.KirchhoffSaintVenantPlaneStrain2DLaw\n"
        "#   under ResidualBasedNewtonRaphsonStrategy hits MAX ITERATIONS on\n"
        "#   every load step (150 criterion evaluations over 5 steps) with the\n"
        "#   displacement ratio stuck near 1.11e-02, and returns tip\n"
        "#   uy = -2.2917e+00 where the verified LINEAR answer on the same mesh\n"
        "#   and load is 3.3040e-02 - a factor of 69 at a load small enough\n"
        "#   that the two must agree.\n"
        "#\n"
        "# A template that returns an unconverged iterate is worse than no\n"
        "# template: it looks like an answer. Two routes that ARE verified:\n"
        "#   prepare_simulation('kratos', 'linear_elasticity')  -> small\n"
        "#     displacement, SmallDisplacementElement2D4N, cantilever tip\n"
        "#     within a few per cent of the Euler-Bernoulli estimate\n"
        "#   prepare_simulation('fourc', 'structure')           -> SOLID/WALL\n"
        "#     with KINEM nonlinear for genuine large deformation\n"
        "# =====================================================\n")


KNOWLEDGE = {
    "linear_elasticity": {
        "description": "Structural mechanics via StructuralMechanicsApplication (SMA)",
        "application": "StructuralMechanicsApplication (pip install KratosStructuralMechanicsApplication)",
        "elements": {
            "2D": ["SmallDisplacementElement2D3N/4N/6N/8N/9N (linear, small strain)",
                   "TotalLagrangianElement2D3N/4N (nonlinear, large deformation)",
                   "UpdatedLagrangianElement2D3N/4N"],
            "3D": ["SmallDisplacementElement3D4N/8N/10N/20N/27N",
                   "TotalLagrangianElement3D4N/8N"],
            "shells": ["ShellThinElement3D3N (MITC, Kirchhoff-Love)",
                      "ShellThickElement3D4N (Reissner-Mindlin)"],
            "beams": ["CrBeamElement3D2N (co-rotational)", "CrLinearBeamElement3D2N"],
            "trusses": ["TrussElement3D2N", "TrussLinearElement3D2N"],
            "cables": ["CableElement3D2N"],
            "springs": ["SpringDamperElement3D2N", "NodalConcentratedElement2D1N/3D1N"],
        },
        # Every name below was checked against the INSTALLED Kratos with
        # KratosGlobals.HasConstitutiveLaw (10.4.0, /usr/bin/python3, 2026-08-03)
        # and RE-checked 2026-08-03 (re-audit) with ONLY StructuralMechanicsApplication +
        # ConstitutiveLawsApplication imported. That distinction matters: the
        # registry is filled per IMPORTED APPLICATION, so a name checked in a
        # process that also imported MPMApplication/DamApplication can be
        # "registered" and still be unusable in a structural job. Confirm with
        # KM.ReadMaterialsUtility, not just HasConstitutiveLaw.
        "constitutive_laws": {
            "linear": ["LinearElastic3DLaw", "LinearElasticPlaneStrain2DLaw",
                       "LinearElasticPlaneStress2DLaw", "LinearElasticAxisym2DLaw",
                       "TrussConstitutiveLaw", "BeamConstitutiveLaw"],
            "hyperelastic": ["KirchhoffSaintVenant3DLaw (Saint Venant-Kirchhoff; also "
                             "KirchhoffSaintVenantPlaneStrain2DLaw / ...PlaneStress2DLaw)",
                             "HyperElasticSimoTaylorNeoHookean3DLaw / "
                             "HyperElasticSimoTaylorNeoHookeanPlaneStrain2DLaw "
                             "(the Neo-Hookean family that IS available to a "
                             "StructuralMechanics job)",
                             "NOT HyperElasticNeoHookean3DLaw / "
                             "HyperElasticNeoHookeanPlaneStrain2DLaw / "
                             "HyperElasticNeoHookeanAxisym2DLaw — those are "
                             "MPMApplication laws. With only StructuralMechanics + "
                             "ConstitutiveLaws imported, HasConstitutiveLaw is False "
                             "and Materials.json dies with 'Error: Kratos components "
                             "missing \"HyperElasticNeoHookean3DLaw\"'. They appear "
                             "only after 'import KratosMultiphysics.MPMApplication'.",
                             "HyperElastic3DLaw (registered, but a DIFFERENT C++ class from "
                             "KirchhoffSaintVenant3DLaw — do not treat it as the SVK law)"],
            "plasticity": ("SmallStrainIsotropicPlasticity3D<YieldSurface><PlasticPotential> — "
                           "5 yield surfaces x 5 plastic potentials, but only 23 of the 25 "
                           "pairings are registered in 10.4.0 (MohrCoulombModifiedMohrCoulomb "
                           "and ModifiedMohrCoulombMohrCoulomb are absent). See KNOWLEDGE["
                           "'plasticity'] for the hardening-curve enum."),
            "damage": ["SmallStrainIsotropicDamageFactory (JSON factory)",
                       "SmallStrainIsotropicDamage3D<YieldSurface> (e.g. ...3DVonMises)",
                       "SmallStrainDplusDminusDamage<TensionYS><CompressionYS><2D|3D> "
                       "(tension/compression split)"],
            "viscoelastic": ["ViscousGeneralizedMaxwell3D (relaxation)",
                             "ViscousGeneralizedKelvin3D (creep)"],
        },
        "solver_types": ["static (Newton-Raphson)", "dynamic (Newmark, Bossak, GenAlpha)",
                        "explicit (central differences)", "formfinding"],
        "pitfalls": [
            "[Syntax] Element names in the .mdpa MUST include the node-count suffix: SmallDisplacementElement2D3N, not SmallDisplacement2D. Kratos resolves element types via a registry keyed by the full name. Signal: ModelPart.CreateNewElement('SmallDisplacement2D', ...) raises RuntimeError 'is not registered!' — the whole line being Error: The Element \"SmallDisplacement2D\" is not registered!, then 'Maybe you need to import the application where it is defined?' and 'The following Elements are registered:' with the list — while the same call with SmallDisplacementElement2D3N succeeds. All three strings are literals in kratos/includes/kratos_components.h:230; only the component name between them is interpolated. 'Trying to construct an element with a wrong name' does not exist: no such text exists anywhere in the Kratos source or in any installed library, and it is not what the call prints. (Re-measured by execution on Kratos 10.4.3, with and without StructuralMechanicsApplication imported — the wording is the same either way.)",
            "[Integration] Materials are defined in StructuralMaterials.json, referenced from the .mdpa by Properties ID. Defining material parameters inline in the .mdpa via 'Begin Properties N' works for simple cases but breaks for laws that need Tables (temperature-dependent E, hardening curves). Signal: Element.Initialize raises RuntimeError 'A constitutive law needs to be specified for the element with ID N' from applications/StructuralMechanicsApplication/custom_elements/solid_elements/base_solid_element.cpp when the Property has YOUNG_MODULUS / POISSON_RATIO set but no CONSTITUTIVE_LAW. (Verified empirically: the message references the element ID, not the Property \u2014 there is no 'No constitutive law assigned to Property X' \u2014 and originates in base_solid_element.cpp:249, not in AnalysisStage.Initialize.)",
            "[Syntax] SubModelPart names must match EXACTLY between .mdpa and ProjectParameters.json \u2014 Kratos is case-sensitive and does not strip whitespace. Signal: RuntimeError 'Error: There is no sub model part with name \"NAME\" in model part \"PARENT\"' from ModelPart::ErrorNonExistingSubModelPart in model_part.cpp, listed alongside the available SubModelPart names. (Verified empirically: the error text is lowercase 'sub model part' with spaces, not the CamelCase 'SubModelPart ... does not exist'.)",
            "[Numerical] For nonlinear analyses: increase the max_iteration argument passed to ResidualBasedNewtonRaphsonStrategy (it is a positional constructor argument on the Strategy, NOT a field on the ResidualCriteria). The Python solver wrappers typically pull it from the JSON solver_settings.max_iteration field; default 10 may not suffice for material nonlinearity or large deformation. Signal: max_iteration is a POSITIONAL argument of the ResidualBasedNewtonRaphsonStrategy constructor: omitting it raises a pybind11 TypeError whose only literal is 'arguments. The following argument types are supported:'; the head comes from the bound signature, so the line reads __init__(): incompatible constructor arguments. followed by the overload list. It cannot be defaulted away. It is not an attribute of ResidualCriteria, so setting it there has no effect at all.",
            "[API] DISPLACEMENT variable is the structural DOF; ROTATION is required additionally for beams and shells. Without ROTATION added to the ModelPart variables list, the beam element can be created and Initialize succeeds, but the failure surfaces when the solver/strategy tries to compute rotational DOFs (Solve / Check). Signal: the predictable Kratos pattern for missing-variable errors fires at the first GetSolutionStepValue(ROTATION_*) inside the strategy: RuntimeError 'This container only can store the variables specified in its variables list. The variables list doesn't have this variable: ROTATION_X/Y/Z' from variables_list_data_value_container. (Verified empirically: Initialize alone does NOT raise and the error does not fire at beam-element InitializeSolutionStep; when it fires later the wording is the container's above, not 'not found in variables list'.)",
            "[Numerical] SHEAR LOCKING: linear hex8 (3D8N) and quad4 (2D4N) elements lock in bending-dominated problems, producing overly stiff results and wrong frequencies. Use quadratic elements (3D20N, 3D27N, 2D8N, 2D9N) for any problem with significant bending. Signal: tip deflection on a cantilever beam meshed with 3D8N is 20-40% smaller than analytic; switching to 3D20N recovers it within 1-2%.",
            "[API] A POINT_LOAD ON NODES ENTERS THE RIGHT-HAND SIDE ONLY THROUGH A PointLoadCondition ON EACH LOADED NODE: mp.CreateNewCondition('PointLoadCondition2D1N', id, [node_id], prop) in 2-D, PointLoadCondition3D1N in 3-D; the nodal value alone is not assembled. Set the value on the nodes with node.SetSolutionStepValue(SMA.POINT_LOAD, ...) or with AssignVectorVariableProcess (assign_vector_variable_process, constrained: [false, false, false]), or on the conditions with assign_vector_by_direction_to_condition_process. There is no AssignVectorByDirectionProcess class on StructuralMechanicsApplication, and the core module KratosMultiphysics.assign_vector_by_direction_process fails on a load variable because it fixes/frees the DOF. A body force is not a point load: it is the nodal VOLUME_ACCELERATION with DENSITY on the Properties, which the element integrates. Signal: (a) SMA.AssignVectorByDirectionProcess -> AttributeError (hasattr is False). (b) KratosMultiphysics.assign_vector_by_direction_process.Factory(...) with variable_name POINT_LOAD -> RuntimeError 'Error: Trying to fix/free dof of variable POINT_LOAD_X but this dof does not exist in node #5!' (the first node of its model part). (c) A POINT_LOAD on nodes that no condition holds, the only load of the run: it exits 0 after '[WARNING] ResidualBasedBlockBuilderAndSolver: ATTENTION! setting the RHS to zero!', with u = 0 and zero reactions. (Measured on this install's Kratos 10.3.0: assign_vector_variable_process set POINT_LOAD = [0, -100, 0] on the loaded nodes and, with no condition, u = 0; with one PointLoadCondition2D1N per loaded node the held edge's reactions summed to the applied load, and assign_vector_by_direction_to_condition_process on those conditions gave the same field; in 3-D one PointLoadCondition3D1N per node made the nodal values the right-hand side.)",
            "[Syntax] problem_data section MUST include the 'echo_level' field. Kratos accesses it during stage initialisation without a default. Signal: Parameters::GetValue raises RuntimeError 'Error: Getting a value that does not exist. entry string : echo_level' from kratos/sources/kratos_parameters.cpp when problem_data omits the field. (Verified empirically: Kratos raises RuntimeError, not Python KeyError, and the message originates in C++ GetValue, not RunSolutionLoop.)",
            "[API] ConstitutiveLaw assignment requires an INSTANCE, not the class \u2014 properties.SetValue(CONSTITUTIVE_LAW, LinearElastic3DLaw) fails because the class object is passed instead of LinearElastic3DLaw(). Signal: TypeError with text 'incompatible function arguments' from the SetValue binding; the .pyi shows the second arg type is the law instance.",
            "[API] Variables (DISPLACEMENT, REACTION, VELOCITY, POINT_LOAD, etc.) must be added to the ModelPart's nodal-variables list via ModelPart.AddNodalSolutionStepVariable BEFORE any Node, Element, or Condition is created. Adding the variable after CreateNewNode raises a runtime error and the existing nodes do not get the DOF. Signal: Two distinct failure modes (both verified empirically): (a) If the variable is added AFTER any Node is created, ModelPart.AddNodalSolutionStepVariable raises RuntimeError 'Attempting to add the variable \"X\" to the model part with name \"Y\" which is not empty' from kratos/includes/model_part.h:521 \u2014 Kratos refuses to extend the variables list once nodes exist. (b) If the variable was NEVER added, the first GetSolutionStepValue / SetSolutionStepValue on the Node raises RuntimeError 'This container only can store the variables specified in its variables list. The variables list doesn't have this variable: X' from variables_list_data_value_container. (A variable added once nodes exist fails in mode (a), at the add call; mode (b) is a variable that was never added.)",
        ],
    },
}

GENERATORS = {
    "linear_elasticity_2d": _elasticity_2d_kratos,
    "linear_elasticity_2d_nonlinear": _elasticity_nonlinear_kratos,
}
