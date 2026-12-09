"""FEBio fluid generators and knowledge.

FEBio Module type: 'fluid'. Incompressible Newtonian fluid solved via
FEBio's pressure-velocity fluid solver. The hallmark module for
cardiovascular CFD, blood-flow benchmarks, and the fluid half of FSI
problems before coupling with 'fluid-FSI'.
"""


from ..._placeholders import MARKUP, derived, is_placeholder, markup_value as _v, setting


def _fluid_3d_channel(params: dict) -> str:
    """Pressure-driven channel flow in a 1x1x1 cube.

    Inlet face (x=0) has prescribed effective pressure; outlet face
    (x=1) has zero effective pressure; lateral walls are no-slip.
    """
    rho = _v(params, "density")
    mu = _v(params, "viscosity")
    p_in = _v(params, "p_inlet")
    p_out = _v(params, "p_outlet")
    bulk_modulus = _v(params, "bulk_modulus")
    time_steps, step_size = _v(params, "time_steps"), _v(params, "step_size")
    pressure_curve = _v(params, "pressure_curve")      # the <pt>t,value</pt> points of the inlet pressure
    lx, ly, lz = _v(params, "lx"), _v(params, "ly"), _v(params, "lz")   # the box [0,lx] x [0,ly] x [0,lz]
    w_wall_y, w_wall_z = _v(params, "w_wall_y"), _v(params, "w_wall_z")   # the walls' fluid velocity (FEBio dofs wy, wz)
    w_init_x, w_init_y, w_init_z = _v(params, "w_init_x"), _v(params, "w_init_y"), _v(params, "w_init_z")   # the initial fluid velocity
    ef_init = _v(params, "ef_init")                     # the initial fluid dilatation
    return f'''\
<?xml version="1.0" encoding="ISO-8859-1"?>
<febio_spec version="4.0">
  <Module type="fluid"/>
  <Control>
    <analysis>DYNAMIC</analysis>
    <time_steps>{time_steps}</time_steps>
    <step_size>{step_size}</step_size>
    <solver type="fluid">
      <symmetric_stiffness>non-symmetric</symmetric_stiffness>
      <linear_solver type="bicgstab"/>
    </solver>
  </Control>
  <Material>
    <material id="1" name="Material1" type="fluid">
      <density>{rho}</density>
      <k>{bulk_modulus}</k>
      <viscous type="Newtonian fluid">
        <mu>{mu}</mu>
      </viscous>
    </material>
  </Material>
  <Mesh>
    <Nodes name="Object1">
      <node id="1">0,0,0</node>
      <node id="2">{lx},0,0</node>
      <node id="3">{lx},{ly},0</node>
      <node id="4">0,{ly},0</node>
      <node id="5">0,0,{lz}</node>
      <node id="6">{lx},0,{lz}</node>
      <node id="7">{lx},{ly},{lz}</node>
      <node id="8">0,{ly},{lz}</node>
    </Nodes>
    <Elements type="hex8" mat="Material1" name="Part1">
      <elem id="1">1,2,3,4,5,6,7,8</elem>
    </Elements>
    <NodeSet name="inlet">1,4,5,8</NodeSet>
    <NodeSet name="outlet">2,3,6,7</NodeSet>
    <NodeSet name="walls">1,2,3,4,5,6,7,8</NodeSet>
    <NodeSet name="all_nodes">1,2,3,4,5,6,7,8</NodeSet>
  </Mesh>
  <MeshDomains>
    <SolidDomain name="Part1" mat="Material1"/>
  </MeshDomains>
  <Initial>
    <ic name="w0" type="initial fluid velocity" node_set="all_nodes">
      <value>{w_init_x},{w_init_y},{w_init_z}</value>
    </ic>
    <ic name="ef_init" type="initial fluid dilatation" node_set="all_nodes">
      <value>{ef_init}</value>
    </ic>
  </Initial>
  <Boundary>
    <bc name="noslip_wy" type="prescribed fluid velocity" node_set="walls">
      <dof>wy</dof>
      <value>{w_wall_y}</value>
    </bc>
    <bc name="noslip_wz" type="prescribed fluid velocity" node_set="walls">
      <dof>wz</dof>
      <value>{w_wall_z}</value>
    </bc>
    <bc name="p_in" type="prescribed fluid dilatation" node_set="inlet">
      <value lc="1">{p_in}</value>
    </bc>
    <bc name="p_out" type="prescribed fluid dilatation" node_set="outlet">
      <value lc="1">{p_out}</value>
    </bc>
  </Boundary>
  <LoadData>
    <load_controller id="1" type="loadcurve">
      <interpolate>LINEAR</interpolate><extend>CONSTANT</extend>
      <points>{pressure_curve}</points>
    </load_controller>
  </LoadData>
  <Output>
    <plotfile type="febio">
      <var type="fluid velocity"/>
      <var type="effective fluid pressure"/>
    </plotfile>
    <logfile>
      <node_data data="nfvx;nfvy;nfvz" delim="," file="fluid_vel.csv"/>
      <element_data data="fJ;fd;fp" delim="," file="fluid_elem.csv"/>
    </logfile>
  </Output>
</febio_spec>
'''


KNOWLEDGE = {
    "fluid": {
        "description": (
            "Incompressible / quasi-incompressible Newtonian fluid via "
            "FEBio's fluid solver (Module type='fluid'). Velocity + "
            "dilatation primary variables; pressure is derived. Suited "
            "to cardiovascular CFD benchmarks and the fluid half of "
            "FSI workflows."
        ),
        "input_format": "FEBio XML v4.0",
        "solver": "Non-symmetric Newton-Raphson (fluid solver)",
        "materials": {
            "fluid": {
                "density": "Mass density rho",
                "k": "Bulk modulus (penalises near-incompressibility)",
                "viscous": "Nested viscous law: 'Newtonian fluid' (mu), "
                           "'Carreau' (mu_0, mu_inf, lambda, n), "
                           "'Carreau-Yasuda', or 'power-law'.",
            },
        },
        "pitfalls": [
            (
                "[Syntax] A `fluid` material needs <Module type=\"fluid\"/>, and the first thing that fails if you leave the module as solid is the SOLVER, not the material — so the message points somewhere you did not edit. "
                "WRONG: <Module type=\"solid\"/> with <solver type=\"fluid\"> and a `fluid` material. "
                "RIGHT: <Module type=\"fluid\"/> with <solver type=\"fluid\"><symmetric_stiffness>non-symmetric</symmetric_stiffness><linear_solver type=\"bicgstab\"/></solver>. "
                "Signal: tag \"solver\" (line N) : `invalid value for attribute \"type\"` and `Reading file ...FAILED!`. The solver factory is module-scoped, so an out-of-module solver name is rejected before the <Material> section is ever read. Do not go looking for a material problem. (Executed on FEBio 4.12.0.86045466d.)"
            ),
            (
                "[Syntax] Fluid velocity DOFs are wx/wy/wz, and a solid-style name is a hard parse error indistinguishable from a made-up one. "
                "WRONG: <bc type=\"zero fluid velocity\" node_set=\"walls\"><y_dof>1</y_dof></bc>. "
                "RIGHT: <bc name=\"noslip\" type=\"zero fluid velocity\" node_set=\"walls\"><wy_dof>1</wy_dof><wz_dof>1</wz_dof></bc>. "
                "Signal: tag \"y_dof\" (line N) : `unrecognized tag` and `Reading file ...FAILED!`. Executed against a deliberately invented name too: the message is byte-identical, so it tells you the tag is unknown and nothing more — it will not hint that you wanted the w prefix. (Executed on FEBio 4.12.0.86045466d.)"
            ),
            (
                "[Numerical] The `fluid` material's <k> is a bulk modulus, and whether it controls anything depends on how you drive the problem. In a deck whose inlet and outlet PRESCRIBE the fluid dilatation, k does not set the volume ratio at all — the boundary condition does. "
                "WRONG: tuning <k> to control compressibility in a dilatation-driven deck, or reading an unchanged volume ratio as evidence that k is ignored. "
                "RIGHT: to make k matter, drive the flow with a velocity or a traction and leave the dilatation free; to control the volume ratio in a dilatation-driven deck, change the prescribed value. "
                "Signal: none — measure it. The fluid log variables are NOT the solid ones: use <element_data data=\"fJ;fd;fp\"/> for volume ratio, dilatation and pressure, and <node_data data=\"nfvx;nfvy;nfvz\"/> for nodal velocity. The rejection is per RECORD TYPE, not per name: <element_data data=\"ef\"/> gives `\"ef\" is not a valid field variable name (line N)` as part of a READ FAILURE — the run prints `Reading file ...FAILED!` and stops there. Re-executed, that rejection does not arrive after a successful read. By contrast <node_data data=\"ef\"/> is ACCEPTED and runs to `N O R M A L   T E R M I N A T I O N` — `ef` is the nodal dilatation DOF, and it is exactly what the shipped fluid_fsi and biphasic_fsi templates log. Check which record type you are writing into before concluding a name is invalid. (Both directions executed.) Executed as a k sweep over six decades on the shipped channel deck: fJ came back identical at every value, because the inlet and outlet prescribe it. "
                "STILL UNVERIFIED: the size of the spurious dilatation k admits when the dilatation is genuinely free. Closing it needs a velocity- or traction-driven channel, which is a different deck from the one shipped here. Retained rather than softened. (Executed on FEBio 4.12.0.86045466d.)"
            ),
            (
                "[Numerical] CFL-like restriction on dt for "
                "convection-dominated flow: dt < h / max|v|. The "
                "fluid solver is implicit but accuracy still depends "
                "on dt; very large steps smooth out transient "
                "features. Signal: a vortex-shedding benchmark "
                "(cylinder in cross-flow) shows no shedding when dt "
                "is larger than ~0.1 * shedding_period. (Audited.)"
            ),
        ],
    },
}


GENERATORS = {
    "fluid_3d_channel": _fluid_3d_channel,
}
