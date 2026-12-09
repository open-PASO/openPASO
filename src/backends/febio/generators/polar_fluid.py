"""FEBio polar-fluid generators and knowledge.

FEBio Module type: 'polar fluid'. A micropolar (Cosserat) fluid model
that augments the standard Navier-Stokes velocity field with an
independent micro-rotation field. Captures size-dependent rheology in
suspensions of rigid particles (red blood cells, polymer fluids,
granular slurries) and turbulent-boundary-layer near-wall behaviour
where classical NS over-predicts shear.
"""


from ..._placeholders import MARKUP, derived, is_placeholder, markup_value as _v, setting


def _polar_fluid_3d_channel(params: dict) -> str:
    """Pressure-driven channel flow with micropolar effects. Same
    geometry as the basic fluid template but with an additional
    micro-rotation field that's zero at the no-slip walls (matches
    the convention for a viscous polar fluid in a smooth channel).
    """
    rho = _v(params, "density")
    mu = _v(params, "viscosity")
    eta = _v(params, "micropolar_viscosity")
    p_in = _v(params, "p_inlet")
    p_out = _v(params, "p_outlet")
    bulk_modulus = _v(params, "bulk_modulus")
    polar_alpha = _v(params, "polar_alpha")
    time_steps, step_size = _v(params, "time_steps"), _v(params, "step_size")
    pressure_curve = _v(params, "pressure_curve")      # the <pt>t,value</pt> points of the inlet pressure
    lx, ly, lz = _v(params, "lx"), _v(params, "ly"), _v(params, "lz")   # the box [0,lx] x [0,ly] x [0,lz]
    w_wall_y, w_wall_z = _v(params, "w_wall_y"), _v(params, "w_wall_z")   # the walls' fluid velocity (FEBio dofs wy, wz)
    g_wall_x, g_wall_y, g_wall_z = _v(params, "g_wall_x"), _v(params, "g_wall_y"), _v(params, "g_wall_z")   # the walls' fluid angular velocity (FEBio dofs gx, gy, gz)
    w_init_x, w_init_y, w_init_z = _v(params, "w_init_x"), _v(params, "w_init_y"), _v(params, "w_init_z")   # the initial fluid velocity
    ef_init = _v(params, "ef_init")                     # the initial fluid dilatation
    g_init_x, g_init_y, g_init_z = _v(params, "g_init_x"), _v(params, "g_init_y"), _v(params, "g_init_z")   # the initial fluid angular velocity
    return f'''\
<?xml version="1.0" encoding="ISO-8859-1"?>
<febio_spec version="4.0">
  <Module type="polar fluid"/>
  <Control>
    <analysis>DYNAMIC</analysis>
    <time_steps>{time_steps}</time_steps>
    <step_size>{step_size}</step_size>
    <solver type="polar fluid">
      <symmetric_stiffness>non-symmetric</symmetric_stiffness>
      <linear_solver type="bicgstab"/>
    </solver>
  </Control>
  <Material>
    <material id="1" name="Material1" type="polar fluid">
      <density>{rho}</density>
      <k>{bulk_modulus}</k>
      <viscous type="Newtonian fluid">
        <mu>{mu}</mu>
      </viscous>
      <polar type="polar linear">
        <tau>{eta}</tau>
        <alpha>{polar_alpha}</alpha>
        <beta>{eta}</beta>
        <gamma>{eta}</gamma>
      </polar>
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
    <ic name="g0" type="initial fluid angular velocity" node_set="all_nodes">
      <value>{g_init_x},{g_init_y},{g_init_z}</value>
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
    <bc name="no_microrot_gx" type="prescribed fluid angular velocity" node_set="walls">
      <dof>gx</dof>
      <value>{g_wall_x}</value>
    </bc>
    <bc name="no_microrot_gy" type="prescribed fluid angular velocity" node_set="walls">
      <dof>gy</dof>
      <value>{g_wall_y}</value>
    </bc>
    <bc name="no_microrot_gz" type="prescribed fluid angular velocity" node_set="walls">
      <dof>gz</dof>
      <value>{g_wall_z}</value>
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
    <!-- text node data beside the binary plot file: the .xplt needs FEBio's own reader,
         while a CSV can be opened, plotted and checked by anything. -->
    <logfile>
      <node_data data="nfvx;nfvy;nfvz" delim="," file="node_fluid_vel.csv"/>
    </logfile>
    <plotfile type="febio">
      <var type="fluid velocity"/>
      <var type="fluid pressure"/>
      <var type="polar fluid angular velocity"/>
    </plotfile>
  </Output>
</febio_spec>
'''


KNOWLEDGE = {
    "polar_fluid": {
        "description": (
            "Micropolar (Cosserat) fluid via FEBio's 'polar fluid' "
            "module. Adds an independent micro-rotation field on "
            "top of standard fluid velocity. Used for suspensions "
            "of rigid microparticles (red blood cells in plasma, "
            "polymer fluids, granular slurries), and for near-wall "
            "turbulence corrections where classical Navier-Stokes "
            "over-predicts wall shear."
        ),
        "input_format": "FEBio XML v4.0",
        "solver": "Non-symmetric solver with extended (velocity + rotation) DOFs",
        "materials": {
            "polar fluid": {
                "density": "Mass density rho",
                "k": "Bulk modulus",
                "viscous": "Nested viscous law (Newtonian / Carreau)",
                "polar": "PROPERTY, not a parameter. The only "
                         "registered type on this build is "
                         "`polar linear`, carrying <tau>, <alpha>, "
                         "<beta> and <gamma>. There is NO <micro_viscosity> parameter: emitting one gives tag micro_viscosity "
                         "(line N) : `unrecognized tag` with "
                         "`Reading file ...FAILED!` and exit 1 "
                         "(executed). See the [Input] "
                         "pitfall for a runnable material block.",
            },
        },
        "pitfalls": [
            (
                "[Input] Module type 'polar fluid' adds a micro-"
                "rotation DOF triplet (gx_dof / gy_dof / gz_dof) "
                "that needs its own BC at walls. The BC type is "
                "\"zero fluid angular velocity\" — see the [Syntax] "
                "pitfall below, and do NOT write "
                "\"zero micro-rotation\", which is not registered. "
                "Forgetting the rotation BC leaves the "
                "micro-rotation field free at the boundary, which "
                "can produce unphysical spinning at the walls. The "
                "plot variable is \"polar fluid angular velocity\"; "
                "\"micro_rotation\" is NOT a variable and asking for "
                "it aborts AFTER a successful read with "
                "`FATAL ERROR: Output variable \"...\" is "
                "not defined` and exit 1. For a number rather than a "
                "picture, log <node_data data=\"nfvx;nfvy;nfvz\"/> "
                "and read the angular velocity out of the .xplt. "
                "Signal: none from the solver — read the field. "
                "MEASURED CAVEAT (executed on "
                "polar_fluid_3d_channel): in the shipped deck the "
                "angular velocity is identically zero WITH or "
                "WITHOUT the wall BC, because the flow carries no "
                "vorticity for the micro-rotation to couple to — so "
                "a zero field is not by itself evidence that the BC "
                "is right. There is no \"micro_rotation\" and no \"zero micro-rotation\": both were executed and rejected — the "
                "BC at parse time, the plot variable at "
                "initialisation. "
                "(Executed on FEBio 4.12.0.86045466d.)"
            ),
            (
                "[Input] There is no <micro_viscosity> parameter, so the question of setting it to zero does not arise. On FEBio 4.12 the polar viscosity is a PROPERTY: <polar type=\"polar linear\"> with <tau>, <alpha>, <beta> and <gamma>. "
                "WRONG: <micro_viscosity>0.001</micro_viscosity> as a parameter of the `polar fluid` material. "
                "RIGHT: <material id=\"1\" name=\"Material1\" type=\"polar fluid\"><density>1.0</density><k>1e3</k><viscous type=\"Newtonian fluid\"><mu>0.01</mu></viscous><polar type=\"polar linear\"><tau>0.001</tau><alpha>0.0</alpha><beta>0.001</beta><gamma>0.001</gamma></polar></material>. "
                "Signal: tag micro_viscosity (line N) : `unrecognized tag` and `Reading file ...FAILED!`. The material also carries its own <k> bulk modulus; the only registered type for the <polar> slot on this build is `polar linear`. (Executed on FEBio 4.12.0.86045466d.)"
            ),
            (
                "[Numerical] Before comparing a polar run against a "
                "classical one, prove the polar term is ACTIVE AT "
                "ALL, because it silently is not in a deck with no "
                "vorticity. EXECUTED on the shipped "
                "polar_fluid_3d_channel: scaling <tau>, <beta> and "
                "<gamma> from 0.001 to 10.0 — a factor of 10^4 — "
                "leaves the logged element data BYTE-IDENTICAL "
                "(fJ, fp, fsxx and fvx; same md5). Deleting the "
                "`zero fluid angular velocity` BC entirely does not "
                "wake it either: the angular velocity stays at "
                "O(1e-17). The deck's <noslip> BC fixes only wy/wz, "
                "so wx is free at every node, there is no wall shear "
                "layer, and with no velocity gradient there is "
                "nothing for the micro-rotation to couple to. "
                "WRONG: reading 'polar and classical agree' as "
                "'the polar correction is small here'. "
                "RIGHT: the invariance test above FIRST — sweep the "
                "polar moduli by decades and require the output to "
                "move — then refine and compare profiles. "
                "Signal: none from the solver. The tell is exact "
                "invariance of the output under a decades-wide "
                "change of tau/beta/gamma. "
                "STILL UNVERIFIED: the SIZE of the micropolar "
                "correction as a function of (micropolar "
                "lengthscale) / (channel half-width), and the mesh "
                "resolution needed to resolve it. Closing it needs a "
                "deck with a real no-slip wall (fix wx as well) and "
                "at least ~16 elements across the channel — a "
                "different deck from the one shipped here. Retained "
                "rather than softened. "
                "(Invariance half executed on FEBio "
                "4.12.0.86045466d.)"
            ),
            (
                "[Syntax] The micro-rotation DOF names gx_dof / gy_dof / gz_dof are correct, but the BC TYPE that carries them is `zero fluid angular velocity` — there is no `zero micro-rotation`. The matching plot variable is `polar fluid angular velocity`, not `micro rotation`. "
                "WRONG: <bc type=\"zero micro-rotation\" node_set=\"walls\">, or <var type=\"micro rotation\"/>. "
                "RIGHT: <bc name=\"no_microrot\" type=\"zero fluid angular velocity\" node_set=\"walls\"><gx_dof>1</gx_dof><gy_dof>1</gy_dof><gz_dof>1</gz_dof></bc>, and <var type=\"polar fluid angular velocity\"/>. "
                "Signal: for the BC, tag \"bc\" (line N) : `invalid value for attribute \"type\"` at parse time. For the plot variable the failure is LATER and looks different: the deck reads `...SUCCESS!` and then aborts with `FATAL ERROR: Output variable \"micro rotation\" is not defined`. The registered polar plot variables all begin with \"polar fluid\" or \"nodal polar fluid\". (Executed on FEBio 4.12.0.86045466d.)"
            ),
        ],
    },
}


GENERATORS = {
    "polar_fluid_3d_channel": _polar_fluid_3d_channel,
}
