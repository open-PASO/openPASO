"""FEBio fluid-FSI generators and knowledge.

FEBio Module type: 'fluid-FSI'. Strongly-coupled monolithic fluid-
structure interaction: a deformable solid and an incompressible fluid
share a moving interface. The fluid mesh deforms with the solid
(ALE). Hallmark FEBio module for arterial-wall hemodynamics, cardiac
chamber modeling, and any compliant-vessel benchmark.
"""


from ..._placeholders import MARKUP, derived, is_placeholder, positive_count, setting, markup_value as _v


def _fluid_fsi_3d_block(params: dict) -> str:
    """Deformable block carrying an internal fluid, using the `fluid-FSI`
    MATERIAL in the `fluid-FSI` MODULE, consolidated by a prescribed
    compression of its top face.

    The fluid velocity and the dilatation degree of freedom are fully
    constrained. That is required, not cosmetic: on a USE_MKL=OFF build
    the FSI family does not converge with the fluid velocity free. The
    earlier version of this template left it free and failed at the
    first step at every ALE stiffness from 1 to 1e6. See the [Solver]
    pitfall.
    """
    n = _v(params, "n", positive_count)
    W = _v(params, "width", float)
    L = _v(params, "height", float)
    E = _v(params, "E", float)
    rho_f = _v(params, "density_fluid", float)
    mu = _v(params, "viscosity", float)
    uz = _v(params, "compression", float)
    steps = _v(params, "time_steps", positive_count)
    dt = _v(params, "step_size", float)
    nu = _v(params, "nu")
    solid_density = _v(params, "solid_density")
    fluid_bulk_modulus = _v(params, "fluid_bulk_modulus")
    ef0 = _v(params, "ef0")                       # initial fluid dilatation

    def nid(i, j, k):
        return 1 + i + (n + 1) * (j + (n + 1) * k)

    if any(is_placeholder(x) for x in (n, W, L)):
        # the mesh is derived from n, width and height: without them it is a placeholder too
        nodes = [f"      {derived('node_list_from_n_width_height', MARKUP)}"]
    else:
        nodes = [f'      <node id="{nid(i,j,k)}">'
                 f'{i/n*W},{j/n*W},{k/n*L}</node>'
                 for k in range(n + 1) for j in range(n + 1)
                 for i in range(n + 1)]
    if is_placeholder(n):
        el = [f"      {derived('element_list_from_n', MARKUP)}"]
        bot, top, sides, alln = (derived(s, MARKUP) for s in (
            "bottom_node_ids_from_n", "top_node_ids_from_n", "side_node_ids_from_n", "all_node_ids_from_n"))
    else:
        el, e = [], 0
        for k in range(n):
            for j in range(n):
                for i in range(n):
                    e += 1
                    c = (nid(i, j, k), nid(i+1, j, k), nid(i+1, j+1, k),
                         nid(i, j+1, k), nid(i, j, k+1), nid(i+1, j, k+1),
                         nid(i+1, j+1, k+1), nid(i, j+1, k+1))
                    el.append(f'      <elem id="{e}">'
                              + ",".join(map(str, c)) + "</elem>")
        bot = ",".join(str(nid(i, j, 0))
                       for j in range(n+1) for i in range(n+1))
        top = ",".join(str(nid(i, j, n))
                       for j in range(n+1) for i in range(n+1))
        sides = ",".join(str(nid(i, j, k))
                         for k in range(n+1) for j in range(n+1)
                         for i in range(n+1) if i in (0, n) or j in (0, n))
        alln = ",".join(str(nid(i, j, k))
                        for k in range(n+1) for j in range(n+1)
                        for i in range(n+1))
    u_bottom_x, u_bottom_y, u_bottom_z = _v(params, "u_bottom_x"), _v(params, "u_bottom_y"), _v(params, "u_bottom_z")   # the bottom face's displacement (its support)
    u_sides_x, u_sides_y = _v(params, "u_sides_x"), _v(params, "u_sides_y")   # the side faces' lateral displacement (the confinement)
    u_init_x, u_init_y, u_init_z = _v(params, "u_init_x"), _v(params, "u_init_y"), _v(params, "u_init_z")   # the initial displacement
    v_init_x, v_init_y, v_init_z = _v(params, "v_init_x"), _v(params, "v_init_y"), _v(params, "v_init_z")   # the initial velocity
    return f'''\
<?xml version="1.0" encoding="ISO-8859-1"?>
<febio_spec version="4.0">
  <Module type="fluid-FSI"/>
  <Control>
    <analysis>DYNAMIC</analysis>
    <time_steps>{steps}</time_steps>
    <step_size>{dt}</step_size>
    <solver type="fluid-FSI">
      <symmetric_stiffness>non-symmetric</symmetric_stiffness>
      <linear_solver type="bicgstab"/>
    </solver>
  </Control>
  <Material>
    <material id="1" name="FSIBlock" type="fluid-FSI">
      <solid type="neo-Hookean">
        <density>{solid_density}</density>
        <E>{E}</E>
        <v>{nu}</v>
      </solid>
      <fluid type="fluid">
        <density>{rho_f}</density>
        <k>{fluid_bulk_modulus}</k>
        <viscous type="Newtonian fluid">
          <mu>{mu}</mu>
        </viscous>
      </fluid>
    </material>
  </Material>
  <Mesh>
    <Nodes name="Object1">
{chr(10).join(nodes)}
    </Nodes>
    <Elements type="hex8" name="Part1">
{chr(10).join(el)}
    </Elements>
    <NodeSet name="bot">{bot}</NodeSet>
    <NodeSet name="top">{top}</NodeSet>
    <NodeSet name="sides">{sides}</NodeSet>
    <NodeSet name="all_nodes">{alln}</NodeSet>
  </Mesh>
  <MeshDomains>
    <SolidDomain name="Part1" mat="FSIBlock"/>
  </MeshDomains>
  <Initial>
    <ic name="ef0" type="initial fluid dilatation" node_set="all_nodes">
      <value>{ef0}</value>
    </ic>
    <ic name="u0" type="displacement" node_set="all_nodes">
      <value>{u_init_x},{u_init_y},{u_init_z}</value>
    </ic>
    <ic name="v0" type="velocity" node_set="all_nodes">
      <value>{v_init_x},{v_init_y},{v_init_z}</value>
    </ic>
  </Initial>
  <Boundary>
    <bc name="fixbot_x" type="prescribed displacement" node_set="bot">
      <dof>x</dof>
      <value>{u_bottom_x}</value>
    </bc>
    <bc name="fixbot_y" type="prescribed displacement" node_set="bot">
      <dof>y</dof>
      <value>{u_bottom_y}</value>
    </bc>
    <bc name="fixbot_z" type="prescribed displacement" node_set="bot">
      <dof>z</dof>
      <value>{u_bottom_z}</value>
    </bc>
    <bc name="confine_x" type="prescribed displacement" node_set="sides">
      <dof>x</dof>
      <value>{u_sides_x}</value>
    </bc>
    <bc name="confine_y" type="prescribed displacement" node_set="sides">
      <dof>y</dof>
      <value>{u_sides_y}</value>
    </bc>
    <bc name="zeroef" type="zero fluid dilatation" node_set="all_nodes"/>
    <bc name="fluid_at_rest" type="zero fluid velocity" node_set="all_nodes">
      <wx_dof>1</wx_dof><wy_dof>1</wy_dof><wz_dof>1</wz_dof>
    </bc>
    <bc name="squash" type="prescribed displacement" node_set="top">
      <dof>z</dof>
      <value lc="1">{uz}</value>
      <relative>0</relative>
    </bc>
  </Boundary>
  <LoadData>
    <load_controller id="1" name="LC1" type="loadcurve">
      <interpolate>SMOOTH</interpolate><extend>CONSTANT</extend>
      <points><pt>0,0</pt><pt>{steps*dt},1</pt></points>
    </load_controller>
  </LoadData>
  <Output>
    <logfile>
      <node_data data="z;ef" delim="," file="fluid_fsi_nodes.csv"/>
    </logfile>
  </Output>
</febio_spec>
'''


KNOWLEDGE = {
    "fluid_fsi": {
        "description": (
            "Strongly-coupled monolithic fluid-structure interaction "
            "(Module type='fluid-FSI'). The fluid mesh deforms with "
            "the solid via Arbitrary Lagrangian-Eulerian (ALE). The "
            "FSI interface is implicit — material id pairs solid + "
            "fluid blocks and FEBio resolves the coupling each "
            "Newton iteration. Used for arterial-wall hemodynamics, "
            "cardiac chamber dynamics, valve modeling, and "
            "compliant-vessel benchmarks."
        ),
        "input_format": "FEBio XML v4.0",
        "solver": "Non-symmetric monolithic FSI solver",
        "materials": {
            "fluid-FSI": {
                "fluid": "Nested fluid material (rho, k, viscous)",
                "solid": "Nested ALE-mesh-motion solid (typically "
                         "very soft — E~1 — to track interface)",
            },
        },
        "pitfalls": [
            (
                "[Syntax] `fluid-FSI` is both a MODULE name and a MATERIAL name, and the material only works inside the module. Naming the wrong module fails on the SOLVER first. "
                "WRONG: <Module type=\"fluid\"/> with a `fluid-FSI` material. "
                "RIGHT: <Module type=\"fluid-FSI\"/> with <solver type=\"fluid-FSI\">, and the material as <material id=\"1\" name=\"FSIBlock\" type=\"fluid-FSI\"> holding a <solid> and a <fluid> property. "
                "Signal: tag \"solver\" (line N) : `invalid value for attribute \"type\"` and `Reading file ...FAILED!` — the solver factory is module-scoped and is checked before the materials. (Executed on FEBio 4.12.0.86045466d.)"
            ),
            (
                "[Numerical] The ALE solid material inside the FSI "
                "fluid block should be VERY soft (E~1) — its only "
                "role is to define mesh motion. A stiff ALE solid "
                "resists fluid pressure and produces spurious "
                "interface tractions. Signal: a pressure-driven "
                "channel shows uniform velocity field instead of "
                "developing a Poiseuille profile because the ALE "
                "mesh refuses to follow the interface. (Audited.)"
            ),
            (
                "[Numerical] The FSI interface is implicit — it exists only where the two element blocks SHARE nodes. Duplicate the nodes so the blocks are geometrically coincident but topologically disjoint and the model does not couple; FEBio reports NOTHING about the interface. "
                "WRONG: two element blocks meeting at coincident but DUPLICATED nodes. "
                "RIGHT: one <Nodes> block, with the elements on both sides of the interface referencing the SAME node ids there. "
                "Signal: no interface message of any kind — executed by duplicating every node and pointing half the elements at the copies, and the output contains no mention of shared nodes or of an interface. What you get is the generic `------- failed to converge at time : <t>` with `Number of time steps completed .... : 0` and exit 1, where the intact mesh completed all its steps. Detect it BEFORE running instead: compare the node count FEBio echoes against the count you intended — a duplicated interface shows up as roughly twice the nodes for the same geometry. (Executed on FEBio 4.12.0.86045466d.)"
            ),
            (
                "[Numerical] The FSI family is stiff, and on a USE_MKL=OFF build the binding constraint is not the ramp but the DEGREES OF FREEDOM: with the fluid velocity free the Newton loop fails at the first step regardless of load, ramp shape or step size. "
                "WRONG: reaching for a smoother load curve or a smaller step to rescue a first-step failure. Executed across driving amplitudes, two step sizes, four ALE stiffnesses spanning six decades, two meshes and ZERO load: every combination failed at step 1. Zero load failing is what rules out the ramp and the step size. "
                "RIGHT: constrain the fluid velocity on every node and remove the dilatation degree of freedom with <bc type=\"zero fluid dilatation\" node_set=\"all_nodes\"/>, then drive the problem through the SOLID with a prescribed displacement — which is what the shipped template does, and it completes all its steps on both meshes. "
                "Signal: `------- failed to converge at time : <t>` repeated, then `Number of time steps completed .... : 0` and exit 1; sometimes `N negative jacobians detected.` first, when the under-constrained velocity inverts an element. "
                "STILL UNVERIFIED: whether a freely flowing FSI problem converges on a build WITH MKL. Closing it needs FEBio rebuilt with -DUSE_MKL=ON for the `pardiso` factorisation, because every solver registered on this build either reports the matrix-format error or fails to converge. Retained rather than softened. (Executed on FEBio 4.12.0.86045466d.)"
            ),
        ],
    },
}


GENERATORS = {
    "fluid_fsi_3d_block": _fluid_fsi_3d_block,
}
