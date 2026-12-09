"""
Inline mesh generation for 4C input files.

Creates NODE COORDS + ELEMENTS sections directly in YAML,
bypassing the need for external Exodus mesh files.
This makes 4C fully self-contained for standard benchmark problems.

WHICH ELEMENT TYPE OWNS 2D STRUCTURAL CELLS IS VERSION-DEPENDENT, and the two
spellings share no keywords:

    WALL  QUAD4 <n..> MAT m KINEM k EAS e THICK t STRESS_STRAIN s GP a b
    SOLID QUAD4 <n..> MAT m KINEM k THICKNESS t PLANE_ASSUMPTION p

Only one of them is registered in any given build: `4C --parameters` lists the
cell types each element factory owns, and in a build where SOLID owns only 3D
cell types, `SOLID QUAD4` aborts before the first assembly with

    Element 'SOLID' does not seem to know cell type 'quad4'.

while in a build where 2D has been folded into SOLID, `WALL` aborts with

    Unknown type 'WALL' of finite element

STRUCT_QUAD4_TYPE / STRUCT_QUAD4_SUFFIX below carry the WALL spelling with all
six of its required keys, because that is what the deployed 4C accepts. Swap
both constants together if you target a build where SOLID owns quad4 — they are
not interchangeable one at a time, since neither keyword set is a subset of the
other.

EVERY NODE COORDINATE IS PRINTED WITH repr, the shortest decimal that reads back as the same double, so a deck's
nodes are the generator's nodes to the last bit and pass openPASO's coordinate identity at full precision
(interface_stats.coord_tol with no declared print_digits; until 7 Nov 2026 six decimals: 1/3 read back 3.3e-7 off).

NO PROBLEM VALUE IS WRITTEN HERE (openPASO's no-anchoring rule, SPEC D7). Every input below takes the problem's
values as keyword arguments that hold no value of their own (None means "not given"): a value it is not given renders
as the placeholder <name> (the argument's name; backend.py passes the params' own names), which 4C's input parser
rejects, so a deck never runs with a value the agent did not set. A count (cells, elements, steps) is a whole number
of at least 1 as given and is refused, naming it, otherwise: it is never raised, capped or rounded. Settings are not
problem values: an input keeps them and states them in its first comment line, with what each decides; what is
structure rather than a value (a gauge, a unit scale factor of a function, a formulation's constraint) is stated in
the second. The mesh is generated from the counts and the extents: the element and topology sections need the
counts, the node coordinates need the extents too. A section that cannot be generated is one placeholder under
comment lines that give its format and its rule in terms of the values.
"""

from __future__ import annotations

from .._placeholders import MARKUP, derived, is_placeholder, positive_count, value as _value

# 2D structural element spelling. Change BOTH constants together.
# THICK 1.0 (a plane-strain slice of unit thickness) and GP 2 2 (the 2 x 2 Gauss rule) are the element's
# formulation, not problem values.
STRUCT_QUAD4_TYPE = "WALL QUAD4"
STRUCT_QUAD4_SUFFIX_LINEAR = (
    "MAT 1 KINEM linear EAS none THICK 1.0 STRESS_STRAIN plane_strain GP 2 2"
)


# ── values, settings and the mesh rules ───────────────────────────────────────────────────────────────────────

def _given(x, name):
    """x as given; not given (None): the placeholder <name>, listed as missing."""
    return _value({name: x}, name, fmt=MARKUP)


def _given_float(x, name):
    """x as given, as a float (refused, naming it, if it is not a number); not given: <name>."""
    return _value({name: x}, name, float, fmt=MARKUP)


def _count(x, name):
    """A count as given: a whole number of at least 1 (refused, naming it, otherwise); not given: <name>."""
    return _value({name: x}, name, positive_count, fmt=MARKUP)


def _known(*xs) -> bool:
    """True when no x is a placeholder, so what depends on them can be generated."""
    return not any(is_placeholder(x) for x in xs)


def _settings(settings, structure=()) -> str:
    """The first comment lines of an input: the settings it writes, with what each decides, and what is structure."""
    out = ("# Settings kept as written (not problem values; each decides how 4C solves, never the problem): "
           + "; ".join(settings) + ".\n")
    if structure:
        out += "# Structure, not problem values: " + "; ".join(structure) + ".\n"
    return out


def _section(title: str, lines, name: str, rule) -> str:
    """One mesh section: `lines` as YAML list items, or (lines None, the mesh cannot be generated) the placeholder
    <name> under the comment lines `rule`, which give the section's format and its rule in terms of the values."""
    if lines is not None:
        return f"{title}:\n" + "".join(f'  - "{ln}"\n' for ln in lines)
    return f"{title}:\n" + "".join(f"  # {r}\n" for r in rule) + f"  {derived(name, MARKUP)}\n"


def _quad_rules(nx, ny, lx, ly, element_type, element_suffix, x0=None, y0=None):
    """The node rule and the cell rule of a structured QUAD4 mesh on [x0, x0 + lx] x [y0, y0 + ly]."""
    xs = f"a*{lx}/{nx}" if x0 is None else f"{x0} + a*{lx}/{nx}"
    ys = f"b*{ly}/{ny}" if y0 is None else f"{y0} + b*{ly}/{ny}"
    nodes = [f'one line per node, "NODE i COORD x y 0.0": node i = 1 + a + b*({nx} + 1) lies at x = {xs}, '
             f'y = {ys} (a = 0 .. {nx}, b = 0 .. {ny})']
    cells = [f'one line per cell, "e {element_type} n1 n2 n3 n4 {element_suffix}": cell e = 1 + a + b*{nx} joins '
             f'the nodes (a, b), (a+1, b), (a+1, b+1), (a, b+1) (a = 0 .. {nx} - 1, b = 0 .. {ny} - 1)']
    return nodes, cells


def _hex_rules(nx, ny, nz, lx, ly, lz, element_type, element_suffix):
    """The node rule and the cell rule of a structured HEX8 mesh on [0, lx] x [0, ly] x [0, lz]."""
    nodes = [f'one line per node, "NODE i COORD x y z": node i = 1 + a + b*({nx} + 1) + c*({nx} + 1)*({ny} + 1) '
             f'lies at x = a*{lx}/{nx}, y = b*{ly}/{ny}, z = c*{lz}/{nz} (a = 0 .. {nx}, b = 0 .. {ny}, '
             f'c = 0 .. {nz})']
    cells = [f'one line per cell, "e {element_type} n1 .. n8 {element_suffix}": cell e = 1 + a + b*{nx} + '
             f'c*{nx}*{ny} joins the nodes (a, b, c), (a+1, b, c), (a+1, b+1, c), (a, b+1, c) and the same four at '
             f'c+1 (a = 0 .. {nx} - 1, b = 0 .. {ny} - 1, c = 0 .. {nz} - 1)']
    return nodes, cells


def _topo_rule(kind: str, sets) -> list:
    """The rule of a topology section: which mesh nodes each design entity holds."""
    return [f'one line per node of each set, "NODE i {kind} k": '
            + "; ".join(f"{kind} {k} = {where}" for k, where in sets)]


def _whole_steps(t_end, dt, t_name, dt_name):
    """The step count of t_end with step dt: a whole number, never rounded silently.

    A placeholder renders the expression t_end / dt; a ratio farther from a whole number than openPASO's
    floating-point zero (REL_FLOOR, relative) is refused, naming both values."""
    if not _known(t_end, dt):
        return t_end / dt
    from tools.interface_stats import REL_FLOOR
    r = t_end / dt
    n = round(r)
    if n < 1 or abs(r - n) > REL_FLOOR * abs(r):
        raise ValueError(f"{t_name} / {dt_name} = {t_end!r} / {dt!r} = {r!r} is not a whole number of steps: "
                         f"set {t_name} and {dt_name} so that it is")
    return n


def generate_quad4_rectangle(nx: int, ny: int, lx, ly,
                              element_section: str = "STRUCTURE",
                              element_type: str = STRUCT_QUAD4_TYPE, *,
                              element_suffix: str):
    """Generate inline QUAD4 mesh on [0,lx]×[0,ly] (nx, ny: given counts; element_suffix: the caller's own).

    Returns dict with:
        nodes: list of "NODE id COORD x y 0.0" strings (None when lx or ly is a placeholder)
        elements: list of element definition strings
        node_grid: dict (i,j) -> node_id for boundary access
        left_nodes, right_nodes, bottom_nodes, top_nodes: boundary node lists
        all_nodes: all node IDs
        n_nodes, n_elements: counts
    """
    nodes = [] if _known(lx, ly) else None
    node_grid = {}
    nid = 1
    for j in range(ny + 1):
        for i in range(nx + 1):
            if nodes is not None:
                x = i * lx / nx
                y = j * ly / ny
                nodes.append(f'NODE {nid} COORD {float(x)!r} {float(y)!r} 0.0')     # full precision (repr)
            node_grid[(i, j)] = nid
            nid += 1

    elements = []
    eid = 1
    elem_section = element_section.upper()
    for j in range(ny):
        for i in range(nx):
            n1 = node_grid[(i, j)]
            n2 = node_grid[(i + 1, j)]
            n3 = node_grid[(i + 1, j + 1)]
            n4 = node_grid[(i, j + 1)]
            elements.append(f'{eid} {element_type} {n1} {n2} {n3} {n4} {element_suffix}')
            eid += 1

    left_nodes = [node_grid[(0, j)] for j in range(ny + 1)]
    right_nodes = [node_grid[(nx, j)] for j in range(ny + 1)]
    bottom_nodes = [node_grid[(i, 0)] for i in range(nx + 1)]
    top_nodes = [node_grid[(i, ny)] for i in range(nx + 1)]
    all_nodes = list(range(1, nid))

    return {
        "nodes": nodes,
        "elements": elements,
        "node_grid": node_grid,
        "left_nodes": left_nodes,
        "right_nodes": right_nodes,
        "bottom_nodes": bottom_nodes,
        "top_nodes": top_nodes,
        "all_nodes": all_nodes,
        "n_nodes": nid - 1,
        "n_elements": len(elements),
        "geometry_section": f"{elem_section} ELEMENTS",
    }


def _rect(nx, ny, lx, ly, element_section, element_type, element_suffix):
    """The QUAD4 mesh dict when the counts are given, else None (nodes None when an extent is a placeholder)."""
    if not _known(nx, ny):
        return None
    return generate_quad4_rectangle(nx, ny, lx, ly, element_section=element_section,
                                    element_type=element_type, element_suffix=element_suffix)


def _get(mesh, key):
    """mesh[key], or None when the mesh (or that part of it) cannot be generated."""
    return None if mesh is None else mesh[key]


def matched_poisson_input(nx=None, ny=None, *, lx=None, ly=None, diffusivity=None, source=None,
                          u_boundary=None, timestep=None, numstep=None) -> str:
    """Poisson -D Δu = f on [0,lx]×[0,ly], u = u_boundary on ∂Ω. Matches FEniCS/deal.II setup."""
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    diffusivity, source = _given(diffusivity, "diffusivity"), _given(source, "source")
    u_boundary = _given(u_boundary, "u_boundary")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    etype, esuffix = "TRANSP QUAD4", "MAT 1 TYPE Std"
    mesh = _rect(nx, ny, lx, ly, "TRANSPORT", etype, esuffix)
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, etype, esuffix)

    yaml = _settings(["SOLVERTYPE linear_full (one linear solve per step)", "SOLVER 1 UMFPACK (a direct solve)"])
    yaml += f'''TITLE:
  - "Poisson -DΔu=f on [0,lx]×[0,ly], u=u_boundary on ∂Ω — cross-solver benchmark"
PROBLEM SIZE:
  DIM: 2
PROBLEM TYPE:
  PROBLEMTYPE: "Scalar_Transport"
SCALAR TRANSPORT DYNAMIC:
  TIMEINTEGR: "Stationary"
  SOLVERTYPE: "linear_full"
  VELOCITYFIELD: "zero"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {numstep * timestep}
  LINEAR_SOLVER: 1
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "direct"
MATERIALS:
  - MAT: 1
    MAT_scatra:
      DIFFUSIVITY: {diffusivity}
DESIGN LINE DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{u_boundary}]
    FUNCT: [0]
  - E: 2
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{u_boundary}]
    FUNCT: [0]
  - E: 3
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{u_boundary}]
    FUNCT: [0]
  - E: 4
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{u_boundary}]
    FUNCT: [0]
DESIGN SURF NEUMANN CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{source}]
    FUNCT: [0]
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("TRANSPORT ELEMENTS", _get(mesh, "elements"), "transport_elements", cell_rule)

    # Boundary topology: 4 lines (edges) + 1 surface (domain)
    yaml += _section(
        "DLINE-NODE TOPOLOGY",
        None if mesh is None else (
            [f"NODE {nid} DLINE 1" for nid in mesh["bottom_nodes"]]
            + [f"NODE {nid} DLINE 2" for nid in mesh["right_nodes"]]
            + [f"NODE {nid} DLINE 3" for nid in mesh["top_nodes"]]
            + [f"NODE {nid} DLINE 4" for nid in mesh["left_nodes"]]),
        "dline_node_topology",
        _topo_rule("DLINE", [(1, "the nodes with b = 0 (y = 0)"), (2, f"a = {nx} (x = {lx})"),
                             (3, f"b = {ny} (y = {ly})"), (4, "a = 0 (x = 0)")]))
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DSURFACE 1" for nid in mesh["all_nodes"]],
                     "dsurf_node_topology", _topo_rule("DSURFACE", [(1, "every node")]))

    return yaml


def matched_heat_input(nx=None, ny=None, T_left=None, T_right=None, *, lx=None, ly=None, diffusivity=None,
                       timestep=None, numstep=None) -> str:
    """Heat conduction on [0,lx]×[0,ly]: T_left on the left edge, T_right on the right, the others insulated."""
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    T_left, T_right = _given(T_left, "T_left"), _given(T_right, "T_right")
    diffusivity = _given(diffusivity, "diffusivity")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    etype, esuffix = "TRANSP QUAD4", "MAT 1 TYPE Std"
    mesh = _rect(nx, ny, lx, ly, "TRANSPORT", etype, esuffix)
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, etype, esuffix)

    yaml = _settings(["SOLVERTYPE linear_full (one linear solve per step)", "SOLVER 1 UMFPACK (a direct solve)"])
    yaml += f'''TITLE:
  - "Heat conduction — cross-solver benchmark"
PROBLEM SIZE:
  DIM: 2
PROBLEM TYPE:
  PROBLEMTYPE: "Scalar_Transport"
SCALAR TRANSPORT DYNAMIC:
  TIMEINTEGR: "Stationary"
  SOLVERTYPE: "linear_full"
  VELOCITYFIELD: "zero"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {numstep * timestep}
  LINEAR_SOLVER: 1
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "direct"
MATERIALS:
  - MAT: 1
    MAT_scatra:
      DIFFUSIVITY: {diffusivity}
DESIGN LINE DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_left}]
    FUNCT: [0]
  - E: 2
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_right}]
    FUNCT: [0]
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("TRANSPORT ELEMENTS", _get(mesh, "elements"), "transport_elements", cell_rule)
    yaml += _section(
        "DLINE-NODE TOPOLOGY",
        None if mesh is None else ([f"NODE {nid} DLINE 1" for nid in mesh["left_nodes"]]
                                   + [f"NODE {nid} DLINE 2" for nid in mesh["right_nodes"]]),
        "dline_node_topology",
        _topo_rule("DLINE", [(1, "the nodes with a = 0 (x = 0)"), (2, f"a = {nx} (x = {lx})")]))

    return yaml


def matched_poisson_rectangle_input(nx=None, ny=None, lx=None, ly=None, *, diffusivity=None, source=None,
                                    u_boundary=None, timestep=None, numstep=None) -> str:
    """Poisson -D Δu = f on [0,lx]×[0,ly], u = u_boundary on ∂Ω. Matches FEniCS/deal.II setup."""
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    diffusivity, source = _given(diffusivity, "diffusivity"), _given(source, "source")
    u_boundary = _given(u_boundary, "u_boundary")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    etype, esuffix = "TRANSP QUAD4", "MAT 1 TYPE Std"
    mesh = _rect(nx, ny, lx, ly, "TRANSPORT", etype, esuffix)
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, etype, esuffix)

    yaml = _settings(["SOLVERTYPE linear_full (one linear solve per step)", "SOLVER 1 UMFPACK (a direct solve)"])
    yaml += f'''TITLE:
  - "Poisson -DΔu=f on [0,{lx}]×[0,{ly}] — cross-solver benchmark"
PROBLEM SIZE:
  DIM: 2
PROBLEM TYPE:
  PROBLEMTYPE: "Scalar_Transport"
SCALAR TRANSPORT DYNAMIC:
  TIMEINTEGR: "Stationary"
  SOLVERTYPE: "linear_full"
  VELOCITYFIELD: "zero"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {numstep * timestep}
  LINEAR_SOLVER: 1
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "direct"
MATERIALS:
  - MAT: 1
    MAT_scatra:
      DIFFUSIVITY: {diffusivity}
DESIGN LINE DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{u_boundary}]
    FUNCT: [0]
  - E: 2
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{u_boundary}]
    FUNCT: [0]
  - E: 3
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{u_boundary}]
    FUNCT: [0]
  - E: 4
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{u_boundary}]
    FUNCT: [0]
DESIGN SURF NEUMANN CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{source}]
    FUNCT: [0]
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("TRANSPORT ELEMENTS", _get(mesh, "elements"), "transport_elements", cell_rule)
    yaml += _section(
        "DLINE-NODE TOPOLOGY",
        None if mesh is None else (
            [f"NODE {nid} DLINE 1" for nid in mesh["bottom_nodes"]]
            + [f"NODE {nid} DLINE 2" for nid in mesh["right_nodes"]]
            + [f"NODE {nid} DLINE 3" for nid in mesh["top_nodes"]]
            + [f"NODE {nid} DLINE 4" for nid in mesh["left_nodes"]]),
        "dline_node_topology",
        _topo_rule("DLINE", [(1, "the nodes with b = 0 (y = 0)"), (2, f"a = {nx} (x = {lx})"),
                             (3, f"b = {ny} (y = {ly})"), (4, "a = 0 (x = 0)")]))
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DSURFACE 1" for nid in mesh["all_nodes"]],
                     "dsurf_node_topology", _topo_rule("DSURFACE", [(1, "every node")]))

    return yaml


def matched_heat_rectangle_input(nx=None, ny=None, lx=None, ly=None, T_left=None, T_right=None, *,
                                 diffusivity=None, timestep=None, numstep=None) -> str:
    """Heat conduction on [0,lx]×[0,ly], T_left on left, T_right on right."""
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    T_left, T_right = _given(T_left, "T_left"), _given(T_right, "T_right")
    diffusivity = _given(diffusivity, "diffusivity")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    etype, esuffix = "TRANSP QUAD4", "MAT 1 TYPE Std"
    mesh = _rect(nx, ny, lx, ly, "TRANSPORT", etype, esuffix)
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, etype, esuffix)

    yaml = _settings(["SOLVERTYPE linear_full (one linear solve per step)", "SOLVER 1 UMFPACK (a direct solve)"])
    yaml += f'''TITLE:
  - "Heat conduction on [0,{lx}]×[0,{ly}] — cross-solver benchmark"
PROBLEM SIZE:
  DIM: 2
PROBLEM TYPE:
  PROBLEMTYPE: "Scalar_Transport"
SCALAR TRANSPORT DYNAMIC:
  TIMEINTEGR: "Stationary"
  SOLVERTYPE: "linear_full"
  VELOCITYFIELD: "zero"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {numstep * timestep}
  LINEAR_SOLVER: 1
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "direct"
MATERIALS:
  - MAT: 1
    MAT_scatra:
      DIFFUSIVITY: {diffusivity}
DESIGN LINE DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_left}]
    FUNCT: [0]
  - E: 2
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_right}]
    FUNCT: [0]
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("TRANSPORT ELEMENTS", _get(mesh, "elements"), "transport_elements", cell_rule)
    yaml += _section(
        "DLINE-NODE TOPOLOGY",
        None if mesh is None else ([f"NODE {nid} DLINE 1" for nid in mesh["left_nodes"]]
                                   + [f"NODE {nid} DLINE 2" for nid in mesh["right_nodes"]]),
        "dline_node_topology",
        _topo_rule("DLINE", [(1, "the nodes with a = 0 (x = 0)"), (2, f"a = {nx} (x = {lx})")]))

    return yaml


def generate_l_domain_mesh(n: int, half_side):
    """Generate L-shaped domain [-a,a]²\\[0,a]×[-a,0] (a = half_side) with QUAD4 elements.

    The L-domain is built from a 2n×2n grid covering [-a,a]², then excluding
    elements in the bottom-right quadrant [0,a]×[-a,0].

    Returns same dict format as generate_quad4_rectangle plus boundary info
    (nodes None when half_side is a placeholder).
    """
    # Create full grid [-a,a]×[-a,a] with 2n subdivisions
    nn = 2 * n  # total subdivisions per direction
    known = _known(half_side)
    if known:
        dx = 2 * half_side / nn
        dy = 2 * half_side / nn

    # Generate all nodes (even those in excluded region — we'll skip unused ones)
    # First pass: determine which nodes are used
    used_nodes = set()
    for j in range(nn):
        for i in range(nn):
            # Skip elements in bottom-right quadrant: i >= n and j < n
            if i >= n and j < n:
                continue
            # This element uses 4 corners
            used_nodes.update([(i, j), (i+1, j), (i+1, j+1), (i, j+1)])

    # Assign node IDs (sequential)
    node_map = {}
    nid = 1
    for j in range(nn + 1):
        for i in range(nn + 1):
            if (i, j) in used_nodes:
                node_map[(i, j)] = nid
                nid += 1

    # Generate nodes
    nodes = [] if known else None
    for j in range(nn + 1):
        for i in range(nn + 1):
            if (i, j) in used_nodes and known:
                x = -half_side + i * dx
                y = -half_side + j * dy
                nodes.append(f'NODE {node_map[(i, j)]} COORD {float(x)!r} {float(y)!r} 0.0')

    # Generate elements
    elements = []
    eid = 1
    for j in range(nn):
        for i in range(nn):
            if i >= n and j < n:
                continue
            n1 = node_map[(i, j)]
            n2 = node_map[(i+1, j)]
            n3 = node_map[(i+1, j+1)]
            n4 = node_map[(i, j+1)]
            elements.append(f'{eid} TRANSP QUAD4 {n1} {n2} {n3} {n4} MAT 1 TYPE Std')
            eid += 1

    # Boundary nodes: all nodes on the exterior boundary of the L
    # The L-domain boundary consists of:
    # - Bottom edge: y=-a, x in [-a, 0] (j=0, i=0..n)
    # - Left edge of bottom-right cutout: x=0, y in [-a, 0] (i=n, j=0..n)
    # - Bottom edge of top-right: y=0, x in [0, a] (j=n, i=n..2n)
    # - Right edge: x=a, y in [0, a] (i=2n, j=n..2n)
    # - Top edge: y=a, x in [-a, a] (j=2n, i=0..2n)
    # - Left edge: x=-a, y in [-a, a] (i=0, j=0..2n)
    boundary_nodes = set()
    # Bottom: y=-a, x in [-a, 0]
    for i in range(n + 1):
        if (i, 0) in node_map:
            boundary_nodes.add(node_map[(i, 0)])
    # Re-entrant vertical: x=0, y in [-a, 0]
    for j in range(n + 1):
        if (n, j) in node_map:
            boundary_nodes.add(node_map[(n, j)])
    # Re-entrant horizontal: y=0, x in [0, a]
    for i in range(n, nn + 1):
        if (i, n) in node_map:
            boundary_nodes.add(node_map[(i, n)])
    # Right: x=a, y in [0, a]
    for j in range(n, nn + 1):
        if (nn, j) in node_map:
            boundary_nodes.add(node_map[(nn, j)])
    # Top: y=a, x in [-a, a]
    for i in range(nn + 1):
        if (i, nn) in node_map:
            boundary_nodes.add(node_map[(i, nn)])
    # Left: x=-a, y in [-a, a]
    for j in range(nn + 1):
        if (0, j) in node_map:
            boundary_nodes.add(node_map[(0, j)])

    all_nodes = list(range(1, nid))

    return {
        "nodes": nodes,
        "elements": elements,
        "node_map": node_map,
        "boundary_nodes": sorted(boundary_nodes),
        "all_nodes": all_nodes,
        "n_nodes": nid - 1,
        "n_elements": len(elements),
    }


def matched_l_domain_poisson_input(n=None, *, half_side=None, diffusivity=None, u_boundary=None, source=None,
                                   timestep=None, numstep=None) -> str:
    """Poisson -D Δu = f on the L-domain [-a,a]²\\[0,a]×[-a,0] (a = half_side), u = u_boundary on ∂Ω.

    Matches FEniCS (Gmsh L-domain) and deal.II (hyper_L) setup.
    """
    n = _count(n, "n")
    half_side = _given(half_side, "half_side")
    diffusivity, source = _given(diffusivity, "diffusivity"), _given(source, "source")
    u_boundary = _given(u_boundary, "u_boundary")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    mesh = generate_l_domain_mesh(n, half_side) if _known(n) else None
    a = half_side

    yaml = _settings(["SOLVERTYPE linear_full (one linear solve per step)", "SOLVER 1 UMFPACK (a direct solve)"])
    yaml += f'''TITLE:
  - "Poisson on L-domain — cross-solver benchmark"
PROBLEM SIZE:
  DIM: 2
PROBLEM TYPE:
  PROBLEMTYPE: "Scalar_Transport"
SCALAR TRANSPORT DYNAMIC:
  TIMEINTEGR: "Stationary"
  SOLVERTYPE: "linear_full"
  VELOCITYFIELD: "zero"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {numstep * timestep}
  LINEAR_SOLVER: 1
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "direct"
MATERIALS:
  - MAT: 1
    MAT_scatra:
      DIFFUSIVITY: {diffusivity}
DESIGN LINE DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{u_boundary}]
    FUNCT: [0]
DESIGN SURF NEUMANN CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{source}]
    FUNCT: [0]
'''

    node_rule = [f'one line per node, "NODE k COORD x y 0.0": the grid nodes x = -{a} + i*{a}/{n}, '
                 f'y = -{a} + j*{a}/{n} (i, j = 0 .. 2*{n}) that belong to a cell, numbered row by row from 1']
    cell_rule = [f'one line per cell, "e TRANSP QUAD4 n1 n2 n3 n4 MAT 1 TYPE Std": the grid cells outside the cut '
                 f'quadrant (i >= {n} and j < {n}), row by row, nodes counter-clockwise from the lower-left one']
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("TRANSPORT ELEMENTS", _get(mesh, "elements"), "transport_elements", cell_rule)

    # All boundary nodes go to DLINE 1 (Dirichlet)
    yaml += _section("DLINE-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DLINE 1" for nid in mesh["boundary_nodes"]],
                     "dline_node_topology",
                     _topo_rule("DLINE", [(1, "every node on the boundary of the L")]))

    # All nodes on DSURFACE 1 for the source
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DSURFACE 1" for nid in mesh["all_nodes"]],
                     "dsurf_node_topology", _topo_rule("DSURFACE", [(1, "every node")]))

    return yaml


def generate_hex8_cube(nx: int, ny: int, nz: int,
                       lx, ly, lz,
                       element_section: str = "TRANSPORT",
                       element_type: str = "TRANSP HEX8",
                       element_suffix: str = "MAT 1 TYPE Std"):
    """Generate inline HEX8 mesh on [0,lx]×[0,ly]×[0,lz] (nx, ny, nz: given counts).

    Returns dict with nodes (None when an extent is a placeholder), elements, boundary node sets, etc.
    """
    nodes = [] if _known(lx, ly, lz) else None
    node_grid = {}
    nid = 1
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                if nodes is not None:
                    x = i * lx / nx
                    y = j * ly / ny
                    z = k * lz / nz
                    nodes.append(f'NODE {nid} COORD {float(x)!r} {float(y)!r} {float(z)!r}')
                node_grid[(i, j, k)] = nid
                nid += 1

    elements = []
    eid = 1
    elem_section = element_section.upper()
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                n1 = node_grid[(i, j, k)]
                n2 = node_grid[(i+1, j, k)]
                n3 = node_grid[(i+1, j+1, k)]
                n4 = node_grid[(i, j+1, k)]
                n5 = node_grid[(i, j, k+1)]
                n6 = node_grid[(i+1, j, k+1)]
                n7 = node_grid[(i+1, j+1, k+1)]
                n8 = node_grid[(i, j+1, k+1)]
                elements.append(
                    f'{eid} {element_type} {n1} {n2} {n3} {n4} {n5} {n6} {n7} {n8} {element_suffix}')
                eid += 1

    # Boundary nodes: all nodes on any face of the cube
    boundary_nodes = set()
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                if i == 0 or i == nx or j == 0 or j == ny or k == 0 or k == nz:
                    boundary_nodes.add(node_grid[(i, j, k)])

    all_nodes = list(range(1, nid))

    return {
        "nodes": nodes,
        "elements": elements,
        "node_grid": node_grid,
        "boundary_nodes": sorted(boundary_nodes),
        "all_nodes": all_nodes,
        "n_nodes": nid - 1,
        "n_elements": len(elements),
        "geometry_section": f"{elem_section} ELEMENTS",
    }


def _box(nx, ny, nz, lx, ly, lz, element_section, element_type, element_suffix):
    """The HEX8 mesh dict when the counts are given, else None (nodes None when an extent is a placeholder)."""
    if not _known(nx, ny, nz):
        return None
    return generate_hex8_cube(nx, ny, nz, lx, ly, lz, element_section=element_section,
                              element_type=element_type, element_suffix=element_suffix)


def _faces(mesh, nx, which):
    """The node ids of the faces x = 0 (which "left") or x = lx ("right") of a HEX8 mesh, None without a mesh."""
    if mesh is None:
        return None
    a = 0 if which == "left" else nx
    return sorted(nid for (i, j, k), nid in mesh["node_grid"].items() if i == a)


def matched_poisson_3d_input(n=None, *, lx=None, ly=None, lz=None, diffusivity=None, u_boundary=None, source=None,
                             timestep=None, numstep=None) -> str:
    """Poisson -D Δu = f on [0,lx]×[0,ly]×[0,lz], u = u_boundary on ∂Ω. Matches FEniCS/deal.II 3D setup."""
    n = _count(n, "n")
    lx, ly, lz = _given(lx, "lx"), _given(ly, "ly"), _given(lz, "lz")
    diffusivity, source = _given(diffusivity, "diffusivity"), _given(source, "source")
    u_boundary = _given(u_boundary, "u_boundary")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    etype, esuffix = "TRANSP HEX8", "MAT 1 TYPE Std"
    mesh = _box(n, n, n, lx, ly, lz, "TRANSPORT", etype, esuffix)
    node_rule, cell_rule = _hex_rules(n, n, n, lx, ly, lz, etype, esuffix)

    yaml = _settings(["SOLVERTYPE linear_full (one linear solve per step)", "SOLVER 1 UMFPACK (a direct solve)"])
    yaml += f'''TITLE:
  - "Poisson 3D on [0,lx]×[0,ly]×[0,lz] — cross-solver benchmark"
PROBLEM SIZE:
  DIM: 3
PROBLEM TYPE:
  PROBLEMTYPE: "Scalar_Transport"
SCALAR TRANSPORT DYNAMIC:
  TIMEINTEGR: "Stationary"
  SOLVERTYPE: "linear_full"
  VELOCITYFIELD: "zero"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {numstep * timestep}
  LINEAR_SOLVER: 1
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "direct"
MATERIALS:
  - MAT: 1
    MAT_scatra:
      DIFFUSIVITY: {diffusivity}
DESIGN SURF DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{u_boundary}]
    FUNCT: [0]
DESIGN VOL NEUMANN CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{source}]
    FUNCT: [0]
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("TRANSPORT ELEMENTS", _get(mesh, "elements"), "transport_elements", cell_rule)

    # All boundary nodes on DSURFACE 1 (Dirichlet)
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DSURFACE 1" for nid in mesh["boundary_nodes"]],
                     "dsurf_node_topology",
                     _topo_rule("DSURFACE", [(1, f"every node on the boundary (a = 0 or {n}, b = 0 or {n}, "
                                                 f"c = 0 or {n})")]))

    # All nodes in DVOL 1 for the volumetric source
    yaml += _section("DVOL-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DVOLUME 1" for nid in mesh["all_nodes"]],
                     "dvol_node_topology", _topo_rule("DVOLUME", [(1, "every node")]))

    return yaml


_TSI_ONEWAY_SETTINGS = [
    "STRUCTURAL DYNAMIC TOLDISP and TOLRES (the Newton stop), MAXITER (the Newton iteration cap), PREDICT TangDis "
    "(the Newton predictor)",
    "TSI DYNAMIC ITEMAX 1 (one pass of the one-way coupling per step)",
    "SOLVER 1 and 2 UMFPACK (direct solves)",
    "INTERVAL_STEPS 1 (output every step)"]


def matched_tsi_oneway_input(
    nx=None, ny=None, nz=None,
    lx=None, ly=None, lz=None,
    E=None, nu=None, alpha=None,
    T_left=None, T_right=None, T_ref=None,
    conductivity=None, capacity=None,
    density=None, *,
    timestep=None, numstep=None,
    u_left_x=None, u_left_y=None, u_left_z=None, T_init=None,
) -> str:
    """Generate 4C TSI one-way input: thermal expansion of a heated beam.

    3D beam [0,lx]x[0,ly]x[0,lz] with SOLIDSCATRA HEX8 elements.
    Thermal BCs: T_left on x=0, T_right on x=lx, insulated elsewhere.
    Structural BCs: the x=0 face held at (u_left_x, u_left_y, u_left_z).
    TSI one-way: thermal -> structural (no reverse coupling).

    Used for cross-solver coupling: FEniCS computes temperature, 4C computes
    structural response via native TSI with the same thermal BCs.
    """
    nx, ny, nz = _count(nx, "nx"), _count(ny, "ny"), _count(nz, "nz")
    lx, ly, lz = _given(lx, "lx"), _given(ly, "ly"), _given(lz, "lz")
    E, nu, alpha = _given(E, "E"), _given(nu, "nu"), _given(alpha, "alpha")
    T_left, T_right, T_ref = _given(T_left, "T_left"), _given(T_right, "T_right"), _given(T_ref, "T_ref")
    conductivity, capacity = _given(conductivity, "conductivity"), _given(capacity, "capacity")
    density = _given(density, "density")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    u_left_x, u_left_y, u_left_z = (_given(u_left_x, "u_left_x"), _given(u_left_y, "u_left_y"),
                                    _given(u_left_z, "u_left_z"))
    maxtime = numstep * timestep
    etype, esuffix = "SOLIDSCATRA HEX8", "MAT 1 KINEM linear TYPE Undefined"
    mesh = _box(nx, ny, nz, lx, ly, lz, "STRUCTURE", etype, esuffix)
    node_rule, cell_rule = _hex_rules(nx, ny, nz, lx, ly, lz, etype, esuffix)

    # Face node sets for boundary conditions
    left_face = _faces(mesh, nx, "left")
    right_face = _faces(mesh, nx, "right")

    # Temperature function expression for INITIALFIELD
    T_init = _given(T_init, "T_init")

    yaml = _settings(_TSI_ONEWAY_SETTINGS)
    yaml += f'''TITLE:
  - "TSI one-way: thermal expansion — cross-solver coupling benchmark"
PROBLEM SIZE:
  DIM: 3
PROBLEM TYPE:
  PROBLEMTYPE: "Thermo_Structure_Interaction"
STRUCTURAL DYNAMIC:
  INT_STRATEGY: Standard
  DYNAMICTYPE: "Statics"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {maxtime}
  TOLDISP: 1e-8
  TOLRES: 1e-8
  MAXITER: 10
  LINEAR_SOLVER: 2
  PREDICT: TangDis
THERMAL DYNAMIC:
  INITIALFIELD: "field_by_function"
  INITFUNCNO: 1
  TIMESTEP: {timestep}
  MAXTIME: {maxtime}
  LINEAR_SOLVER: 1
TSI DYNAMIC:
  COUPALGO: "tsi_oneway"
  MAXTIME: {maxtime}
  TIMESTEP: {timestep}
  ITEMAX: 1
# COUPVARIABLE Temperature = one-way direction thermo -> structure
# (thermal strain loads the structure). The 4C DEFAULT is Displacement
# (structure -> thermo): with the default, these one-way decks ran to
# rc=0 but produced ZERO displacement — silently wrong physics
# (verified live against a built 4C binary).
TSI DYNAMIC/PARTITIONED:
  COUPVARIABLE: "Temperature"
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Thermal_Solver"
SOLVER 2:
  SOLVER: "UMFPACK"
  NAME: "Structure_Solver"
MATERIALS:
  - MAT: 1
    MAT_Struct_ThermoStVenantK:
      YOUNGNUM: 1
      YOUNG: [{E}]
      NUE: {nu}
      DENS: {density}
      THEXPANS: {alpha}
      INITTEMP: {T_ref}
      THERMOMAT: 2
  - MAT: 2
    MAT_Fourier:
      CAPA: {capacity}
      CONDUCT:
        constant: [{conductivity}]
CLONING MATERIAL MAP:
  - SRC_FIELD: "structure"
    SRC_MAT: 1
    TAR_FIELD: "thermo"
    TAR_MAT: 2
FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{T_init}"
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/STRUCTURE:
  OUTPUT_STRUCTURE: true
  DISPLACEMENT: true
DESIGN SURF THERMO DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_left}]
    FUNCT: [0]
  - E: 2
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_right}]
    FUNCT: [0]
DESIGN SURF DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [1, 1, 1]
    VAL: [{u_left_x}, {u_left_y}, {u_left_z}]
    FUNCT: [0, 0, 0]
'''

    # Node coordinates
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("STRUCTURE ELEMENTS", _get(mesh, "elements"), "structure_elements", cell_rule)

    # Surface topology: DSURFACE 1 = left face, DSURFACE 2 = right face
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else ([f"NODE {nid} DSURFACE 1" for nid in left_face]
                                                + [f"NODE {nid} DSURFACE 2" for nid in right_face]),
                     "dsurf_node_topology",
                     _topo_rule("DSURFACE", [(1, "the nodes with a = 0 (x = 0)"), (2, f"a = {nx} (x = {lx})")]))

    return yaml


def matched_elasticity_input(nx=None, ny=None, E=None, nu=None, lx=None, ly=None, *, rho=None,
                             u_left_x=None, u_left_y=None, fy=None, timestep=None, numstep=None) -> str:
    """Cantilever beam lx×ly: the left edge held at (u_left_x, u_left_y), body force (0, fy). Matches FEniCS/deal.II.

    Uses KINEM linear (small-strain St. Venant-Kirchhoff) so that
    the 4C result matches the linear-elasticity formulations the
    FEniCS / deal.II / NGSolve / scikit-fem cantilever tests use.
    With KINEM nonlinear (finite-strain) a slender beam's deflection
    diverged from the linear answer (audit 2026-06-01).
    """
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    E, nu = _given(E, "E"), _given(nu, "nu")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    rho, fy = _given(rho, "rho"), _given(fy, "fy")
    u_left_x, u_left_y = _given(u_left_x, "u_left_x"), _given(u_left_y, "u_left_y")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    mesh = _rect(nx, ny, lx, ly, "STRUCTURE", STRUCT_QUAD4_TYPE, STRUCT_QUAD4_SUFFIX_LINEAR)
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, STRUCT_QUAD4_TYPE, STRUCT_QUAD4_SUFFIX_LINEAR)

    yaml = _settings(["TOLDISP and TOLRES (the Newton stop)", "MAXITER (the Newton iteration cap)",
                      "PREDICT TangDis (the Newton predictor)", "SOLVER 1 UMFPACK (a direct solve)",
                      "INTERVAL_STEPS 1 (output every step)"])
    yaml += f'''TITLE:
  - "Cantilever {lx}x{ly} — cross-solver benchmark"
PROBLEM SIZE:
  DIM: 2
PROBLEM TYPE:
  PROBLEMTYPE: "Structure"
STRUCTURAL DYNAMIC:
  INT_STRATEGY: Standard
  DYNAMICTYPE: "Statics"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {numstep * timestep}
  TOLDISP: 1e-8
  TOLRES: 1e-8
  # KINEM nonlinear (St. Venant-Kirchhoff finite strain) needs
  # > 2 Newton iters for moderate body loads. With MAXITER=2
  # NOX hits the StatusTest::MaxIters threshold and 4C aborts
  # with MPI_Abort(1), in FourC::Solid::Nln::SOLVER::Nox::solve().
  MAXITER: 20
  LINEAR_SOLVER: 1
  PREDICT: TangDis
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "direct"
MATERIALS:
  - MAT: 1
    MAT_Struct_StVenantKirchhoff:
      YOUNG: {E}
      NUE: {nu}
      DENS: {rho}
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/STRUCTURE:
  OUTPUT_STRUCTURE: true
  DISPLACEMENT: true
'''

    # Dirichlet: hold each left-edge node individually via DNODE
    if mesh is None:
        yaml += ("DESIGN POINT DIRICH CONDITIONS:\n"
                 f"  # one entry per node k = 1 .. {ny} + 1 of the left edge (DNODE k): - E: k, NUMDOF: 3, "
                 f"ONOFF: [1, 1, 0], VAL: [{u_left_x}, {u_left_y}, 0.0], FUNCT: [0, 0, 0]\n"
                 f"  {derived('left_edge_point_conditions', MARKUP)}\n")
    else:
        yaml += 'DESIGN POINT DIRICH CONDITIONS:\n'
        for i in range(len(mesh["left_nodes"])):
            yaml += f'''  - E: {i+1}
    NUMDOF: 3
    ONOFF: [1, 1, 0]
    VAL: [{u_left_x}, {u_left_y}, 0.0]
    FUNCT: [0, 0, 0]
'''

    # Body force via surface Neumann
    yaml += f'''DESIGN SURF NEUMANN CONDITIONS:
  - E: 1
    NUMDOF: 6
    ONOFF: [0, 1, 0, 0, 0, 0]
    VAL: [0.0, {fy}, 0.0, 0.0, 0.0, 0.0]
    FUNCT: [0, 0, 0, 0, 0, 0]
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("STRUCTURE ELEMENTS", _get(mesh, "elements"), "structure_elements", cell_rule)
    yaml += _section("DNODE-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DNODE {i+1}" for i, nid in enumerate(mesh["left_nodes"])],
                     "dnode_node_topology",
                     _topo_rule("DNODE", [("k", f"the k-th node of the left edge, a = 0, b = k - 1 "
                                                f"(k = 1 .. {ny} + 1)")]))
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DSURFACE 1" for nid in mesh["all_nodes"]],
                     "dsurf_node_topology", _topo_rule("DSURFACE", [(1, "every node")]))

    return yaml


def generate_l_domain_hex8(n: int, lz, half_side,
                           element_type: str = "SOLIDSCATRA HEX8",
                           element_suffix: str = "MAT 1 KINEM linear TYPE Undefined"):
    """Generate 3D L-shaped domain by extruding the 2D L-domain in z.

    L-domain: [-a,a]^2 \\ [0,a]x[-a,0] (a = half_side), extruded to thickness lz.
    Uses HEX8 elements (SOLIDSCATRA for TSI or SOLID for pure structure).

    Returns dict with nodes (None when lz or half_side is a placeholder), elements, face node sets, all_nodes, etc.
    """
    nn = 2 * n
    used_nodes_2d = set()
    for j in range(nn):
        for i in range(nn):
            if i >= n and j < n:
                continue
            used_nodes_2d.update([(i, j), (i+1, j), (i+1, j+1), (i, j+1)])

    nz = max(n // 2, 1)      # the extrusion's layer count follows from n (a rule of this mesh, not a value)
    known = _known(lz, half_side)
    if known:
        dx = 2 * half_side / nn
        dy = 2 * half_side / nn
        dz = lz / nz

    node_map = {}
    nid = 1
    nodes = [] if known else None
    for k in range(nz + 1):
        for j in range(nn + 1):
            for i in range(nn + 1):
                if (i, j) in used_nodes_2d:
                    node_map[(i, j, k)] = nid
                    if known:
                        x = -half_side + i * dx
                        y = -half_side + j * dy
                        z = k * dz
                        nodes.append(f'NODE {nid} COORD {float(x)!r} {float(y)!r} {float(z)!r}')
                    nid += 1

    elements = []
    eid = 1
    for k in range(nz):
        for j in range(nn):
            for i in range(nn):
                if i >= n and j < n:
                    continue
                n1 = node_map[(i, j, k)]
                n2 = node_map[(i+1, j, k)]
                n3 = node_map[(i+1, j+1, k)]
                n4 = node_map[(i, j+1, k)]
                n5 = node_map[(i, j, k+1)]
                n6 = node_map[(i+1, j, k+1)]
                n7 = node_map[(i+1, j+1, k+1)]
                n8 = node_map[(i, j+1, k+1)]
                elements.append(
                    f'{eid} {element_type} {n1} {n2} {n3} {n4} '
                    f'{n5} {n6} {n7} {n8} {element_suffix}')
                eid += 1

    left_face = sorted({node_map[(0, j, k)]
                        for j in range(nn + 1) for k in range(nz + 1)
                        if (0, j) in used_nodes_2d})
    top_face = sorted({node_map[(i, nn, k)]
                       for i in range(nn + 1) for k in range(nz + 1)
                       if (i, nn) in used_nodes_2d})
    bottom_face = sorted({node_map[(i, 0, k)]
                          for i in range(n + 1) for k in range(nz + 1)
                          if (i, 0) in used_nodes_2d})
    right_face = sorted({node_map[(nn, j, k)]
                         for j in range(n, nn + 1) for k in range(nz + 1)
                         if (nn, j) in used_nodes_2d})

    all_nodes = list(range(1, nid))

    return {
        "nodes": nodes,
        "elements": elements,
        "node_map": node_map,
        "left_face": left_face,
        "right_face": right_face,
        "top_face": top_face,
        "bottom_face": bottom_face,
        "all_nodes": all_nodes,
        "n_nodes": nid - 1,
        "n_elements": len(elements),
    }


def matched_l_bracket_tsi_input(
    n=None, lz=None,
    E=None, nu=None, alpha=None,
    T_hot=None, T_cold=None, T_ref=None,
    conductivity=None, capacity=None, density=None, *,
    half_side=None, timestep=None, numstep=None,
    u_left_x=None, u_left_y=None, u_left_z=None,
) -> str:
    """Generate 4C TSI one-way input on L-shaped bracket.

    Demonstrates thermal stress concentration at the re-entrant corner.
    Thermal BCs: T_hot on left face (x=-a), T_cold on right face (x=a).
    Structural BCs: the left face (x=-a) held at (u_left_x, u_left_y, u_left_z).
    """
    n, lz = _count(n, "n"), _given(lz, "lz")
    half_side = _given(half_side, "half_side")
    E, nu, alpha = _given(E, "E"), _given(nu, "nu"), _given(alpha, "alpha")
    T_hot, T_cold, T_ref = _given(T_hot, "T_hot"), _given(T_cold, "T_cold"), _given(T_ref, "T_ref")
    conductivity, capacity = _given(conductivity, "conductivity"), _given(capacity, "capacity")
    density = _given(density, "density")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    u_left_x, u_left_y, u_left_z = (_given(u_left_x, "u_left_x"), _given(u_left_y, "u_left_y"),
                                    _given(u_left_z, "u_left_z"))
    maxtime = numstep * timestep
    mesh = generate_l_domain_hex8(
        n=n, lz=lz, half_side=half_side,
        element_type="SOLIDSCATRA HEX8",
        element_suffix="MAT 1 KINEM linear TYPE Undefined",
    ) if _known(n) else None

    t_expr = f"{T_hot} + ({T_cold} - {T_hot}) * (x + {half_side}) / {2 * half_side}"

    yaml = _settings(_TSI_ONEWAY_SETTINGS)
    yaml += f'''TITLE:
  - "L-bracket TSI: thermal stress concentration — cross-solver benchmark"
PROBLEM SIZE:
  DIM: 3
PROBLEM TYPE:
  PROBLEMTYPE: "Thermo_Structure_Interaction"
STRUCTURAL DYNAMIC:
  INT_STRATEGY: Standard
  DYNAMICTYPE: "Statics"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {maxtime}
  TOLDISP: 1e-8
  TOLRES: 1e-8
  MAXITER: 10
  LINEAR_SOLVER: 2
  PREDICT: TangDis
THERMAL DYNAMIC:
  INITIALFIELD: "field_by_function"
  INITFUNCNO: 1
  TIMESTEP: {timestep}
  MAXTIME: {maxtime}
  LINEAR_SOLVER: 1
TSI DYNAMIC:
  COUPALGO: "tsi_oneway"
  MAXTIME: {maxtime}
  TIMESTEP: {timestep}
  ITEMAX: 1
# COUPVARIABLE Temperature = one-way direction thermo -> structure
# (thermal strain loads the structure). The 4C DEFAULT is Displacement
# (structure -> thermo): with the default, these one-way decks ran to
# rc=0 but produced ZERO displacement — silently wrong physics
# (verified live against a built 4C binary).
TSI DYNAMIC/PARTITIONED:
  COUPVARIABLE: "Temperature"
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Thermal_Solver"
SOLVER 2:
  SOLVER: "UMFPACK"
  NAME: "Structure_Solver"
MATERIALS:
  - MAT: 1
    MAT_Struct_ThermoStVenantK:
      YOUNGNUM: 1
      YOUNG: [{E}]
      NUE: {nu}
      DENS: {density}
      THEXPANS: {alpha}
      INITTEMP: {T_ref}
      THERMOMAT: 2
  - MAT: 2
    MAT_Fourier:
      CAPA: {capacity}
      CONDUCT:
        constant: [{conductivity}]
CLONING MATERIAL MAP:
  - SRC_FIELD: "structure"
    SRC_MAT: 1
    TAR_FIELD: "thermo"
    TAR_MAT: 2
FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{t_expr}"
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/STRUCTURE:
  OUTPUT_STRUCTURE: true
  DISPLACEMENT: true
DESIGN SURF THERMO DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_hot}]
    FUNCT: [0]
  - E: 2
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_cold}]
    FUNCT: [0]
DESIGN SURF DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [1, 1, 1]
    VAL: [{u_left_x}, {u_left_y}, {u_left_z}]
    FUNCT: [0, 0, 0]
'''

    a = half_side
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates",
                     [f'one line per node, "NODE k COORD x y z": the L-domain grid x = -{a} + i*{a}/{n}, '
                      f'y = -{a} + j*{a}/{n} (i, j = 0 .. 2*{n}, nodes that belong to a cell) in max({n} // 2, 1) '
                      f'layers z = l*{lz}/max({n} // 2, 1), numbered layer by layer and row by row from 1'])
    yaml += _section("STRUCTURE ELEMENTS", _get(mesh, "elements"), "structure_elements",
                     [f'one line per cell, "e SOLIDSCATRA HEX8 n1 .. n8 MAT 1 KINEM linear TYPE Undefined": the '
                      f'L-domain cells (outside i >= {n} and j < {n}) of every layer'])
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else ([f"NODE {nid} DSURFACE 1" for nid in mesh["left_face"]]
                                                + [f"NODE {nid} DSURFACE 2" for nid in mesh["right_face"]]),
                     "dsurf_node_topology",
                     _topo_rule("DSURFACE", [(1, f"the nodes at x = -{a}"), (2, f"the nodes at x = {a}")]))

    return yaml


def matched_heat_transient_input(nx=None, ny=None,
                                 T_left=None,
                                 T_right=None,
                                 numstep=None,
                                 timestep=None,
                                 theta: float = 0.66, *,
                                 lx=None, ly=None, diffusivity=None, T_init=None) -> str:
    """Transient heat conduction on [0,lx]×[0,ly] with One-Step-Theta.

    Same setup as matched_heat_input (T_left / T_right Dirichlet ends)
    but integrates the parabolic problem for `numstep` steps from a
    the initial field T_init (a value: an expression in x, y), so the catalog's heat_transient_2d variant is
    actually transient instead of routing to the stationary solve.
    theta is a setting (the One-Step-Theta scheme), not a problem value.
    """
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    T_left, T_right = _given(T_left, "T_left"), _given(T_right, "T_right")
    diffusivity = _given(diffusivity, "diffusivity")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    T_init = _given(T_init, "T_init")
    etype, esuffix = "TRANSP QUAD4", "MAT 1 TYPE Std"
    mesh = _rect(nx, ny, lx, ly, "TRANSPORT", etype, esuffix)
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, etype, esuffix)

    yaml = _settings([f"THETA {theta} (One-Step-Theta's theta, the time scheme: theta = 1/2 is Crank-Nicolson, "
                      f"Crank & Nicolson 1947; theta = 1 is backward Euler)",
                      "SOLVERTYPE linear_full (one linear solve per step)", "SOLVER 1 UMFPACK (a direct solve)"])
    yaml += f'''TITLE:
  - "Transient heat conduction — One-Step-Theta"
PROBLEM SIZE:
  DIM: 2
PROBLEM TYPE:
  PROBLEMTYPE: "Scalar_Transport"
SCALAR TRANSPORT DYNAMIC:
  TIMEINTEGR: "One_Step_Theta"
  THETA: {theta}
  SOLVERTYPE: "linear_full"
  VELOCITYFIELD: "zero"
  INITIALFIELD: "field_by_function"
  INITFUNCNO: 1
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {numstep * timestep}
  LINEAR_SOLVER: 1
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "direct"
MATERIALS:
  - MAT: 1
    MAT_scatra:
      DIFFUSIVITY: {diffusivity}
FUNCT1:
  - SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{T_init}"
DESIGN LINE DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_left}]
    FUNCT: [0]
  - E: 2
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_right}]
    FUNCT: [0]
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("TRANSPORT ELEMENTS", _get(mesh, "elements"), "transport_elements", cell_rule)
    yaml += _section(
        "DLINE-NODE TOPOLOGY",
        None if mesh is None else ([f"NODE {nid} DLINE 1" for nid in mesh["left_nodes"]]
                                   + [f"NODE {nid} DLINE 2" for nid in mesh["right_nodes"]]),
        "dline_node_topology",
        _topo_rule("DLINE", [(1, "the nodes with a = 0 (x = 0)"), (2, f"a = {nx} (x = {lx})")]))

    return yaml


def matched_elasticity_genalpha_input(nx=None, ny=None,
                                      E=None, nu=None,
                                      dens=None,
                                      numstep=None,
                                      timestep=None,
                                      lx=None,
                                      ly=None, *,
                                      u_left_x=None, u_left_y=None, fy=None,
                                      u_init_x=None, u_init_y=None, v_init_x=None, v_init_y=None) -> str:
    """Transient cantilever under a sudden body load (0, fy), GenAlpha, from the initial displacement (u_init_x,
    u_init_y) and velocity (v_init_x, v_init_y), values (expressions in x, y).

    Same cantilever geometry as matched_elasticity_input, but
    DYNAMICTYPE GenAlpha with non-zero density so the structural
    inertia matters — the catalog's structural_dynamics/genalpha_2d
    variant gets a real transient instead of the placeholder
    template (which aborted in 4C's MatchTree, probe 2026-06-12).
    """
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    E, nu, dens = _given(E, "E"), _given(nu, "nu"), _given(dens, "dens")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    u_left_x, u_left_y, fy = _given(u_left_x, "u_left_x"), _given(u_left_y, "u_left_y"), _given(fy, "fy")
    u_init_x, u_init_y = _given(u_init_x, "u_init_x"), _given(u_init_y, "u_init_y")
    v_init_x, v_init_y = _given(v_init_x, "v_init_x"), _given(v_init_y, "v_init_y")
    mesh = _rect(nx, ny, lx, ly, "STRUCTURE", STRUCT_QUAD4_TYPE, STRUCT_QUAD4_SUFFIX_LINEAR)
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, STRUCT_QUAD4_TYPE, STRUCT_QUAD4_SUFFIX_LINEAR)

    yaml = _settings(["DYNAMICTYPE GenAlpha with 4C's default coefficients (the generalized-alpha method, Chung & "
                      "Hulbert 1993)", "TOLDISP and TOLRES (the Newton stop)", "MAXITER (the Newton iteration cap)",
                      "SOLVER 1 UMFPACK (a direct solve)", "INTERVAL_STEPS 1 (output every step)"])
    yaml += f'''TITLE:
  - "Cantilever {lx}x{ly} transient — GenAlpha"
PROBLEM SIZE:
  DIM: 2
PROBLEM TYPE:
  PROBLEMTYPE: "Structure"
STRUCTURAL DYNAMIC:
  INT_STRATEGY: Standard
  DYNAMICTYPE: "GenAlpha"
  INITIALDISP: "displacement_by_function"
  STARTFUNCNO: 1
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {numstep * timestep}
  TOLDISP: 1e-8
  TOLRES: 1e-8
  MAXITER: 20
  LINEAR_SOLVER: 1
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "direct"
MATERIALS:
  - MAT: 1
    MAT_Struct_StVenantKirchhoff:
      YOUNG: {E}
      NUE: {nu}
      DENS: {dens}
FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{u_init_x}"
  - COMPONENT: 1
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{u_init_y}"
FUNCT2:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{v_init_x}"
  - COMPONENT: 1
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{v_init_y}"
DESIGN SURF INITIAL FIELD CONDITIONS:
  - E: 1
    FIELD: "Velocity"
    FUNCT: 2
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/STRUCTURE:
  OUTPUT_STRUCTURE: true
  DISPLACEMENT: true
'''

    if mesh is None:
        yaml += ("DESIGN POINT DIRICH CONDITIONS:\n"
                 f"  # one entry per node k = 1 .. {ny} + 1 of the left edge (DNODE k): - E: k, NUMDOF: 3, "
                 f"ONOFF: [1, 1, 0], VAL: [{u_left_x}, {u_left_y}, 0.0], FUNCT: [0, 0, 0]\n"
                 f"  {derived('left_edge_point_conditions', MARKUP)}\n")
    else:
        yaml += 'DESIGN POINT DIRICH CONDITIONS:\n'
        for i in range(len(mesh["left_nodes"])):
            yaml += f'''  - E: {i+1}
    NUMDOF: 3
    ONOFF: [1, 1, 0]
    VAL: [{u_left_x}, {u_left_y}, 0.0]
    FUNCT: [0, 0, 0]
'''

    yaml += f'''DESIGN SURF NEUMANN CONDITIONS:
  - E: 1
    NUMDOF: 6
    ONOFF: [0, 1, 0, 0, 0, 0]
    VAL: [0.0, {fy}, 0.0, 0.0, 0.0, 0.0]
    FUNCT: [0, 0, 0, 0, 0, 0]
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("STRUCTURE ELEMENTS", _get(mesh, "elements"), "structure_elements", cell_rule)
    yaml += _section("DNODE-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DNODE {i+1}" for i, nid in enumerate(mesh["left_nodes"])],
                     "dnode_node_topology",
                     _topo_rule("DNODE", [("k", f"the k-th node of the left edge, a = 0, b = k - 1 "
                                                f"(k = 1 .. {ny} + 1)")]))
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DSURFACE 1" for nid in mesh["all_nodes"]],
                     "dsurf_node_topology", _topo_rule("DSURFACE", [(1, "every node")]))

    return yaml


def matched_elasticity_3d_nonlinear_input(n=None,
                                          E=None,
                                          nu=None,
                                          load=None, *,
                                          lx=None, ly=None, lz=None, rho=None,
                                          u_left_x=None, u_left_y=None, u_left_z=None,
                                          timestep=None, numstep=None) -> str:
    """3D block [0,lx]×[0,ly]×[0,lz] under a transverse traction, St. Venant-Kirchhoff, KINEM nonlinear.

    Left face (x=0) held at (u_left_x, u_left_y, u_left_z), right face (x=lx) loaded in y by `load`.
    Small n^3 HEX8 mesh so the nonlinear Newton solve completes in
    seconds. Gives the catalog's solid_mechanics/nonlinear_3d
    variant a real finite-strain solve instead of the placeholder
    template (probe 2026-06-12: MatchTree abort).
    """
    n = _count(n, "n")
    E, nu, load = _given(E, "E"), _given(nu, "nu"), _given(load, "load")
    lx, ly, lz = _given(lx, "lx"), _given(ly, "ly"), _given(lz, "lz")
    rho = _given(rho, "rho")
    u_left_x, u_left_y, u_left_z = (_given(u_left_x, "u_left_x"), _given(u_left_y, "u_left_y"),
                                    _given(u_left_z, "u_left_z"))
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    etype, esuffix = "SOLID HEX8", "MAT 1 KINEM nonlinear"
    mesh = _box(n, n, n, lx, ly, lz, "STRUCTURE", etype, esuffix)
    node_rule, cell_rule = _hex_rules(n, n, n, lx, ly, lz, etype, esuffix)

    # Face node sets from the structured grid
    left_face = _faces(mesh, n, "left")
    right_face = _faces(mesh, n, "right")

    yaml = _settings(["TOLDISP and TOLRES (the Newton stop)", "MAXITER (the Newton iteration cap)",
                      "PREDICT TangDis (the Newton predictor)", "SOLVER 1 UMFPACK (a direct solve)",
                      "INTERVAL_STEPS 1 (output every step)"])
    yaml += f'''TITLE:
  - "3D block nonlinear elasticity — finite strain"
PROBLEM SIZE:
  DIM: 3
PROBLEM TYPE:
  PROBLEMTYPE: "Structure"
STRUCTURAL DYNAMIC:
  INT_STRATEGY: Standard
  DYNAMICTYPE: "Statics"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {numstep * timestep}
  TOLDISP: 1e-8
  TOLRES: 1e-8
  MAXITER: 20
  LINEAR_SOLVER: 1
  PREDICT: TangDis
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "direct"
MATERIALS:
  - MAT: 1
    MAT_Struct_StVenantKirchhoff:
      YOUNG: {E}
      NUE: {nu}
      DENS: {rho}
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/STRUCTURE:
  OUTPUT_STRUCTURE: true
  DISPLACEMENT: true
DESIGN SURF DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [1, 1, 1]
    VAL: [{u_left_x}, {u_left_y}, {u_left_z}]
    FUNCT: [0, 0, 0]
DESIGN SURF NEUMANN CONDITIONS:
  - E: 2
    NUMDOF: 6
    ONOFF: [0, 1, 0, 0, 0, 0]
    VAL: [0.0, {load}, 0.0, 0.0, 0.0, 0.0]
    FUNCT: [0, 0, 0, 0, 0, 0]
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("STRUCTURE ELEMENTS", _get(mesh, "elements"), "structure_elements", cell_rule)
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else ([f"NODE {nid} DSURFACE 1" for nid in left_face]
                                                + [f"NODE {nid} DSURFACE 2" for nid in right_face]),
                     "dsurf_node_topology",
                     _topo_rule("DSURFACE", [(1, "the nodes with a = 0 (x = 0)"), (2, f"a = {n} (x = {lx})")]))

    return yaml


def matched_ale_2d_input(nx=None, ny=None,
                         E=None, nu=None,
                         dens=None,
                         numstep=None,
                         timestep=None,
                         shear=None, *,
                         lx=None, ly=None,
                         u_bottom_x=None, u_bottom_y=None, u_top_y=None) -> str:
    """Pure 2D ALE mesh motion on [0,lx]×[0,ly] (catalog row ale/ale_2d).

    Bottom edge held at (u_bottom_x, u_bottom_y), top edge moved in x by `shear` times a time-ramp FUNCT
    (reaching `shear` at MAXTIME) and held at u_top_y in y; interior follows the
    laplace_material mesh-motion PDE. Mirrors the self-contained
    ale2d_laplace_*.4C.yaml regression inputs (ALE2 QUAD4 elements,
    MAT_Struct_StVenantKirchhoff pseudo-material, UMFPACK) but with
    an inline structured grid and DLINE boundary conditions instead
    of the two-element point-condition setup.
    """
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    E, nu, dens = _given(E, "E"), _given(nu, "nu"), _given(dens, "dens")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    shear = _given(shear, "shear")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    u_bottom_x, u_bottom_y = _given(u_bottom_x, "u_bottom_x"), _given(u_bottom_y, "u_bottom_y")
    u_top_y = _given(u_top_y, "u_top_y")
    etype, esuffix = "ALE2 QUAD4", "MAT 1"
    mesh = _rect(nx, ny, lx, ly, "ALE", etype, esuffix)
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, etype, esuffix)
    maxtime = f"{numstep * timestep:g}"

    yaml = _settings(["ALE_TYPE laplace_material (the mesh-motion operator)",
                      "RESULTSEVERY 1 (output every step)", "SOLVER 1 UMFPACK (a direct solve)"],
                     ["FUNCT1 = t/MAXTIME ramps the top edge's x-motion to its full value at MAXTIME"])
    yaml += f'''TITLE:
  - "2D ALE mesh motion (laplace_material) — sheared top edge"
PROBLEM SIZE:
  DIM: 2
PROBLEM TYPE:
  PROBLEMTYPE: "Ale"
ALE DYNAMIC:
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {maxtime}
  ALE_TYPE: laplace_material
  RESULTSEVERY: 1
  LINEAR_SOLVER: 1
SOLVER 1:
  SOLVER: "UMFPACK"
MATERIALS:
  - MAT: 1
    MAT_Struct_StVenantKirchhoff:
      YOUNG: {E}
      NUE: {nu}
      DENS: {dens}
FUNCT1:
  - SYMBOLIC_FUNCTION_OF_SPACE_TIME: "t/{maxtime}"
DESIGN LINE DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 2
    ONOFF: [1, 1]
    VAL: [{u_bottom_x}, {u_bottom_y}]
    FUNCT: [0, 0]
  - E: 2
    NUMDOF: 2
    ONOFF: [1, 1]
    VAL: [{shear}, {u_top_y}]
    FUNCT: [1, 0]
'''

    yaml += _section(
        "DLINE-NODE TOPOLOGY",
        None if mesh is None else ([f"NODE {nid} DLINE 1" for nid in mesh["bottom_nodes"]]
                                   + [f"NODE {nid} DLINE 2" for nid in mesh["top_nodes"]]),
        "dline_node_topology",
        _topo_rule("DLINE", [(1, "the nodes with b = 0 (y = 0)"), (2, f"b = {ny} (y = {ly})")]))
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("ALE ELEMENTS", _get(mesh, "elements"), "ale_elements", cell_rule)

    return yaml


def matched_level_set_advection_input(nx=None, ny=None,
                                      numstep=None,
                                      timestep=None,
                                      radius=None, *,
                                      lx=None, ly=None, diffusivity=None,
                                      center_x=None, center_y=None,
                                      velocity_x=None, velocity_y=None, velocity_z=None) -> str:
    """Level-set advection on [0,lx]×[0,ly]: the signed-distance circle
    phi0 = sqrt((x-center_x)^2+(y-center_y)^2) - radius advected by the
    velocity field (velocity_x, velocity_y, velocity_z), three functions of x, y, z and t.

    Uses PROBLEMTYPE Level_Set with TRANSP HEX8 / TYPE Ls elements on a
    one-element-thick pseudo-2D layer, following the corpus pattern
    (levelset_gaussian_hill_pbc, levelset_zalesaks_disc_*): LEVEL-SET
    CONTROL time loop, VELOCITYFIELD "function" + VELFUNCNO,
    INITIALFIELD field_by_function, MAT_scatra with the diffusivity given.
    HEX8 (not QUAD4) is required: 4C's level-set zero-isosurface
    capture (4C_levelset_intersection_utils.cpp) only supports
    hex8/hex20/hex27 cells and aborts on QUAD4. The layer is one cell
    thick, lx/nx, so the cells are cubes.

    The signed-distance field is shifted by +1.0 so it has no zero
    crossing inside the domain, following the corpus deck
    levelset_gaussian_hill ("shifted by +1.0 not to run into cut
    troubles"). The circular interface is thus the phi = 1 isoline;
    the advection dynamics are unchanged.

    CORRECTED 2026-08-07. This shift was previously justified here as
    a workaround for a missing Qhull ("builds without Qhull abort in
    Cut::TetMesh::call_q_hull when the zero isosurface cuts a hex").
    That is not true of this install: the build has
    FOUR_C_WITH_QHULL:BOOL=ON and lib4C.so links libqhull.so.6, and
    the same deck with the +1.0 removed -- so the zero isosurface
    really does cut the hexes -- runs to completion, rc 0. The shift
    is kept because it is what the corpus deck does, not because the
    unshifted case fails.
    """
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    numstep = _count(numstep, "numstep")
    timestep = _given_float(timestep, "timestep")
    radius = _given_float(radius, "radius")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    diffusivity = _given(diffusivity, "diffusivity")
    center_x, center_y = _given(center_x, "center_x"), _given(center_y, "center_y")
    velocity_x, velocity_y, velocity_z = (_given(velocity_x, "velocity_x"), _given(velocity_y, "velocity_y"),
                                          _given(velocity_z, "velocity_z"))
    maxtime = numstep * timestep
    etype, esuffix = "TRANSP HEX8", "MAT 1 TYPE Ls"
    mesh = _box(nx, ny, 1, lx, ly, lx / nx, "TRANSPORT", etype, esuffix)
    node_rule, cell_rule = _hex_rules(nx, ny, 1, lx, ly, lx / nx, etype, esuffix)

    yaml = _settings(["DEFINITION_TAU Taylor_Hughes_Zarins (the stabilization parameter's definition)",
                      "SOLVER 1 UMFPACK (a direct solve)"],
                     ["the +1.0 in FUNCT2 shifts the signed distance so that the interface is the phi = 1 isoline, "
                      "as 4C's corpus deck levelset_gaussian_hill does (the advection does not depend on it)",
                      "the layer's thickness lx/nx makes the cells cubes"])
    yaml += f'''TITLE:
  - "Level-set advection on [0,lx]×[0,ly] — signed-distance circle in a prescribed velocity field"
PROBLEM TYPE:
  PROBLEMTYPE: "Level_Set"
LEVEL-SET CONTROL:
  NUMSTEP: {numstep}
  TIMESTEP: {timestep}
  MAXTIME: {maxtime}
SCALAR TRANSPORT DYNAMIC:
  NUMSTEP: {numstep}
  TIMESTEP: {timestep}
  MAXTIME: {maxtime}
  MATID: 1
  VELOCITYFIELD: "function"
  VELFUNCNO: 1
  INITIALFIELD: "field_by_function"
  INITFUNCNO: 2
  LINEAR_SOLVER: 1
SCALAR TRANSPORT DYNAMIC/STABILIZATION:
  DEFINITION_TAU: "Taylor_Hughes_Zarins"
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Sca_Tra_Solver"
MATERIALS:
  - MAT: 1
    MAT_scatra:
      DIFFUSIVITY: {diffusivity}
FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{velocity_x}"
  - COMPONENT: 1
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{velocity_y}"
  - COMPONENT: 2
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{velocity_z}"
FUNCT2:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "sqrt((x-{center_x})^2+(y-{center_y})^2)-{radius}+1.0"
DESIGN SURF DIRICH CONDITIONS: []
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("TRANSPORT ELEMENTS", _get(mesh, "elements"), "transport_elements", cell_rule)
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DSURFACE 1" for nid in mesh["all_nodes"]],
                     "dsurf_node_topology", _topo_rule("DSURFACE", [(1, "every node")]))

    return yaml


def matched_nernst_planck_3d_input(n=None,
                                   c_left=None, c_right=None,
                                   d_cation=None, d_anion=None,
                                   numstep=None, timestep=None, *,
                                   lx=None, ly=None, lz=None,
                                   temperature=None, z_cation=None, z_anion=None,
                                   c_init_cation=None, c_init_anion=None) -> str:
    """Nernst-Planck binary electrolyte on [0,lx]×[0,ly]×[0,lz] (4C Electrochemistry).

    Two ionic species (MAT_ion, valences z_cation / z_anion) plus electric potential
    closed by the electroneutrality condition (ELCH CONTROL EQUPOT "ENC",
    element TYPE ElchNP — syntax matched to the 4C regression corpus,
    e.g. elch_Kwok_Wu_BDF2.4C.yaml). The cation concentration is fixed on
    the x=0 / x=lx faces (c_left / c_right); the anion follows from the
    ENC constraint there. Pinning BOTH species would make the nodal ENC
    row (the potential dof's equation, z1*c1 + z2*c2 = 0) an exact linear
    combination of the two Dirichlet identity rows — a singular Jacobian
    (first Newton update explodes). All other faces are insulated, and
    the potential is grounded at a single corner node (required gauge
    fixing for the ENC formulation). Unequal diffusivities
    establish a liquid-junction potential. The initial concentrations are values (c_init_cation,
    c_init_anion: expressions in x, y, z); the potential starts at 0, the Newton start of an algebraic unknown.
    The temperature enters through F/(R*T); the corpus convention takes the T at which F/(R*T) = 1.
    Transient one-step-theta with nonlinear solver, a few fast steps.
    """
    n = _count(n, "n")
    c_left, c_right = _given(c_left, "c_left"), _given(c_right, "c_right")
    d_cation, d_anion = _given(d_cation, "d_cation"), _given(d_anion, "d_anion")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    lx, ly, lz = _given(lx, "lx"), _given(ly, "ly"), _given(lz, "lz")
    temperature = _given(temperature, "temperature")
    z_cation, z_anion = _given(z_cation, "z_cation"), _given(z_anion, "z_anion")
    c_init_cation, c_init_anion = _given(c_init_cation, "c_init_cation"), _given(c_init_anion, "c_init_anion")
    etype, esuffix = "TRANSP HEX8", "MAT 3 TYPE ElchNP"
    mesh = _box(n, n, n, lx, ly, lz, "TRANSPORT", etype, esuffix)
    node_rule, cell_rule = _hex_rules(n, n, n, lx, ly, lz, etype, esuffix)
    left_face = _faces(mesh, n, "left")
    right_face = _faces(mesh, n, "right")
    maxtime = numstep * timestep

    yaml = _settings(["THETA 1.0 (One-Step-Theta with theta = 1: backward Euler; theta = 1/2 would be "
                      "Crank-Nicolson, Crank & Nicolson 1947)",
                      "SOLVERTYPE nonlinear with ITEMAX 20 (the Newton iteration cap) and CONVTOL 1e-08 "
                      "(the Newton stop)", "STABTYPE no_stabilization", "SOLVER 1 UMFPACK (a direct solve)"],
                     ["DESIGN POINT DIRICH on DNODE 1 pins the potential at one node (the gauge of the ENC "
                      "potential, not a datum)",
                      "FUNCT1 component 2 = 0.0 is the potential's start value (under ENC the potential has no "
                      "time derivative)"])
    yaml += f'''TITLE:
  - "Nernst-Planck binary electrolyte on [0,lx]×[0,ly]×[0,lz] — inline-mesh benchmark"
PROBLEM SIZE:
  DIM: 3
PROBLEM TYPE:
  PROBLEMTYPE: "Electrochemistry"
SCALAR TRANSPORT DYNAMIC:
  SOLVERTYPE: "nonlinear"
  TIMEINTEGR: "One_Step_Theta"
  THETA: 1.0
  MAXTIME: {maxtime}
  NUMSTEP: {numstep}
  TIMESTEP: {timestep}
  MATID: 3
  INITIALFIELD: "field_by_function"
  INITFUNCNO: 1
  LINEAR_SOLVER: 1
SCALAR TRANSPORT DYNAMIC/NONLINEAR:
  ITEMAX: 20
  CONVTOL: 1e-08
SCALAR TRANSPORT DYNAMIC/STABILIZATION:
  STABTYPE: "no_stabilization"
ELCH CONTROL:
  TEMPERATURE: {temperature}
  EQUPOT: "ENC"
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Sca_Tra_Solver"
MATERIALS:
  - MAT: 1
    MAT_ion:
      DIFFUSIVITY: {d_cation}
      VALENCE: {z_cation}
  - MAT: 2
    MAT_ion:
      DIFFUSIVITY: {d_anion}
      VALENCE: {z_anion}
  - MAT: 3
    MAT_matlist:
      LOCAL: false
      NUMMAT: 2
      MATIDS: [1, 2]
FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{c_init_cation}"
  - COMPONENT: 1
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{c_init_anion}"
  - COMPONENT: 2
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "0.0"
DESIGN POINT DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [0, 0, 1]
    VAL: [0.0, 0.0, 0.0]
    FUNCT: [0, 0, 0]
DESIGN SURF DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [1, 0, 0]
    VAL: [{c_left}, 0.0, 0.0]
    FUNCT: [0, 0, 0]
  - E: 2
    NUMDOF: 3
    ONOFF: [1, 0, 0]
    VAL: [{c_right}, 0.0, 0.0]
    FUNCT: [0, 0, 0]
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("TRANSPORT ELEMENTS", _get(mesh, "elements"), "transport_elements", cell_rule)

    # Potential ground at one corner node (on the x=0 face)
    yaml += _section("DNODE-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {mesh['node_grid'][(0, 0, 0)]} DNODE 1"],
                     "dnode_node_topology", _topo_rule("DNODE", [(1, "the corner node a = b = c = 0")]))

    # Concentration Dirichlet faces: x=0 -> DSURFACE 1, x=lx -> DSURFACE 2
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else ([f"NODE {nid} DSURFACE 1" for nid in left_face]
                                                + [f"NODE {nid} DSURFACE 2" for nid in right_face]),
                     "dsurf_node_topology",
                     _topo_rule("DSURFACE", [(1, "the nodes with a = 0 (x = 0)"), (2, f"a = {n} (x = {lx})")]))

    return yaml


def matched_low_mach_heated_channel_input(
    nx=None, ny=None,
    lx=None, ly=None,
    u_max=None,
    T_in=None, T_wall=None,
    numstep=None, timestep=None, *,
    mu_ref=None, T_ref=None, T_suth=None, c_p=None, Pr=None, p_therm=None, R_gas=None,
    u_init_y=None, p_init=None, u_init_x=None, T_init=None,
    u_bottom_x=None, u_bottom_y=None, u_top_x=None, u_top_y=None, u_inlet_y=None,
) -> str:
    """Low-Mach variable-density 2D heated channel (PROBLEMTYPE
    Low_Mach_Number_Flow).

    Channel [0,lx]x[0,ly]: parabolic inlet velocity (peak u_max, y-component u_inlet_y) with
    cold inlet temperature T_in, heated bottom wall (thermal Dirichlet
    T_wall, inlet corner excluded), walls held at (u_bottom_x, u_bottom_y) and (u_top_x, u_top_y), natural
    outflow at x=lx. FLUID QUAD4 elements with MAT_sutherland (mu_ref, T_ref, T_suth, c_p, Pr, p_therm, R_gas);
    the temperature equation runs on a TRANSP discretization cloned via
    CLONING MATERIAL MAP — section combination mirrors the working
    corpus case loma_2d_heated_chan_30x100.4C.yaml, with Belos/MueLu
    solvers replaced by self-contained UMFPACK (no XML files). The initial
    velocity is (u_init_x, u_init_y), the initial pressure p_init, the initial temperature T_init: values.

    Replaces the placeholder low_mach generator template (probe
    2026-06-12: literal <...> scalars + external Exodus mesh ->
    MatchTree abort).

    VTU note: 4C's fluid runtime writer packs nodal dofs assuming 3D
    (3 velocity dofs + pressure 4th), so for this 2D case the
    "velocity" point array carries (vx, vy, p) — the pressure rides in
    the z-component. A standalone PRESSURE array would be all-NaN in
    2D, so it is not requested.
    """
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    u_max, T_in, T_wall = _given(u_max, "u_max"), _given(T_in, "T_in"), _given(T_wall, "T_wall")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    mu_ref, T_ref, T_suth = _given(mu_ref, "mu_ref"), _given(T_ref, "T_ref"), _given(T_suth, "T_suth")
    c_p, Pr, p_therm, R_gas = _given(c_p, "c_p"), _given(Pr, "Pr"), _given(p_therm, "p_therm"), _given(R_gas, "R_gas")
    u_init_y, p_init = _given(u_init_y, "u_init_y"), _given(p_init, "p_init")
    u_init_x, T_init = _given(u_init_x, "u_init_x"), _given(T_init, "T_init")
    u_bottom_x, u_bottom_y = _given(u_bottom_x, "u_bottom_x"), _given(u_bottom_y, "u_bottom_y")
    u_top_x, u_top_y = _given(u_top_x, "u_top_x"), _given(u_top_y, "u_top_y")
    u_inlet_y = _given(u_inlet_y, "u_inlet_y")
    etype, esuffix = "FLUID QUAD4", "MAT 1 NA Euler"
    mesh = _rect(nx, ny, lx, ly, "FLUID", etype, esuffix)
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, etype, esuffix)

    # Parabolic profile vanishing at both walls so the inlet velocity
    # Dirichlet is consistent with no-slip at the shared corner nodes.
    profile = f"{4.0 * u_max / (ly * ly):.10g}*y*({ly:.10g}-y)"
    maxtime = numstep * timestep

    yaml = _settings(["TIMEINTEGR Af_Gen_Alpha and Gen_Alpha with ALPHA_M 0.83333333333333, ALPHA_F "
                      "0.66666666666666 and GAMMA 0.66666666666666 (the generalized-alpha method for first-order "
                      "systems with rho_inf = 1/2, Jansen, Whiting & Hulbert 2000)",
                      "fluid ITEMAX 10 (the Newton iteration cap) and TOL_* 1e-06 (the Newton stop)",
                      "scalar transport ITEMAX 10 and CONVTOL 1e-06 (its Newton cap and stop)",
                      "LOMA CONTROL ITEMAX 1 and CONVTOL 0.0001 (the outer coupling loop: one pass per step)",
                      "SOLVER 1 and 2 UMFPACK (direct solves)", "INTERVAL_STEPS 1 (output every step)"],
                     ["the inlet's VAL 1 scales FUNCT1, which carries the profile"])
    yaml += f'''TITLE:
  - "Low-Mach 2D heated channel {nx}x{ny} — self-contained inline mesh"
PROBLEM SIZE:
  DIM: 2
PROBLEM TYPE:
  PROBLEMTYPE: "Low_Mach_Number_Flow"
FLUID DYNAMIC:
  PHYSICAL_TYPE: "Loma"
  LINEAR_SOLVER: 1
  TIMEINTEGR: "Af_Gen_Alpha"
  INITIALFIELD: "field_by_function"
  STARTFUNCNO: 2
  NUMSTEP: {numstep}
  TIMESTEP: {timestep}
  MAXTIME: {maxtime}
  ITEMAX: 10
  ALPHA_M: 0.83333333333333
  ALPHA_F: 0.66666666666666
  GAMMA: 0.66666666666666
FLUID DYNAMIC/NONLINEAR SOLVER TOLERANCES:
  TOL_VEL_RES: 1e-06
  TOL_VEL_INC: 1e-06
  TOL_PRES_RES: 1e-06
  TOL_PRES_INC: 1e-06
SCALAR TRANSPORT DYNAMIC:
  SOLVERTYPE: "nonlinear"
  TIMEINTEGR: "Gen_Alpha"
  NUMSTEP: {numstep}
  TIMESTEP: {timestep}
  MAXTIME: {maxtime}
  ALPHA_M: 0.83333333333333
  ALPHA_F: 0.66666666666666
  GAMMA: 0.66666666666666
  MATID: 1
  VELOCITYFIELD: "Navier_Stokes"
  INITIALFIELD: "field_by_function"
  INITFUNCNO: 3
  LINEAR_SOLVER: 2
SCALAR TRANSPORT DYNAMIC/NONLINEAR:
  ITEMAX: 10
  CONVTOL: 1e-06
LOMA CONTROL:
  NUMSTEP: {numstep}
  TIMESTEP: {timestep}
  MAXTIME: {maxtime}
  ITEMAX: 1
  CONVTOL: 0.0001
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Fluid_Solver"
SOLVER 2:
  SOLVER: "UMFPACK"
  NAME: "Sca_Tra_Solver"
MATERIALS:
  - MAT: 1
    MAT_sutherland:
      REFVISC: {mu_ref}
      REFTEMP: {T_ref}
      SUTHTEMP: {T_suth}
      SHC: {c_p}
      PRANUM: {Pr}
      THERMPRESS: {p_therm}
      GASCON: {R_gas}
CLONING MATERIAL MAP:
  - SRC_FIELD: "fluid"
    SRC_MAT: 1
    TAR_FIELD: "scatra"
    TAR_MAT: 1
FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{profile}"
FUNCT2:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{u_init_x}"
  - COMPONENT: 1
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{u_init_y}"
  - COMPONENT: 2
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{p_init}"
FUNCT3:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{T_init}"
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/FLUID:
  OUTPUT_FLUID: true
  VELOCITY: true
DESIGN LINE DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [1, 1, 0]
    VAL: [{u_bottom_x}, {u_bottom_y}, 0]
    FUNCT: [0, 0, 0]
  - E: 2
    NUMDOF: 3
    ONOFF: [1, 1, 0]
    VAL: [{u_top_x}, {u_top_y}, 0]
    FUNCT: [0, 0, 0]
  - E: 3
    NUMDOF: 3
    ONOFF: [1, 1, 0]
    VAL: [1, {u_inlet_y}, 0]
    FUNCT: [1, 0, 0]
DESIGN LINE TRANSPORT DIRICH CONDITIONS:
  - E: 3
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_in:.10g}]
    FUNCT: [0]
  - E: 4
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_wall:.10g}]
    FUNCT: [0]
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("FLUID ELEMENTS", _get(mesh, "elements"), "fluid_elements", cell_rule)

    # DLINE 1 = bottom wall, DLINE 2 = top wall,
    # DLINE 3 = inlet (x=0), DLINE 4 = heated part of bottom wall
    # (inlet corner excluded so the cold-inlet and hot-wall thermal
    # Dirichlet conditions never disagree on a shared node).
    yaml += _section(
        "DLINE-NODE TOPOLOGY",
        None if mesh is None else (
            [f"NODE {nid} DLINE 1" for nid in mesh["bottom_nodes"]]
            + [f"NODE {nid} DLINE 2" for nid in mesh["top_nodes"]]
            + [f"NODE {nid} DLINE 3" for nid in mesh["left_nodes"]]
            + [f"NODE {nid} DLINE 4" for nid in mesh["bottom_nodes"][1:]]),
        "dline_node_topology",
        _topo_rule("DLINE", [(1, "the nodes with b = 0 (y = 0, the bottom wall)"),
                             (2, f"b = {ny} (y = {ly}, the top wall)"), (3, "a = 0 (x = 0, the inlet)"),
                             (4, "b = 0 and a >= 1 (the heated bottom wall without the inlet corner)")]))

    return yaml


def matched_porofluid_single_phase_3d_input(
    n=None,
    permeability=None,
    viscosity=None,
    density=None,
    bulk_modulus=None,
    p_in=None,
    p_out=None,
    p_init=None,
    numstep=None,
    timestep=None, *,
    lx=None, ly=None, lz=None,
    porosity=None, E_skeleton=None, nu_skeleton=None, rho_skeleton=None, bulk_modulus_skeleton=None,
) -> str:
    """Single-phase Darcy flow through a block [0,lx]×[0,ly]×[0,lz] (porofluid_pressure_based).

    Pressure-driven flow: p = p_in on the inlet face (x=0), p = p_out on
    the outlet face (x=lx), uniform initial pressure p_init.  Single fluid
    phase via the full 4C material hierarchy (MAT_FluidPoroMultiPhase ->
    MAT_FluidPoroSinglePhase -> DofPressure/PhaseLawConstraint/density/
    viscosity/rel-permeability laws), matching the corpus single-phase
    setup in porofluid_pressure_based_elast_3D_hex27.4C.yaml. The skeleton
    material the CLONING MATERIAL MAP needs (porosity, E_skeleton, nu_skeleton,
    rho_skeleton, bulk_modulus_skeleton) is given like every other value.

    Element lines follow the corpus convention for the porofluid field:
    "FLUID ELEMENTS" section with "POROFLUIDMULTIPHASE HEX8 ... MAT 1"
    (no TYPE suffix) — the old generator template used
    "TRANSPORT ELEMENTS" + "TYPE PoroFluidMultiPhase", which 4C's input
    matcher rejects (MPI_Abort).
    """
    n = _count(n, "n")
    permeability, viscosity = _given(permeability, "permeability"), _given(viscosity, "viscosity")
    density, bulk_modulus = _given(density, "density"), _given(bulk_modulus, "bulk_modulus")
    p_in, p_out, p_init = _given(p_in, "p_in"), _given(p_out, "p_out"), _given(p_init, "p_init")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    lx, ly, lz = _given(lx, "lx"), _given(ly, "ly"), _given(lz, "lz")
    porosity = _given(porosity, "porosity")
    E_skeleton, nu_skeleton = _given(E_skeleton, "E_skeleton"), _given(nu_skeleton, "nu_skeleton")
    rho_skeleton = _given(rho_skeleton, "rho_skeleton")
    bulk_modulus_skeleton = _given(bulk_modulus_skeleton, "bulk_modulus_skeleton")
    etype, esuffix = "POROFLUIDMULTIPHASE HEX8", "MAT 1"
    mesh = _box(n, n, n, lx, ly, lz, "FLUID", etype, esuffix)
    node_rule, cell_rule = _hex_rules(n, n, n, lx, ly, lz, etype, esuffix)
    inlet_nodes = _faces(mesh, n, "left")
    outlet_nodes = _faces(mesh, n, "right")
    inlet_node = inlet_nodes[0] if mesh is not None else derived("inlet_node_id", MARKUP)

    total_time = numstep * timestep

    yaml = _settings(["theta 1 (One-Step-Theta with theta = 1: backward Euler; theta = 1/2 would be "
                      "Crank-Nicolson, Crank & Nicolson 1947)", "SOLVER 1 UMFPACK (a direct solve)",
                      "IO VERBOSITY Minimal (the log's detail)",
                      "RESULT DESCRIPTION TOLERANCE 1e-06 (decides only whether 4C exits non-zero on its own "
                      "check that an inlet node holds p_in, never an openPASO verdict)"],
                     ["MAT 105's VALUE 1.0 is the single phase's relative permeability, 1 by definition"])
    yaml += f'''TITLE:
  - "Single-phase Darcy flow through a 3D porous block"
PROBLEM TYPE:
  PROBLEMTYPE: "porofluid_pressure_based"
DISCRETISATION:
  NUMSTRUCDIS: 0
  NUMALEDIS: 0
  NUMTHERMDIS: 0
porofluid_dynamic:
  total_simulation_time: {total_time}
  time_integration:
    number_of_time_steps: {numstep}
    time_step_size: {timestep}
    theta: 1
  nonlinear_solver:
    linear_solver_id: 1
  output:
    porosity: false
  initial_condition:
    type: by_function
    function_id: 1
  flux_reconstruction:
    active: true
    solver_id: 1
IO:
  VERBOSITY: "Minimal"
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "porofluid_solver"
MATERIALS:
  - MAT: 1
    MAT_FluidPoroMultiPhase:
      LOCAL: false
      PERMEABILITY: {permeability}
      NUMMAT: 1
      MATIDS: [10]
      NUMFLUIDPHASES_IN_MULTIPHASEPORESPACE: 1
  - MAT: 10
    MAT_FluidPoroSinglePhase:
      DENSITYLAWID: 103
      DENSITY: {density}
      RELPERMEABILITYLAWID: 105
      VISCOSITY_LAW_ID: 104
      DOFTYPEID: 101
  - MAT: 101
    MAT_FluidPoroSinglePhaseDofPressure:
      PHASELAWID: 102
  - MAT: 102
    MAT_PhaseLawConstraint: {{}}
  - MAT: 103
    MAT_PoroDensityLawExp:
      BULKMODULUS: {bulk_modulus}
  - MAT: 104
    MAT_FluidPoroViscosityLawConstant:
      VALUE: {viscosity}
  - MAT: 105
    MAT_FluidPoroRelPermeabilityLawConstant:
      VALUE: 1.0
  - MAT: 2
    MAT_StructPoro:
      MATID: 501
      POROLAWID: 502
      INITPOROSITY: {porosity}
  - MAT: 501
    MAT_Struct_StVenantKirchhoff:
      YOUNG: {E_skeleton}
      NUE: {nu_skeleton}
      DENS: {rho_skeleton}
  - MAT: 502
    MAT_PoroLawDensityDependent:
      DENSITYLAWID: 503
  - MAT: 503
    MAT_PoroDensityLawExp:
      BULKMODULUS: {bulk_modulus_skeleton}
CLONING MATERIAL MAP:
  - SRC_FIELD: "porofluid"
    SRC_MAT: 1
    TAR_FIELD: "structure"
    TAR_MAT: 2
FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{p_init}"
DESIGN SURF DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{p_in}]
    FUNCT: [0]
  - E: 2
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{p_out}]
    FUNCT: [0]
RESULT DESCRIPTION:
  - POROFLUIDMULTIPHASE:
      DIS: "porofluid"
      NODE: {inlet_node}
      QUANTITY: "phi1"
      VALUE: {p_in}
      TOLERANCE: 1e-06
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("FLUID ELEMENTS", _get(mesh, "elements"), "fluid_elements", cell_rule)
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else ([f"NODE {nid} DSURFACE 1" for nid in inlet_nodes]
                                                + [f"NODE {nid} DSURFACE 2" for nid in outlet_nodes]),
                     "dsurf_node_topology",
                     _topo_rule("DSURFACE", [(1, "the nodes with a = 0 (x = 0, the inlet)"),
                                             (2, f"a = {n} (x = {lx}, the outlet)")]))

    return yaml


def matched_tsi_monolithic_3d_input(
    nx=None, ny=None, nz=None,
    lx=None, ly=None, lz=None,
    E=None, nu=None, alpha=None,
    T_left=None, T_right=None, T_ref=None,
    conductivity=None, capacity=None,
    density=None,
    numstep=None, timestep=None, *,
    u_left_x=None, u_left_y=None, u_left_z=None, T_init=None,
    v_init_x=None, v_init_y=None, v_init_z=None,
) -> str:
    """Generate 4C TSI monolithic input: thermal expansion of a heated beam.

    The initial state is a value: the temperature T_init and the velocity v_init_* (expressions in x, y, z, on
    DVOL 1 = every node). The initial displacement is the reference configuration: monolithic TSI reads no
    INITIALDISP (measured: a nonzero one changed no output).

    3D beam [0,lx]x[0,ly]x[0,lz] with SOLIDSCATRA HEX8 elements.
    Thermal BCs: T_left on x=0, T_right on x=lx, insulated elsewhere.
    Structural BCs: the x=0 face held at (u_left_x, u_left_y, u_left_z).

    Fully MONOLITHIC two-way coupling (COUPALGO tsi_monolithic): the
    structural and thermal residuals are assembled into one block
    system and solved together each Newton step. Layout follows the 4C
    corpus example tsi_lincompression_monolithic_mergeTSImatrix.4C.yaml:
    OneStepTheta (THETA=1) dynamics in both fields, the TSI block
    matrix merged (MERGE_TSI_BLOCK_MATRIX) so the direct UMFPACK
    solver (SOLVER 3) can handle the coupled system without the
    Belos/Teko block-preconditioner XML files.
    """
    nx, ny, nz = _count(nx, "nx"), _count(ny, "ny"), _count(nz, "nz")
    lx, ly, lz = _given(lx, "lx"), _given(ly, "ly"), _given(lz, "lz")
    E, nu, alpha = _given(E, "E"), _given(nu, "nu"), _given(alpha, "alpha")
    T_left, T_right, T_ref = _given(T_left, "T_left"), _given(T_right, "T_right"), _given(T_ref, "T_ref")
    conductivity, capacity = _given(conductivity, "conductivity"), _given(capacity, "capacity")
    density = _given(density, "density")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    u_left_x, u_left_y, u_left_z = (_given(u_left_x, "u_left_x"), _given(u_left_y, "u_left_y"),
                                    _given(u_left_z, "u_left_z"))
    etype, esuffix = "SOLIDSCATRA HEX8", "MAT 1 KINEM linear TYPE Undefined"
    mesh = _box(nx, ny, nz, lx, ly, lz, "STRUCTURE", etype, esuffix)
    node_rule, cell_rule = _hex_rules(nx, ny, nz, lx, ly, lz, etype, esuffix)

    # Face node sets for boundary conditions
    left_face = _faces(mesh, nx, "left")
    right_face = _faces(mesh, nx, "right")

    maxtime = numstep * timestep
    T_init = _given(T_init, "T_init")
    v_init = [_given(x, f"v_init_{c}") for x, c in zip((v_init_x, v_init_y, v_init_z), "xyz")]

    yaml = _settings(["THETA 1 in STRUCTURAL and THERMAL DYNAMIC/ONESTEPTHETA (One-Step-Theta with theta = 1: "
                      "backward Euler; theta = 1/2 would be Crank-Nicolson, Crank & Nicolson 1947)",
                      "TOLDISP, TOLRES, TOLTEMP, CONVTOL and TOLINC (the Newton stops), MAXITER and ITEMAX "
                      "(the Newton iteration caps), NORM_RESF Rel (the residual norm the stop reads)",
                      "MERGE_TSI_BLOCK_MATRIX true and SOLVER 1, 2 and 3 UMFPACK (direct solves)",
                      "INTERVAL_STEPS 1 (output every step)"])
    yaml += f'''TITLE:
  - "TSI monolithic 3D: thermal expansion of a heated beam (two-way coupling)"
PROBLEM SIZE:
  DIM: 3
PROBLEM TYPE:
  PROBLEMTYPE: "Thermo_Structure_Interaction"
STRUCTURAL DYNAMIC:
  INT_STRATEGY: Standard
  DYNAMICTYPE: "OneStepTheta"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {maxtime}
  TOLDISP: 1e-8
  TOLRES: 1e-6
  MAXITER: 20
  LINEAR_SOLVER: 2
STRUCTURAL DYNAMIC/ONESTEPTHETA:
  THETA: 1
THERMAL DYNAMIC:
  INITIALFIELD: "field_by_function"
  INITFUNCNO: 1
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {maxtime}
  TOLTEMP: 1e-7
  TOLRES: 1e-6
  LINEAR_SOLVER: 1
THERMAL DYNAMIC/ONESTEPTHETA:
  THETA: 1
TSI DYNAMIC:
  COUPALGO: "tsi_monolithic"
  NUMSTEP: {numstep}
  MAXTIME: {maxtime}
  TIMESTEP: {timestep}
  ITEMAX: 20
TSI DYNAMIC/MONOLITHIC:
  CONVTOL: 1e-6
  TOLINC: 1e-6
  NORM_RESF: "Rel"
  LINEAR_SOLVER: 3
  MERGE_TSI_BLOCK_MATRIX: true
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Thermal_Solver"
SOLVER 2:
  SOLVER: "UMFPACK"
  NAME: "Structure_Solver"
SOLVER 3:
  SOLVER: "UMFPACK"
  NAME: "TSI_Monolithic_Solver"
MATERIALS:
  - MAT: 1
    MAT_Struct_ThermoStVenantK:
      YOUNGNUM: 1
      YOUNG: [{E}]
      NUE: {nu}
      DENS: {density}
      THEXPANS: {alpha}
      INITTEMP: {T_ref}
      THERMOMAT: 2
  - MAT: 2
    MAT_Fourier:
      CAPA: {capacity}
      CONDUCT:
        constant: [{conductivity}]
CLONING MATERIAL MAP:
  - SRC_FIELD: "structure"
    SRC_MAT: 1
    TAR_FIELD: "thermo"
    TAR_MAT: 2
FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{T_init}"
FUNCT2:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{v_init[0]}"
  - COMPONENT: 1
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{v_init[1]}"
  - COMPONENT: 2
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{v_init[2]}"
DESIGN VOL INITIAL FIELD CONDITIONS:
  - E: 1
    FIELD: "Velocity"
    FUNCT: 2
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/STRUCTURE:
  OUTPUT_STRUCTURE: true
  DISPLACEMENT: true
DESIGN SURF THERMO DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_left}]
    FUNCT: [0]
  - E: 2
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_right}]
    FUNCT: [0]
DESIGN SURF DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [1, 1, 1]
    VAL: [{u_left_x}, {u_left_y}, {u_left_z}]
    FUNCT: [0, 0, 0]
'''

    # Node coordinates
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("STRUCTURE ELEMENTS", _get(mesh, "elements"), "structure_elements", cell_rule)

    # Surface topology: DSURFACE 1 = left face, DSURFACE 2 = right face
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else ([f"NODE {nid} DSURFACE 1" for nid in left_face]
                                                + [f"NODE {nid} DSURFACE 2" for nid in right_face]),
                     "dsurf_node_topology",
                     _topo_rule("DSURFACE", [(1, "the nodes with a = 0 (x = 0)"), (2, f"a = {nx} (x = {lx})")]))
    yaml += _section("DVOL-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DVOL 1" for nid in mesh["all_nodes"]],
                     "dvol_node_topology", _topo_rule("DVOL", [(1, "every node")]))

    return yaml


def matched_tsi_plane_strain_input(
    nx=None, ny=None,
    lx=None, ly=None, thickness=None,
    E=None, nu=None, alpha=None,
    T_ref=None, T_left=None, T_right=None,
    temp_expr=None,
    density=None,
    conductivity=None, capacity=None, *,
    timestep=None, numstep=None,
    u_clamped_x=None, u_clamped_y=None, u_clamped_z=None,
) -> str:
    """4C thermo-elastic PLANE STRAIN via a pseudo-2D thin slab (one-way TSI).

    Why this exists: 4C has NO 2D TSI elements — every TSI corpus test is
    3D SOLIDSCATRA. The two 2D structural eletypes both dead-end when a
    thermo material is attached:
      * WALL QUAD4  + MAT_Struct_ThermoStVenantK
          -> "Invalid type of material law for wall element" (4C_w1_mat.cpp:179)
      * SOLID QUAD4 (any material, current builds)
          -> "Element 'SOLID' does not seem to know cell type 'quad4'"
    Both reproduced live against a built 4C binary. The correct route is
    the standard thin-slab trick implemented here:

      - 3D mesh [0,lx]x[0,ly]x[0,t] with ONE SOLIDSCATRA HEX8 layer in z
        (t is the given thickness; not given, it is ly/ny, so elements stay well-shaped),
      - plane strain enforced exactly by fixing u_z on ALL nodes
        (DESIGN VOL DIRICH, ONOFF [0,0,1]),
      - the x=0 face clamped at (u_clamped_x, u_clamped_y, u_clamped_z) (structural Dirichlet, all 3 dofs),
      - the temperature FIELD imposed on the whole volume via
        DESIGN VOL THERMO DIRICH + FUNCT1 = ``temp_expr`` (also the thermal
        initial field), so a partner code's temperature solution can be
        passed in as a symbolic expression of x/y — the one-way coupled
        (partner -> 4C) use case,
      - COUPALGO tsi_oneway, Statics: thermal expansion of
        the imposed field drives the structural solve.

    ``temp_expr`` not given is the linear profile
    "T_left + (T_right-T_left)*x/lx". The deck runs rc=0 on a built 4C
    binary; validate the result yourself against the analytic
    plane-strain thermal-expansion estimate for the parameters you pass
    (see tests/test_fourc_inline_tsi.py for the deck-level checks).
    """
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    E, nu, alpha = _given(E, "E"), _given(nu, "nu"), _given(alpha, "alpha")
    T_ref, T_left, T_right = _given(T_ref, "T_ref"), _given(T_left, "T_left"), _given(T_right, "T_right")
    density = _given(density, "density")
    conductivity, capacity = _given(conductivity, "conductivity"), _given(capacity, "capacity")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    u_clamped_x, u_clamped_y, u_clamped_z = (_given(u_clamped_x, "u_clamped_x"), _given(u_clamped_y, "u_clamped_y"),
                                             _given(u_clamped_z, "u_clamped_z"))
    # the slab's thickness: the given one, else one cell's height (derived from the values, as the docstring says)
    lz = _given_float(thickness, "thickness") if thickness is not None else ly / ny
    maxtime = numstep * timestep
    etype, esuffix = "SOLIDSCATRA HEX8", "MAT 1 KINEM linear TYPE Undefined"
    mesh = _box(nx, ny, 1, lx, ly, lz, "STRUCTURE", etype, esuffix)
    node_rule, cell_rule = _hex_rules(nx, ny, 1, lx, ly, lz, etype, esuffix)

    clamp_face = (None if mesh is None else
                  sorted({mesh["node_grid"][(0, j, k)] for j in range(ny + 1) for k in (0, 1)}))
    all_nodes = None if mesh is None else sorted(mesh["node_grid"].values())

    if temp_expr is None:
        temp_expr = f"{T_left} + ({T_right} - {T_left}) * x / {lx}"

    yaml = _settings(_TSI_ONEWAY_SETTINGS,
                     ["DESIGN VOL DIRICH's u_z = 0 on every node IS the plane-strain assumption, not boundary data",
                      "the VOL THERMO DIRICH's VAL 1.0 scales FUNCT1, which carries the temperature field"])
    yaml += f'''TITLE:
  - "TSI plane strain (pseudo-2D thin slab): imposed temperature field -> thermo-elastic expansion"
PROBLEM SIZE:
  DIM: 3
PROBLEM TYPE:
  PROBLEMTYPE: "Thermo_Structure_Interaction"
STRUCTURAL DYNAMIC:
  INT_STRATEGY: Standard
  DYNAMICTYPE: "Statics"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {maxtime}
  TOLDISP: 1e-8
  TOLRES: 1e-8
  MAXITER: 20
  LINEAR_SOLVER: 2
  PREDICT: TangDis
THERMAL DYNAMIC:
  INITIALFIELD: "field_by_function"
  INITFUNCNO: 1
  TIMESTEP: {timestep}
  MAXTIME: {maxtime}
  LINEAR_SOLVER: 1
TSI DYNAMIC:
  COUPALGO: "tsi_oneway"
  MAXTIME: {maxtime}
  TIMESTEP: {timestep}
  ITEMAX: 1
# COUPVARIABLE Temperature = one-way direction thermo -> structure
# (thermal strain loads the structure). The 4C DEFAULT is Displacement
# (structure -> thermo): with the default, these one-way decks ran to
# rc=0 but produced ZERO displacement — silently wrong physics
# (verified live against a built 4C binary).
TSI DYNAMIC/PARTITIONED:
  COUPVARIABLE: "Temperature"
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Thermal_Solver"
SOLVER 2:
  SOLVER: "UMFPACK"
  NAME: "Structure_Solver"
MATERIALS:
  - MAT: 1
    MAT_Struct_ThermoStVenantK:
      YOUNGNUM: 1
      YOUNG: [{E}]
      NUE: {nu}
      DENS: {density}
      THEXPANS: {alpha}
      INITTEMP: {T_ref}
      THERMOMAT: 2
  - MAT: 2
    MAT_Fourier:
      CAPA: {capacity}
      CONDUCT:
        constant: [{conductivity}]
CLONING MATERIAL MAP:
  - SRC_FIELD: "structure"
    SRC_MAT: 1
    TAR_FIELD: "thermo"
    TAR_MAT: 2
FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{temp_expr}"
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/STRUCTURE:
  OUTPUT_STRUCTURE: true
  DISPLACEMENT: true
# Impose the (partner-supplied) temperature field on the whole volume:
# thermal Dirichlet everywhere = the thermal solve reproduces FUNCT1
# exactly, and one-way TSI turns it into thermal strain.
DESIGN VOL THERMO DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [1.0]
    FUNCT: [1]
# Plane strain: u_z = 0 on every node of the slab.
DESIGN VOL DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [0, 0, 1]
    VAL: [0.0, 0.0, 0.0]
    FUNCT: [0, 0, 0]
# Clamped edge x=0 (all displacement dofs).
DESIGN SURF DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [1, 1, 1]
    VAL: [{u_clamped_x}, {u_clamped_y}, {u_clamped_z}]
    FUNCT: [0, 0, 0]
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("STRUCTURE ELEMENTS", _get(mesh, "elements"), "structure_elements", cell_rule)
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DSURFACE 1" for nid in clamp_face],
                     "dsurf_node_topology", _topo_rule("DSURFACE", [(1, "the nodes with a = 0 (x = 0)")]))
    yaml += _section("DVOL-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DVOL 1" for nid in all_nodes],
                     "dvol_node_topology", _topo_rule("DVOL", [(1, "every node")]))

    return yaml


# ── Beam line meshes (BEAM3R cantilevers) ──────────────────────────────


def generate_beam_line_mesh(n_elem: int, length,
                            order: int = 1) -> dict:
    """Straight beam centerline along the x-axis from 0 to ``length``.

    order=1 -> LINE2 connectivity (n1, n2); n_elem+1 nodes.
    order=2 -> LINE3 connectivity in the 4C convention
               (endpoint1, endpoint2, midpoint); 2*n_elem+1 nodes.

    Returns dict with "nodes" ('NODE id COORD x y z' strings; None when
    ``length`` is a placeholder), "connectivity" (list of node-id tuples)
    and "n_nodes".
    """
    n_elem = positive_count(n_elem)
    order = 2 if int(order) == 2 else 1
    n_nodes = order * n_elem + 1
    if _known(length):
        dx = float(length) / (n_nodes - 1)
        nodes = [f"NODE {i + 1} COORD {float(i * dx)!r} 0.0 0.0"
                 for i in range(n_nodes)]
    else:
        nodes = None
    connectivity = []
    for e in range(n_elem):
        if order == 1:
            connectivity.append((e + 1, e + 2))
        else:
            # LINE3: endpoint1, endpoint2, midpoint (NOT sequential)
            connectivity.append((2 * e + 1, 2 * e + 3, 2 * e + 2))
    return {"nodes": nodes, "connectivity": connectivity,
            "n_nodes": n_nodes}


def matched_beam_cantilever_static_input(
    number_of_elements=None,
    length=None,
    radius=None,
    E=None,
    nu=None,
    load_factor=None,
    numstep=None, *,
    rho=None,
    u_clamped_x=None, u_clamped_y=None, u_clamped_z=None,
    rot_clamped_x=None, rot_clamped_y=None, rot_clamped_z=None,
) -> str:
    """Static cantilever: ``number_of_elements`` BEAM3R LINE2 elements on [0, length], clamped at x=0
    (the six dofs held at the u_clamped_* and rot_clamped_* values), transverse tip force F_z at x=length,
    ramped over ``numstep`` load steps (Statics + TangDis predictor).

    The mesh follows from the values: node i at x = (i-1)*length/number_of_elements, i = 1 .. number_of_elements+1;
    the tip is node number_of_elements+1.

    Circular cross-section of radius r: A = pi r^2,
    I_yy = I_zz = pi r^4 / 4, J = pi r^4 / 2, shear correction 6/7.

    The tip force is derived from the values: F = load_factor * 3 E I / L^3, the force whose LINEAR tip
    deflection F L^3 / (3 E I) is ``load_factor`` (so the load scales with E).

    Element/material syntax mirrors the working corpus case
    beam3r_line2_static_test2.4C.yaml (plain BEAM3R LINE2, 6 TRIADS
    values, NUMDOF 6, MAT_BeamReissnerElastHyper with SHEARMOD).
    Replaces the placeholder beams generator template (probe
    2026-06-12: literal <...> scalars -> 4C MatchTree abort).
    """
    import math

    n_elem = _count(number_of_elements, "number_of_elements")
    length, radius = _given(length, "length"), _given(radius, "radius")
    E, nu = _given(E, "E"), _given(nu, "nu")
    load_factor, numstep = _given(load_factor, "load_factor"), _count(numstep, "numstep")
    rho = _given(rho, "rho")
    u_clamped = [_given(u_clamped_x, "u_clamped_x"), _given(u_clamped_y, "u_clamped_y"),
                 _given(u_clamped_z, "u_clamped_z")]
    rot_clamped = [_given(rot_clamped_x, "rot_clamped_x"), _given(rot_clamped_y, "rot_clamped_y"),
                   _given(rot_clamped_z, "rot_clamped_z")]
    G = E / (2.0 * (1.0 + nu))
    A = math.pi * radius ** 2
    I = math.pi * radius ** 4 / 4.0
    J = 2.0 * I
    shearcorr = 6.0 / 7.0
    tip_force = load_factor * 3.0 * E * I / length ** 3
    timestep = 1.0 / numstep
    clamped = ", ".join(str(v) for v in u_clamped + rot_clamped)

    mesh = generate_beam_line_mesh(n_elem, length, order=1) if _known(n_elem) else None
    n_nodes = n_elem + 1

    yaml = _settings(["PREDICT TangDis (the Newton predictor)", "TOLRES 1e-06 and TOLDISP 1e-08 (the Newton stop)",
                      "MAXITER 25 (the Newton iteration cap)", "SOLVER 1 UMFPACK (a direct solve)",
                      "INTERVAL_STEPS 1 (output every step)", "IO VERBOSITY Standard (the log's detail)"],
                     ["MAXTIME 1 with FUNCT1 = t: the load ramps from 0 to its full value over the pseudo-time "
                      "[0, 1], so TIMESTEP = 1/NUMSTEP",
                      "SHEARCORR 6/7 is the shear correction of the circular cross-section",
                      "TRIADS 0: each node's reference triad is the global frame, the centreline along x"])
    yaml += f'''TITLE:
  - "Static cantilever beam — {n_elem} BEAM3R LINE2 elements, tip force"
PROBLEM SIZE:
  DIM: 3
PROBLEM TYPE:
  PROBLEMTYPE: "Structure"
IO:
  VERBOSITY: "Standard"
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/BEAMS:
  OUTPUT_BEAMS: true
  DISPLACEMENT: true
  STRAINS_GAUSSPOINT: true
STRUCTURAL DYNAMIC:
  DYNAMICTYPE: "Statics"
  PREDICT: "TangDis"
  TIMESTEP: {timestep:.10g}
  NUMSTEP: {numstep}
  MAXTIME: 1
  TOLRES: 1e-06
  TOLDISP: 1e-08
  MAXITER: 25
  LINEAR_SOLVER: 1
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Structure_Solver"
MATERIALS:
  - MAT: 1
    MAT_BeamReissnerElastHyper:
      YOUNG: {E:.10g}
      SHEARMOD: {G:.10g}
      DENS: {rho}
      CROSSAREA: {A:.10g}
      SHEARCORR: {shearcorr:.10g}
      MOMINPOL: {J:.10g}
      MOMIN2: {I:.10g}
      MOMIN3: {I:.10g}
DESIGN POINT DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 6
    ONOFF: [1, 1, 1, 1, 1, 1]
    VAL: [{clamped}]
    FUNCT: [0, 0, 0, 0, 0, 0]
DESIGN POINT NEUMANN CONDITIONS:
  - E: 2
    NUMDOF: 6
    ONOFF: [0, 0, 1, 0, 0, 0]
    VAL: [0, 0, {tip_force:.10g}, 0, 0, 0]
    FUNCT: [0, 0, 1, 0, 0, 0]
FUNCT1:
  - SYMBOLIC_FUNCTION_OF_TIME: "t"
DNODE-NODE TOPOLOGY:
  - "NODE 1 DNODE 1"
  - "NODE {n_nodes} DNODE 2"
'''
    yaml += _section("DLINE-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DLINE 1" for nid in range(1, n_nodes + 1)],
                     "dline_node_topology",
                     _topo_rule("DLINE", [(1, f"every node, i = 1 .. {n_elem} + 1")]))
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates",
                     [f'one line per node, "NODE i COORD x 0.0 0.0": x = (i - 1)*{length}/{n_elem}, '
                      f'i = 1 .. {n_elem} + 1'])
    yaml += _section("STRUCTURE ELEMENTS",
                     None if mesh is None else [f"{eid} BEAM3R LINE2 {n1} {n2} MAT 1 TRIADS 0 0 0 0 0 0"
                                                for eid, (n1, n2) in enumerate(mesh["connectivity"], start=1)],
                     "structure_elements",
                     [f'one line per element, "e BEAM3R LINE2 e e+1 MAT 1 TRIADS 0 0 0 0 0 0", e = 1 .. {n_elem}'])

    return yaml


def matched_beam_cantilever_dynamic_input(
    number_of_elements=None,
    length=None,
    radius=None,
    E=None,
    nu=None,
    dens=None,
    moment_factor=None,
    numstep=None,
    timestep=None,
    rho_inf: float = 0.9, *,
    u_clamped_x=None, u_clamped_y=None, u_clamped_z=None,
    rot_clamped_x=None, rot_clamped_y=None, rot_clamped_z=None,
) -> str:
    """Dynamic cantilever: ``number_of_elements`` BEAM3R LINE3 elements with Hermite
    centerline interpolation (9 DOFs/node) on [0, length], clamped at x=0 (the six displacement and rotation
    dofs held at the u_clamped_* and rot_clamped_* values), bending moment M_y at the tip ramped linearly over
    the run, GenAlphaLieGroup time integration (MASSLIN rotations, RHO_INF: a setting).

    The mesh follows from the values: node i at x = (i-1)*length/(2*number_of_elements),
    i = 1 .. 2*number_of_elements+1; the tip is node 2*number_of_elements+1.

    Circular cross-section of radius r (A = pi r^2,
    I = pi r^4 / 4, J = pi r^4 / 2). The tip moment is derived from the values: M = moment_factor E I / L, the
    moment whose static tip rotation M L / (E I) is ``moment_factor`` radians (so the load scales with E).

    Element/integrator syntax mirrors the working corpus case
    beam3r_herm2line3_genalpha_liegroup_lineload_dynamic.4C.yaml
    (LINE3 connectivity endpoint1-endpoint2-midpoint, 9 TRIADS
    values + HERMITE_CENTERLINE true, NUMDOF 9 conditions).
    Replaces the placeholder beams generator template (probe
    2026-06-12: literal <...> scalars -> 4C MatchTree abort).
    """
    import math

    n_elem = _count(number_of_elements, "number_of_elements")
    length, radius = _given(length, "length"), _given(radius, "radius")
    E, nu, dens = _given(E, "E"), _given(nu, "nu"), _given(dens, "dens")
    moment_factor = _given(moment_factor, "moment_factor")
    numstep, timestep = _count(numstep, "numstep"), _given(timestep, "timestep")
    u_clamped = [_given(u_clamped_x, "u_clamped_x"), _given(u_clamped_y, "u_clamped_y"),
                 _given(u_clamped_z, "u_clamped_z")]
    rot_clamped = [_given(rot_clamped_x, "rot_clamped_x"), _given(rot_clamped_y, "rot_clamped_y"),
                   _given(rot_clamped_z, "rot_clamped_z")]
    G = E / (2.0 * (1.0 + nu))
    A = math.pi * radius ** 2
    I = math.pi * radius ** 4 / 4.0
    J = 2.0 * I
    shearcorr = 6.0 / 7.0
    tip_moment = moment_factor * E * I / length
    maxtime = numstep * timestep
    clamped = ", ".join(str(v) for v in u_clamped + rot_clamped)

    mesh = generate_beam_line_mesh(n_elem, length, order=2) if _known(n_elem) else None
    n_nodes = 2 * n_elem + 1

    yaml = _settings([f"DYNAMICTYPE GenAlphaLieGroup with RHO_INF {rho_inf:.10g} (the generalized-alpha method's "
                      f"spectral radius at infinite frequency, Chung & Hulbert 1993, on the rotation group)",
                      "MASSLIN rotations (the mass matrix's linearization)",
                      "TOLRES 1e-06 and TOLDISP 1e-09 (the Newton stop)", "MAXITER 80 (the Newton iteration cap)",
                      "SOLVER 1 UMFPACK (a direct solve)", "INTERVAL_STEPS 1 (output every step)",
                      "IO VERBOSITY Standard (the log's detail)"],
                     ["FUNCT1 = t/MAXTIME ramps the moment to its full value at MAXTIME",
                      "SHEARCORR 6/7 is the shear correction of the circular cross-section",
                      "TRIADS 0: each node's reference triad is the global frame, the centreline along x",
                      "the clamped node's three Hermite tangent dofs carry ONOFF 0",
                      "the beam starts at its reference geometry (the node coordinates and TRIADS, values) at rest: "
                      "a Reissner beam's rotations have no initial-field form and a Velocity initial field would act "
                      "on the rotation dofs of HERMITE_CENTERLINE's internal nodes"])
    yaml += f'''TITLE:
  - "Dynamic cantilever beam — {n_elem} BEAM3R HERM2LINE3 elements, tip moment"
PROBLEM SIZE:
  DIM: 3
PROBLEM TYPE:
  PROBLEMTYPE: "Structure"
IO:
  VERBOSITY: "Standard"
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/BEAMS:
  OUTPUT_BEAMS: true
  DISPLACEMENT: true
  TRIAD_VISUALIZATIONPOINT: true
  STRAINS_GAUSSPOINT: true
STRUCTURAL DYNAMIC:
  DYNAMICTYPE: "GenAlphaLieGroup"
  TIMESTEP: {timestep:.10g}
  NUMSTEP: {numstep}
  MAXTIME: {maxtime:.10g}
  TOLRES: 1e-06
  TOLDISP: 1e-09
  MAXITER: 80
  MASSLIN: "rotations"
  LINEAR_SOLVER: 1
STRUCTURAL DYNAMIC/GENALPHA:
  RHO_INF: {rho_inf:.10g}
STRUCT NOX/Printing:
  Inner Iteration: false
  Outer Iteration StatusTest: false
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Structure_Solver"
MATERIALS:
  - MAT: 1
    MAT_BeamReissnerElastHyper:
      YOUNG: {E:.10g}
      SHEARMOD: {G:.10g}
      DENS: {dens:.10g}
      CROSSAREA: {A:.10g}
      SHEARCORR: {shearcorr:.10g}
      MOMINPOL: {J:.10g}
      MOMIN2: {I:.10g}
      MOMIN3: {I:.10g}
DESIGN POINT DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 9
    ONOFF: [1, 1, 1, 1, 1, 1, 0, 0, 0]
    VAL: [{clamped}, 0, 0, 0]
    FUNCT: [0, 0, 0, 0, 0, 0, 0, 0, 0]
DESIGN POINT NEUMANN CONDITIONS:
  - E: 2
    NUMDOF: 9
    ONOFF: [0, 0, 0, 0, 1, 0, 0, 0, 0]
    VAL: [0, 0, 0, 0, {tip_moment:.10g}, 0, 0, 0, 0]
    FUNCT: [0, 0, 0, 0, 1, 0, 0, 0, 0]
FUNCT1:
  - SYMBOLIC_FUNCTION_OF_TIME: "t/{maxtime:.10g}"
DNODE-NODE TOPOLOGY:
  - "NODE 1 DNODE 1"
  - "NODE {n_nodes} DNODE 2"
'''
    yaml += _section("DLINE-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DLINE 1" for nid in range(1, n_nodes + 1)],
                     "dline_node_topology",
                     _topo_rule("DLINE", [(1, f"every node, i = 1 .. 2*{n_elem} + 1")]))
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates",
                     [f'one line per node, "NODE i COORD x 0.0 0.0": x = (i - 1)*{length}/(2*{n_elem}), '
                      f'i = 1 .. 2*{n_elem} + 1'])
    yaml += _section("STRUCTURE ELEMENTS",
                     None if mesh is None else [
                         f"{eid} BEAM3R LINE3 {n1} {n2} {nmid} MAT 1 TRIADS 0 0 0 0 0 0 0 0 0 HERMITE_CENTERLINE true"
                         for eid, (n1, n2, nmid) in enumerate(mesh["connectivity"], start=1)],
                     "structure_elements",
                     [f'one line per element, "e BEAM3R LINE3 2e-1 2e+1 2e MAT 1 TRIADS 0 0 0 0 0 0 0 0 0 '
                      f'HERMITE_CENTERLINE true" (end node, end node, midpoint), e = 1 .. {n_elem}'])

    return yaml


def matched_thermo_2d_input(nx=None, ny=None,
                            T_left=None, T_right=None,
                            conductivity=None,
                            capacity=None, *,
                            lx=None, ly=None, timestep=None, numstep=None) -> str:
    """Pure-thermal (PROBLEMTYPE "Thermo") 2D steady heat conduction.

    [0,lx]×[0,ly] QUAD4 mesh with THERMO QUAD4 elements + MAT_Fourier,
    T_left on x=0, T_right on x=lx, insulated top/bottom. Steady state
    (THERMAL DYNAMIC -> DYNAMICTYPE Statics), so the exact solution is
    the linear profile T(x) = T_left + (T_right - T_left) * x / lx.
    Self-contained: inline NODE COORDS, no external mesh files.
    """
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    T_left, T_right = _given(T_left, "T_left"), _given(T_right, "T_right")
    conductivity, capacity = _given(conductivity, "conductivity"), _given(capacity, "capacity")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    etype, esuffix = "THERMO QUAD4", "MAT 1"
    mesh = _rect(nx, ny, lx, ly, "THERMO", etype, esuffix)
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, etype, esuffix)

    yaml = _settings(["SOLVER 1 UMFPACK (a direct solve)"])
    yaml += f'''TITLE:
  - "Pure thermal 2D steady conduction - inline mesh benchmark"
PROBLEM SIZE:
  DIM: 2
PROBLEM TYPE:
  PROBLEMTYPE: "Thermo"
THERMAL DYNAMIC:
  DYNAMICTYPE: Statics
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {numstep * timestep}
  LINEAR_SOLVER: 1
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Thermal_Solver"
MATERIALS:
  - MAT: 1
    MAT_Fourier:
      CAPA: {capacity}
      CONDUCT:
        constant: [{conductivity}]
DESIGN LINE DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_left}]
    FUNCT: [0]
  - E: 2
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_right}]
    FUNCT: [0]
'''

    yaml += _section(
        "DLINE-NODE TOPOLOGY",
        None if mesh is None else ([f"NODE {nid} DLINE 1" for nid in mesh["left_nodes"]]
                                   + [f"NODE {nid} DLINE 2" for nid in mesh["right_nodes"]]),
        "dline_node_topology",
        _topo_rule("DLINE", [(1, "the nodes with a = 0 (x = 0)"), (2, f"a = {nx} (x = {lx})")]))
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("THERMO ELEMENTS", _get(mesh, "elements"), "thermo_elements", cell_rule)

    return yaml


def matched_thermo_3d_input(n=None,
                            T_left=None, T_right=None,
                            conductivity=None,
                            capacity=None,
                            numstep=None,
                            timestep=None, *,
                            lx=None, ly=None, lz=None, T_init=None) -> str:
    """Pure-thermal (PROBLEMTYPE "Thermo") 3D transient heat conduction.

    Block [0,lx]×[0,ly]×[0,lz] with n x n x n THERMO HEX8 elements + MAT_Fourier.
    T_left on the x=0 face, T_right on the x=lx face, insulated elsewhere;
    the initial temperature T_init (a value: an expression in x, y, z), one-step-theta time integration.
    Resolution is the single parameter "n" (NOT nx/ny/nz). Self-contained: inline
    NODE COORDS, no external mesh files.
    """
    n = _count(n, "n")
    T_left, T_right = _given(T_left, "T_left"), _given(T_right, "T_right")
    conductivity, capacity = _given(conductivity, "conductivity"), _given(capacity, "capacity")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    lx, ly, lz = _given(lx, "lx"), _given(ly, "ly"), _given(lz, "lz")
    T_init = _given(T_init, "T_init")
    etype, esuffix = "THERMO HEX8", "MAT 1"
    mesh = _box(n, n, n, lx, ly, lz, "THERMO", etype, esuffix)
    node_rule, cell_rule = _hex_rules(n, n, n, lx, ly, lz, etype, esuffix)
    left_face = _faces(mesh, n, "left")
    right_face = _faces(mesh, n, "right")

    maxtime = numstep * timestep

    yaml = _settings(["DYNAMICTYPE OneStepTheta with 4C's default theta (the time scheme)",
                      "SOLVER 1 UMFPACK (a direct solve)"],
                     ["INITIALFIELD field_by_function with INITFUNCNO 1 names the FUNCT that holds the initial "
                      "temperature (a value)"])
    yaml += f'''TITLE:
  - "Pure thermal 3D transient conduction - inline mesh benchmark"
PROBLEM SIZE:
  DIM: 3
PROBLEM TYPE:
  PROBLEMTYPE: "Thermo"
THERMAL DYNAMIC:
  DYNAMICTYPE: OneStepTheta
  INITIALFIELD: "field_by_function"
  INITFUNCNO: 1
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {maxtime}
  LINEAR_SOLVER: 1
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Thermal_Solver"
MATERIALS:
  - MAT: 1
    MAT_Fourier:
      CAPA: {capacity}
      CONDUCT:
        constant: [{conductivity}]
FUNCT1:
  - SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{T_init}"
DESIGN SURF DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_left}]
    FUNCT: [0]
  - E: 2
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{T_right}]
    FUNCT: [0]
'''

    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else ([f"NODE {nid} DSURFACE 1" for nid in left_face]
                                                + [f"NODE {nid} DSURFACE 2" for nid in right_face]),
                     "dsurf_node_topology",
                     _topo_rule("DSURFACE", [(1, "the nodes with a = 0 (x = 0)"), (2, f"a = {n} (x = {lx})")]))
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("THERMO ELEMENTS", _get(mesh, "elements"), "thermo_elements", cell_rule)

    return yaml


def matched_thermo_transient_mms_input(n=None,
                                       lx=None, ly=None,
                                       kappa=None,
                                       rho=None, c=None,
                                       theta: float = 0.5,
                                       dt=None,
                                       t_end=None,
                                       temp_offset=None,
                                       amp=None,
                                       grad_amp=None,
                                       mode_x=None, mode_y=None,
                                       omega=None,
                                       time_profile: str = "cos") -> str:
    """Transient thermo MMS deck for TEMPORAL convergence studies.

    Manufactured solution on [0,lx] x [0,ly] (PROBLEMTYPE "Thermo",
    THERMO QUAD4 + MAT_Fourier, One-Step-Theta):

        u*(x,y,t) = temp_offset
                    + (amp * sin(kx x) * sin(ky y)
                       + grad_amp * x / lx) * f(t)

    with kx = mode_x*pi/lx, ky = mode_y*pi/ly and
    f(t) = cos(omega t) (time_profile "cos") or exp(-omega t)
    (time_profile "exp"; the time profile is a string model choice). The matching volumetric source

        q = rho*c * du*/dt - kappa * lap(u*)

    is emitted as FUNCT2 and applied through a plain
    "DESIGN SURF NEUMANN CONDITIONS" on a DSURF covering the whole
    domain — in a 2D discretization that condition's geometry is the
    QUAD4 elements themselves, so 4C's thermo body-load path
    (TemperImpl::radiation, which looks up the PLAIN "SurfaceNeumann"
    condition name) integrates it as a volumetric heat source. The
    THERMO-prefixed Neumann sections are registered under
    "ThermoSurfaceNeumann" and are SILENTLY IGNORED in standalone
    Thermo (verified empirically against a built 4C binary).

    Time-dependent Dirichlet u* on the whole boundary (VAL 1.0 scaled
    by FUNCT 1 = exact solution) and INITIALFIELD field_by_function
    from the same function (evaluated at t=0), so the only model error
    is discretization error. On a fixed mesh, halving dt grades the
    temporal order of One-Step-Theta: ~2 for theta=0.5
    (Crank-Nicolson; the 4C OST residual theta-weights the external
    force at t_n / t_{n+1}, i.e. trapezoid quadrature, and consistent
    initial rates are computed), ~1 for theta=1 (backward Euler).
    theta is a setting (the time scheme). Note the error vs the exact solution saturates at the spatial Q1
    floor, so an error-vs-exact dt table flattens at small dt no matter
    how good the time integrator is. Grade the order from Richardson
    differences of consecutive-dt solutions on the SAME mesh: the
    spatial error is identical in both and cancels in the difference,
    leaving the temporal order alone (exercised live 2026-08-01).

    t_end / dt must be a whole number of steps (refused, naming them, otherwise).

    Final-time nodal temperatures land in
    <prefix>-vtk-files/thermo-<step>-0.vtu (point_data key
    "temperature", readable with meshio); INTERVAL_STEPS is set to
    NUMSTEP so step 0 and the final step are written.
    """
    import math

    n = _count(n, "n")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    kappa, rho, c = _given(kappa, "kappa"), _given(rho, "rho"), _given(c, "c")
    dt = _given_float(dt, "dt")
    t_end = _given_float(t_end, "t_end")
    temp_offset, amp, grad_amp = _given(temp_offset, "temp_offset"), _given(amp, "amp"), _given(grad_amp, "grad_amp")
    mode_x = _value({"mode_x": mode_x}, "mode_x", _whole, fmt=MARKUP)
    mode_y = _value({"mode_y": mode_y}, "mode_y", _whole, fmt=MARKUP)
    omega = _given(omega, "omega")
    numstep = _whole_steps(t_end, dt, "t_end", "dt")
    maxtime = numstep * dt

    kx = mode_x * math.pi / lx
    ky = mode_y * math.pi / ly
    rhoc = rho * c
    lap_coeff = kappa * amp * (kx * kx + ky * ky)

    spatial = (f"({amp:.16g}*sin({kx:.16g}*x)*sin({ky:.16g}*y)"
               f" + {grad_amp / lx:.16g}*x)")
    if time_profile == "exp":
        f_t = f"exp(-{omega:.16g}*t)"
        fp_t = f"(-{omega:.16g}*exp(-{omega:.16g}*t))"
    else:  # "cos"
        f_t = f"cos({omega:.16g}*t)"
        fp_t = f"(-{omega:.16g}*sin({omega:.16g}*t))"

    u_exact = f"{temp_offset:.16g} + {spatial}*{f_t}"
    source = (f"{rhoc:.16g}*{spatial}*{fp_t}"
              f" + {lap_coeff:.16g}*sin({kx:.16g}*x)*sin({ky:.16g}*y)"
              f"*{f_t}")

    etype, esuffix = "THERMO QUAD4", "MAT 1"
    mesh = _rect(n, n, lx, ly, "THERMO", etype, esuffix)
    node_rule, cell_rule = _quad_rules(n, n, lx, ly, etype, esuffix)
    boundary = None if mesh is None else sorted(set(mesh["left_nodes"]) | set(mesh["right_nodes"])
                                                | set(mesh["bottom_nodes"]) | set(mesh["top_nodes"]))

    yaml = _settings([f"THETA {theta:.16g} (One-Step-Theta's theta, the time scheme: theta = 1/2 is "
                      f"Crank-Nicolson, Crank & Nicolson 1947; theta = 1 is backward Euler)",
                      "RESULTSEVERY and INTERVAL_STEPS NUMSTEP (output at the start and the end)",
                      "RESTARTEVERY 0 (no restart files)", "SOLVER 1 UMFPACK (a direct solve)"],
                     ["the boundary's and the source's VAL 1.0 scale FUNCT1 and FUNCT2, which carry the data"])
    yaml += f'''TITLE:
  - "Transient thermo MMS — temporal convergence (One-Step-Theta)"
  - "u* = {temp_offset:.6g} + ({amp:.6g}*sin({kx:.6g}x)*sin({ky:.6g}y) + {grad_amp / lx:.6g}x)*f(t), f = {time_profile}(omega t), omega = {omega:.6g}"
PROBLEM SIZE:
  DIM: 2
PROBLEM TYPE:
  PROBLEMTYPE: "Thermo"
THERMAL DYNAMIC:
  DYNAMICTYPE: OneStepTheta
  INITIALFIELD: "field_by_function"
  INITFUNCNO: 1
  TIMESTEP: {dt:.16g}
  NUMSTEP: {numstep}
  MAXTIME: {maxtime:.16g}
  RESULTSEVERY: {numstep}
  RESTARTEVERY: 0
  LINEAR_SOLVER: 1
THERMAL DYNAMIC/ONESTEPTHETA:
  THETA: {theta:.16g}
THERMAL DYNAMIC/RUNTIME VTK OUTPUT:
  OUTPUT_THERMO: true
  TEMPERATURE: true
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: {numstep}
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Thermal_Solver"
MATERIALS:
  - MAT: 1
    MAT_Fourier:
      CAPA: {rhoc:.16g}
      CONDUCT:
        constant: [{kappa:.16g}]
FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{u_exact}"
FUNCT2:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{source}"
DESIGN LINE DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [1.0]
    FUNCT: [1]
DESIGN SURF NEUMANN CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [1.0]
    FUNCT: [2]
'''
    yaml += _section("DLINE-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DLINE 1" for nid in boundary],
                     "dline_node_topology", _topo_rule("DLINE", [(1, "every node on the boundary")]))
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DSURFACE 1" for nid in mesh["all_nodes"]],
                     "dsurf_node_topology", _topo_rule("DSURFACE", [(1, "every node")]))
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("THERMO ELEMENTS", _get(mesh, "elements"), "thermo_elements", cell_rule)

    return yaml


def _whole(v):
    """A whole number as given (a mode number may be 0 or negative), refusing a non-integral one."""
    from .._placeholders import count
    return count(v)


def matched_lubrication_slider_bearing_input(nx=None, ny=None, *,
                                             lx=None, ly=None, x_min=None, y_min=None,
                                             timestep=None, numstep=None, T_end=None,
                                             viscosity=None, density=None,
                                             u_slide_x=None, u_slide_y=None, u_slide_z=None,
                                             height_x=None, height_y=None, height_z=None,
                                             p_ends=None, penalty_cavitation=None, roughness=None) -> str:
    """2-D slider bearing (Reynolds equation) — self-contained inline mesh.

    Ports the authoritative 4C corpus case
    tests/input_files/lubrication_sb_2d.4C.yaml into an inline-mesh
    generator so the catalog row lubrication/slider_bearing_2d runs
    without the external Exodus file the placeholder generator
    template emitted (which aborted 4C's MatchTree, probe 2026-06-12).

    PURE_LUB Reynolds solve on a thin film over [x_min, x_min+lx] x [y_min, y_min+ly]: the lower surface
    moves with the velocity field (u_slide_x, u_slide_y, u_slide_z) (FUNCT2, VELOCITYFIELD), the
    film height field (height_x, height_y, height_z) is prescribed (FUNCT3, HEIGHTFEILD; 4C reads one
    component per spatial dimension), and the pressure is p_ends (Dirichlet) at the inlet (x=x_min) and
    outlet (x=x_min+lx) lines. LUBRICATION QUAD4 elements (2-D surface elements in the film plane) carry
    MAT_lubrication with MAT_lubrication_law_constant viscosity.

    NB: the corpus uses SOLVER "Superlu"; this build's Superlu
    segfaults at the first Reynolds linear solve (the corpus file
    itself crashes with it), so we pin SOLVER 3 to UMFPACK — the
    same direct solver every other working inline input uses here.
    Verified live: rc=0 in ~0.5 s (2026-06-12).
    """
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    x0, y0 = _given(x_min, "x_min"), _given(y_min, "y_min")
    timestep, numstep, T_end = _given(timestep, "timestep"), _count(numstep, "numstep"), _given(T_end, "T_end")
    viscosity, density = _given(viscosity, "viscosity"), _given(density, "density")
    u_slide = [_given(u_slide_x, "u_slide_x"), _given(u_slide_y, "u_slide_y"), _given(u_slide_z, "u_slide_z")]
    height = [_given(height_x, "height_x"), _given(height_y, "height_y"), _given(height_z, "height_z")]
    p_ends = _given(p_ends, "p_ends")
    penalty_cavitation, roughness = _given(penalty_cavitation, "penalty_cavitation"), _given(roughness, "roughness")
    etype, esuffix = "LUBRICATION QUAD4", "MAT 3"
    mesh = _rect(nx, ny, lx, ly, "LUBRICATION", etype, esuffix)
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, etype, esuffix, x0=x0, y0=y0)
    # Shift the generated [0,lx]x[0,ly] grid into [x_min, x_min+lx]x[y_min, y_min+ly]
    # so the FUNCTs (which reference x) see the problem's coordinates.
    shifted_nodes = None
    if mesh is not None and mesh["nodes"] is not None and _known(x0, y0):
        shifted_nodes = []
        for nd in mesh["nodes"]:
            # "NODE id COORD x y z"
            parts = nd.split()
            nid = parts[1]
            x = float(parts[3]) + x0
            y = float(parts[4]) + y0
            shifted_nodes.append(f'NODE {nid} COORD {float(x)!r} {float(y)!r} 0.0')

    # Pressure Dirichlet line = inlet (left, x=x_min) + outlet (right, x=x_min+lx)
    dirich_nodes = None if mesh is None else sorted(set(mesh["left_nodes"]) | set(mesh["right_nodes"]))

    yaml = _settings(["CALCERRORNO 0 (no error against an analytic solution is computed)",
                      "CONVTOL 1e-06 (the Newton stop)",
                      "SOLVER 3 UMFPACK (a direct solve; the corpus case's own direct solver segfaults on this build)",
                      "IO STRUCT_DISP false (no structure output)"],
                     ["FUNCT1 is not referenced by any condition"])
    yaml += f'''TITLE:
  - "2-D slider bearing (Reynolds equation) — inline-mesh benchmark"
  - "Ported from 4C corpus lubrication_sb_2d.4C.yaml"
PROBLEM TYPE:
  PROBLEMTYPE: "Lubrication"
DISCRETISATION:
  NUMSTRUCDIS: 0
  NUMALEDIS: 0
  NUMTHERMDIS: 0
IO:
  STRUCT_DISP: false
LUBRICATION DYNAMIC:
  MAXTIME: {T_end}
  NUMSTEP: {numstep}
  TIMESTEP: {timestep}
  CALCERRORNO: 0
  VELOCITYFIELD: "function"
  VELFUNCNO: 2
  HEIGHTFEILD: "function"
  HFUNCNO: 3
  LINEAR_SOLVER: 3
  CONVTOL: 1e-06
  PENALTY_CAVITATION: {penalty_cavitation}
  ROUGHNESS_STD_DEVIATION: {roughness}
  PURE_LUB: true
SOLVER 3:
  SOLVER: "UMFPACK"
  NAME: "Direct_Solver"
MATERIALS:
  - MAT: 3
    MAT_lubrication:
      LUBRICATIONLAWID: 30
      DENSITY: {density}
  - MAT: 30
    MAT_lubrication_law_constant:
      VISCOSITY: {viscosity}
FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "0.0"
FUNCT2:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{u_slide[0]}"
  - COMPONENT: 1
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{u_slide[1]}"
  - COMPONENT: 2
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{u_slide[2]}"
FUNCT3:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{height[0]}"
  - COMPONENT: 1
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{height[1]}"
  - COMPONENT: 2
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{height[2]}"
DESIGN LINE DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 1
    ONOFF: [1]
    VAL: [{p_ends}]
    FUNCT: [0]
'''

    yaml += _section("DLINE-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DLINE 1" for nid in dirich_nodes],
                     "dline_node_topology",
                     _topo_rule("DLINE", [(1, f"the nodes with a = 0 or a = {nx} (the inlet and the outlet line)")]))
    yaml += _section("NODE COORDS", shifted_nodes, "node_coordinates", node_rule)
    yaml += _section("LUBRICATION ELEMENTS", _get(mesh, "elements"), "lubrication_elements", cell_rule)

    return yaml


def matched_mixture_3d_input(n=None,
                             E=None,
                             nu=None,
                             density=None,
                             load=None, *,
                             lx=None, ly=None, lz=None,
                             u_left_x=None, u_left_y=None, u_left_z=None,
                             timestep=None, numstep=None) -> str:
    """3D block [0,lx]×[0,ly]×[0,lz] under tension with a MAT_Mixture material.

    Routes the catalog's mixture/mixture_3d row (previously a one-line
    comment template that failed validate_input — "Input is not a YAML
    dictionary", probe 2026-06-12). Builds a self-contained inline HEX8
    block whose single material is the 4C Mixture toolbox:

        MAT_Mixture
          -> MIX_Rule_Simple (one constituent, MASSFRAC [1.0])
          -> MIX_Constituent_ElastHyper
          -> ELAST_CoupLogNeoHooke (MODE "YN": C1=E, C2=nu)

    The block mirrors mixture_elast_hyper.4C.yaml / mixture_solid_material
    .4C.yaml in the 4C corpus but with a single isotropic NeoHooke
    constituent so there is no fibre direction to set (the mass
    fractions sum to 1, as the mixture rule requires). KINEM nonlinear
    finite-strain SOLID HEX8 elements, Statics, UMFPACK.

    Left face (x=0) held at (u_left_x, u_left_y, u_left_z), right face (x=lx) pulled in +x by a
    surface Neumann traction `load`. Resolution keyed off `n` (NOT nx/ny/nz).
    """
    n = _count(n, "n")
    E, nu, density, load = _given(E, "E"), _given(nu, "nu"), _given(density, "density"), _given(load, "load")
    lx, ly, lz = _given(lx, "lx"), _given(ly, "ly"), _given(lz, "lz")
    u_left_x, u_left_y, u_left_z = (_given(u_left_x, "u_left_x"), _given(u_left_y, "u_left_y"),
                                    _given(u_left_z, "u_left_z"))
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    etype, esuffix = "SOLID HEX8", "MAT 1 KINEM nonlinear"
    mesh = _box(n, n, n, lx, ly, lz, "STRUCTURE", etype, esuffix)
    node_rule, cell_rule = _hex_rules(n, n, n, lx, ly, lz, etype, esuffix)
    left_face = _faces(mesh, n, "left")
    right_face = _faces(mesh, n, "right")

    yaml = _settings(["TOLDISP and TOLRES (the Newton stop)", "MAXITER (the Newton iteration cap)",
                      "PREDICT TangDis (the Newton predictor)", "SOLVER 1 UMFPACK (a direct solve)",
                      "INTERVAL_STEPS 1 (output every step)"],
                     ["MASSFRAC [1.0]: the single constituent carries the whole mass (the mixture rule's fractions "
                      "sum to 1)"])
    yaml += f'''TITLE:
  - "3D block tension — MAT_Mixture (single NeoHooke constituent)"
PROBLEM TYPE:
  PROBLEMTYPE: "Structure"
PROBLEM SIZE:
  DIM: 3
STRUCTURAL DYNAMIC:
  INT_STRATEGY: Standard
  DYNAMICTYPE: "Statics"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {numstep * timestep}
  TOLDISP: 1e-8
  TOLRES: 1e-8
  MAXITER: 25
  LINEAR_SOLVER: 1
  PREDICT: TangDis
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "direct"
MATERIALS:
  - MAT: 1
    MAT_Mixture:
      MATIDMIXTURERULE: 10
      MATIDSCONST: [11]
  - MAT: 10
    MIX_Rule_Simple:
      DENS: {density}
      MASSFRAC:
        constant: [1.0]
  - MAT: 11
    MIX_Constituent_ElastHyper:
      NUMMAT: 1
      MATIDS: [101]
  - MAT: 101
    ELAST_CoupLogNeoHooke:
      MODE: "YN"
      C1: {E}
      C2: {nu}
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/STRUCTURE:
  OUTPUT_STRUCTURE: true
  DISPLACEMENT: true
DESIGN SURF DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [1, 1, 1]
    VAL: [{u_left_x}, {u_left_y}, {u_left_z}]
    FUNCT: [0, 0, 0]
DESIGN SURF NEUMANN CONDITIONS:
  - E: 2
    NUMDOF: 6
    ONOFF: [1, 0, 0, 0, 0, 0]
    VAL: [{load}, 0.0, 0.0, 0.0, 0.0, 0.0]
    FUNCT: [0, 0, 0, 0, 0, 0]
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("STRUCTURE ELEMENTS", _get(mesh, "elements"), "structure_elements", cell_rule)
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else ([f"NODE {nid} DSURFACE 1" for nid in left_face]
                                                + [f"NODE {nid} DSURFACE 2" for nid in right_face]),
                     "dsurf_node_topology",
                     _topo_rule("DSURFACE", [(1, "the nodes with a = 0 (x = 0)"), (2, f"a = {n} (x = {lx})")]))

    return yaml


def matched_constraint_3d_input(n=None,
                                E=None,
                                nu=None,
                                load=None, *,
                                lx=None, ly=None, lz=None, rho=None,
                                u_left_x=None, u_left_y=None, u_left_z=None,
                                timestep=None, numstep=None) -> str:
    """3D block with a multi-point coupling constraint (DESIGN POINT
    COUPLING CONDITIONS) tying a set of nodes to move identically.

    Routes the catalog's constraint/constraint_3d row (previously a
    one-line comment template that failed validate_input — "Input is not
    a YAML dictionary", probe 2026-06-12). Builds a self-contained
    inline HEX8 block (St. Venant-Kirchhoff, Statics, UMFPACK) and adds a
    real constraint: a DESIGN POINT COUPLING CONDITION that gathers the
    free-face (x=lx) nodes into one design point set and couples their
    y- and z-displacements so the loaded face translates rigidly in the
    transverse directions — a linear multi-point constraint enforced
    directly by 4C (mirrors sohex8_distributed-pointcoupling.4C.yaml in
    the corpus, the DESIGN POINT COUPLING CONDITIONS / DNODE-NODE
    pattern, on a structured block).

    Left face (x=0) held at (u_left_x, u_left_y, u_left_z), right face (x=lx) pulled in +x by a
    surface Neumann traction `load`. Resolution keyed off `n` (NOT nx/ny/nz).
    """
    n = _count(n, "n")
    E, nu, load, rho = _given(E, "E"), _given(nu, "nu"), _given(load, "load"), _given(rho, "rho")
    lx, ly, lz = _given(lx, "lx"), _given(ly, "ly"), _given(lz, "lz")
    u_left_x, u_left_y, u_left_z = (_given(u_left_x, "u_left_x"), _given(u_left_y, "u_left_y"),
                                    _given(u_left_z, "u_left_z"))
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    etype, esuffix = "SOLID HEX8", "MAT 1 KINEM nonlinear"
    mesh = _box(n, n, n, lx, ly, lz, "STRUCTURE", etype, esuffix)
    node_rule, cell_rule = _hex_rules(n, n, n, lx, ly, lz, etype, esuffix)
    left_face = _faces(mesh, n, "left")
    right_face = _faces(mesh, n, "right")

    yaml = _settings(["TOLDISP and TOLRES (the Newton stop)", "MAXITER (the Newton iteration cap)",
                      "PREDICT TangDis (the Newton predictor)", "SOLVER 1 UMFPACK (a direct solve)",
                      "INTERVAL_STEPS 1 (output every step)"],
                     ["DESIGN POINT COUPLING CONDITIONS ONOFF [0, 1, 1] is the constraint: it ties the loaded "
                      "face's y- and z-displacements together"])
    yaml += f'''TITLE:
  - "3D block — multi-point coupling constraint on loaded face"
PROBLEM TYPE:
  PROBLEMTYPE: "Structure"
PROBLEM SIZE:
  DIM: 3
STRUCTURAL DYNAMIC:
  INT_STRATEGY: Standard
  DYNAMICTYPE: "Statics"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {numstep * timestep}
  TOLDISP: 1e-8
  TOLRES: 1e-8
  MAXITER: 25
  LINEAR_SOLVER: 1
  PREDICT: TangDis
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "direct"
MATERIALS:
  - MAT: 1
    MAT_Struct_StVenantKirchhoff:
      YOUNG: {E}
      NUE: {nu}
      DENS: {rho}
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/STRUCTURE:
  OUTPUT_STRUCTURE: true
  DISPLACEMENT: true
DESIGN SURF DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [1, 1, 1]
    VAL: [{u_left_x}, {u_left_y}, {u_left_z}]
    FUNCT: [0, 0, 0]
DESIGN SURF NEUMANN CONDITIONS:
  - E: 2
    NUMDOF: 6
    ONOFF: [1, 0, 0, 0, 0, 0]
    VAL: [{load}, 0.0, 0.0, 0.0, 0.0, 0.0]
    FUNCT: [0, 0, 0, 0, 0, 0]
DESIGN POINT COUPLING CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [0, 1, 1]
'''

    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("STRUCTURE ELEMENTS", _get(mesh, "elements"), "structure_elements", cell_rule)

    # Couple the loaded-face nodes into one design point set: their
    # y/z displacements are tied together (the MPC).
    yaml += _section("DNODE-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DNODE 1" for nid in right_face],
                     "dnode_node_topology",
                     _topo_rule("DNODE", [(1, f"the nodes with a = {n} (x = {lx}, the loaded face)")]))
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else ([f"NODE {nid} DSURFACE 1" for nid in left_face]
                                                + [f"NODE {nid} DSURFACE 2" for nid in right_face]),
                     "dsurf_node_topology",
                     _topo_rule("DSURFACE", [(1, "the nodes with a = 0 (x = 0)"), (2, f"a = {n} (x = {lx})")]))

    return yaml


def matched_membrane_2d_input(nx=None, ny=None,
                              lx=None, ly=None,
                              E=None, nu=None,
                              thick=None,
                              stretch=None, *,
                              rho=None, timestep=None, numstep=None,
                              u_patch_y=None, u_patch_z=None) -> str:
    """Flat MEMBRANE4 QUAD4 patch under a prescribed uniaxial stretch.

    Self-contained inline-mesh structural membrane (PROBLEMTYPE
    "Structure"), modelled on tests/input_files/membrane_patch_new_struct
    .4C.yaml. Membranes carry NO bending stiffness, so an unconstrained
    membrane under a traction load has a singular stiffness matrix
    (zero-eigenvalue out-of-plane modes - the membrane.py pitfalls call
    this out). The corpus patch avoids this by prescribing the FULL
    displacement field of every node via Dirichlet conditions: a uniaxial
    stretch in x (u_x = stretch * t * x) plus u_y = u_patch_y and u_z = u_patch_z. That makes the solve
    unconditionally well-posed (no free DOFs left to buckle), so it
    converges at any E. The membrane material is MAT_Membrane_ElastHyper
    wrapping an ELAST_IsoNeoHooke (MUE = E / (2*(1+nu))), element token
    "MEMBRANE4 QUAD4 ... KINEM nonlinear THICK <t> STRESS_STRAIN
    plane_stress" copied from the corpus element line.
    """
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    E, nu, thick, stretch = _given(E, "E"), _given(nu, "nu"), _given(thick, "thick"), _given(stretch, "stretch")
    rho = _given(rho, "rho")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    u_patch_y, u_patch_z = _given(u_patch_y, "u_patch_y"), _given(u_patch_z, "u_patch_z")
    mue = E / (2.0 * (1.0 + nu))
    etype = "MEMBRANE4 QUAD4"
    esuffix = f"MAT 1 KINEM nonlinear THICK {thick} STRESS_STRAIN plane_stress"
    mesh = _rect(nx, ny, lx, ly, "STRUCTURE", etype, esuffix)
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, etype, esuffix)

    maxtime = numstep * timestep
    # NB: no "PROBLEM SIZE: DIM:" section — MEMBRANE4 elements are
    # surface elements embedded in 3D ambient space (the corpus
    # membrane_patch_new_struct.4C.yaml omits PROBLEM SIZE too).
    # Forcing DIM: 2 makes 4C SIGFPE in initialize_elements().
    yaml = _settings(["THETA 1 (One-Step-Theta with theta = 1: backward Euler; theta = 1/2 would be "
                      "Crank-Nicolson, Crank & Nicolson 1947)",
                      "TOLDISP and TOLRES (the Newton stop)", "MAXITER (the Newton iteration cap)",
                      "LOADLIN true (the load's linearization)", "SOLVER 1 UMFPACK (a direct solve)",
                      "IO STRUCT_STRESS Cauchy and STRUCT_STRAIN GL (the output measures)",
                      "INTERVAL_STEPS 1 (output every step)"],
                     ["the Dirichlet VAL [1, 1, 1] scales FUNCT1, which carries the prescribed displacement "
                      "field", "every dof is prescribed on DSURFACE 1 (every node), so the initial state is that "
                      "field's at t = 0, no separate value"])
    yaml += f"""TITLE:
  - "Membrane patch {lx}x{ly} - prescribed uniaxial stretch (inline mesh)"
PROBLEM TYPE:
  PROBLEMTYPE: "Structure"
IO:
  STRUCT_STRESS: "Cauchy"
  STRUCT_STRAIN: "GL"
STRUCTURAL DYNAMIC:
  DYNAMICTYPE: "OneStepTheta"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {maxtime}
  TOLDISP: 1e-9
  TOLRES: 1e-9
  MAXITER: 25
  LOADLIN: true
  LINEAR_SOLVER: 1
STRUCTURAL DYNAMIC/ONESTEPTHETA:
  THETA: 1
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Structure_Solver"
MATERIALS:
  - MAT: 1
    MAT_Membrane_ElastHyper:
      NUMMAT: 1
      MATIDS: [2]
      DENS: {rho}
  - MAT: 2
    ELAST_IsoNeoHooke:
      MUE:
        constant: {mue}
FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "a*x"
  - COMPONENT: 1
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{u_patch_y}"
  - COMPONENT: 2
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{u_patch_z}"
  - VARIABLE: 0
    NAME: "a"
    TYPE: "multifunction"
    NUMPOINTS: 2
    TIMES: [0, {maxtime}]
    DESCRIPTION: ["{stretch}*t"]
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/STRUCTURE:
  OUTPUT_STRUCTURE: true
  DISPLACEMENT: true
DESIGN SURF DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [1, 1, 1]
    VAL: [1, 1, 1]
    FUNCT: [1, 1, 1]
"""

    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DSURFACE 1" for nid in mesh["all_nodes"]],
                     "dsurf_node_topology", _topo_rule("DSURFACE", [(1, "every node")]))
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("STRUCTURE ELEMENTS", _get(mesh, "elements"), "structure_elements", cell_rule)

    return yaml


def matched_shell_3d_input(nx=None, ny=None,
                           lx=None, ly=None,
                           E=None, nu=None,
                           thick=None,
                           load=None, *,
                           rho=None, timestep=None, numstep=None,
                           u_clamped_x=None, u_clamped_y=None, u_clamped_z=None,
                           dir_clamped_x=None, dir_clamped_y=None, dir_clamped_z=None) -> str:
    """Flat SHELL7P QUAD4 clamped cantilever under transverse pressure.

    Self-contained inline-mesh structural shell (PROBLEMTYPE
    "Structure"). The SHELL7P element + material/BC pattern is copied
    from tests/input_files/shell7p_spring_dashpot.4C.yaml: element token
    "SHELL7P QUAD4 ... MAT 1 THICK <t> EAS N_7 N_7 N_4 N_4 N_4 SDC 1.0
    USE_ANS true", material MAT_ElastHyper wrapping ELAST_CoupNeoHooke,
    and a DESIGN SURF NEUMANN orthopressure load. The shell lies in the
    z=0 plane (a flat QUAD4 patch); the left edge (x=0) is held (its 3 displacement and 3 director dofs at
    the u_clamped_* and dir_clamped_* values) and a transverse orthopressure `load` is applied to the
    surface, producing a bending cantilever.

    SHELL7P carries bending stiffness, so unlike the membrane it is
    well-posed under a traction load once one edge is clamped.
    """
    nx, ny = _count(nx, "nx"), _count(ny, "ny")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    E, nu, thick, load = _given(E, "E"), _given(nu, "nu"), _given(thick, "thick"), _given(load, "load")
    rho = _given(rho, "rho")
    timestep, numstep = _given(timestep, "timestep"), _count(numstep, "numstep")
    clamped = ", ".join(str(_given(v, k)) for v, k in (
        (u_clamped_x, "u_clamped_x"), (u_clamped_y, "u_clamped_y"), (u_clamped_z, "u_clamped_z"),
        (dir_clamped_x, "dir_clamped_x"), (dir_clamped_y, "dir_clamped_y"), (dir_clamped_z, "dir_clamped_z")))
    etype = "SHELL7P QUAD4"
    esuffix = f"MAT 1 THICK {thick} EAS N_7 N_7 N_4 N_4 N_4 SDC 1.0 USE_ANS true"
    mesh = _rect(nx, ny, lx, ly, "STRUCTURE", etype, esuffix)
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, etype, esuffix)

    yaml = _settings(["the element technology EAS N_7 N_7 N_4 N_4 N_4, SDC 1.0 and USE_ANS true (locking "
                      "remedies of the element)", "TOLDISP and TOLRES (the Newton stop)",
                      "MAXITER (the Newton iteration cap)", "LOADLIN true (the load's linearization)",
                      "SOLVER 1 UMFPACK (a direct solve)",
                      "IO STRUCT_STRESS Cauchy and STRUCT_STRAIN GL (the output measures)",
                      "INTERVAL_STEPS 1 (output every step)"],
                     ["FUNCT1 = t scales the load: the pressure at time t is t times VAL",
                      "SHELL7P's dofs 4 to 6 are the director's increments"])
    yaml += f"""TITLE:
  - "Shell7p clamped cantilever {lx}x{ly} - transverse pressure (inline mesh)"
PROBLEM SIZE:
  DIM: 3
PROBLEM TYPE:
  PROBLEMTYPE: "Structure"
IO:
  STRUCT_STRESS: "Cauchy"
  STRUCT_STRAIN: "GL"
STRUCTURAL DYNAMIC:
  INT_STRATEGY: Standard
  DYNAMICTYPE: "Statics"
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {numstep * timestep}
  TOLDISP: 1e-9
  TOLRES: 1e-9
  MAXITER: 25
  LOADLIN: true
  LINEAR_SOLVER: 1
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Structure_Solver"
MATERIALS:
  - MAT: 1
    MAT_ElastHyper:
      NUMMAT: 1
      MATIDS: [2]
      DENS: {rho}
  - MAT: 2
    ELAST_CoupNeoHooke:
      YOUNG: {E}
      NUE: {nu}
FUNCT1:
  - SYMBOLIC_FUNCTION_OF_SPACE_TIME: "t"
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/STRUCTURE:
  OUTPUT_STRUCTURE: true
  DISPLACEMENT: true
DESIGN LINE DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 6
    ONOFF: [1, 1, 1, 1, 1, 1]
    VAL: [{clamped}]
    FUNCT: [0, 0, 0, 0, 0, 0]
DESIGN SURF NEUMANN CONDITIONS:
  - E: 1
    NUMDOF: 6
    ONOFF: [0, 0, 1, 0, 0, 0]
    VAL: [0, 0, {load}, 0, 0, 0]
    FUNCT: [0, 0, 1, 0, 0, 0]
    TYPE: "orthopressure"
"""

    yaml += _section("DLINE-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DLINE 1" for nid in mesh["left_nodes"]],
                     "dline_node_topology", _topo_rule("DLINE", [(1, "the nodes with a = 0 (x = 0)")]))
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {nid} DSURFACE 1" for nid in mesh["all_nodes"]],
                     "dsurf_node_topology", _topo_rule("DSURFACE", [(1, "every node")]))
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("STRUCTURE ELEMENTS", _get(mesh, "elements"), "structure_elements", cell_rule)

    return yaml


def matched_cardiovascular0d_windkessel_input(
    n=None,
    E=None, nu=None, density=None,
    C=None, R_p=None, Z_c=None,
    L=None, p_ref=None, p_0=None,
    pressure_rate=None, numstep=None, timestep=None, *,
    lx=None, ly=None, lz=None, m_damp=None, k_damp=None,
    u_clamped_x=None, u_clamped_y=None, u_clamped_z=None,
) -> str:
    """0-D cardiovascular 4-element Windkessel coupled to a 3-D solid.

    Ports tests/input_files/cardiovascular0d_4elementwindkessel_structure_direct_stat.4C.yaml:
    a structural HEX8 block [0,lx]×[0,ly]×[0,lz] (StVenantKirchhoff) whose x=lx face is closed off
    against a lumped-parameter 4-element Windkessel model (C, R_p, Z_c, L, p_ref, p_0)
    via DESIGN SURF CARDIOVASCULAR 0D 4-ELEMENT WINDKESSEL + 0D-STRUCTURE
    COUPLING conditions. The cavity volume seen by the 0D model is integrated
    over that surface (DESIGN SURFACE VOLUME MONITOR 3D). The x=0 face is
    held at (u_clamped_x, u_clamped_y, u_clamped_z); an orthopressure rising as pressure_rate*t
    (FUNCT1) on the coupled face drives a cavity-volume change so the monolithic 0D-3D system is
    genuinely exercised. M_DAMP and K_DAMP are the Rayleigh damping coefficients (values).

    Self-contained: inline NODE COORDS, no external mesh and no external NOX
    "Status Test" XML - omitting STRUCT NOX/Status Test makes 4C build the
    convergence test from STRUCTURAL DYNAMIC TOLDISP/TOLRES (including the
    Cardiovascular0D quantity), see structure_new_nln_solver_factory.cpp.
    Statics integrator (the simplest of the corpus _stat/_ost/_genalpha set).
    Resolution is the single param "n" (NOT nx/ny/nz).
    """
    n = _count(n, "n")
    E, nu, density = _given(E, "E"), _given(nu, "nu"), _given(density, "density")
    C, R_p, Z_c = _given(C, "C"), _given(R_p, "R_p"), _given(Z_c, "Z_c")
    L, p_ref, p_0 = _given(L, "L"), _given(p_ref, "p_ref"), _given(p_0, "p_0")
    pressure_rate = _given(pressure_rate, "pressure_rate")
    numstep, timestep = _count(numstep, "numstep"), _given(timestep, "timestep")
    lx, ly, lz = _given(lx, "lx"), _given(ly, "ly"), _given(lz, "lz")
    m_damp, k_damp = _given(m_damp, "m_damp"), _given(k_damp, "k_damp")
    u_clamped_x, u_clamped_y, u_clamped_z = (_given(u_clamped_x, "u_clamped_x"), _given(u_clamped_y, "u_clamped_y"),
                                             _given(u_clamped_z, "u_clamped_z"))
    etype, esuffix = "SOLID HEX8", "MAT 1 KINEM nonlinear"
    mesh = _box(n, n, n, lx, ly, lz, "STRUCTURE", etype, esuffix)
    node_rule, cell_rule = _hex_rules(n, n, n, lx, ly, lz, etype, esuffix)
    # x=0 face: clamped Dirichlet.   x=lx face: 0D-windkessel-coupled cavity.
    fixed_face = _faces(mesh, n, "left")
    coupled_face = _faces(mesh, n, "right")

    maxtime = numstep * timestep

    yaml = _settings(["TIMINT_THETA 1 (the 0D model's One-Step-Theta with theta = 1: backward Euler; theta = 1/2 "
                      "would be Crank-Nicolson, Crank & Nicolson 1947)",
                      "TOL_CARDVASC0D_RES, TOLDISP and TOLRES (the Newton stops)",
                      "MAXITER (the Newton iteration cap)", "LOADLIN true (the load's linearization)",
                      "PRESTRESSTIME past MAXTIME (no prestressing happens in the run)",
                      "SOLVER 1 UMFPACK (a direct solve)",
                      "IO STRUCT_STRESS Cauchy and STRUCT_STRAIN GL (the output measures)"],
                     ["the orthopressure's VAL -1 is its sign: FUNCT1 > 0 pushes against the face's outward "
                      "normal"])
    yaml += f'''TITLE:
  - "0D 4-element Windkessel coupled to a 3D solid - inline mesh benchmark"
PROBLEM SIZE:
  DIM: 3
PROBLEM TYPE:
  PROBLEMTYPE: "Structure"
IO:
  STRUCT_STRESS: "Cauchy"
  STRUCT_STRAIN: "GL"
SOLVER 1:
  SOLVER: "UMFPACK"
CARDIOVASCULAR 0D-STRUCTURE COUPLING:
  TOL_CARDVASC0D_RES: 1e-06
  TIMINT_THETA: 1
  LINEAR_COUPLED_SOLVER: 1
STRUCTURAL DYNAMIC:
  DYNAMICTYPE: "Statics"
  PRESTRESSTIME: {maxtime + timestep + 0.001}
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  MAXTIME: {maxtime}
  M_DAMP: {m_damp}
  K_DAMP: {k_damp}
  TOLDISP: 1e-07
  TOLRES: 1e-05
  MAXITER: 500
  LOADLIN: true
  LINEAR_SOLVER: 1
MATERIALS:
  - MAT: 1
    MAT_Struct_StVenantKirchhoff:
      YOUNG: {E}
      NUE: {nu}
      DENS: {density}
FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{pressure_rate}*t"
DESIGN SURF NEUMANN CONDITIONS:
  - E: 2
    NUMDOF: 6
    ONOFF: [1, 0, 0, 0, 0, 0]
    VAL: [-1, 0, 0, 0, 0, 0]
    FUNCT: [1, 0, 0, 0, 0, 0]
    TYPE: "orthopressure"
DESIGN SURF DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [1, 1, 1]
    VAL: [{u_clamped_x}, {u_clamped_y}, {u_clamped_z}]
    FUNCT: [0, 0, 0]
DESIGN SURFACE VOLUME MONITOR 3D:
  - E: 2
    ConditionID: 1
DESIGN SURF CARDIOVASCULAR 0D 4-ELEMENT WINDKESSEL CONDITIONS:
  - E: 2
    id: 0
    C: {C}
    R_p: {R_p}
    Z_c: {Z_c}
    L: {L}
    p_ref: {p_ref}
    p_0: {p_0}
DESIGN SURF CARDIOVASCULAR 0D-STRUCTURE COUPLING CONDITIONS:
  - E: 2
    coupling_id: 0
'''

    # DSURFACE 1 = clamped face (E:1), DSURFACE 2 = windkessel face (E:2).
    yaml += _section("DSURF-NODE TOPOLOGY",
                     None if mesh is None else ([f"NODE {nid} DSURFACE 1" for nid in fixed_face]
                                                + [f"NODE {nid} DSURFACE 2" for nid in coupled_face]),
                     "dsurf_node_topology",
                     _topo_rule("DSURFACE", [(1, "the nodes with a = 0 (x = 0)"),
                                             (2, f"a = {n} (x = {lx}, the Windkessel face)")]))
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("STRUCTURE ELEMENTS", _get(mesh, "elements"), "structure_elements", cell_rule)

    return yaml


def _fluid_quad4_mesh(nx: int, ny: int, lx, ly) -> dict:
    """QUAD4 mesh tagged as FLUID elements (MAT 1, NA Euler)."""
    return generate_quad4_rectangle(
        nx, ny, lx, ly,
        element_section="FLUID",
        element_type="FLUID QUAD4",
        element_suffix="MAT 1 NA Euler",
    )


_FLUID_SETTINGS = [
    "TIMEINTEGR Np_Gen_Alpha with ALPHA_M 0.8333, ALPHA_F 0.6666 and GAMMA 0.6666 (the generalized-alpha method for "
    "first-order systems with rho_inf = 1/2, Jansen, Whiting & Hulbert 2000)",
    "NONLINITER Newton with ITEMAX 10 (the Newton iteration cap)",
    "STABTYPE residual_based with CHARELELENGTH_PC root_of_volume (the stabilization's definition)",
    "SOLVER 1 UMFPACK (a direct solve)", "INTERVAL_STEPS 1 (output every step)"]


def _fluid_common_sections(nx, ny, title: str,
                           viscosity, density,
                           numstep, timestep, structure=(), start_funct=None) -> str:
    """Shared PROBLEM/SOLVER/MATERIALS block for a 2D incompressible
    Navier-Stokes case (PROBLEMTYPE Fluid, Np_Gen_Alpha + UMFPACK).

    Mirrors the corpus case f2_channel20x20_drt_weak.4C.yaml but with
    a self-contained UMFPACK solver (no external XML) and strong
    Dirichlet conditions instead of weak ones.
    """
    maxtime = numstep * timestep
    return _settings(_FLUID_SETTINGS, structure) + f'''TITLE:
  - "{title}"
PROBLEM SIZE:
  DIM: 2
PROBLEM TYPE:
  PROBLEMTYPE: "Fluid"
FLUID DYNAMIC:
  PHYSICAL_TYPE: "Incompressible"
  LINEAR_SOLVER: 1
  TIMEINTEGR: "Np_Gen_Alpha"
  NONLINITER: Newton
  NUMSTEP: {numstep}
  TIMESTEP: {timestep:.10g}
  MAXTIME: {maxtime:.10g}
  ITEMAX: 10
  ALPHA_M: 0.8333
  ALPHA_F: 0.6666
  GAMMA: 0.6666
  INITIALFIELD: "field_by_function"
  STARTFUNCNO: {start_funct}
FLUID DYNAMIC/RESIDUAL-BASED STABILIZATION:
  STABTYPE: "residual_based"
  CHARELELENGTH_PC: "root_of_volume"
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Fluid_Solver"
MATERIALS:
  - MAT: 1
    MAT_fluid:
      DYNVISCOSITY: {viscosity:.10g}
      DENSITY: {density:.10g}
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/FLUID:
  OUTPUT_FLUID: true
  VELOCITY: true
'''


def _at_least_two(n, name, why):
    """A count the structure needs at least 2 of: refused, naming it and why, when it is 1."""
    if _known(n) and n < 2:
        raise ValueError(f"the value {name} = {n!r} is refused: {why}")
    return n


def matched_fluid_cavity_input(
    nx=None, ny=None,
    lx=None, ly=None,
    u_lid=None,
    viscosity=None, density=None,
    numstep=None, timestep=None, *,
    u_lid_y=None, u_bottom_x=None, u_bottom_y=None, u_init_x=None, u_init_y=None, p_init=None,
    u_left_x=None, u_left_y=None, u_right_x=None, u_right_y=None,
) -> str:
    """2D lid-driven cavity, incompressible Navier-Stokes.

    Cavity [0,lx]x[0,ly]: the bottom, left and right walls held at their
    (u_<wall>_x, u_<wall>_y); the top lid moves with the prescribed velocity
    (u_lid, u_lid_y). Self-contained inline FLUID QUAD4 mesh,
    MAT_fluid, Np_Gen_Alpha time integration, UMFPACK solver. No
    external mesh file.

    DLINE topology: 1 bottom, 2 top (lid), 3 left,
    4 right. The lid line excludes its two corner nodes so the
    moving-lid and wall Dirichlet values never disagree on a
    shared corner; it therefore needs nx >= 2 (an interior top node).
    """
    nx = _at_least_two(_count(nx, "nx"), "nx", "the lid line holds the top edge's interior nodes, which exist "
                                               "for nx >= 2")
    ny = _count(ny, "ny")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    u_lid, u_lid_y = _given(u_lid, "u_lid"), _given(u_lid_y, "u_lid_y")
    u_init_x, u_init_y, p_init = _given(u_init_x, "u_init_x"), _given(u_init_y, "u_init_y"), _given(p_init, "p_init")
    viscosity, density = _given(viscosity, "viscosity"), _given(density, "density")
    numstep, timestep = _count(numstep, "numstep"), _given(timestep, "timestep")
    u_bottom_x, u_bottom_y = _given(u_bottom_x, "u_bottom_x"), _given(u_bottom_y, "u_bottom_y")
    u_left_x, u_left_y = _given(u_left_x, "u_left_x"), _given(u_left_y, "u_left_y")
    u_right_x, u_right_y = _given(u_right_x, "u_right_x"), _given(u_right_y, "u_right_y")
    mesh = _fluid_quad4_mesh(nx, ny, lx, ly) if _known(nx, ny) else None
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, "FLUID QUAD4", "MAT 1 NA Euler")
    title = f"Lid-driven cavity {nx}x{ny} — self-contained inline mesh"
    yaml = _fluid_common_sections(
        nx, ny, title, viscosity, density, numstep, timestep,
        ["DESIGN POINT DIRICH pins the pressure (dof 3) at the corner node DNODE 1: the gauge of the enclosed "
         "flow's pressure, not a datum"], start_funct=1)
    yaml += f'''FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{u_init_x}"
  - COMPONENT: 1
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{u_init_y}"
  - COMPONENT: 2
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{p_init}"
'''
    # NUMDOF 3 = (vx, vy, p) in 2D fluid. The cavity is fully enclosed by
    # velocity Dirichlet conditions, so the incompressible pressure is
    # determined only up to a constant (singular pressure null space ->
    # divide-by-zero in the solver). Pin the pressure at one corner node
    # (DNODE 1, ONOFF only on the 3rd = pressure dof) to remove it.
    yaml += f'''DESIGN POINT DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [0, 0, 1]
    VAL: [0, 0, 0]
    FUNCT: [0, 0, 0]
DESIGN LINE DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [1, 1, 0]
    VAL: [{u_bottom_x}, {u_bottom_y}, 0]
    FUNCT: [0, 0, 0]
  - E: 3
    NUMDOF: 3
    ONOFF: [1, 1, 0]
    VAL: [{u_left_x}, {u_left_y}, 0]
    FUNCT: [0, 0, 0]
  - E: 4
    NUMDOF: 3
    ONOFF: [1, 1, 0]
    VAL: [{u_right_x}, {u_right_y}, 0]
    FUNCT: [0, 0, 0]
  - E: 2
    NUMDOF: 3
    ONOFF: [1, 1, 0]
    VAL: [{u_lid:.10g}, {u_lid_y}, 0]
    FUNCT: [0, 0, 0]
'''
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("FLUID ELEMENTS", _get(mesh, "elements"), "fluid_elements", cell_rule)
    yaml += _section("DNODE-NODE TOPOLOGY",
                     None if mesh is None else [f"NODE {mesh['bottom_nodes'][0]} DNODE 1"],
                     "dnode_node_topology",
                     _topo_rule("DNODE", [(1, "the bottom-left corner node a = b = 0")]))
    yaml += _section(
        "DLINE-NODE TOPOLOGY",
        None if mesh is None else (
            [f"NODE {nid} DLINE 1" for nid in mesh["bottom_nodes"]]
            # Lid: interior nodes only (corners belong to side walls).
            + [f"NODE {nid} DLINE 2" for nid in mesh["top_nodes"][1:-1]]
            + [f"NODE {nid} DLINE 3" for nid in mesh["left_nodes"]]
            + [f"NODE {nid} DLINE 4" for nid in mesh["right_nodes"]]),
        "dline_node_topology",
        _topo_rule("DLINE", [(1, "the nodes with b = 0 (the bottom wall)"),
                             (2, f"b = {ny} and 0 < a < {nx} (the lid without its corners)"),
                             (3, "a = 0 (the left wall)"), (4, f"a = {nx} (the right wall)")]))
    return yaml


def matched_fluid_channel_input(
    nx=None, ny=None,
    lx=None, ly=None,
    u_max=None,
    viscosity=None, density=None,
    numstep=None, timestep=None, *,
    u_bottom_x=None, u_bottom_y=None, u_top_x=None, u_top_y=None, u_inlet_y=None,
    u_init_x=None, u_init_y=None, p_init=None,
) -> str:
    """2D plane channel flow, incompressible Navier-Stokes.

    Channel [0,lx]x[0,ly]: parabolic inlet velocity (peak u_max, y-component u_inlet_y) at
    x=0, the top and bottom walls held at (u_top_x, u_top_y) and (u_bottom_x, u_bottom_y), natural (do-nothing)
    outflow at x=lx. Self-contained inline FLUID QUAD4 mesh, MAT_fluid,
    Np_Gen_Alpha + UMFPACK. No external mesh.

    DLINE topology: 1 bottom wall, 2 top wall, 3 inlet (x=0). The inlet
    parabola vanishes at both walls so it is consistent with no-slip on
    the shared corner nodes; the outlet (x=lx) carries no Dirichlet
    condition (natural outflow). The inlet line holds the left edge's interior nodes, so ny >= 2.
    """
    u_init_x, u_init_y, p_init = _given(u_init_x, "u_init_x"), _given(u_init_y, "u_init_y"), _given(p_init, "p_init")
    nx = _count(nx, "nx")
    ny = _at_least_two(_count(ny, "ny"), "ny", "the inlet line holds the left edge's interior nodes, which exist "
                                               "for ny >= 2")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    u_max = _given(u_max, "u_max")
    viscosity, density = _given(viscosity, "viscosity"), _given(density, "density")
    numstep, timestep = _count(numstep, "numstep"), _given(timestep, "timestep")
    u_bottom_x, u_bottom_y = _given(u_bottom_x, "u_bottom_x"), _given(u_bottom_y, "u_bottom_y")
    u_top_x, u_top_y = _given(u_top_x, "u_top_x"), _given(u_top_y, "u_top_y")
    u_inlet_y = _given(u_inlet_y, "u_inlet_y")
    mesh = _fluid_quad4_mesh(nx, ny, lx, ly) if _known(nx, ny) else None
    node_rule, cell_rule = _quad_rules(nx, ny, lx, ly, "FLUID QUAD4", "MAT 1 NA Euler")
    profile = f"{4.0 * u_max / (ly * ly):.10g}*y*({ly:.10g}-y)"
    title = f"Plane channel flow {nx}x{ny} — self-contained inline mesh"
    yaml = _fluid_common_sections(
        nx, ny, title, viscosity, density, numstep, timestep,
        ["the inlet's VAL 1 scales FUNCT1, which carries the profile"], start_funct=2)
    yaml += f'''FUNCT1:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{profile}"
FUNCT2:
  - COMPONENT: 0
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{u_init_x}"
  - COMPONENT: 1
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{u_init_y}"
  - COMPONENT: 2
    SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{p_init}"
DESIGN LINE DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [1, 1, 0]
    VAL: [{u_bottom_x}, {u_bottom_y}, 0]
    FUNCT: [0, 0, 0]
  - E: 2
    NUMDOF: 3
    ONOFF: [1, 1, 0]
    VAL: [{u_top_x}, {u_top_y}, 0]
    FUNCT: [0, 0, 0]
  - E: 3
    NUMDOF: 3
    ONOFF: [1, 1, 0]
    VAL: [1, {u_inlet_y}, 0]
    FUNCT: [1, 0, 0]
'''
    yaml += _section("NODE COORDS", _get(mesh, "nodes"), "node_coordinates", node_rule)
    yaml += _section("FLUID ELEMENTS", _get(mesh, "elements"), "fluid_elements", cell_rule)
    yaml += _section(
        "DLINE-NODE TOPOLOGY",
        None if mesh is None else (
            [f"NODE {nid} DLINE 1" for nid in mesh["bottom_nodes"]]
            + [f"NODE {nid} DLINE 2" for nid in mesh["top_nodes"]]
            # Inlet: interior nodes only (corners belong to the walls so the
            # parabola-vs-wall values agree at y=0 and y=ly anyway, but
            # excluding them keeps the walls authoritative).
            + [f"NODE {nid} DLINE 3" for nid in mesh["left_nodes"][1:-1]]),
        "dline_node_topology",
        _topo_rule("DLINE", [(1, "the nodes with b = 0 (the bottom wall)"), (2, f"b = {ny} (the top wall)"),
                             (3, f"a = 0 and 0 < b < {ny} (the inlet without its corners)")]))
    return yaml


def _text_section(title: str, body, name: str, rule) -> str:
    """A mesh section given as text (its YAML list items), or the placeholder <name> under `rule`."""
    if is_placeholder(body):
        return f"{title}:\n" + "".join(f"  # {r}\n" for r in rule) + f"  {body}\n"
    return f"{title}:\n  {body}\n"


def _count_items(body):
    """The number of list items in a mesh section given as text; a placeholder when the section is one."""
    if is_placeholder(body):
        return None
    return sum(1 for ln in str(body).splitlines() if ln.strip().startswith("- "))


def matched_reduced_airways_input(
    peak_pressure=None,
    numstep=None, period=None, *,
    timestep=None,
    mu=None, rho=None, gamma=None,
    acinus_stiffness1=None, acinus_stiffness2=None, acinus_viscosity1=None, acinus_viscosity2=None,
    p_outlet1_factor=None, p_outlet2_factor=None,
    node_coordinates=None, airway_elements=None, dnode_topology=None,
) -> str:
    """1-D reduced-dimensional airway tree (PROBLEMTYPE
    ReducedDimensionalAirWays), self-contained inline mesh.

    The tree is the problem's geometry, given as three texts: node_coordinates (the NODE COORDS items),
    airway_elements (the RED_AIRWAY and RED_ACINUS element lines, which carry each element's wall and
    acinus values) and dnode_topology (the inlet node DNODE 1 and the two acinar outlets DNODE 2 and 3).
    The inlet pressure is driven sinusoidally from 0 to peak_pressure
    (cmH2O) with the given period; the fractions p_outlet1_factor and p_outlet2_factor of that pressure
    are prescribed at the two acinar outlets, mapped to the airways via
    the airway-acinus interdependency (COMPAWACINTER). TIMESTEP is written: 4C's default (0.01) would
    otherwise set the time step silently.

    Ported from the corpus case red_airway_3airway_2acinus_awacinter
    .4C.yaml; the RESULT DESCRIPTION (baked expected pressures) is
    intentionally NOT included. Solver is self-contained UMFPACK.
    """
    peak_pressure, period = _given(peak_pressure, "peak_pressure"), _given(period, "period")
    numstep, timestep = _count(numstep, "numstep"), _given(timestep, "timestep")
    mu, rho, gamma = _given(mu, "mu"), _given(rho, "rho"), _given(gamma, "gamma")
    k1, k2 = _given(acinus_stiffness1, "acinus_stiffness1"), _given(acinus_stiffness2, "acinus_stiffness2")
    v1, v2 = _given(acinus_viscosity1, "acinus_viscosity1"), _given(acinus_viscosity2, "acinus_viscosity2")
    f1, f2 = _given(p_outlet1_factor, "p_outlet1_factor"), _given(p_outlet2_factor, "p_outlet2_factor")
    nodes = _given(node_coordinates, "node_coordinates")
    elements = _given(airway_elements, "airway_elements")
    topology = _given(dnode_topology, "dnode_topology")
    amp = peak_pressure / 2.0 if not _known(peak_pressure) else float(peak_pressure) / 2.0
    n_el = _count_items(elements)
    n_nd = _count_items(nodes)
    n_el = derived("number_of_elements", MARKUP) if n_el is None else n_el
    n_nd = derived("number_of_nodes", MARKUP) if n_nd is None else n_nd

    yaml = _settings(["SOLVERTYPE Nonlinear with MAXITERATIONS 40 (the Newton iteration cap) and TOLERANCE 1e-07 "
                      "(the Newton stop)", "COMPAWACINTER true (the airway-acinus interdependency)",
                      "RESTARTEVERY and RESULTSEVERY 100000 (no restart and no result files during the run)",
                      "SOLVER 1 UMFPACK (a direct solve)"],
                     ["the inlet's VAL 1 scales FUNCT1, the inlet pressure; the outlets' VAL are the fractions of "
                      "it", "PROBLEM SIZE counts the given elements and nodes",
                      "4C starts the airways at zero pressure and the acini at their relaxed volume (a value): it "
                      "reads no initial field for them (4C_red_airways_airway_impl.cpp, 4C_red_airways_acinus_impl.cpp)"])
    yaml += f'''TITLE:
  - "Reduced-dimensional airway tree (airways and acini) — self-contained inline mesh"
PROBLEM SIZE:
  ELEMENTS: {n_el}
  NODES: {n_nd}
  MATERIALS: 2
  NUMDF: 1
PROBLEM TYPE:
  PROBLEMTYPE: "ReducedDimensionalAirWays"
REDUCED DIMENSIONAL AIRWAYS DYNAMIC:
  SOLVERTYPE: Nonlinear
  TIMESTEP: {timestep}
  NUMSTEP: {numstep}
  RESTARTEVERY: 100000
  RESULTSEVERY: 100000
  MAXITERATIONS: 40
  TOLERANCE: 1e-07
  LINEAR_SOLVER: 1
  COMPAWACINTER: true
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Reduced_dimensional_Airways_Solver"
MATERIALS:
  - MAT: 1
    MAT_fluid:
      DYNVISCOSITY: {mu}
      DENSITY: {rho}
      GAMMA: {gamma}
  - MAT: 2
    MAT_0D_MAXWELL_ACINUS_EXPONENTIAL:
      Stiffness1: {k1:.10g}
      Stiffness2: {k2:.10g}
      Viscosity1: {v1:.10g}
      Viscosity2: {v2:.10g}
FUNCT1:
  - SYMBOLIC_FUNCTION_OF_TIME: "{amp:.10g}*(sin(pi*t/{period / 2.0:.10g}-pi/2)+1)"
DESIGN NODE Reduced D AIRWAYS PRESCRIBED CONDITIONS:
  - E: 1
    boundarycond: "pressure"
    VAL: [1]
    curve: [1, null]
  - E: 2
    boundarycond: "pressure"
    VAL: [{f1}]
    curve: [1, null]
  - E: 3
    boundarycond: "pressure"
    VAL: [{f2}]
    curve: [1, null]
'''
    yaml += _text_section(
        "REDUCED D AIRWAYS ELEMENTS", elements, "airway_elements",
        ['one line per element: "e RED_AIRWAY LINE2 n1 n2 MAT 1 ElemSolvingType NonLinear TYPE '
         'ConvectiveViscoElasticRLC Resistance Poiseuille PowerOfVelocityProfile p WallElasticity E_w '
         'PoissonsRatio nu_w ViscousTs T_s ViscousPhaseShift phi_s WallThickness t_w Area A Generation g" for an '
         'airway, "e RED_ACINUS LINE2 n1 n2 MAT 2 TYPE Exponential AcinusVolume V_a AlveolarDuctVolume V_d E1_0 '
         'e0 E1_LIN e_lin E1_EXP e_exp TAU tau" for an acinus, each value the element\'s own'])
    yaml += _text_section("NODE COORDS", nodes, "node_coordinates",
                          ['one line per node, "NODE i COORD x y z"'])
    yaml += _text_section("DNODE-NODE TOPOLOGY", topology, "dnode_topology",
                          ['one line per design node, "NODE i DNODE k": DNODE 1 = the inlet node, DNODE 2 and 3 = '
                           'the two acinar outlet nodes'])
    return yaml


def matched_contact_3d_input(nx=None, ny=None, nz=None,
                             gap=None, indent=None,
                             penalty=None,
                             E=None, nu=None,
                             n_steps=None, *,
                             lx=None, ly=None, lz_bottom=None, lz_top=None, rho=None,
                             u_base_x=None, u_base_y=None, u_base_z=None,
                             u_top_x=None, u_top_y=None) -> str:
    """Two stacked HEX8 blocks driven into mortar-penalty contact.

    Self-contained: inline nodes, inline elements, no external mesh.
    The lower block is [0,lx]×[0,ly]×[0,lz_bottom], the upper one starts ``gap`` above it and is
    lz_top high; the lower block's base is held at (u_base_x, u_base_y, u_base_z), the upper block's top
    face is moved to (u_top_x, u_top_y, -indent) times the ramp FUNCT1 = t.
    Runs to completion on the deployed 4C (rc=0, all load steps
    finalised, contact active set non-empty from the step where the
    prescribed displacement closes ``gap``).

    The contact-specific ingredients — and there are exactly three
    sections — are CONTACT DYNAMIC, MORTAR COUPLING, and one Master +
    one Slave DESIGN SURF MORTAR CONTACT CONDITIONS 3D entry sharing an
    InterfaceID. CONTACT DYNAMIC/LINEAR_SOLVER may reuse the structural
    solver id; the separate SOLVER 2 block below is convention, not a
    requirement.

    ``penalty`` is a physical interface stiffness for STRATEGY Penalty and
    scales with ``E``. If Newton fails, shrink ``n_steps``' step size
    (raise ``n_steps``) rather than lowering ``penalty``: the failure mode
    is active-set chatter, and a smaller ``penalty`` buys convergence by
    permitting more penetration. A deck that exhausts MAXITER with few load
    steps completes with many, unchanged otherwise.
    """
    nx, ny, nz = _count(nx, "nx"), _count(ny, "ny"), _count(nz, "nz")
    gap, indent, penalty = _given(gap, "gap"), _given(indent, "indent"), _given(penalty, "penalty")
    E, nu, n_steps = _given(E, "E"), _given(nu, "nu"), _count(n_steps, "n_steps")
    lx, ly = _given(lx, "lx"), _given(ly, "ly")
    lz_bottom, lz_top, rho = _given(lz_bottom, "lz_bottom"), _given(lz_top, "lz_top"), _given(rho, "rho")
    u_base_x, u_base_y, u_base_z = (_given(u_base_x, "u_base_x"), _given(u_base_y, "u_base_y"),
                                    _given(u_base_z, "u_base_z"))
    u_top_x, u_top_y = _given(u_top_x, "u_top_x"), _given(u_top_y, "u_top_y")

    counts_known = _known(nx, ny, nz)
    coords_known = counts_known and _known(lx, ly, lz_bottom, lz_top, gap)
    nodes, elements = [], []
    nid, eid = 1, 1
    face = {"bot_lo": [], "bot_hi": [], "top_lo": [], "top_hi": []}

    if counts_known:
        blocks = [(0.0, lz_bottom, "bot_lo", "bot_hi"),
                  (lz_bottom + gap, (lz_bottom + lz_top) + gap, "top_lo", "top_hi")] if coords_known else \
            [(None, None, "bot_lo", "bot_hi"), (None, None, "top_lo", "top_hi")]
        for blk, (z0, z1, lo_key, hi_key) in enumerate(blocks):
            grid = {}
            for k in range(nz + 1):
                for j in range(ny + 1):
                    for i in range(nx + 1):
                        if coords_known:
                            x = i * lx / nx
                            y = j * ly / ny
                            z = z0 + k * (z1 - z0) / nz
                            nodes.append(f'NODE {nid} COORD {float(x)!r} {float(y)!r} {float(z)!r}')
                        grid[(i, j, k)] = nid
                        if k == 0:
                            face[lo_key].append(nid)
                        if k == nz:
                            face[hi_key].append(nid)
                        nid += 1
            for k in range(nz):
                for j in range(ny):
                    for i in range(nx):
                        c = [grid[(i, j, k)], grid[(i + 1, j, k)],
                             grid[(i + 1, j + 1, k)], grid[(i, j + 1, k)],
                             grid[(i, j, k + 1)], grid[(i + 1, j, k + 1)],
                             grid[(i + 1, j + 1, k + 1)], grid[(i, j + 1, k + 1)]]
                        ids = " ".join(str(c_) for c_ in c)
                        elements.append(
                            f'{eid} SOLID HEX8 {ids} MAT {blk + 1} KINEM nonlinear')
                        eid += 1

    def topo(ids, dsurf):
        return "\n".join(f'  - "NODE {n} DSURFACE {dsurf}"' for n in ids)

    def held(block, name, rule):
        return block if block is not None else "".join(f"  # {r}\n" for r in rule) + f"  {derived(name, MARKUP)}"

    per_block = (f"(nx + 1)*(ny + 1)*(nz + 1) = ({nx} + 1)*({ny} + 1)*({nz} + 1) nodes per block, numbered "
                 f"node i = 1 + a + b*({nx} + 1) + c*({nx} + 1)*({ny} + 1) in the lower block and the same plus one "
                 f"block's count in the upper one")
    node_block = held(
        "\n".join(f"  - \"{n}\"" for n in nodes) if coords_known else None, "node_coordinates",
        [f'one line per node, "NODE i COORD x y z": {per_block}; x = a*{lx}/{nx}, y = b*{ly}/{ny}, '
         f'z = c*{lz_bottom}/{nz} in the lower block and z = {lz_bottom} + {gap} + c*{lz_top}/{nz} in the upper one '
         f'(a = 0 .. {nx}, b = 0 .. {ny}, c = 0 .. {nz})'])
    ele_block = held(
        "\n".join(f"  - \"{e}\"" for e in elements) if counts_known else None, "structure_elements",
        [f'one line per cell, "e SOLID HEX8 n1 .. n8 MAT m KINEM nonlinear": the cells of the lower block (MAT 1) '
         f'then of the upper block (MAT 2), each cell joining (a, b, c), (a+1, b, c), (a+1, b+1, c), (a, b+1, c) '
         f'and the same four at c+1'])
    topo_block = held(
        "\n".join([
            topo(face["bot_lo"], 1),
            topo(face["bot_hi"], 2),
            topo(face["top_lo"], 3),
            topo(face["top_hi"], 4),
        ]) if counts_known else None, "dsurf_node_topology",
        _topo_rule("DSURFACE", [(1, "the lower block's base (c = 0)"), (2, f"its top (c = {nz}, master)"),
                                (3, "the upper block's base (c = 0, slave)"), (4, f"its top (c = {nz})")]))

    yaml = _settings(["TOLDISP 1.0e-08 and TOLRES 1.0e-06 (the Newton stop)", "MAXITER 50 (the Newton iteration cap)",
                      "STRATEGY Penalty and LM_DUAL_CONSISTENT none (the contact method)",
                      "SOLVER 1 and 2 UMFPACK (direct solves)",
                      "INTERVAL_STEPS 1 (output every step)",
                      "RESULT DESCRIPTION TOLERANCE 1.0e30 (a check that never fails: it decides nothing)"],
                     ["MAXTIME 1.0 with FUNCT1 = t: the top face's displacement ramps to its full value over the "
                      "pseudo-time [0, 1], so TIMESTEP = 1/NUMSTEP"])
    return yaml + f'''TITLE:
  - "Two blocks in mortar-penalty contact -- inline mesh, self-contained"
PROBLEM SIZE:
  DIM: 3
PROBLEM TYPE:
  PROBLEMTYPE: "Structure"
STRUCTURAL DYNAMIC:
  DYNAMICTYPE: "Statics"
  TIMESTEP: {1.0 / n_steps}
  NUMSTEP: {n_steps}
  MAXTIME: 1.0
  TOLDISP: 1.0e-08
  TOLRES: 1.0e-06
  MAXITER: 50
  LINEAR_SOLVER: 1
CONTACT DYNAMIC:
  LINEAR_SOLVER: 2
  STRATEGY: "Penalty"
  PENALTYPARAM: {penalty}
MORTAR COUPLING:
  LM_DUAL_CONSISTENT: "none"
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "Structure_Solver"
SOLVER 2:
  SOLVER: "UMFPACK"
  NAME: "Contact_Solver"
MATERIALS:
  - MAT: 1
    MAT_Struct_StVenantKirchhoff:
      YOUNG: {E}
      NUE: {nu}
      DENS: {rho}
  - MAT: 2
    MAT_Struct_StVenantKirchhoff:
      YOUNG: {E}
      NUE: {nu}
      DENS: {rho}
FUNCT1:
  - SYMBOLIC_FUNCTION_OF_SPACE_TIME: "t"
DESIGN SURF DIRICH CONDITIONS:
  - E: 1
    NUMDOF: 3
    ONOFF: [1, 1, 1]
    VAL: [{u_base_x}, {u_base_y}, {u_base_z}]
    FUNCT: [0, 0, 0]
  - E: 4
    NUMDOF: 3
    ONOFF: [1, 1, 1]
    VAL: [{u_top_x}, {u_top_y}, {-indent}]
    FUNCT: [0, 0, 1]
DESIGN SURF MORTAR CONTACT CONDITIONS 3D:
  - E: 2
    InterfaceID: 1
    Side: "Master"
  - E: 3
    InterfaceID: 1
    Side: "Slave"
DSURF-NODE TOPOLOGY:
{topo_block}
NODE COORDS:
{node_block}
STRUCTURE ELEMENTS:
{ele_block}
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
IO/RUNTIME VTK OUTPUT/STRUCTURE:
  OUTPUT_STRUCTURE: true
  DISPLACEMENT: true
  OUTPUT_CONTACT: true
RESULT DESCRIPTION:
  - STRUCTURE:
      DIS: "structure"
      NODE: 1
      QUANTITY: "dispz"
      VALUE: 0.0
      TOLERANCE: 1.0e30
'''
