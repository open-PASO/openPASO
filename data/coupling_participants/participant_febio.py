"""FEBio 4 participant for the openPASO `couple` driver.

FEBio has NO scripting API: it is XML-in / (plot|log)-file-out. This module is
therefore a WRAPPER that, each coupling iteration:
  1. reads imports.json,
  2. writes a complete FEBio 4.0 .feb deck with the imported interface data
     baked in, PER POINT:
       Dirichlet  <MeshData><NodeData name="ux_map" node_set="iface"> +
                  <bc type="prescribed displacement"><value type="map">ux_map
       Neumann    <MeshData><SurfaceData name="t_map" data_type="vec3"> +
                  <surface_load type="traction"><traction type="map">t_map
     (both map forms reproduce a non-uniform imported profile per point; `lid`
      is the 1-based index INTO THE SET, not the node or face id),
  3. runs `febio4 -i deck.feb`,
  4. parses the ASCII <logfile> output (ux at EVERY node, sx per element, a Dirichlet side's Rx),
  5. writes its level's files and, a coupled side, exports.json last.

PHYSICS.  FEBio 4 has no heat module (FEBioHeat was removed upstream and is
only available as a plugin), so the canonical heat problem of SPEC.md cannot
be run.  What is solved instead is its exact linear analogue: a uniaxial-strain
elastic bar.  With uy = uz = 0 enforced on every node the 3D problem collapses
to the 1D equation

    d/dx ( M du/dx ) = 0 ,   M = lambda + 2 mu   (P-wave / oedometric modulus)

which is `-div(k grad T) = 0` with T -> u_x and k -> M.  It exchanges ONE number per
point: for a plane-strain elastic exchange (a displacement and a traction vector) the
contract is write_participant_contract(solver='febio', variant='elasticity').
Dirichlet/Neumann interface structure is identical:
  * Dirichlet side: imports the partner's `values` (interface u_x), applies
    them as a per-node prescribed x-displacement.
  * Neumann side  : imports the partner's `normal_fluxes` and applies them
    UNCHANGED as an x-traction on the interface surface (SPEC.md sign rule).

SIGN CONVENTION (the elastic image of SPEC.md's q_out = -k dT/dn):
    exported normal_fluxes  q_out = -(sigma . n_own)_x = -sigma_xx * S
with S = +1 if the interface is this subdomain's +x face, -1 if it is its -x
face.  The two sides then export opposite signs and sum(A)+sum(B) ~ 0, and the
Neumann side applying the partner's number unchanged is the correct traction.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, the material, the outer value) come from config.json alone, read by the served block THE PROBLEM'S DATA
#    below, and a datum config.json does not state stops this script before it solves, naming the key.
SIDE      = "dirichlet"   # SETTING: "dirichlet" | "neumann"
PARTNER   = "right"       # SETTING: name of the partner participant in couple(...)
Z0, Z1    = 0.0, 0.1      # SETTING: the slab's z-extent, one element thick; ANY positive thickness (u_x does not
                          # vary in z: the problem is the one in x and y)
NX, NY    = 26, 8         # SETTING: this subdomain's own mesh (NZ is always 1; nx, ny per level)
U_INIT    = 5.0e-5        # SETTING: iteration-1 fallback interface displacement
Q_INIT    = 0.0           # SETTING: iteration-1 fallback interface flux (traction)
FEBIO     = "febio4"      # SETTING: the FEBio binary path `discover(query='list')` prints
# ─────────────────────────────────────────────────────────────────────────
# config.json / OPENPASO_CONFIG_JSON {"level": k, "nx": .., "ny": .., "degree": ..}: the level's files carry k; this
# contract builds hex8 (degree 1) only.
_cfg = {}
for _src, _txt in (("config.json", Path("config.json").read_text() if Path("config.json").is_file() else ""),
                   ("OPENPASO_CONFIG_JSON", os.environ.get("OPENPASO_CONFIG_JSON", ""))):
    try:
        _cfg.update(**json.loads(_txt or "{}"))
        LEVEL, NX, NY = int(_cfg.get("level", 1)), int(_cfg.get("nx", NX)), int(_cfg.get("ny", NY))
    except (ValueError, TypeError) as _e:
        raise SystemExit(f"{_src} could not be read ({_e}); nothing was solved")
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(_cfg):
    raise SystemExit(retired_stop(_cfg))
# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is
#    the one reader of their presence and of the box: each datum under the problem file's key, in its form; a datum
#    this contract needs that config.json does not state stops it here, naming the key. It sets X0, X1, Y0, Y1 (the
#    box x0 .. y1, the problem's plane), E_MOD, NU (E and nu, or lam and mu converted: M = lam + 2 mu below) and
#    U_OUTER, the u_x the bar holds on its outer x-face (config.json "outer", read in its form by THE OUTER DATA
#    below: that face's number, the y-faces natural).
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
from openpaso_interface import problem_data
try:
    _D = problem_data(_cfg, need=("box", "material", "outer"))
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
if "E" in _D:
    E_MOD, NU = _D["E"], _D["nu"]
else:
    _lam, _mu = _D["lam"], _D["mu"]
    E_MOD, NU = _mu * (3.0 * _lam + 2.0 * _mu) / (_lam + _mu), _lam / (2.0 * (_lam + _mu))
print(_D["said"])
from openpaso_interface import declared_degree   # the element is the problem's, declared in config.json
DEGREE, _why_deg = declared_degree(_cfg)        # ("element" or "degree", read as the checks read it)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is the problem's, and this contract takes it from "
                     f"config.json. Nothing was solved")
if DEGREE != 1:
    raise SystemExit(f"DEGREE = {DEGREE}: this contract builds hex8 elements (degree 1) only; nothing was solved")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(_cfg)

# ── THE INTERFACE IS DECLARED ONCE, IN config.json (served) ─ keep this block. "interface" (a chain of vertices
#    [x, y], the format of "boundary"), "interface_legs" ([axis, position, from, to]) or "iface" (a face of the box
#    config.json states) names it, and openPASO's checks judge the same declaration (openpaso_interface.
#    interface_geometry, the one reader). This contract couples on one whole edge of its box (box_edge).
#    NO DECLARATION IS THE n = 1 CASE: a single-code result run through this same contract. It reads no imports.json
#    and writes no exports.json and no interface file; its export self-check does not apply and prints NO_INTERFACE
#    in its place; it writes field_level<k>.csv and cells_level<k>.json at every level, and every other self-check
#    runs as on a coupled side.
from openpaso_interface import NO_INTERFACE, box_edge, interface_geometry
try:
    _GAMMA = interface_geometry(_cfg)
except ValueError as _e:
    raise SystemExit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
COUPLED = _GAMMA is not None
IFACE_AXIS, IFACE_X = "x", None                        # the interface line (axis "x": x = IFACE_X): a coupled side's
if COUPLED:
    try:
        _ax, IFACE_X = box_edge(_GAMMA, ((X0, X1), (Y0, Y1)), _cfg.get("print_digits"), axes=(0,))
    except ValueError as _e:
        raise SystemExit(f"{_e}. Nothing was solved")
    IFACE_AXIS = "xy"[_ax]
AX = 0 if IFACE_AXIS == "x" else 1         # the coordinate the interface FIXES
AL = 1 - AX                                # the coordinate that RUNS ALONG it
LO, HI = (X0, X1) if AX == 0 else (Y0, Y1)         # this subdomain, across the interface
ALO, AHI = (Y0, Y1) if AX == 0 else (X0, X1)       # this subdomain, along it
OUTER_X = S = None                         # the interface's opposite face and normal (coupled only)
if COUPLED:
    OUTER_X = LO if abs(IFACE_X - HI) < abs(IFACE_X - LO) else HI
    S = 1.0 if IFACE_X > OUTER_X else -1.0     # outward normal at interface = S * e_AX
# ── THE OUTER DATA (served) ─ keep this block. config.json "outer" in the problem file's form, per piece: the bar holds
#    u_x on ONE outer x-face (the face opposite the interface; x = X1 in the n = 1 case, the face the mesh holds) at
#    one number, U_OUTER, and leaves its y-faces free in x (null: natural). openpaso_interface.outer_data is the one
#    reader; outer data that hold another piece, or that face at no number, stop this script: they are another problem.
from openpaso_interface import box_pieces, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, _cfg.get("print_digits"))
from openpaso_interface import coord_tol   # two points are one at the coordinate identity of the print digits
TOL = coord_tol(_cfg.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])   # config.json declares
_FACE = ("left" if OUTER_X == X0 else "right") if COUPLED else "right"
try:
    OUTER = outer_data(_cfg.get("outer"), OUTER_PIECES, key="outer", interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
if [_p for _p, _g in OUTER.items() if _g is not None] != [_FACE] or not hasattr(OUTER[_FACE], "constant"):
    raise SystemExit(f"OUTER DATA: this contract, a bar, holds u_x on its one outer x-face ({_FACE}) at one number and "
                     f"leaves its y-faces free in x: config.json \"outer\" = {_cfg.get('outer')!r} states another "
                     f"problem. State {{\"{_FACE}\": <u_x>}} and null for "
                     f"{', '.join(_p for _p in OUTER_PIECES if _p != _FACE)}. "
                     f"Nothing was solved")
U_OUTER = OUTER[_FACE].constant
LAM = E_MOD * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
MU = E_MOD / (2.0 * (1.0 + NU))
M_MOD = LAM + 2.0 * MU                     # the effective 1D "conductivity"

DECK = "cpl.feb"
LOG_NODE = "cpl_node.csv"
LOG_ELEM = "cpl_elem.csv"
LOG_R = "cpl_r.csv"        # Rx at the interface nodes (Dirichlet side)


# Uses: no name of this file.
# Leaves: no name the served lines read.
# The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
def _n(v):
    """Full-precision XML number. NEVER use repr()/!r: numpy 2 scalars
    stringify as 'np.float64(0.0)' and FEBio rejects the deck."""
    return format(float(v), ".17g")
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


# ---------------------------------------------------------------- imports

def _partner_block(imp):
    """The partner's block from imports.json, by the name the driver actually used."""
    if not isinstance(imp, dict) or not imp:
        return None
    if PARTNER in imp:
        return imp[PARTNER] or None
    others = [k for k in imp if isinstance(imp.get(k), dict)]
    if len(others) == 1:     # named differently in couple(...) than here: read it, say so
        import sys as _sys
        print(f"NOTE: PARTNER is {PARTNER!r} but imports.json is keyed {others[0]!r} "
              f"-- reading that block; align PARTNER with the name in your "
              f"couple(...) call.", file=_sys.stderr)
        return imp[others[0]] or None
    if others:
        raise SystemExit(f"imports.json holds blocks named {others} and none is "
                         f"PARTNER={PARTNER!r}: set PARTNER to the partner's name "
                         f"in your couple(...) call.")
    return None


def read_imports():
    p = Path("imports.json")
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text() or "{}")
    except json.JSONDecodeError:
        return None
    return _partner_block(d)


def sample(imp, key, fallback, y):
    """Interpolate the partner's samples onto this participant's y-coordinates. Both sides' fields live on
    their declared interface cells: this side's `iface_cells` (index lists into `y`, VTK order), the
    partner's imports.json "cells" with its "degree"."""
    if not imp or not imp.get("coordinates"):
        return np.full(len(y), float(fallback))
    ys = np.array([c[AL] for c in imp["coordinates"]], float)   # the coordinate ALONG the interface
    vs = np.asarray(imp.get(key, []), float).ravel()
    if vs.size != ys.size:
        return np.full(len(y), float(fallback))
    from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
    return np.asarray(apply_trace(np.asarray(y, float).tolist(), ys.tolist(), vs.tolist(), 1, imp["degree"],
                                  essential=(key == "values"), cells=iface_cells, src_cells=imp["cells"]), float)


# ------------------------------------------------------------------- mesh
# Uses: the box X0..X1 by Y0..Y1 by Z0..Z1, NX, NY, E_MOD, NU, OUTER, DECK and the log files.
# Its deck writer writes FEBio XML (<febio_spec version="4.0">): the knowledge tool serves its grammar with
# topic 'physics', solver 'febio' and physics 'elasticity'.
# Leaves:
#   `build_mesh`  a function of no argument returning nodes (a list of id, x, y, z), elems (a list of id and its 8
#     node ids) and outer_all (the node ids of the opposite x-face). The deck writer reads MESH, which the served
#     lines complete with the interface's nodes (iface_nodes, iface_y, iface_all) and its quadrilaterals (faces).
# The lines after it stop when imports.json holds several blocks and none is PARTNER's, or when this side's nodes do not
# cover the declared interface from end to end, once.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
def build_mesh():
    xs = np.linspace(X0, X1, NX + 1)
    ys = np.linspace(Y0, Y1, NY + 1)
    zs = np.linspace(Z0, Z1, 2)

    def nid(i, j, k):
        return 1 + i + (NX + 1) * j + (NX + 1) * (NY + 1) * k

    nodes = []
    for k in range(2):
        for j in range(NY + 1):
            for i in range(NX + 1):
                nodes.append((nid(i, j, k), xs[i], ys[j], zs[k]))
    nodes.sort()
    elems = []
    e = 1
    for j in range(NY):
        for i in range(NX):
            elems.append((e, [nid(i, j, 0), nid(i + 1, j, 0),
                              nid(i + 1, j + 1, 0), nid(i, j + 1, 0),
                              nid(i, j, 1), nid(i + 1, j, 1),
                              nid(i + 1, j + 1, 1), nid(i, j + 1, 1)]))
            e += 1
    i_out = 0 if IFACE_X == X1 else NX
    outer_all = [nid(i_out, j, k) for k in range(2) for j in range(NY + 1)]
    return nodes, elems, outer_all


# -------------------------------------------------------------- deck text
def write_deck(u_if_map, traction_x):
    nodes, elems, iface_nodes, iface_y, iface_all, outer_all, faces = MESH
    L = []
    L.append('<?xml version="1.0" encoding="ISO-8859-1"?>')
    L.append('<febio_spec version="4.0">')
    L.append('  <Module type="solid"/>')
    L.append('  <Control><analysis>STATIC</analysis><time_steps>1</time_steps>'
             '<step_size>1</step_size>'
             '<solver type="solid"><symmetric_stiffness>symmetric'
             '</symmetric_stiffness></solver></Control>')
    L.append('  <Globals><Constants><T>0</T><R>0</R><Fc>0</Fc></Constants></Globals>')
    L.append(f'  <Material><material id="1" name="Mat" type="isotropic elastic">'
             f'<density>1</density><E>{_n(E_MOD)}</E><v>{_n(NU)}</v></material></Material>')
    L.append('  <Mesh>')
    L.append('    <Nodes name="Object1">')
    for (nid_, x, y, z) in nodes:
        L.append(f'      <node id="{nid_}">{_n(x)},{_n(y)},{_n(z)}</node>')
    L.append('    </Nodes>')
    L.append('    <Elements type="hex8" mat="1" name="Part1">')
    for (eid, conn) in elems:
        L.append(f'      <elem id="{eid}">{",".join(str(c) for c in conn)}</elem>')
    L.append('    </Elements>')
    L.append('    <NodeSet name="all_nodes">'
             + ",".join(str(n[0]) for n in nodes) + '</NodeSet>')
    L.append('    <NodeSet name="outer">' + ",".join(str(n) for n in outer_all)
             + '</NodeSet>')
    if COUPLED:              # the n = 1 case has no interface: no set, map, condition, load or log on it
        L.append('    <NodeSet name="iface">' + ",".join(str(n) for n in iface_all)
                 + '</NodeSet>')
        L.append('    <Surface name="iface_surf">')
        for fi, f in enumerate(faces, 1):
            L.append(f'      <quad4 id="{fi}">{",".join(str(c) for c in f)}</quad4>')
        L.append('    </Surface>')
    L.append('  </Mesh>')
    L.append('  <MeshDomains><SolidDomain name="Part1" mat="Mat"/></MeshDomains>')

    if not COUPLED:
        pass
    elif SIDE == "dirichlet":
        # per-node Dirichlet map: lid is the 1-based index INTO the node set
        L.append('  <MeshData>')
        L.append('    <NodeData name="ux_map" node_set="iface" data_type="scalar">')
        for lid, n in enumerate(iface_all, 1):
            L.append(f'      <node lid="{lid}">{_n(u_if_map[n])}</node>')
        L.append('    </NodeData>')
        L.append('  </MeshData>')
    else:
        # per-FACE traction map: lid is the 1-based index INTO the facet set
        L.append('  <MeshData>')
        L.append('    <SurfaceData name="t_map" surface="iface_surf" data_type="vec3">')
        for lid, tv in enumerate(traction_x, 1):
            L.append(f'      <face lid="{lid}">{_n(tv)},0,0</face>')
        L.append('    </SurfaceData>')
        L.append('  </MeshData>')

    L.append('  <Boundary>')
    L.append('    <bc name="planar" type="zero displacement" node_set="all_nodes">'
             '<x_dof>0</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>')
    L.append('    <bc name="outer_ux" type="prescribed displacement" node_set="outer">'
             f'<dof>x</dof><value lc="1">{_n(U_OUTER)}</value><relative>0</relative></bc>')
    if COUPLED and SIDE == "dirichlet":
        L.append('    <bc name="iface_ux" type="prescribed displacement" node_set="iface">'
                 '<dof>x</dof><value lc="1" type="map">ux_map</value>'
                 '<relative>0</relative></bc>')
    L.append('  </Boundary>')

    if COUPLED and SIDE == "neumann":
        L.append('  <Loads>')
        L.append('    <surface_load name="iface_t" type="traction" surface="iface_surf">')
        L.append('      <traction type="map">t_map</traction>')
        L.append('      <scale lc="1">1.0</scale>')
        L.append('      <linear>0</linear>')
        L.append('    </surface_load>')
        L.append('  </Loads>')

    L.append('  <LoadData><load_controller id="1" type="loadcurve">'
             '<interpolate>LINEAR</interpolate><extend>CONSTANT</extend>'
             '<points><pt>0,0</pt><pt>1,1</pt></points>'
             '</load_controller></LoadData>')
    L.append('  <Output><logfile>')
    L.append(f'    <node_data data="ux" delim="," file="{LOG_NODE}" node_set="all_nodes"/>')
    L.append(f'    <element_data data="sx" delim="," file="{LOG_ELEM}"/>')
    if COUPLED and SIDE == "dirichlet":
        L.append(f'    <node_data data="Rx" delim="," file="{LOG_R}" node_set="iface"/>')
    L.append('  </logfile></Output>')
    L.append('</febio_spec>')
    Path(DECK).write_text("\n".join(L) + "\n")


# ------------------------------------------------------------ log parsing
def parse_log(path):
    """FEBio ASCII logfile: '*Step ...' / '*Data =' blocks, then 'id,val'.
    Returns {id: value} for the LAST step in the file."""
    out = {}
    txt = Path(path).read_text()
    blocks = txt.split("*Step")
    body = blocks[-1] if len(blocks) > 1 else txt
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("*"):
            continue
        parts = line.split(",")
        if len(parts) < 2:
            continue
        try:
            out[int(float(parts[0]))] = float(parts[1])
        except ValueError:
            continue
    return out
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


# -------------------------------------------------------------------- run
nodes, elems, outer_all = build_mesh()
imp = read_imports() if COUPLED else None             # the n = 1 case reads no imports
# THE INTERFACE NODES, SERVED (openpaso_interface.interface_nodes) ─ keep this block.
#    Which nodes lie on the interface is the coupling's bookkeeping, not the solve's, so they are read here from the
#    mesh's own nodes, never by a place in its numbering: iface_nodes, the nodes of the layer z = Z0 on the line
#    x = IFACE_X, sorted along it, iface_y their y (exported in ascending y: the two z-layers carry identical values,
#    the problem being z-invariant, so one point per distinct y); iface_all the interface nodes of both layers, the
#    layer z = Z0 first (the Dirichlet node set); faces the interface's quadrilaterals, each (y_j, Z0), (y_j+1, Z0),
#    (y_j+1, Z1), (y_j, Z1). A mesh that does not cover the line from end to end, once, stops there.
iface_nodes, iface_y, iface_all, faces = [], [], [], []
if COUPLED:                                          # the n = 1 case has no interface
    from openpaso_interface import interface_nodes
    _P = np.array([[x, y, z] for _n, x, y, z in nodes], float)
    _ids = [int(_n) for _n, _x, _y, _z in nodes]
    _on = np.where(np.abs(_P[:, 0] - IFACE_X) <= TOL)[0]
    _bot = _on[np.abs(_P[_on, 2] - Z0) <= TOL]
    _rows, _at = interface_nodes(_P[_bot, :2], TOL, 0, IFACE_X, (Y0, Y1))
    iface_y = [float(_y) for _y in _at]
    _stack = []
    for _y in iface_y:                                # the node ids at y_j, bottom layer first
        _at_y = _on[np.abs(_P[_on, 1] - _y) <= TOL]
        _stack.append([_ids[_r] for _r in _at_y[np.argsort(_P[_at_y, 2])]])
    iface_nodes = [_s[0] for _s in _stack]
    iface_all = [_s[0] for _s in _stack] + [_s[1] for _s in _stack]
    faces = [[_stack[j][0], _stack[j + 1][0], _stack[j + 1][1], _stack[j][1]] for j in range(len(_stack) - 1)]
MESH = (nodes, elems, iface_nodes, iface_y, iface_all, outer_all, faces)
y_if = np.asarray(iface_y, float)
# the interface cells: the interface faces' nodes at z = Z0, as positions in iface_nodes ([end0, end1], VTK order)
_pos = {n: j for j, n in enumerate(iface_nodes)} if COUPLED else {}
iface_cells = [[_pos[n] for n in f if n in _pos] for f in faces] if COUPLED else []

u_map = {}
traction_x = np.zeros(0)
if not COUPLED:
    pass                                           # the n = 1 case: no partner, nothing applied at an interface
elif SIDE == "dirichlet":
    u_line = sample(imp, "values", U_INIT, y_if)
    for lid, n in enumerate(iface_all):
        u_map[n] = float(u_line[lid % (NY + 1)])
else:
    q_line = sample(imp, "normal_fluxes", Q_INIT, y_if)
    # PER-FACE traction: the imported nodal fluxes are averaged onto each
    # interface quad4 (FEBio's <traction> takes a vec3 SurfaceData map with
    # one vector per face). SPEC.md's rule: the partner's number is applied
    # UNCHANGED as the x-traction.
    traction_x = 0.5 * (q_line[:-1] + q_line[1:])

Path(DECK).with_suffix(".log").unlink(missing_ok=True)             # FEBio's log of an earlier run is not this one's

# Uses: u_map and traction_x (the interface data above), MESH, DECK, the log files, FEBIO, and hole 2's deck writer and
#   log reader.
# Leaves:
#   `ux`  a dict from every FEBio node id to its logged ux (the node log on the set of all nodes).
#   `sx`  a dict from each element id to its logged sx.
#   `rx`  a dict from each interface node id to its logged Rx on the Dirichlet role, empty on the other.
# The lines after it stop when a node is held or free otherwise than the data say, when a value of the solved field is
# not finite, when an exported value or flux is not finite, when on the Neumann role the nodal force the served lines
# built from the import is zero in floating point at every interface node no outer value holds, while the import's own
# load there is not, when on the Dirichlet role the exported flux is the partner's array negated, bit for bit, or when
# the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
write_deck(u_map, traction_x)
for f in (LOG_NODE, LOG_ELEM, LOG_R):
    Path(f).unlink(missing_ok=True)

r = subprocess.run([FEBIO, "-i", DECK], capture_output=True, text=True, timeout=1800)
tail = (r.stdout or "")[-1500:]
if "N O R M A L   T E R M I N A T I O N" not in (r.stdout or ""):
    sys.stderr.write(f"FEBio did not terminate normally (rc={r.returncode})\n{tail}\n")
    sys.exit(1)

ux = parse_log(LOG_NODE)
sx = parse_log(LOG_ELEM)
rx = parse_log(LOG_R) if COUPLED and SIDE == "dirichlet" else {}
if not ux or not sx or (COUPLED and SIDE == "dirichlet" and not rx):
    sys.stderr.write(f"empty FEBio logfile output: n_ux={len(ux)} n_sx={len(sx)} n_Rx={len(rx)}\n")
    sys.exit(2)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# ── FEBio's OWN OUTPUT, ECHOED (served): FEBio writes its whole console to <deck>.log, and this script's output is the
#    level's run log
_flog = Path(DECK).with_suffix(".log")
if _flog.is_file():                                                  # this run's: removed above before the solve
    print(f"── FEBio log {_flog.name} ──\n" + _flog.read_text(errors="ignore")[-60000:])

# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. The dof judged here is x (u_y = u_z = 0 is the bar's
#   kinematics), as a <bc> of the deck's <Boundary> holds it. (The values it holds are the deck's own and are not
#   compared here: the audit's boundary check judges the field on the held pieces after the level.)
from openpaso_interface import febio_held_nodes, held_boundary_reason
_dxyz, _dheld = febio_held_nodes(Path(DECK).read_text())
_why = held_boundary_reason([_dxyz[_n][:2] for _n in sorted(_dxyz)], ["x" in _dheld.get(_n, ()) for _n in sorted(_dxyz)],
                            OUTER, ((X0, X1), (Y0, Y1)), TOL, _GAMMA, SIDE == "dirichlet", cfg=_cfg)
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held node is one a <bc> of the deck holds in x: the deck must hold "
                     f"u_x on exactly the nodes of the face the outer data hold"
                     + (", and on the interface's" if COUPLED and SIDE == "dirichlet" else
                        ", and on no node of the interface between its ends" if COUPLED else "")
                     + ". Nothing was exported.")
from openpaso_interface import refuse_non_finite
# served: a solved field that is not finite stops every side here, with one code too
refuse_non_finite(list(ux.values()))

# PER-LEVEL PERSISTENCE (all or none, before exports.json), named by LEVEL. field_level<k>.csv: u_x at each node of the
# plane, a node's two z-layers averaged (ux holds EVERY node: the deck's node log on the set of all nodes).
# cells_level<k>.json: each element's four nodes on z = Z0, counter-clockwise (VTK's quad), as rows of the field
# file. A coupled side's interface_level<k>.csv: its own trace and own-element flux -M du/dn.
_dumps = (f"field_level{LEVEL}.csv", f"cells_level{LEVEL}.json", f"interface_level{LEVEL}.csv")
try:
    _lack = [_i for _i, _x, _y, _z in nodes if _i not in ux]
    if _lack:
        raise KeyError(f"the node log {LOG_NODE} holds u_x at {len(nodes) - len(_lack)} of the {len(nodes)} nodes: log "
                       f"ux on every node (<node_data data=\"ux\" ... node_set=<the set of all nodes>/>)")
    _xy = {int(_i): (float(_x), float(_y)) for _i, _x, _y, _z in nodes}
    _zz = {int(_i): float(_z) for _i, _x, _y, _z in nodes}
    _acc = {}
    for _i in _xy:
        _acc.setdefault(_xy[_i], []).append(ux[_i])
    _P = sorted(_acc)
    _uv = [float(np.mean(_acc[_p])) for _p in _P]
    from openpaso_interface import OwnElements, number_format, write_cells, write_side_interface
    _num = number_format(_cfg.get("print_digits"))      # the digits config.json declares (17 where none)
    Path(_dumps[0]).write_text("x,y,u\n" + "".join(",".join(_num(_v) for _v in (*_p, _u)) + "\n"
                                                  for _p, _u in zip(_P, _uv)))
    _ix, _cells = {_p: _k for _k, _p in enumerate(_P)}, []
    for _e, _conn in elems:
        _on = [_n for _n in _conn if abs(_zz[_n] - Z0) <= TOL]
        _c = np.mean([_xy[_n] for _n in _on], axis=0)
        _cells.append([_ix[_xy[_n]] for _n in sorted(_on, key=lambda _n: np.arctan2(_xy[_n][1] - _c[1],
                                                                               _xy[_n][0] - _c[0]))])
    write_cells(_dumps[1], _cells, 1)
    if COUPLED:                                         # the n = 1 case has no interface file
        write_side_interface(_dumps[2], OwnElements(_P, _cells, 1), _uv, [((IFACE_X, Y0), (IFACE_X, Y1))], _cfg,
                             k=M_MOD)
except Exception as _dump_exc:                          # all or none: half a set could be read as this level's result
    for _partial in _dumps:
        Path(_partial).unlink(missing_ok=True)
    print(f"[febio dump] level {LEVEL} dump failed: {_dump_exc!r}; no field file until it is fixed and run again.")

if not COUPLED:
    print(NO_INTERFACE)                              # the n = 1 case: nothing is exported
else:
    u_out = np.array([ux[n] for n in iface_nodes], float)
    sig_xx = float(np.mean(list(sx.values())))
    # THE EXPORTED FLUX: the density q with int q phi_j dy = -F_j / (Z1 - Z0), F_j the x-force at the interface
    # node pair j (Dirichlet side: FEBio's reaction Rx = (A u - b)_x; Neumann side: the traction map's nodal force,
    # t_face * area / 4 per corner), the trace's mass solved (openpaso_density). An end that the outer condition also
    # holds: its row dropped, its value the degree-k polynomial through the next k + 1 nodes.
    from openpaso_density import trace_density
    if SIDE == "dirichlet":
        F = np.array([rx[a] + rx[b] for a, b in zip(iface_all[:NY + 1], iface_all[NY + 1:])])   # the two z-layers
    else:
        F = np.zeros(len(iface_nodes))
        F[:-1] += 0.5 * traction_x * np.diff(y_if) * (Z1 - Z0)
        F[1:] += 0.5 * traction_x * np.diff(y_if) * (Z1 - Z0)
    q_out = np.asarray(trace_density(y_if, iface_cells, -F / (Z1 - Z0), [n in outer_all for n in iface_nodes]))

    # ── EXPORT SELF-CHECK ─ keep this block. It stops the three exports that look
    #    fine and are worthless: a non-finite field; a Neumann side whose nodal
    #    force built from the import is zero in floating point where the import's
    #    own load is not; and a flux that is the partner's
    #    array negated instead of a recovery from THIS side's own system.
    _chk_vals = np.asarray(u_out, float).ravel()
    _chk_flux = np.asarray(q_out, float).ravel()
    if not (np.isfinite(_chk_vals).all() and np.isfinite(_chk_flux).all()):
        raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or fluxes; "
                         "the solve did not produce a usable field, so nothing was "
                         "exported")
    _chk_imp = (json.loads(Path("imports.json").read_text() or "{}")
                if Path("imports.json").is_file() else {})
    _chk_qin = (np.concatenate([np.asarray(_d.get("normal_fluxes") or [], float).ravel()
                                for _d in _chk_imp.values()])
                if _chk_imp else np.zeros(0))
    # F, THE NODAL FORCE THE SERVED LINES BUILT FROM THE IMPORT (the traction map's, above), is zero in floating point
    # where |F_i| <= REL_FLOOR times the sum of its terms' magnitudes (Higham 2002, the bound of a computed sum;
    # REL_FLOOR openPASO's floating-point zero). The stop reads F at the interface nodes no outer value holds against
    # the import's own load there, int g phi_i ds, by the same rule; an import whose own load is zero by that rule
    # cannot be told from round-off, and nothing is said. No line reads a vector of FEBio's system: a deck written
    # without its load runs and exports, and its field is judged after the level by the catalogue's interface checks.
    # The map takes one traction per face, the mean of the import at the face's two nodes, so an import that
    # alternates in sign from node to node applies no load and is not stopped (measured: face tractions of 3e-17, F of
    # 9e-19, an exported flux of 4e-17, exit code 0).
    def _cell_load(pos, cells, q):
        """int g_h phi_i ds at every interface node: g_h the function of the nodal values q on this side's own interface
        cells (index lists into pos, their degree k from their node count), phi_i the Lagrange basis on each cell's node
        positions pos (along the interface), by the cell's (k + 1)-point Gauss rule (exact: the integrand has degree 2k)."""
        pos, q = np.asarray(pos, float), np.asarray(q, float)
        f = np.zeros_like(q)
        for c in cells:
            c = np.asarray(c, int)
            t, k = pos[c], len(c) - 1
            xg, wg = np.polynomial.legendre.leggauss(k + 1)
            lo_, hi_ = float(t.min()), float(t.max())
            xq = 0.5 * (lo_ + hi_) + 0.5 * (hi_ - lo_) * xg
            phi = np.array([np.prod([(xq - t[m]) / (t[j] - t[m]) for m in range(k + 1) if m != j], axis=0)
                            for j in range(k + 1)])
            gq = phi.T @ q[c]
            f[c] += phi @ (gq * (0.5 * (hi_ - lo_) * wg).reshape(-1, *([1] * (gq.ndim - 1))))
        return f


    if SIDE == "neumann" and _chk_qin.size:
        from openpaso_interface import REL_FLOOR
        _chk_on = np.where(~np.asarray([n in outer_all for n in iface_nodes], bool))[0]   # no outer value holds them
        _chk_dz = 0.5 * np.abs(traction_x) * np.abs(np.diff(y_if)) * (Z1 - Z0)   # each term of F (a sum: its scale)
        _chk_zr = REL_FLOOR * (np.r_[_chk_dz, 0.0] + np.r_[0.0, _chk_dz])[_chk_on]
        _chk_ri = np.abs(np.asarray(F, float)[_chk_on])
        _chk_fi = np.abs(_cell_load(y_if, iface_cells, q_line)[_chk_on]) * (Z1 - Z0)
        if _chk_on.size and (_chk_ri <= _chk_zr).all() and (_chk_fi > _chk_zr).any():
            _chk_x, _chk_y = float(_chk_ri.max()), float(_chk_fi.max())   # magnitudes
            raise SystemExit(f"EXPORT SELF-CHECK: F, the nodal force the served lines built from the import, is zero in "
                             f"floating point at the {_chk_on.size} interface nodes no outer value holds (|F_i| at most "
                             f"{_chk_x:.1e}, within REL_FLOOR of its terms), while the import's own load int g phi_i ds "
                             f"there is up to {_chk_y:.1e}. Do not couple on")
    # (Dirichlet role only: a Neumann side's consistent recovery of a CONSTANT
    #  applied flux can legitimately reproduce it to the last bit.)
    if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
            and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported flux is the partner's "
                         "array negated, bit for bit: a copy, not a recovery from "
                         "this side's own assembled system")

if COUPLED:                                          # exports.json LAST; the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "displacement_x",
        "n_points": int(len(iface_nodes)),
        "coordinates": [([float(IFACE_X), float(yy), float(Z0)] if AX == 0 else
                         [float(yy), float(IFACE_X), float(Z0)]) for yy in y_if],
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`, VTK order
        "values": [float(v) for v in u_out],
        "normal_fluxes": [float(v) for v in q_out],
        "degree": DEGREE,
        "cell_dim": 1,                   # line cells: the interface line of the z-invariant slab
    }), indent=2))
    print(f"FEBio {SIDE}: u_if_mean={u_out.mean():.8e} sigma_xx={sig_xx:.8e} "
          f"q_out={q_out[0]:.8e} M={M_MOD:.4f}")
