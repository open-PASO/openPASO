"""NGSolve VECTOR participant for the openPASO `couple` driver.

Plane-strain linear elasticity  -div(sigma(u)) = 0  on ONE rectangular
subdomain of a domain split by the straight interface config.json declares,
x = IFACE_X (or y = IFACE_X when IFACE_AXIS is "y"). Unlike the
scalar (heat) participants, the exchanged interface state is a VECTOR on BOTH
channels:

    values        = displacement       u = (u_x, u_y)   at the interface nodes
    normal_fluxes = interface traction export            (SIGN CONVENTION below)

CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.

SIGN CONVENTION — the thing a vector coupling gets wrong silently.
`normal_fluxes` is exported as

    q_out = -(sigma . n_own)                       n_own = S * e_x

the SAME convention the shipped scalar participants use for heat
(q_out = -k dT/dn_own). The two sides' exports therefore CANCEL componentwise,
and the NEUMANN side applies the partner's numbers UNCHANGED
(`f += InnerProduct(g, v) * ds("interface")`), because the natural boundary
term of the elasticity weak form is +(sigma . n_own) . v = +q_out_partner . v.

NGSolve's VectorH1 is BLOCKED BY COMPONENT: GetDofNrs(NodeId(VERTEX, i))
returns (dof of u_x, dof of u_y) and those two indices are nv apart, not
adjacent. Writing nodal values with an adjacency assumption silently scatters
u_y into the u_x block.
"""
import json
import os
from pathlib import Path

import ngsolve                # the MODULE, so ngsolve.ngsglobals.msg_level = 3 resolves:
                              # a run log that must carry this code's own output needs it,
                              # and `from ngsolve import ...` alone leaves `ngsolve` undefined
import numpy as np
from netgen.geom2d import SplineGeometry
from ngsolve import (BND, VERTEX, BilinearForm, CF, GridFunction, InnerProduct,
                     LinearForm, Mesh, NodeId, TaskManager, VectorH1, ds, dx,
                     grad)


# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, the material, the outer displacement, the body force) come from config.json alone, read by the served
#    block THE PROBLEM'S DATA below, and a datum config.json does not state stops this script before it solves,
#    naming the key. As shipped this is the LEFT / Dirichlet side.
SIDE      = "dirichlet"   # SETTING: "dirichlet" (import u, export traction) | "neumann"
PARTNER   = "right"       # SETTING: name of the partner participant in couple(...)
NX, NY    = 46, 26        # SETTING: this subdomain's own mesh, NX x NY cells (quadrilaterals: MakeStructured2DMesh(
                          # quads=True, nx=NX, ny=NY, ...) over the box; triangles: netgen maxh derived below);
                          # nx, ny per level
UI_X, UI_Y = 0.0, 0.0     # SETTING: iteration-1 fallback interface displacement
TI_X, TI_Y = 0.0, 0.0     # SETTING: iteration-1 fallback interface traction export
# ─────────────────────────────────────────────────────────────────────────

# ── THE PER-LEVEL RULE (served). A ./config.json {"level": k, "nx": .., "ny": .., "degree": ..}
#    next to this script overrides the mesh knobs and names the level. The dumps
#    at the foot of this file carry that level in their NAME, so a mesh study
#    leaves one file per level instead of the fine mesh overwriting the coarse.
LEVEL = 1
_cfg = {}
for _src, _txt in (("config.json", Path("config.json").read_text() if Path("config.json").is_file() else ""),
                   ("OPENPASO_CONFIG_JSON", os.environ.get("OPENPASO_CONFIG_JSON", ""))):
    try:
        _cfg.update(**json.loads(_txt or "{}"))
        LEVEL = int(_cfg.get("level", LEVEL))
        NX = int(_cfg.get("nx", NX))
        NY = int(_cfg.get("ny", NY))
    except (ValueError, TypeError) as _e:
        raise SystemExit(f"{_src} could not be read ({_e}); nothing was solved")
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(_cfg):
    raise SystemExit(retired_stop(_cfg))
from openpaso_interface import declared_degree   # the element is the problem's, declared in config.json
DEGREE, _why_deg = declared_degree(_cfg)        # ("element" or "degree", read as the checks read it)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is the problem's, and this contract takes it from "
                     f"config.json. Nothing was solved")
if DEGREE not in (1, 2):
    raise SystemExit(f"DEGREE = {DEGREE}: this contract serves 1 (P1) and 2 (Q2)")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(_cfg)

# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is
#    the one reader of their presence and of the box: each datum under the problem file's key, in its form; a datum
#    this contract needs that config.json does not state stops it here, naming the key. It sets the names your solve
#    uses: X0, X1, Y0, Y1 (the box x0 .. y1), E_MOD, NU (E and nu, or lam and mu converted: LAM, MU below are the
#    plane-strain Lame constants of them), U_OUTER (u_outer, read in its form by the outer-data block below) and
#    B_SRC (source_ux, source_uy: a function of NumPy arrays x, y returning the two components, each an array of
#    their shape). How B_SRC enters your space: THE BODY FORCE IN YOUR SPACE, right above hole 1. Measured on
#    coupled runs: the side written as CODE solved a textbook sine source while
#    its own config.json held the problem's source; a source typed twice is transcribed once wrong. The audit's
#    momentum check reads the same keys.
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
def _expr_fn(expr):
    """A NumPy function of (x, y) from an expression string as a task writes it."""
    src = str(expr).replace("^", "**")
    code = compile(src, "<source>", "eval")
    names = {"pi": np.pi, "sin": np.sin, "cos": np.cos, "exp": np.exp, "sqrt": np.sqrt,
             "abs": np.abs, "log": np.log, "tanh": np.tanh, "cosh": np.cosh, "sinh": np.sinh}
    def f(x, y):
        env = dict(names); env["x"] = x; env["y"] = y
        return eval(code, {"__builtins__": {}}, env) + 0.0 * x
    return f
_cfg_all = _cfg   # config.json and OPENPASO_CONFIG_JSON, read and checked by the level rule above
from openpaso_interface import problem_data
try:
    _D = problem_data(_cfg_all, need=("box", "material", "body_force", "u_outer"),
                      kinematics=("small_strain", "finite_strain"))
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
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
    _GAMMA = interface_geometry(_cfg_all)
except ValueError as _e:
    raise SystemExit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
COUPLED = _GAMMA is not None
IFACE_AXIS, IFACE_X = "x", None                        # the interface line (axis "x": x = IFACE_X): a coupled side's
if COUPLED:
    try:
        _ax, IFACE_X = box_edge(_GAMMA, ((X0, X1), (Y0, Y1)), _cfg_all.get("print_digits"))
    except ValueError as _e:
        raise SystemExit(f"{_e}. Nothing was solved")
    IFACE_AXIS = "xy"[_ax]
if str(_cfg_all.get("side", "")).strip().lower() in ("dirichlet", "neumann"):
    SIDE = str(_cfg_all["side"]).strip().lower()
if str(_cfg_all.get("partner", "")).strip():
    PARTNER = str(_cfg_all["partner"]).strip()
if "E" in _D:
    E_MOD, NU = _D["E"], _D["nu"]
else:
    _lam, _mu = _D["lam"], _D["mu"]
    E_MOD, NU = _mu * (3.0 * _lam + 2.0 * _mu) / (_lam + _mu), _lam / (2.0 * (_lam + _mu))
U_OUTER = _cfg_all.get("u_outer")                         # in its form: the outer-data block below reads it
_bx_cfg, _by_cfg = _expr_fn(_cfg_all["source_ux"]), _expr_fn(_cfg_all["source_uy"])


def B_SRC(x, y):
    """The body force (b_x, b_y) config.json states, at NumPy arrays x, y or at NGSolve's own x, y."""
    return _bx_cfg(x, y), _by_cfg(x, y)


print(_D["said"])

MAXH = min((X1 - X0) / NX, (Y1 - Y0) / NY)    # triangles: netgen's scalar mesh size, GenerateMesh(maxh=MAXH); quadrilaterals take NX, NY
ORDER = DEGREE                                # H1 order

LAM = E_MOD * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))   # plane strain
MU = E_MOD / (2.0 * (1.0 + NU))

AX = 0 if IFACE_AXIS == "x" else 1         # the coordinate the interface FIXES
AL = 1 - AX                                # the coordinate that RUNS ALONG it
LO, HI = (X0, X1) if AX == 0 else (Y0, Y1)         # this subdomain, across the interface
ALO, AHI = (Y0, Y1) if AX == 0 else (X0, X1)       # this subdomain, along it
ON_RIGHT = OUTER_X = S = None              # the interface's side, opposite face and normal (coupled only)
if COUPLED:
    ON_RIGHT = abs(IFACE_X - HI) < abs(IFACE_X - LO)   # interface at this side's MAX of that axis?
    OUTER_X = LO if ON_RIGHT else HI           # the opposite face, on the same axis
    S = 1.0 if ON_RIGHT else -1.0              # outward normal at interface = S * e_AX
from openpaso_interface import coord_tol   # two points are one at the coordinate identity of the print digits
TOL = coord_tol(_cfg_all.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])   # config.json declares

# ── THE OUTER DATA (served) ─ keep this block. U_OUTER (config.json "u_outer") in the problem file's form: a list of
#    two numbers or expressions in x and y, [u_x, u_y], holds every outer edge of this side, its box's edges less the
#    interface; per edge {"left": [.., ..], "bottom": null, ..}, null a traction-free edge. openpaso_interface.
#    outer_data is the one reader: OUTER maps each outer edge (left, right, bottom, top) to a function of (x, y) giving
#    (u_x, u_y), or to None where the edge is traction free; an edge the per-edge data do not name stops this script,
#    it is never guessed. Your solve holds exactly the edges OUTER holds, each at its data. END_HELD says whether the
#    outer condition holds each of the interface's two ends (at ALO and AHI along it): the edge it lies on is held.
from openpaso_interface import FACE_OF, box_pieces, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, _cfg_all.get("print_digits"))
try:
    OUTER = outer_data(U_OUTER, OUTER_PIECES, ncomp=2, key="u_outer", interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: " + "; ".join(f"{_p} " + ("traction free" if _g is None else "held")
                                        for _p, _g in OUTER.items()))
END_HELD = ((OUTER.get(("bottom", "left")[AX]) is not None, OUTER.get(("top", "right")[AX]) is not None)
            if COUPLED else (False, False))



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
        d = json.loads(p.read_text())
    except json.JSONDecodeError:
        return None
    return _partner_block(d)


def sample(imp, key, fallback, y, cells):
    """Map the partner's VECTOR samples onto this participant's y-coordinates,
    COMPONENT BY COMPONENT. One np.interp over a flattened (N, 2) array
    interleaves the components: right length, converges, every number wrong.
    `cells`: this side's interface cells.

    Returns (len(y), ncomp)."""
    fb = np.asarray(fallback, float).ravel()
    if not imp or not imp.get("coordinates"):
        return np.tile(fb, (len(y), 1))
    ys = np.array([c[AL] for c in imp["coordinates"]], float)   # the coordinate ALONG the interface
    vs = np.asarray(imp.get(key) or [], float)
    if vs.ndim == 1:
        vs = vs.reshape(-1, 1)
    if vs.shape[0] != ys.size or vs.shape[1] != fb.size:
        return np.tile(fb, (len(y), 1))
    from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
    return np.asarray(apply_trace(y, ys, vs, ORDER, imp["degree"], essential=(key == "values"), cells=cells,
                                  src_cells=imp["cells"]), float).reshape(len(y), -1)


# ── LAGRANGE NODES (served): an order-2 dof on an edge or a cell is a coefficient, not a value.
_NODE = {}


def lagrange_nodes(fes):
    """(dofs, points) of every node: vertices; ORDER 2 also edge midpoints, cell centres."""
    m, out = fes.mesh, []
    for _k, _ns in enumerate((m.vertices, m.edges, m.faces)[:2 * ORDER - 1]):
        for _n in _ns:
            _p = np.mean([m[_w].point for _w in _n.vertices], 0) if _k else np.array(_n.point)
            _ds = fes.GetDofNrs(NodeId((VERTEX, ngsolve.EDGE, ngsolve.FACE)[_k], _n.nr))
            _NODE.update({int(_d): (_p, _k, _c) for _c, _d in enumerate(_ds)})
            out += [(_ds[:2], _p)] if _ds else []
    return np.array([_d for _d, _ in out], int).reshape(len(out), -1), np.array([_p for _, _p in out], float).reshape(-1, 2)


def value_at(gf, d):
    """gf's value at the node of dof d."""
    _p, _k, _c = _NODE.get(int(d), (0, 0, 0))
    return float(gf.vec[int(d)]) if _k == 0 else float(np.ravel(gf(gf.space.mesh(*_p)))[_c])


def grad_at(gf, d):
    """|grad| of dof d's component at its node where value_at EVALUATES gf there (an edge node: its dof is a
    coefficient), 0 where it reads the dof (a vertex): times the coordinate identity TOL, the uncertainty of a value
    at a point known only to that identity (spec 4.4)."""
    _p, _k, _c = _NODE.get(int(d), (0, 0, 0))
    if _k == 0:
        return 0.0
    _mp = gf.space.mesh(*_p)
    _g = np.ravel(grad(gf)(_mp)).reshape(len(np.ravel(gf(_mp))), -1)
    return float(np.linalg.norm(_g[_c]))


def from_values(gf, dofs):
    """gf.vec at `dofs` holds values at their nodes: make them NGSolve's coefficients."""
    for _d in sorted({int(_d) for _d in dofs}, key=lambda _d: _NODE.get(_d, (0, 0))[1]):
        if _NODE.get(_d, (0, 0))[1]:
            _v, gf.vec[_d] = float(gf.vec[_d]), 0.0
            _b = value_at(gf, _d)
            gf.vec[_d] = 1.0
            gf.vec[_d] = (_v - _b) / (value_at(gf, _d) - _b)


def own_cells(fes, rows):
    """Every cell as rows of the field file (`rows`: a node's x-dof -> row) in VTK order: each node (vertex; at
    ORDER 2 edge, quadrilateral face) at the mean of its vertices' reference points (fem.ElementTopology), by
    vtk_permutation."""
    from openpaso_interface import vtk_permutation
    _m, _out = fes.mesh, []
    for _el in _m.Elements(ngsolve.VOL):
        _ref = dict(zip((_w.nr for _w in _el.vertices), ngsolve.fem.ElementTopology(_el.type).vertices))
        _nodes = [_n for _n in list(_el.vertices) + (list(_el.edges) + list(_el.faces) if ORDER == 2 else [])
                  if fes.GetDofNrs(_n)]
        _vs = [[_n] if _n.type == VERTEX else _m[_n].vertices for _n in _nodes]
        _r = [tuple(sum(float(_ref[_w.nr][_c]) for _w in _v) / len(_v) for _c in range(2)) for _v in _vs]
        _out.append([rows[int(fes.GetDofNrs(_nodes[_i])[0])] for _i in vtk_permutation(_r)])
    return _out


def trace_flux(fes, r, dofs, s, held, cells):
    """The consistent density at the interface nodes (dofs, positions s, in order along it): int q phi_i ds = -r_i,
    r on NGSolve's basis turned into the functional on the nodal one (B: each basis function's values at the
    nodes; cells: the interface cells as positions in dofs); an end node `held` by an outer value too is dropped
    (openpaso_density)."""
    from openpaso_density import trace_density
    _B, _g = np.zeros((len(dofs),) * 2), GridFunction(fes)
    _g.vec[:] = 0.0
    for _j, _d in enumerate(dofs):
        _g.vec[int(_d)] = 1.0
        _B[max(_j - 1, 0):_j + 2, _j] = [value_at(_g, _e) for _e in dofs[max(_j - 1, 0):_j + 2]]
        _g.vec[int(_d)] = 0.0
    _f = np.linalg.solve(_B.T, -np.array([r[int(_d)] for _d in dofs]))
    return np.asarray(trace_density(s, cells, _f, held))

imp = read_imports() if COUPLED else None             # the n = 1 case reads no imports

# MAKE THIS CODE SPEAK, BEFORE THE SOLVE RUNS. It is silent by default, and a
# per-level run log carrying no line the solver itself emitted cannot
# establish which code ran on this side, however right its numbers are.
# It sits HERE, beside the level rule, and not up with the imports: a line
# placed in the import block goes when that block is rewritten.
ngsolve.ngsglobals.msg_level = 3

# THE BODY FORCE IN YOUR SPACE (hole 1 puts it there): B_SRC is a function of points returning the two components: of
#   NumPy arrays x, y, and of NGSolve's own x, y (from ngsolve import x, y), on which each component is a
#   CoefficientFunction, the body force itself at any ORDER: CoefficientFunction(B_SRC(x, y)) is the vector, and it
#   integrates as InnerProduct(CoefficientFunction(B_SRC(x, y)), v) * dx, v the test function the served lines use.
#   A body force known only at points enters a space of ORDER through the space's own interpolation, one of two ways:
#     * B_SRC's values at the points lagrange_nodes(fes) returns (served below: every dof with its node's point, one
#       dof column per component; component i's dofs take B_SRC's component i), written into a GridFunction's vector
#       at those dofs, then from_values(gf, dofs) (served below), which turns the values on edges and cells into
#       NGSolve's coefficients;
#     * gf.Set(cf), cf the body force as a vector CoefficientFunction written with NGSolve's own x, y and functions.
#   Values written into a GridFunction's vector WITHOUT from_values are right at ORDER 1 only. Above it each
#   component's H1 basis is hierarchical: a dof on an edge or a cell is the coefficient of a bubble function, not the
#   value at a point, so those values make ANOTHER function. The vertex dofs ARE point values: values written at the
#   vertex dofs alone, the edge and cell coefficients left at zero, are the order-1 interpolant, right as a function,
#   but its error caps the field's L2 order at 2. Measured on this install on the scalar space of the same
#   order (Q2 on structured quadrilaterals, a manufactured problem): without from_values the L2 error stayed at 2.0e-2
#   on every level while the field's change between levels fell at rate 2.0; with from_values, with gf.Set of a
#   CoefficientFunction, and with the exact source, the error fell at rate 3.0. The GridFunction integrates as
#   InnerProduct(gf, v) * dx, v the test function the served lines use. Do NOT wrap B_SRC itself
#   (CoefficientFunction(B_SRC) is a TypeError, "incompatible constructor arguments", measured: call it first,
#   B_SRC(x, y)).
# Uses: the box X0..X1 by Y0..Y1, NX and NY (quadrilaterals) or MAXH (triangles), ORDER, OUTER (each outer edge,
#   held or traction free), _ON_GAMMA (the box's edges on the interface), SIDE, LAM, MU and B_SRC.
# Leaves:
#   `mesh`  a Mesh of the box, each edge named as OUTER names it and the interface edge "interface": the served
#     lines integrate over that name. MakeStructured2DMesh names its edges bottom, right, top, left itself and takes
#     no bcs (TypeError: MakeStructured2DMesh() got an unexpected keyword argument 'bcs'), and an NGSolve Mesh has
#     no SetBCName (AttributeError: 'ngsolve.comp.Mesh' object has no attribute 'SetBCName'): edge i is renamed by
#     the SetBCName of the netgen mesh it wraps, mesh.ngmesh, with i = 0 bottom, 1 right, 2 top, 3 left, and the Mesh
#     is then made anew from mesh.ngmesh (measured on this install).
#   `fes`  a VectorH1 space of order ORDER on mesh whose dirichlet boundaries are exactly the edges OUTER holds, and
#     the interface on the Dirichlet role: the served lines read its free dofs and each node's two dofs.
#   `v`  the test function of fes: the Neumann role's lines add the partner's load with it, and the self-check reads
#     it (a loop over mesh vertices that names its variable v rebinds it to the last vertex).
#   `f`  a LinearForm on fes holding the volume load, not yet assembled: the Neumann role's lines after this hole
#     add the partner's interface load to it, and a vector assembled before them holds none of it.
#   `gfu`  a GridFunction on fes, zero: the Dirichlet role's lines write the partner's displacement into it.
#   `outer_v`  an integer array of the nodes on the edges OUTER holds, numbered as the served lagrange_nodes numbers
#     them (at ORDER 1 the mesh's vertex numbers).
# The lines after it stop when this side's nodes do not cover the declared interface from end to end, once, when the
# boundary the mesh names interface is not exactly the whole interface line, or when a node is held or free otherwise
# than the data say.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
# ── mesh: SplineGeometry.AddRectangle edge order is bottom, right, top, left ──
# Each edge named as the outer data name it, the interface's "interface"; the
# edges OUTER holds carry the prescribed displacement.
geo = SplineGeometry()
_names = ["interface" if _p in _ON_GAMMA else _p for _p in ("bottom", "right", "top", "left")]
geo.AddRectangle((X0, Y0), (X1, Y1), bcs=tuple(_names))
if ORDER == 1:
    mesh = Mesh(geo.GenerateMesh(maxh=MAXH))
else:            # Q2: NX x NY quadrilaterals, the edges named in the same order
    from ngsolve.meshes import MakeStructured2DMesh
    mesh = MakeStructured2DMesh(quads=True, nx=NX, ny=NY,
                                mapping=lambda s, t: (X0 + (X1 - X0) * s, Y0 + (Y1 - Y0) * t))
    for _i, _nm in enumerate(_names):
        mesh.ngmesh.SetBCName(_i, _nm)
    mesh = Mesh(mesh.ngmesh)

_held = "|".join(_p for _p, _g in OUTER.items() if _g is not None)     # the edges OUTER holds
fes = VectorH1(mesh, order=ORDER,
               dirichlet="|".join(_s for _s in (_held, "interface" if SIDE == "dirichlet" else "") if _s))
u, v = fes.TnT()

# vertex -> (x-dof, y-dof). VectorH1 blocks by COMPONENT, so these are nv apart.
vdof = np.array([fes.GetDofNrs(NodeId(VERTEX, i))[:2] for i in range(mesh.nv)], int)
vxy = np.array([mesh.vertices[i].point for i in range(mesh.nv)], float)
if ORDER == 2:                             # every node: vertices, edge midpoints, cell centres
    vdof, vxy = lagrange_nodes(fes)

outer_v = np.where([any(_g is not None and abs((_x, _y)[FACE_OF[_p][0]]
                                                 - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]) < TOL
                        for _p, _g in OUTER.items()) for _x, _y in vxy[:, :2]])[0]   # on the held outer edges


def eps_of(g):
    exx, eyy = g[0, 0], g[1, 1]
    return exx, eyy, 0.5 * (g[0, 1] + g[1, 0])


a = BilinearForm(fes)
gu, gv = grad(u), grad(v)
eu = eps_of(gu)
ev = eps_of(gv)
a += (2.0 * MU * (eu[0] * ev[0] + eu[1] * ev[1] + 2.0 * eu[2] * ev[2])
      + LAM * (eu[0] + eu[1]) * (ev[0] + ev[1])) * dx
f = LinearForm(fes)
# BODY FORCE. B_SRC is sampled at the vertices and carried by a GridFunction,
# which IS a CoefficientFunction, so the linear form's source varies in space
# instead of being the constant it used to be: the source's interpolant in the
# space of ORDER (values at the nodes, then from_values), of the order of the
# discretization error itself. B_SRC called on ngsolve's own x, y
# gives the body force's components as CoefficientFunctions (the other route
# the statement above hole 1 names).
# Nodal writes go through vdof, because VectorH1 blocks BY COMPONENT.
gfb = GridFunction(fes)
gfb.vec[:] = 0.0
bx, by = B_SRC(vxy[:, 0], vxy[:, 1])
bvals = gfb.vec.FV().NumPy()
bvals[vdof[:, 0]] = np.broadcast_to(np.asarray(bx, float), (len(vdof),))
bvals[vdof[:, 1]] = np.broadcast_to(np.asarray(by, float), (len(vdof),))
from_values(gfb, vdof.ravel())
f += InnerProduct(gfb, v) * dx
# THE VOLUME LOAD ALONE, in its own form. The Neumann branch adds the partner's
# interface term into `f`; the traction recovery at the bottom must subtract
# the volume load WITHOUT it, on both sides — subtracting the combined vector
# is what made the reaction look like zero on the Neumann side.
f_vol = LinearForm(fes)
f_vol += InnerProduct(gfb, v) * dx

gfu = GridFunction(fes)                    # also carries the Dirichlet data
gfu.vec[:] = 0.0
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# ── WHAT THE SERVED LINES BELOW RELY ON, CHECKED (served) ─ keep this block.
#    y_if is the coordinate ALONG the interface: x on a horizontal one (the
#    name is the vertical case's). And the two served lines that integrate over
#    ds("interface") need a boundary of exactly that name on the interface line:
#    NGSolve integrates a ds() over a name the mesh does not carry over NOTHING,
#    with no error, so the Neumann load and the traction weights come out zero.
#    (The n = 1 case has no interface: only the nodes and their dofs, _ND and _NP, read by the dumps too.)
_ND, _NP = lagrange_nodes(fes)
if COUPLED:                                          # the n = 1 case has no interface
    # THE INTERFACE NODES, SERVED (openpaso_interface.interface_nodes): which dofs lie
    # on the interface is the coupling's bookkeeping, not built in the hole: every node of this space on the declared
    # line -- lagrange_nodes(fes): its vertices and, at ORDER 2, its edge midpoints -- sorted along the line; y_if
    # their coordinate along it, _ND[iface_v] their two dofs; a mesh that does not cover the line from end to end,
    # once, stops there.
    from openpaso_interface import interface_nodes
    iface_v, y_if = (np.asarray(_r) for _r in interface_nodes(_NP, TOL, AX, IFACE_X, (ALO, AHI)))
    iface_v = iface_v.astype(int)
    _line = {_i for _i in range(len(_NP)) if abs(_NP[_i][AX] - IFACE_X) < TOL}   # the line's nodes (checks below)
    _ends = (((np.abs(y_if - ALO) <= TOL) & END_HELD[0])
             | ((np.abs(y_if - AHI) <= TOL) & END_HELD[1]))             # the interface's ends the outer data hold
    _if_pts = np.array([mesh[_n].point for _el in mesh.Elements(BND) if _el.mat == "interface"
                        for _n in _el.vertices], float).reshape(-1, 2)
    if (not len(_if_pts) or np.abs(_if_pts[:, AX] - IFACE_X).max() > TOL
            or _if_pts[:, AL].min() > ALO + TOL or _if_pts[:, AL].max() < AHI - TOL):
        _iface_edge = [_i for _i, _p in enumerate(("bottom", "right", "top", "left")) if _p in _ON_GAMMA]
        raise SystemExit("BOUNDARY NAME: two served lines integrate over ds(\"interface\"), and on this mesh "
                         + ("no boundary carries that name" if not len(_if_pts) else
                            "that name is not exactly the whole interface line")
                         + f" (the mesh's boundary names: {sorted(set(mesh.GetBoundaries()))}). Name the edge "
                         f"on the line {'xy'[AX]} = {IFACE_X:g}, and only that edge, \"interface\". On a "
                         f"SplineGeometry the bcs of AddRectangle are YOUR names, given in the edge order bottom, "
                         f"right, top, left. MakeStructured2DMesh names its edges bottom, right, top, left itself "
                         f"and takes no bcs (TypeError), and an NGSolve Mesh has no SetBCName (AttributeError): "
                         f"rename the edge on the netgen mesh, mesh.ngmesh.SetBCName(i, \"interface\") with i = 0 "
                         f"bottom, 1 right, 2 top, 3 left"
                         + (f" (here {_iface_edge[0]})" if len(_iface_edge) == 1 else "")
                         + ", then mesh = Mesh(mesh.ngmesh).")
# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. Read here, before the solve, from the space your
#   hole built: a dof fes.FreeDofs() leaves free is free, every other held, both dofs of every node of the space
#   (lagrange_nodes(fes): the vertices and, at ORDER 2, the edge and cell nodes). (The values it holds are not compared
#   here: the audit's boundary check judges the field on the held pieces after the level.) A space whose dirichlet= set
#   leaves an edge free while the problem holds it (or the reverse) solves a different problem (measured: sides written
#   for this contract declared their space with no dirichlet= at all, and the coupling of those that reached one did not
#   converge, the side being no function of its imports).
from openpaso_interface import held_boundary_reason
_free = fes.FreeDofs()
_why = held_boundary_reason(_NP, [[not _free[int(_d)] for _d in _ds] for _ds in _ND], OUTER, ((X0, X1), (Y0, Y1)),
                            TOL, _GAMMA, SIDE == "dirichlet", cfg=_cfg_all, unknowns=("ux", "uy"))
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one fes.FreeDofs() does not leave free: the dirichlet= "
                     f"names of the space must name exactly the edges the outer data hold"
                     + (", and the interface" if COUPLED and SIDE == "dirichlet" else
                        ", and not the interface" if COUPLED else "") + ". Nothing was solved.")
if COUPLED:                                          # the n = 1 case has no interface
    # the interface cells: each boundary element of "interface", as positions of its x-dofs in _ND[iface_v, 0] (its
    # two vertices, then its edge: VTK's order)
    _pos = {int(_d): _i for _i, _d in enumerate(_ND[iface_v, 0])}
    iface_cells = [[_pos[int(_d)] for _d in fes.GetDofNrs(_el) if int(_d) in _pos]
                   for _el in mesh.Boundaries("interface").Elements()]

    if SIDE == "dirichlet":
        u_if = sample(imp, "values", (UI_X, UI_Y), y_if, iface_cells)
        for k, vtx in enumerate(iface_v):
            if _ends[k]:
                continue
            gfu.vec[int(_ND[vtx, 0])] = float(u_if[k, 0])
            gfu.vec[int(_ND[vtx, 1])] = float(u_if[k, 1])
    else:
        t_if = sample(imp, "normal_fluxes", (TI_X, TI_Y), y_if, iface_cells)
        gfun = GridFunction(fes)               # the trace of the partner's samples
        gfun.vec[:] = 0.0
        for k, vtx in enumerate(iface_v):
            gfun.vec[int(_ND[vtx, 0])] = float(t_if[k, 0])
            gfun.vec[int(_ND[vtx, 1])] = float(t_if[k, 1])
        from_values(gfun, _ND[iface_v].ravel())
        # APPLY the partner's numbers UNCHANGED
        f += InnerProduct(gfun, v) * ds("interface")
        _f_loaded = f                          # served: the form that now carries the import's term

# Uses: gfu, outer_v, OUTER and FACE_OF, and the served lagrange_nodes and from_values.
# Leaves:
#   `gfu`  holding, at every dof of the edges OUTER holds, that edge's displacement (at an edge or cell node as
#     NGSolve's coefficient, as from_values makes it), the interface's ends on those edges included.
# The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
# The outer boundary is written LAST so it wins at the interface corners it holds; each held edge at its data.
ox, oy = vxy[outer_v, 0], vxy[outer_v, 1]
oux, ouy = np.zeros(len(outer_v)), np.zeros(len(outer_v))
for _p, _g in OUTER.items():
    if _g is not None:
        _on = np.abs((ox, oy)[FACE_OF[_p][0]] - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]) < TOL
        oux[_on], ouy[_on] = _g(ox[_on], oy[_on])
for k, vtx in enumerate(outer_v):
    gfu.vec[int(vdof[vtx, 0])] = float(oux[k])
    gfu.vec[int(vdof[vtx, 1])] = float(ouy[k])
from_values(gfu, vdof[outer_v].ravel())
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
if COUPLED and SIDE == "dirichlet":        # the trace's values as coefficients, its ends held
    from_values(gfu, _ND[iface_v[~_ends]].ravel())

with TaskManager():
    # Uses: fes, gfu and f from hole 1, LAM, MU and B_SRC.
    # Leaves:
    #   `a`  a BilinearForm of the elasticity operator on fes, assembled with no boundary condition in it: the served
    #     lines read its matrix for the traction recovery and the self-checks.
    #   `f`  assembled: the volume load, with the partner's interface load on the Neumann role.
    #   `f_vol`  a LinearForm on fes, assembled, holding the volume load alone: a form other than f on the Neumann role.
    #   `gfu`  the displacement: its held values on every dof fes leaves held, and solving the assembled system on the
    #     free dofs.
    # The lines after it stop when a value of the solved field is not finite, when on the Dirichlet role an interface
    # node between its ends has no applied value at its position, when on the Dirichlet role the solution misses the
    # partner's values at an interface node between its ends by more than the floating-point zero plus |grad u| TOL,
    # when an exported value or traction is not finite, when on the Neumann role f_vol is the form the served lines
    # added the partner's interface load to, and f another form, when on the Neumann role the recovered interface load
    # is zero in floating point at every interface node no outer value holds, while the import's own load there is not,
    # when on the Dirichlet role the exported traction is the partner's array negated, bit for bit, when the backward
    # error on the free dofs off the interface is above the solver_tol config.json declares with its test, for a form
    # that is not condensed, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    a.Assemble()
    f.Assemble()
    f_vol.Assemble()
    res = f.vec.CreateVector()
    res.data = f.vec - a.mat * gfu.vec
    gfu.vec.data += a.mat.Inverse(fes.FreeDofs(),
                                  inverse="sparsecholesky") * res
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
    from openpaso_interface import refuse_non_finite
    # served: a solved field that is not finite stops every side here, with one code too
    refuse_non_finite(gfu.vec.FV().NumPy())

    # ── DID THE PARTNER'S DISPLACEMENT ENTER THE SOLVE? (served) ─ keep this block.
    #    A Dirichlet side whose solve freed the interface dofs returns its own
    #    answer and the coupling "converges" to two fields that disagree there.
    #    The nodes are the mesh's own on the interface line, never the lists the
    #    data were written through: a list naming the wrong nodes agrees with itself.
    # the values the solve applied, read back at the checked nodes (the projection depends on the whole node set
    # it is made onto, so it is not recomputed on a subset)
    def _applied_at(where, at, vals):
        """the row of the applied values AT that node (the coordinate identity TOL), never the nearest row"""
        _s = np.asarray(where, float).reshape(len(where), -1)
        _a = np.asarray(at, float).reshape(len(at), -1)
        _d = np.abs(_s[None, :, :] - _a[:, None, :]).max(axis=2)
        _row = _d.argmin(axis=1)
        if (_d[np.arange(len(_row)), _row] > TOL).any():
            raise SystemExit("EXPORT SELF-CHECK: an interface node of this side has no applied value at its "
                             "position: the partner's data are evaluated at this side's own interface nodes, "
                             "and the list they were applied through does not hold them")
        return np.asarray(vals, float)[_row]
    _tv = sorted((float(_NP[_i][AL]), _i) for _i in _line) if COUPLED else []
    _tv = [(_a, _i) for _a, _i in _tv if ALO + TOL < _a < AHI - TOL]
    if COUPLED and SIDE == "dirichlet" and _tv:
        _ut = _applied_at(y_if, np.array([_a for _a, _ in _tv], float), u_if)
        # per node and component: its gap and the uncertainty of its value at a point, |grad u_c| TOL (grad_at)
        _gz = [(abs(value_at(gfu, _ND[_i][_c]) - float(_ut[_k, _c])), grad_at(gfu, _ND[_i][_c]) * TOL)
               for _k, (_a, _i) in enumerate(_tv) for _c in (0, 1)]
        _gap = max(_g for _g, _ in _gz)
        from openpaso_interface import REL_FLOOR
        # HELD means equal to the applied values to the floating-point zero, REL_FLOOR of the values: held values are
        # imposed values, and a solve that imposes them keeps them exactly (a direct solve of the lifted system, a
        # condensed solve, an iterative solve whose initial guess holds them on a system that keeps them: gap 0.0,
        # measured). An iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to
        # its tolerance (measured, dolfinx CG and GMRES at rtol 1e-6 to 1e-10: 2e-13 to 5e-9 of the values), and no
        # declared solver test bounds a held value: the test is of the system of the dofs no condition holds.
        _hold = REL_FLOOR
        if any(_g > _hold * float(np.abs(u_if).max()) + _z for _g, _z in _gz):
            raise SystemExit("EXPORT SELF-CHECK: the partner's displacement is not in the solution at the "
                             f"interface nodes (largest gap {_gap:.3e}, above {_hold:g} of the values, the "
                             "floating-point zero -- held values are imposed values -- plus |grad u| TOL at a node "
                             "whose value is evaluated there): the interface must "
                             "be a Dirichlet boundary of the space "
                             "(dirichlet='outer|interface') and the solve must use fes.FreeDofs(); a solve "
                             "that frees them returns this side's own answer and couples to nothing." +
                                 " Impose the held values exactly: condense the held unknowns, or zero their columns with the lifting "
                                 "and solve directly, or set them into the initial guess of an iterative solve that keeps them; an "
                                 "iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to its "
                                 "tolerance.")

    # Interface traction export q_out = -(sigma . n_own): THE CONSISTENT (REACTION) TRACTION.
    # From a(u,v) - (f,v) = int_dOmega (sigma(u).n).v ds = -int_Gamma q_out.v ds (this file's sign
    # convention), for every vector interface basis function phi_i: int_Gamma q_out . phi_i ds = -r_i,
    # r = A u_h - b_vol, the UNCONSTRAINED residual (the Dirichlet condition lives in fes.FreeDofs()).
    # The export is the density with that functional, component by component through _ND (VectorH1
    # blocks by component), at every ORDER (trace_flux). ONE FORMULA, BOTH SIDES: subtract
    # the VOLUME load alone, and the Neumann side's free interface rows carry exactly the functional the
    # partner applied (on the Dirichlet side f_vol == f). Reading an applied traction back is an assembly
    # identity, not a convergence test. The stress of a P1 solution is O(h) on the boundary, which is why
    # no L2-projected stress is used (measured on heat: order ~1, 0.50 in rms, stalling in the max norm).
    # At ORDER 1 the order measured against an analytic flux is the scalar one (FEniCSx, P1: 1.996 1.998 1.993 at
    # interior interface nodes, first order at the two ends).
    if COUPLED:                                 # the n = 1 case recovers no interface traction
        rvec = f.vec.CreateVector()
        rvec.data = a.mat * gfu.vec - f_vol.vec   # r = A u_h - b_vol, no bc here

        # AN INTERFACE CORNER THE OUTER DATA HOLD IS ON THE OUTER DIRICHLET BOUNDARY
        # (a face the interface ends on), so its row carries the OUTER reaction too: it
        # is dropped, its end value the degree-k polynomial through the next k + 1
        # nodes (trace_flux). BOTH sides. Such corners are found by position (_ends), so
        # an outer_v that leaves them out does not let them through.
        suspect = _ends | np.isin(iface_v, outer_v)
        Q = np.column_stack([trace_flux(fes, rvec, _ND[iface_v, _c], y_if, suspect, iface_cells) for _c in (0, 1)])

# THE RUN-LOG CONTRACT LINE: `NDOF = <integer>` on a line of its OWN.
# The audit reads that exact shape, and they read it PER
# LEVEL: it is how anyone checking the result tells a refined mesh from the same mesh run
# three times. The LEADING NEWLINE is deliberate -- a program that writes
# without a trailing newline glues its text onto the front of the next
# line, and an X11 warning has done exactly that here, turning a correct
# line into 'Invalid MIT-MAGIC-COOKIE-1 keyNDOF = 113'.
# A number inside a prose sentence does not count either, and a
# wrong number is worse than none: an NDOF that is the same at every level
# cannot tell a refined mesh from an unrefined one.
try:
    print(f"\nNDOF = {int(fes.ndof)}")
except Exception as _ndof_exc:
    print(f"[ngsolve] could not report NDOF: {_ndof_exc!r}. Your task's"
          f" execution log needs `NDOF = <integer>` on a line of its own,"
          f" so print your own degree-of-freedom count here.")

# PER-LEVEL PERSISTENCE: this level's whole field, and its interface trace and
# traction, named by LEVEL. exports.json is overwritten by the next level;
# these files are not: interpolate THESE onto the probe points your task names.
# THE tx, ty COLUMNS OF THE INTERFACE FILE ARE THIS SIDE'S OWN TRACTION sigma(u) . n_own (the first Piola
# traction P N where config.json declares "kinematics": "finite_strain"), from an element of its
# own at each interface point -- the NEGATIVE of its export q_out = -(sigma . n_own) (the sign convention at the
# top of this file). A task that fixes a single normal for both sides flips the side whose own normal points the
# other way: map the columns to your task's definition when you write its files.
# A DUMP DEFECT MUST NOT COST YOU THE SOLVE. exports.json is the driver's
# proof that this participant succeeded, and it is written after these files,
# so an exception here would throw away a coupling iteration that worked.
try:
    from openpaso_interface import number_format       # the digits config.json declares (17 where none)
    _num = number_format(_cfg.get("print_digits"))
    with open(f"field_level{LEVEL}.csv", "w") as _f:
        _f.write("x,y,ux,uy\n")
        for _i in range(len(_NP)):
            _p = _NP[_i]
            _f.write(f"{_num(_p[0])},{_num(_p[1])},{_num(value_at(gfu, _ND[_i][0]))},"
                     f"{_num(value_at(gfu, _ND[_i][1]))}\n")
    # this level's cells beside the field file (own_cells)
    from openpaso_interface import write_cells
    write_cells(f"cells_level{LEVEL}.json", own_cells(fes, {int(_ND[_i][0]): _i for _i in range(len(_ND))}), ORDER)
    # THE INTERFACE FILE (the contract): this side's own displacement and its own traction t = sigma(u) n (P N at a
    # declared finite strain) at the
    # interface points (config.json "interface_points": the points, as their list or by the name of the CSV file
    # that holds them, read by openpaso_interface.declared_interface_points, the one reader; else every node of its
    # interface cells), each evaluated by NGSolve
    # in an element of this mesh that contains the point (mesh(x, y)), with this side's outward normal S e_AX -- not
    # the traction it exports or receives.
    if COUPLED:                                      # the n = 1 case has no interface file
        from openpaso_interface import declared_interface_points
        _pts = declared_interface_points(_cfg)
        if _pts is None:
            _ys = np.sort(np.asarray(y_if, float))            # every node of the interface cells, each once at the
            _ys = _ys[np.concatenate([[True], np.diff(_ys) > TOL])] if _ys.size else _ys   # coordinate identity TOL
            _pts = [((float(IFACE_X), float(_m)) if AX == 0 else (float(_m), float(IFACE_X))) for _m in _ys]
        _n_out = np.zeros(2)
        _n_out[AX] = S
        # the traction of the model config.json declares: sigma(u) n at small strain (the default), the first Piola
        # traction P N at "kinematics": "finite_strain" (openpaso_interface.first_piola_traction, as openPASO's checks)
        _kin = _cfg.get("kinematics") or "small_strain"          # one problem_data admits above
        from openpaso_interface import first_piola_traction
        _gu = ngsolve.Grad(gfu)
        with open(f"interface_level{LEVEL}.csv", "w") as _f:
            _f.write("x,y,ux,uy,tx,ty\n")
            for _px, _py in _pts:
                _mp = mesh(float(_px), float(_py))
                _uv = np.asarray(gfu(_mp), float).ravel()
                _G = np.asarray(_gu(_mp), float).reshape(2, 2)          # G[i, j] = du_i / dx_j
                _eps = 0.5 * (_G + _G.T)
                _sig = 2.0 * MU * _eps + LAM * np.trace(_eps) * np.eye(2)
                _t = (np.asarray(first_piola_traction(_G, _n_out, LAM, MU), float) if _kin == "finite_strain"
                      else _sig @ _n_out)
                _f.write(f"{_num(_px)},{_num(_py)},{_num(_uv[0])},{_num(_uv[1])},{_num(_t[0])},{_num(_t[1])}\n")
except Exception as _dump_exc:
    # AND KEEP BOTH FILES OR NEITHER. A dump that failed part-way can leave a
    # truncated file, a whole field file with no interface file, or a file an
    # earlier run wrote, and any of them could be read as this level's result.
    # So every file of this level goes, whatever it holds.
    for _partial in (f"field_level{LEVEL}.csv", f"cells_level{LEVEL}.json", f"interface_level{LEVEL}.csv"):
        try:
            Path(_partial).unlink(missing_ok=True)
        except OSError:
            pass
    print(f"[ngsolve_elastic per-level dump] level {LEVEL} dump failed: "
          f"{_dump_exc!r}. exports.json is still written, so the coupling\n"
          f"continues, but this level has no field file to hand in. Fix the\n"
          f"names the dump reads and run this level again.")

# ── EXPORT SELF-CHECK ─ keep this block. It stops the three exports that look
#    fine and are worthless: a non-finite field; a Neumann side whose recovered
#    load is zero in floating point where one was imported (the no-load answer,
#    a traction of ~0); and a traction that is the
#    partner's array negated instead of a recovery from THIS side's own system.
#    A VECTOR side needs it more, not less: a displacement field that came out
#    ~0 still couples, still converges and still hands in three tidy levels.
if not COUPLED:
    print(NO_INTERFACE)                              # the n = 1 case: nothing is exported
else:
    _chk_vals = np.asarray([[value_at(gfu, _ND[i, 0]), value_at(gfu, _ND[i, 1])] for i in iface_v], float).ravel()
    _chk_flux = np.asarray(Q, float).ravel()
    if not (np.isfinite(_chk_vals).all() and np.isfinite(_chk_flux).all()):
        raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or "
                         "tractions; the solve did not produce a usable field, so "
                         "nothing was exported")
    _chk_imp = (json.loads(Path("imports.json").read_text() or "{}")
                if Path("imports.json").is_file() else {})
    _chk_qin = (np.concatenate([np.asarray(_d.get("normal_fluxes") or [], float).ravel()
                                for _d in _chk_imp.values()])
                if _chk_imp else np.zeros(0))
    # THE VOLUME LOAD IS A FORM OF ITS OWN, by an identity of the forms (no number): the served lines above added the
    # partner's interface load to the form f was then (_f_loaded), and the recovery subtracts f_vol as the volume load
    # alone. Where f_vol is that form and the solve read another f, no recovered value need be zero, and the stop on a
    # recovered load of zero below cannot see it (measured: f made anew from f_vol's vector and a load of its own, the
    # partner's flux applied twice, and a coupling that converged with its flux mismatch flat at 0.63)
    if SIDE == "neumann" and f_vol is _f_loaded and f is not f_vol:
        raise SystemExit("EXPORT SELF-CHECK: f_vol is the form the served lines above added the partner's interface "
                         "load to, and f, the load the solve read, is another form bound after them: the recovery "
                         "subtracts f_vol as the volume load alone, and here it carries that load with it. Keep the "
                         "volume load in a form of its own. Fix the application; do not couple on")
    # THE IMPORTED LOAD ENTERED THE SYSTEM. A COMPUTED residual is zero when |r_i| <= REL_FLOOR (|A||u| + |b|)_i, the
    # scale of a computed residual (Higham 2002, the componentwise bound for a computed residual; REL_FLOOR openPASO's
    # floating-point zero): its round-off scales with |A||u|, not with the flux. On the interface rows no outer value
    # holds, r = A u - b_vol is the load the import made there. Zero at every such row, while the import's own load on
    # this side's interface cells, int g phi_i ds, is not zero by the same rule: A u equals the volume load there, and
    # the stop says what its vectors show (one measured cause: an interface measure covering no facet). An import
    # whose own load is zero by that rule cannot be told from round-off, and nothing is said (measured: a flux of
    # 1e-15).
    if SIDE == "neumann" and _chk_qin.size:
        from openpaso_interface import REL_FLOOR
        import scipy.sparse as _sps
        _chk_ai, _chk_aj, _chk_av = a.mat.COO()
        _chk_abs = _sps.coo_matrix((np.abs(np.asarray(_chk_av, float)), (np.asarray(_chk_ai, int),
                                    np.asarray(_chk_aj, int))), shape=(fes.ndof, fes.ndof)).tocsr()
        _chk_lf = LinearForm(fes)                    # the import's own load, on NGSolve's basis: the rows of A
        _chk_lf += InnerProduct(gfun, v) * ds("interface")
        _chk_lf.Assemble()
        _chk_on = np.where(~np.asarray(suspect, bool))[0]       # the interface nodes no outer value holds
        _chk_ids = np.asarray(_ND, int)[np.asarray(iface_v, int)[_chk_on]]    # (node, component) dofs
        _chk_zr = REL_FLOOR * (_chk_abs @ np.abs(np.asarray(gfu.vec.FV().NumPy(), float))
                               + np.abs(np.asarray(f_vol.vec.FV().NumPy(), float)))[_chk_ids]
        _chk_ri = np.abs(np.asarray(rvec.FV().NumPy(), float)[_chk_ids])
        _chk_fi = np.abs(np.asarray(_chk_lf.vec.FV().NumPy(), float)[_chk_ids])
        if _chk_on.size and (_chk_ri <= _chk_zr).all() and (_chk_fi > _chk_zr).any():
            _chk_x, _chk_y = float(_chk_ri.max()), float(_chk_fi.max())   # magnitudes
            # WHAT THE FORMS AND THE VECTORS SHOW, and no cause beyond it (a cause is named only where an identity
            # decides it). The served line above added the import's term to the form f (_f_loaded); the recovery
            # subtracts the volume load alone (f_vol)
            if f_vol is f:
                _chk_says = ("f_vol is f, one form: the recovery subtracts the volume load alone, and here b_vol "
                             "carries the import's load with it. Keep the volume load in a form of its own")
            elif f is not _f_loaded:
                _chk_says = ("f is not the form the served line above added the import's term to: it was made anew "
                             "after that line, and the new form carries no such term")
            else:
                try:
                    _chk_fv = np.abs(np.asarray(f.vec.FV().NumPy(), float)
                                     - np.asarray(f_vol.vec.FV().NumPy(), float))[_chk_ids]
                    _chk_says = ("f.vec holds none of the import's load on those rows, so the solve had none to read: "
                                 "assemble f after the served lines and solve on that vector"
                                 if (_chk_fv <= _chk_zr).all() else
                                 "f.vec holds the import's load on those rows and the field does not answer for it: "
                                 "the solve read another right-hand side than f.vec")
                except Exception:                              # noqa: BLE001
                    _chk_says = "the vectors of f and f_vol could not be read"
            raise SystemExit(f"EXPORT SELF-CHECK: the recovered interface traction is zero in floating point: r = A u - b_vol is "
                             f"within its floating-point zero, REL_FLOOR (|A||u| + |b_vol|), at the "
                             f"{_chk_on.size} interface nodes no outer value holds (|r_i| at most {_chk_x:.1e}), while the "
                             f"imported traction makes a load int g phi_i ds there of up to {_chk_y:.1e}, above that zero. "
                             f"{_chk_says}. Fix the application; do not couple on")
    # (Dirichlet role only: a Neumann side's consistent recovery of a CONSTANT
    #  applied traction can legitimately reproduce it to the last bit.)
    if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
            and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported traction is the partner's "
                         "array negated, bit for bit: a copy, not a recovery from "
                         "this side's own assembled system")
def _backward_error(A, u, b, rows):
    """THE SOLVE'S RESIDUAL, openPASO's one definition: the normwise backward error of the rows `rows` of A u = b,
    eta = ||b - A u||_2 / (||A||_2 ||u||_2 + ||b||_2) (Rigal & Gaches 1967; Higham 2002, Thm 7.1), A a scipy sparse
    matrix, ||A||_2 its largest singular value (||A||_F, an upper bound, where that cannot be computed). None when
    there is neither field nor load."""
    import numpy as np
    from scipy.sparse.linalg import svds
    Ai = A[np.asarray(rows, int)]
    bi = np.asarray(b, float)[np.asarray(rows, int)]
    u = np.asarray(u, float)
    try:
        n2 = (float(np.linalg.norm(Ai.toarray(), 2)) if min(Ai.shape) <= 400 else
              float(svds(Ai.astype(float), k=1, return_singular_vectors=False)[0]))
    except Exception:                                    # noqa: BLE001 -- the Frobenius norm bounds it from above
        n2 = float(np.sqrt((Ai.multiply(Ai)).sum()))
    den = n2 * float(np.linalg.norm(u)) + float(np.linalg.norm(bi))
    return float(np.linalg.norm(Ai @ u - bi)) / den if den > 0 else None


def _declared_bound(cfg):
    """(the bound this side's own solve's backward error is judged against, what it is), openPASO's rule: a positive
    solver_tol config.json declares bounds it only for the test config.json "solver_test" names
    "relative_residual_2norm": ||b - A u||_2 <= solver_tol ||b||_2, unpreconditioned, on the system of the dofs no
    condition holds, with the held values moved to its right-hand side (b there: this side's b less A times the held
    values), from a zero guess there; then it is judged. That test leaves the backward error of the free rows at most
    solver_tol: their residual is that system's residual, and its right-hand side is at most ||b|| + ||A|| ||u||. A
    preconditioned test bounds it only up to the preconditioner's condition number, and a test on a system that
    keeps the held dofs as rows is relative to a right-hand side that holds the held values: neither is this test.
    Any other test, solver_tol 0 (a direct solve) or none declared: reported, not judged."""
    try:
        t = float(cfg.get("solver_tol"))
    except (TypeError, ValueError):
        return None, "no solver_tol declared: reported, not judged"
    if not t > 0:
        return None, "a direct solve declared (solver_tol 0): reported, not judged"
    if str(cfg.get("solver_test") or "").strip().lower() != "relative_residual_2norm":
        return None, (f"solver_tol {t:g} declared without the test it bounds (config.json \"solver_test\": "
                      f"\"relative_residual_2norm\"): reported, not judged")
    return t, (f"the solver_tol config.json declares ({t:g}, test relative_residual_2norm: on the system of the dofs "
               f"no condition holds, with the held values moved to its right-hand side, from a zero guess there)")


# THE SOLVE ANSWERS FOR ITS OWN SYSTEM. On every dof that fes.FreeDofs() leaves
# free and that is off the interface, a solved system leaves r = A u - f at
# round-off; it is judged by openPASO's one definition, the normwise backward error, against a positive solver
# tolerance config.json declares (solver_tol) for the test it bounds ("solver_test": "relative_residual_2norm",
# _declared_bound); any other: reported, not judged. Measured: a solve mask built by looping over a BitArray (which
# yields True/False, not dof numbers) holds one bit, so the solve moves nothing: the
# side exports the imported trace over a zero interior and its coupling converges with
# every exchange check passing. A
# correction applied to the load alone, instead of to the residual of the values
# already in gfu, fails here the same way.
_chk_fd = fes.FreeDofs()
_chk_on = fes.GetDofs(mesh.Boundaries("interface"))
_chk_in = np.array([d for d in range(fes.ndof) if _chk_fd[d] and not _chk_on[d]], int)
try:                                   # the scale is |A| |u|, not |A u|: a constant
    _chk_i, _chk_j, _chk_v = a.mat.COO()     # field has A u ~ 1e-13 and is solved all the same
    _chk_rows = np.bincount(np.asarray(_chk_i, int), weights=np.abs(np.asarray(_chk_v, float)),
                            minlength=fes.ndof)
except Exception:                      # noqa: BLE001 -- no entries to read: no check
    _chk_rows = None
if _chk_in.size and _chk_rows is not None and not getattr(a, "condense", False):
    _chk_Au = f.vec.CreateVector()
    _chk_Au.data = a.mat * gfu.vec
    _chk_A = np.asarray(_chk_Au.FV().NumPy(), float)
    _chk_F = np.asarray(f.vec.FV().NumPy(), float)
    _chk_U = np.abs(np.asarray(gfu.vec.FV().NumPy(), float)).max()
    import scipy.sparse as _sps
    _chk_S = _sps.coo_matrix((np.asarray(_chk_v, float), (np.asarray(_chk_i, int), np.asarray(_chk_j, int))),
                             shape=(fes.ndof, fes.ndof)).tocsr()
    _chk_eta = _backward_error(_chk_S, np.asarray(gfu.vec.FV().NumPy(), float), _chk_F, _chk_in)
    _chk_bound, _chk_says = _declared_bound(_cfg)
    print(f"SOLVE RESIDUAL: the normwise backward error of the free rows off the interface is "
          f"{'undefined' if _chk_eta is None else f'{_chk_eta:.2e}'}"
          + ("" if _chk_bound is not None else f" ({_chk_says})"))
    if _chk_eta is not None and _chk_bound is not None and _chk_eta > _chk_bound:
        raise SystemExit(
            f"SOLVE SELF-CHECK: off the interface, on the dofs fes.FreeDofs() leaves free "
            f"({_chk_in.size} of them), the normwise backward error of A u = f, ||f - A u||_2 / (||A||_2 "
            f"||u||_2 + ||f||_2), is {_chk_eta:.2e}, above {_chk_says}. The field was "
            f"not solved for those dofs from "
            f"this a and f. Two ways measured to get here: a mask whose bits are not the "
            f"free dofs (a loop over a BitArray yields True/False, not dof numbers), or a "
            f"correction applied to the load alone instead of to the residual that the "
            f"values already in gfu leave. The flux recovery above reads the same a.mat, "
            f"so nothing was exported.")

if COUPLED:                                          # exports.json LAST; the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "displacement",
        "n_points": int(len(iface_v)),
        "coordinates": [([float(IFACE_X), float(yy)] if AX == 0 else [float(yy), float(IFACE_X)])
                        for yy in y_if],
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`
        "cell_dim": 1,                   # line cells
        "values": [[value_at(gfu, _ND[i, 0]), value_at(gfu, _ND[i, 1])] for i in iface_v],
        "normal_fluxes": [[float(q0), float(q1)] for q0, q1 in Q],
        "degree": int(ORDER),
    }), indent=2))
