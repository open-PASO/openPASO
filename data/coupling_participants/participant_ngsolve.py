"""NGSolve participant for the openPASO `couple` driver.

Steady heat conduction  -div(k grad T) = f  on one rectangular subdomain.
CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.
"""
import json
import os
from pathlib import Path

import ngsolve                # the MODULE, so ngsolve.ngsglobals.msg_level = 3 resolves:
                              # a run log that must carry this code's own output needs it,
                              # and `from ngsolve import ...` alone leaves `ngsolve` undefined
import numpy as np
from netgen.geom2d import SplineGeometry
from ngsolve import (BND, VERTEX, BilinearForm, GridFunction, H1, LinearForm, Mesh,
                     NodeId, TaskManager, ds, dx, grad)


# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, k, the reaction, the source, the outer data) come from config.json alone, read by the served block THE
#    PROBLEM'S DATA below, and a datum config.json does not state stops this script before it solves, naming the key.
#    As shipped this is the LEFT / Dirichlet side; the payload that served
#    this script gives the block for the RIGHT / Neumann side.
SIDE      = "dirichlet"   # SETTING: "dirichlet" | "neumann"
PARTNER   = "right"       # SETTING: name of the partner participant in couple(...)
NX, NY    = 46, 26        # SETTING: this subdomain's own mesh, NX x NY cells (quadrilaterals: MakeStructured2DMesh(
                          # quads=True, nx=NX, ny=NY, ...) over the box; triangles: netgen maxh derived below);
                          # config.json's nx, ny win
T_INIT    = 310.0          # SETTING: iteration-1 fallback interface temperature (no partner export yet)
Q_INIT    = 0.0           # SETTING: iteration-1 fallback interface flux
# ─────────────────────────────────────────────────────────────────────────

# ── THE PER-LEVEL RULE (served). A ./config.json {"level": k, "nx": .., "ny": .., "degree": ..}
#    next to this script overrides NX, NY, DEGREE and names the level. The dumps at the
#    foot of this file carry that level in their NAME, so a mesh study leaves
#    one file per level instead of the fine mesh overwriting the coarse ones.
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

# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is the
#    one reader: each datum under the problem file's key, in its form; a datum this contract needs that config.json
#    does not state stops it here, naming the key. It sets the names your solve uses: X0, X1, Y0, Y1 (the box x0 ..
#    y1), K (k: one number, or the 2x2 matrix as a CoefficientFunction, below), REACTION (the c of + c T: 0 where
#    config.json states no "reaction", the equation's term absent), F_SRC (source_expr as a function of NumPy arrays
#    x, y) and T_OUTER (outer, read in its form by the outer-data block below). The audit's equation check reads the
#    same keys. A DOMAIN STATED BY "regions" (a union of boxes, k, the source and c per region) is read too: X0 .. Y1
#    are then the box around the union, which your mesh fills less what no region holds, and K, F_SRC (and REACTION
#    where the regions differ in it) give each region's own value at a point (Regional; openpaso_interface.
#    coefficient_at reads the same: the first declared box that holds the point). Take them per element (k as a
#    CoefficientFunction by the region an element lies in, the source on each region's own elements), since a point
#    on a face two regions share belongs to the first of them; the interface file takes each element's k by its
#    centroid. How F_SRC enters your space: THE SOURCE IN YOUR SPACE, right above hole 1.
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
_cfg_all = _cfg   # config.json and OPENPASO_CONFIG_JSON, read and checked by the level rule above
from openpaso_interface import problem_data      # the one reader: the box, k (one number or a 2x2 matrix), source_expr
try:
    _D = problem_data(_cfg_all, k_forms=("number", "matrix"), need=("box", "k", "source_expr", "outer"),
                      regions=True)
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


def _k_tensor(value, where):
    """A TENSOR CONDUCTIVITY, [[kxx, kxy], [kyx, kyy]] (the problem file's nested matrix, one row per coordinate), as
    the CoefficientFunction the form below reads: K * grad(u) is the matrix times the gradient."""
    if not all(isinstance(_row, (list, tuple)) for _row in value):
        raise SystemExit(f"{where} is not a nested matrix: a 2-D conductivity tensor is stated one row per "
                         f"coordinate, [[kxx, kxy], [kyx, kyy]].")
    _flat = [float(_c) for _row in value for _c in _row]
    if len(_flat) != 4:
        raise SystemExit(f"{where} is a matrix of {len(_flat)} entries; a 2-D conductivity tensor has "
                         f"four, [[kxx, kxy], [kyx, kyy]].")
    return ngsolve.CoefficientFunction(tuple(_flat), dims=(2, 2))


K = _K_TEXT = None
if isinstance(_D["k"], list):
    K, _K_TEXT = _k_tensor(_D["k"], "config.json's k"), str(_cfg_all["k"])
elif _D["k"] is not None:
    K = _D["k"]
REACTION, F_SRC, T_OUTER = _D["reaction"], _D["source"], _cfg_all.get("outer")
if _D.get("k_note"):
    print(_D["k_note"])
print(_D["said"])

MAXH  = min((X1 - X0) / NX, (Y1 - Y0) / NY)   # triangles: netgen's scalar mesh size, GenerateMesh(maxh=MAXH); quadrilaterals take NX, NY
ORDER = DEGREE                                # H1 order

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

# ── THE OUTER DATA (served) ─ keep this block. T_OUTER (config.json "outer") in the problem file's form: a number or
#    an expression in x and y holds every outer edge of this side, its box's edges less the interface; per edge
#    {"left": .., "bottom": null, ..}, null a natural edge (zero flux). openpaso_interface.outer_data is the one
#    reader: OUTER maps each outer edge (OUTER_PIECES, the names left, right, bottom, top) to a function of (x, y), or
#    to None where the edge is natural; no outer data, or an edge the per-edge data do not name, stops this script: it
#    is never guessed. Your solve holds exactly the edges OUTER holds, each at its data; G_OUTER(x, y) is the data at
#    a point of a held edge.
from openpaso_interface import FACE_OF, box_pieces, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, _cfg_all.get("print_digits"))
try:
    OUTER = outer_data(T_OUTER, OUTER_PIECES, key="outer", interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: " + "; ".join(f"{_p} " + ("natural" if _g is None else "held") for _p, _g in OUTER.items()))


def _on_edge(x, y, piece):
    """True where (x, y) lies on the outer edge `piece` of this side's box (the coordinate identity TOL)."""
    _a, _e = FACE_OF[piece]
    return abs((x, y)[_a] - ((X0, X1), (Y0, Y1))[_a][_e]) <= TOL


def G_OUTER(x, y):
    """The outer data at the point (x, y) of a held edge: the data of the first edge of OUTER (left, right, bottom,
    top) that holds it and passes through the point; NaN on no held edge."""
    for _p, _g in OUTER.items():
        if _g is not None and _on_edge(x, y, _p):
            return float(_g(x, y))
    return float("nan")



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
    """Interpolate the partner's samples onto this participant's y-coordinates (`cells`: this side's interface
    cells)."""
    if not imp or not imp.get("coordinates"):
        return np.full(len(y), float(fallback))
    ys = np.array([c[AL] for c in imp["coordinates"]], float)   # the coordinate ALONG the interface
    vs = np.asarray(imp.get(key, []), float).ravel()
    if vs.size != ys.size:
        return np.full(len(y), float(fallback))
    from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
    return np.asarray(apply_trace(y, ys, vs, ORDER, imp["degree"], essential=(key == "values"), cells=cells,
                                  src_cells=imp["cells"]), float)


# ── LAGRANGE NODES (served): an order-2 dof on an edge or a cell is a coefficient, not a value.
_NODE = {}


def lagrange_nodes(fes):
    """(dofs, points) of every node: the vertices; at ORDER 2 also edge midpoints and cell centres."""
    m, out = fes.mesh, []
    for _k, _ns in enumerate((m.vertices, m.edges, m.faces)[:2 * ORDER - 1]):
        for _n in _ns:
            _p = np.mean([m[_w].point for _w in _n.vertices], 0) if _k else np.array(_n.point)
            _ds = fes.GetDofNrs(NodeId((VERTEX, ngsolve.EDGE, ngsolve.FACE)[_k], _n.nr))
            _NODE.update({int(_d): (_p, _k, _c) for _c, _d in enumerate(_ds)})
            out += [(_ds, _p)] if _ds else []
    return np.array([_d[0] for _d, _ in out], int), np.array([_p for _, _p in out], float).reshape(-1, 2)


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
    """gf.vec at `dofs` holds values at their nodes: make them NGSolve's coefficients (edges, then cells)."""
    for _d in sorted({int(_d) for _d in dofs}, key=lambda _d: _NODE.get(_d, (0, 0))[1]):
        if _NODE.get(_d, (0, 0))[1]:
            _v, gf.vec[_d] = float(gf.vec[_d]), 0.0
            _b = value_at(gf, _d)
            gf.vec[_d] = 1.0
            gf.vec[_d] = (_v - _b) / (value_at(gf, _d) - _b)


def own_cells(fes, rows):
    """Every cell as rows of the field file (`rows`: dof -> row) in VTK order: each node (vertex; at ORDER 2 edge,
    quadrilateral face) at the mean of its vertices' reference points (fem.ElementTopology), by vtk_permutation."""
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

# THE SOURCE IN YOUR SPACE (hole 1 puts it there): F_SRC is a function of points: of NumPy arrays x, y, and of NGSolve's
#   own x, y (from ngsolve import x, y), on which it returns the source as a CoefficientFunction, the source itself at
#   any ORDER: it integrates as F_SRC(x, y) * v * dx, v the test function the served lines use (a source stated per
#   region chooses its region by the point and takes numbers and arrays only: it enters by its values at points). A
#   source known only at points enters a space of ORDER through the space's own interpolation, one of two ways:
#     * F_SRC's values at the points lagrange_nodes(fes) returns (served below: every dof with its node's point; at
#       ORDER 1 the nodes are the vertices, np.array([vert.point for vert in mesh.vertices])), written into a
#       GridFunction's vector at those dofs, then from_values(gf, dofs) (served below), which turns the values on edges
#       and cells into NGSolve's coefficients;
#     * gf.Set(cf), cf the source as a CoefficientFunction written with NGSolve's own x, y and functions.
#   Values written into a GridFunction's vector WITHOUT from_values are right at ORDER 1 only. Above it NGSolve's H1
#   basis is hierarchical: a dof on an edge or a cell is the coefficient of a bubble function, not the value at a
#   point, so those values make ANOTHER function. The vertex dofs ARE point values: values written at the vertex dofs
#   alone, the edge and cell coefficients left at zero, are the order-1 interpolant, right as a function, but its
#   error caps the field's L2 order at 2. Measured on this install (Q2 on structured quadrilaterals, a
#   manufactured problem with a reaction): without from_values the L2 error stayed at 2.0e-2 on every level while the
#   field's change between levels fell at rate 2.0, a converging field of the wrong problem; with from_values, with
#   gf.Set of a CoefficientFunction, and with the exact source, the error fell at rate 3.0. The GridFunction IS a
#   CoefficientFunction and integrates as gf * v * dx, with v the test function the served lines use. Do NOT wrap
#   F_SRC (CoefficientFunction(F_SRC) is a TypeError, "incompatible constructor arguments", measured: call it,
#   F_SRC(x, y)).
# Uses: the box X0..X1 by Y0..Y1, NX and NY (quadrilaterals) or MAXH (triangles), ORDER, OUTER (each outer edge,
#   held or natural), G_OUTER (the data at a point of a held edge), _ON_GAMMA (the box's edges on the interface),
#   SIDE, K, REACTION and F_SRC.
# Leaves:
#   `mesh`  a Mesh of the box, each edge named as OUTER names it and the interface edge "interface": the served
#     lines integrate over that name. MakeStructured2DMesh names its edges bottom, right, top, left itself and takes
#     no bcs (TypeError: MakeStructured2DMesh() got an unexpected keyword argument 'bcs'), and an NGSolve Mesh has
#     no SetBCName (AttributeError: 'ngsolve.comp.Mesh' object has no attribute 'SetBCName'): edge i is renamed by
#     the SetBCName of the netgen mesh it wraps, mesh.ngmesh, with i = 0 bottom, 1 right, 2 top, 3 left, and the Mesh
#     is then made anew from mesh.ngmesh (measured on this install).
#   `fes`  an H1 space of order ORDER on mesh whose dirichlet boundaries are exactly the edges OUTER holds, and the
#     interface on the Dirichlet role: the served lines read its free dofs and each node's dof.
#   `v`  the test function of fes: the Neumann role's lines add the partner's load with it (a loop over mesh vertices
#     that names its variable v rebinds it to the last vertex, and that line then stops with TypeError).
#   `f`  a LinearForm on fes holding the volume load, not yet assembled: the Neumann role's lines after this hole
#     add the partner's interface load to it, and a vector assembled before them holds none of it.
#   `gfu`  a GridFunction on fes holding the outer data at the dofs of the edges OUTER holds (an edge or cell node's
#     as NGSolve's coefficient, as from_values makes it): the Dirichlet role's lines write the partner's trace into it.
#   `outer_dofs`  the dof numbers of the nodes on the edges OUTER holds, an integer array, a list or a set.
# The lines after it stop when this side's nodes do not cover the declared interface from end to end, once, when the
# boundary the mesh names interface is not exactly the whole interface line, or when a node is held or free otherwise
# than the data say.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
# ── mesh: SplineGeometry.AddRectangle edge order is bottom, right, top, left ──
geo = SplineGeometry()
# each edge named as the outer data name it, the interface's "interface"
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
fes = H1(mesh, order=ORDER,
         dirichlet=(_held + "|interface" if SIDE == "dirichlet" else _held))
u, v = fes.TnT()

# node -> dof map and the outer node set (every dof's node: lagrange_nodes)
vdof, vxy = lagrange_nodes(fes)

outer_v = np.where([any(_g is not None and _on_edge(_x, _y, _p) for _p, _g in OUTER.items())
                    for _x, _y in vxy[:, :2]])[0]
outer_dofs = vdof[outer_v]

a = BilinearForm(fes)
a += K * grad(u) * grad(v) * dx
if REACTION:
    a += REACTION * u * v * dx
f = LinearForm(fes)
# VOLUMETRIC SOURCE. F_SRC is sampled at the vertices and carried by a
# GridFunction, which IS a CoefficientFunction, so the linear form's source
# varies in space instead of being the constant it used to be. It is the
# interpolant of the source in the space of ORDER (values at the nodes, then
# from_values), so its error is of the order of the discretization error itself. F_SRC called on
# ngsolve's own x, y gives the source itself as a CoefficientFunction (the other
# route the statement above hole 1 names).
gff = GridFunction(fes)
gff.vec[:] = 0.0
gff.vec.FV().NumPy()[vdof] = np.broadcast_to(
    np.asarray(F_SRC(vxy[:, 0], vxy[:, 1]), float), (len(vdof),))
from_values(gff, vdof)
f += gff * v * dx
# THE VOLUME LOAD ALONE, in its own form. The Neumann branch adds the partner's
# interface term into `f`; the flux recovery at the bottom must subtract the
# volume load WITHOUT it, on both sides — subtracting the combined vector is
# what made the reaction look like zero on the Neumann side.
f_vol = LinearForm(fes)
f_vol += gff * v * dx

gfu = GridFunction(fes)                    # also carries the Dirichlet data
gfu.vec[:] = 0.0
for i_v, d in zip(outer_v, outer_dofs):
    gfu.vec[int(d)] = float(G_OUTER(vxy[i_v, 0], vxy[i_v, 1]))
from_values(gfu, outer_dofs)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# ── WHAT THE SERVED LINES BELOW RELY ON, CHECKED (served) ─ keep this block.
#    y_if is the coordinate ALONG the interface: x on a horizontal one (the
#    name is the vertical case's). And the two served lines that integrate over
#    ds("interface") need a boundary of exactly that name on the interface line:
#    NGSolve integrates a ds() over a name the mesh does not carry over NOTHING,
#    with no error, so the Neumann load and the flux weights come out zero.
#    (The n = 1 case has no interface: only each node's dof and point, _d2p.)
_ld, _lp = lagrange_nodes(fes)                       # every node's dof and point
_d2p = {int(_d): _pt for _d, _pt in zip(_ld, _lp)}
if COUPLED:                                          # the n = 1 case has no interface
    # THE INTERFACE NODES, SERVED (openpaso_interface.interface_nodes): which dofs lie
    # on the interface is the coupling's bookkeeping, not built in the hole: every node of this space on the declared
    # line -- lagrange_nodes(fes): its vertices and, at ORDER 2, its edge midpoints -- sorted along the line; y_if
    # their coordinate along it; a mesh that does not cover the line from end to end, once, stops there.
    from openpaso_interface import interface_nodes
    iface_v, y_if = (np.asarray(_r) for _r in interface_nodes(_lp, TOL, AX, IFACE_X, (ALO, AHI)))
    iface_v = iface_v.astype(int)
    iface_dofs = _ld[iface_v]                       # their dofs, in that order
    _line = {_d for _d, _pt in _d2p.items() if abs(_pt[AX] - IFACE_X) < TOL}   # the line's dofs (checks below)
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
#   hole built: a dof fes.FreeDofs() leaves free is free, every other held, at every node of the space
#   (lagrange_nodes(fes): the vertices and, at ORDER 2, the edge and cell nodes). (The values it holds are not compared
#   here: the audit's boundary check judges the field on the held pieces after the level.) A space whose dirichlet= set
#   leaves an edge free while the problem holds it (or the reverse) solves a different problem and converges cleanly to
#   it (measured: a side copied "the NON-interface x-boundary" and left both edges the interface ends on natural).
from openpaso_interface import held_boundary_reason
_free = fes.FreeDofs()
_why = held_boundary_reason(_lp, [not _free[int(_d)] for _d in _ld], OUTER, ((X0, X1), (Y0, Y1)), TOL, _GAMMA,
                            SIDE == "dirichlet", cfg=_cfg_all)
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one fes.FreeDofs() does not leave free: the dirichlet= "
                     f"names of the space must name exactly the edges the outer data hold"
                     + (", and the interface" if COUPLED and SIDE == "dirichlet" else
                        ", and not the interface" if COUPLED else "") + ". Nothing was solved.")
if COUPLED:                                          # the n = 1 case has no interface
    # the interface cells: each boundary element of "interface", as positions of its dofs in iface_dofs (its two
    # vertices, then its edge: VTK's order)
    _pos = {int(_d): _i for _i, _d in enumerate(iface_dofs)}
    iface_cells = [[_pos[int(_d)] for _d in fes.GetDofNrs(_el) if int(_d) in _pos]
                   for _el in mesh.Boundaries("interface").Elements()]

    if SIDE == "dirichlet":
        T_if = sample(imp, "values", T_INIT, y_if, iface_cells)
        from openpaso_interface import held_trace       # an interface node the outer data hold keeps their value
        T_if = np.asarray(held_trace(T_if, _lp[iface_v], OUTER, ((X0, X1), (Y0, Y1)), TOL, _GAMMA), float)
        for d, t in zip(iface_dofs, T_if):
            gfu.vec[int(d)] = float(t)
        from_values(gfu, iface_dofs)
    else:
        q_if = sample(imp, "normal_fluxes", Q_INIT, y_if, iface_cells)
        gfun = GridFunction(fes)               # the trace of the partner's samples
        gfun.vec[:] = 0.0
        for d, q in zip(iface_dofs, q_if):
            gfun.vec[int(d)] = float(q)
        from_values(gfun, iface_dofs)
        f += gfun * v * ds("interface")        # APPLY the partner's number unchanged
        _f_loaded = f                          # served: the form that now carries the import's term

# THE SOLVE AND THE RECOVERY RUN AT MODULE LEVEL, NOT INSIDE A `with` BLOCK: the hole
# sat inside `with TaskManager():`, and a fill written at column 0 ended that block and
# broke the served lines after it with an IndentationError (measured).
# Wrap your own solve in `with TaskManager():` if you want its threads.
# Uses: fes, gfu and f from hole 1, K and REACTION.
# Leaves:
#   `a`  a BilinearForm of the operator on fes, assembled with no boundary condition in it: the served lines read its
#     matrix for the flux recovery and the self-checks.
#   `f`  assembled: the volume load, with the partner's interface load on the Neumann role.
#   `f_vol`  a LinearForm on fes, assembled, holding the volume load alone: a form other than f on the Neumann role.
#   `gfu`  the solution: its held values on every dof fes leaves held, and the assembled system solved on the free
#     dofs.
# The lines after it stop when a value of the solved field is not finite, when on the Dirichlet role an interface node
# between its ends has no applied value at its position, when on the Dirichlet role the solution misses the partner's
# values at an interface node between its ends by more than the floating-point zero plus |grad u| TOL, when an exported
# value or flux is not finite, when on the Neumann role f_vol is the form the served lines added the partner's interface
# load to, and f another form, when on the Neumann role the recovered interface load is zero in floating point at every
# interface node no outer value holds, while the import's own load there is not, when on the Dirichlet role the exported
# flux is the partner's array negated, bit for bit, when the backward error on the free dofs off the interface is above
# the solver_tol config.json declares with its test, for a form that is not condensed, when off the boundary the load f
# the solve used differs from the volume load f_vol by more than the floating-point zero, or both are zero while the
# source is not, or when the export's coordinates are empty.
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

# ── DID THE PARTNER'S TRACE ENTER THE SOLVE? (served) ─ keep this block.
#    A Dirichlet side whose solve freed the interface dofs returns its own
#    answer there, and the coupling "converges" to two fields that disagree.
#    Measured: with the interface left out of the space's dirichlet= set, the
#    solved vector replaces the imported values, the side exports its own
#    insulated trace and nothing stops it. The two end
#    nodes are left out -- the outer boundary may hold them too. The nodes
#    are the mesh's own on the interface line, never the list the trace was
#    written through: a list naming the wrong dofs agrees with itself.
# THE VALUES THE SOLVE APPLIED, read back at the checked nodes (the projection depends on the whole node set it
# is made onto, so it is not recomputed on a subset)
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


_tv = sorted((float(_d2p[_d][AL]), _d) for _d in _line) if COUPLED else []
_tv = [(_a, _d) for _a, _d in _tv if ALO + TOL < _a < AHI - TOL]
if COUPLED and SIDE == "dirichlet" and _tv:
    # per node: its gap and the uncertainty of its value at a point, |grad u| TOL (grad_at)
    _gz = [(abs(value_at(gfu, _d) - float(_t)), grad_at(gfu, _d) * TOL) for (_a, _d), _t in
           zip(_tv, _applied_at(y_if, np.array([_a for _a, _ in _tv], float), T_if))]
    _gap = max(_g for _g, _ in _gz)
    from openpaso_interface import REL_FLOOR
    # HELD means equal to the applied values to the floating-point zero, REL_FLOOR of the values: held values are
    # imposed values, and a solve that imposes them keeps them exactly (a direct solve of the lifted system, a
    # condensed solve, an iterative solve whose initial guess holds them on a system that keeps them: gap 0.0,
    # measured). An iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to
    # its tolerance (measured, dolfinx CG and GMRES at rtol 1e-6 to 1e-10: 2e-13 to 5e-9 of the values), and no
    # declared solver test bounds a held value: the test is of the system of the dofs no condition holds.
    _hold = REL_FLOOR
    if any(_g > _hold * float(np.abs(np.asarray(T_if, float)).max()) + _z for _g, _z in _gz):
        raise SystemExit("EXPORT SELF-CHECK: the partner's temperature is not in the solution at "
                         "the interface nodes (largest gap %.3e, above %g of the values, the floating-point "
                         "zero -- held values are imposed values -- plus |grad u| TOL at a node whose "
                         "value is evaluated there): on the Dirichlet side the "
                         "interface must be held -- named in the space's dirichlet= set, or "
                         "cleared from the mask the solve inverts on -- and the solve must keep "
                         "the values already in gfu. A solve that frees them returns this "
                         "side's own answer and couples to nothing." % (_gap, _hold) +
                             " Impose the held values exactly: condense the held unknowns, or zero their columns with the lifting "
                             "and solve directly, or set them into the initial guess of an iterative solve that keeps them; an "
                             "iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to its "
                             "tolerance.")

# Outward normal flux density q = -(k grad T).n on the interface: THE CONSISTENT (REACTION) FLUX.
# From a(u,v) - (f,v) = int_dOmega (k grad u . n) v ds = -int_Gamma q v ds, for every interface basis
# function phi_i: int_Gamma q phi_i ds = -r_i, r = A u_h - b_vol, the UNCONSTRAINED residual (NGSolve's
# a.mat and load vectors never see the Dirichlet condition: it lives in fes.FreeDofs()); the export is the
# density with that functional, at every ORDER (trace_flux). ONE FORMULA,
# BOTH SIDES: subtract the VOLUME load alone, and the Neumann side's free interface rows carry exactly the
# functional the partner applied (on the Dirichlet side f_vol == f). Handing the Neumann side a flux and
# reading it back is an assembly identity (the L2 projection of -g), not a convergence test
# (tests/test_interface_flux_recovery.py tests sign, weight, facet set, blocked dofs).
# MEASURED on the Dirichlet side against an analytic flux it is never handed
# (tests/test_interface_flux_converges_to_a_known_exact_flux.py; P1, 8..64 cells, interior interface
# nodes): 2.889e-01 7.243e-02 1.814e-02 4.556e-03, order 1.996 1.998 1.993; first order (1.10, 1.06,
# 1.04) at the two end nodes. The L2-projected gradient this replaced: order ~1
# away from the ends (0.93), 0.50 in rms, stalling at 2.6 (true flux 2 to 5) in the max norm.
if COUPLED:                                 # the n = 1 case recovers no interface flux
    rvec = f.vec.CreateVector()
    rvec.data = a.mat * gfu.vec - f_vol.vec    # r = A u_h - b_vol, no bc

    # An interface end node that ALSO lies on the outer Dirichlet boundary carries
    # the OUTER reaction as well: its row is dropped, its value the degree-k
    # polynomial through the next k + 1 nodes (trace_flux, openpaso_density).
    # outer_dofs AS DOF NUMBERS, whatever the hole built: np.isin reads a Python set
    # as ONE object and a BitArray (fes.GetDofs(...)) as bits, and read so this rule
    # matches nothing and the corner values go out unreplaced.
    _od = outer_dofs
    if type(_od).__name__ == "BitArray":
        _od = [_i for _i in range(len(_od)) if _od[_i]]
    elif isinstance(_od, (set, frozenset)):
        _od = sorted(_od)
    suspect = np.isin(iface_dofs, np.asarray(_od, int))
    Q = trace_flux(fes, rvec, iface_dofs, y_if, suspect, iface_cells)
# ── EXPORT SELF-CHECK ─ keep this block. It stops the three exports that look
#    fine and are worthless: a non-finite field; a Neumann side whose recovered
#    load is zero in floating point where one was imported (the no-load answer,
#    a flux of ~0); and a flux that is the partner's
#    array negated instead of a recovery from THIS side's own system.
if not COUPLED:
    print(NO_INTERFACE)                     # the n = 1 case: nothing is exported
else:
    _chk_vals = np.asarray([value_at(gfu, d) for d in iface_dofs], float).ravel()
    _chk_flux = np.asarray(Q, float).ravel()
    if not (np.isfinite(_chk_vals).all() and np.isfinite(_chk_flux).all()):
        raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or fluxes; "
                         "the solve did not produce a usable field, so nothing was "
                         "exported")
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
        _chk_lf += gfun * v * ds("interface")
        _chk_lf.Assemble()
        _chk_on = np.where(~np.asarray(suspect, bool))[0]       # the interface nodes no outer value holds
        _chk_ids = np.asarray(iface_dofs, int)[_chk_on]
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
            raise SystemExit(f"EXPORT SELF-CHECK: the recovered interface flux is zero in floating point: r = A u - b_vol is "
                             f"within its floating-point zero, REL_FLOOR (|A||u| + |b_vol|), at the "
                             f"{_chk_on.size} interface nodes no outer value holds (|r_i| at most {_chk_x:.1e}), while the "
                             f"imported flux makes a load int g phi_i ds there of up to {_chk_y:.1e}, above that zero. "
                             f"{_chk_says}. Fix the application; do not couple on")
    # (Dirichlet role only: a Neumann side's consistent recovery of a CONSTANT
    #  applied flux can legitimately reproduce it to the last bit.)
    if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
            and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported flux is the partner's "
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
            f"this a and f. Three ways measured to get here: a mask whose bits are not the "
            f"free dofs (a loop over a BitArray yields True/False, not dof numbers), a "
            f"correction applied to the load alone instead of to the residual that the "
            f"values already in gfu leave, and a solve whose result went into another "
            f"vector (M.Mult(x, y) writes M x INTO y). The flux recovery above reads the "
            f"same a.mat, so nothing was exported.")

# THE LOAD THE SOLVE USED CARRIES THE SOURCE. Off every boundary, f (the solve's
# load) and f_vol (the one the flux recovery subtracts) are the same volume
# integral. Measured on coupled runs: f built and never assembled (the side solved
# with no source through a whole ladder, and the check above -- which compares A u
# with that same f -- passed it); and f assembled, then written over by the solve's
# own Mult call.
_chk_bd = fes.GetDofs(mesh.Boundaries(".*"))
_chk_io = np.array([d for d in range(fes.ndof) if not _chk_bd[d]], int)
if _chk_io.size:
    _chk_lf = np.asarray(f.vec.FV().NumPy(), float)[_chk_io]
    _chk_lv = np.asarray(f_vol.vec.FV().NumPy(), float)[_chk_io]
    _chk_m = max(float(np.abs(_chk_lf).max()), float(np.abs(_chk_lv).max()))
    try:
        _chk_xy = np.array([mesh.vertices[_i].point for _i in range(mesh.nv)], float)
        _chk_s = float(np.abs(np.asarray(F_SRC(_chk_xy[:, 0], _chk_xy[:, 1]), float)).max())
    except Exception:                  # noqa: BLE001 -- a source this line cannot sample: no check
        _chk_s = 0.0
    # ONE INTEGRAL COMPUTED TWICE: off the boundary f and f_vol agree within REL_FLOOR of the load's own norm (the
    # stated floating-point zero relative to a quantity's own norm, SPEC_v6 4.3; was 0.25 of it, a number of its own)
    from openpaso_interface import REL_FLOOR
    if (_chk_m > 0 and np.abs(_chk_lf - _chk_lv).max() > REL_FLOOR * _chk_m) or (_chk_m == 0 and _chk_s > 0):
        raise SystemExit(
            f"LOAD: off the boundary, the load the solve used (f) reaches {np.abs(_chk_lf).max():.3e} "
            f"and the volume load the flux recovery subtracts (f_vol) {np.abs(_chk_lv).max():.3e}"
            + (f", while F_SRC reaches {_chk_s:.3e}" if _chk_m == 0 else "")
            + ". There both are the same volume integral of the source. Two ways measured to get "
              "here: a form built and never assembled (it holds zeros), and a vector written over "
              "after its assembly -- M.Mult(x, y) writes M x INTO y. Nothing was exported.")
# WHAT THE HELD NON-INTERFACE EDGES HOLD, read from the solved field: the line
# printed before the solve says only what this file or config.json states.
from openpaso_interface import REL_FLOOR   # held: equal to the stated value, as the interface check above reads it
_hold = REL_FLOOR                          # at the floating-point zero: held values are imposed values
_chk_hd = [(_d, _pt) for _d, _pt in _d2p.items()
           if not _chk_fd[_d] and (not COUPLED or abs(_pt[AX] - IFACE_X) > TOL)]   # off the interface
if _chk_hd:
    _chk_hu = np.array([value_at(gfu, _d) for _d, _ in _chk_hd])
    _chk_hg = np.array([float(G_OUTER(float(_pt[0]), float(_pt[1]))) for _, _pt in _chk_hd])
    _chk_hz = np.array([grad_at(gfu, _d) * TOL for _d, _ in _chk_hd])     # |grad u| TOL, as above
    print(f"HELD OUTER EDGES: the solved field holds {_chk_hu.min():g} .. {_chk_hu.max():g} there"
          + ("" if (np.abs(_chk_hu - _chk_hg) <= _hold * float(np.abs(_chk_hg).max()) + _chk_hz).all() else
             f", NOT the value stated for them ({_chk_hg.min():g} .. {_chk_hg.max():g}): the stated "
             f"value is not your problem's (\"outer\" in config.json), "
             f"or those dofs are not held at it exactly (held values are imposed values: condense them, or "
             f"set them into the initial guess of an iterative solve that keeps them)."))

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
# flux, named by LEVEL. exports.json is overwritten by the next level; these
# files are not.
# Interpolate THESE onto the probe points your task names. A file the next
# level overwrites cannot carry a mesh study.
# A DUMP DEFECT MUST NOT COST YOU THE SOLVE. exports.json is the driver's
# proof that this participant succeeded, and it is written after these files,
# so an exception here would throw away a coupling iteration that worked.
try:
    with open(f"field_level{LEVEL}.csv", "w") as _f:
        _f.write("x,y,u\n")
        from openpaso_interface import number_format   # the digits config.json declares (17 where none)
        _num = number_format(_cfg.get("print_digits"))
        for _dn, _p in _d2p.items():
            _f.write(f"{_num(_p[0])},{_num(_p[1])},{_num(value_at(gfu, _dn))}\n")
    # this level's cells beside the field file (own_cells)
    from openpaso_interface import write_cells
    write_cells(f"cells_level{LEVEL}.json", own_cells(fes, {_dn: _r for _r, _dn in enumerate(_d2p)}), ORDER)
    # THE INTERFACE FILE (the contract): this side's own trace and its own outward conormal flux
    # q = -(K grad u) . n at the interface points (config.json "interface_points": the points, as their list or by
    # the name of the CSV file that holds them, read by openpaso_interface.declared_interface_points, the one reader;
    # else every node of its interface cells), each
    # evaluated by NGSolve in an element of this mesh that contains the point (mesh(x, y)), with this side's
    # outward normal S e_AX -- not the flux it exports or receives.
    if COUPLED:                                      # the n = 1 case has no interface file
        from openpaso_interface import declared_interface_points
        _pts = declared_interface_points(_cfg)
        if _pts is None:
            _ys = np.sort(np.asarray(y_if, float))            # every node of the interface cells, each once at the
            _ys = _ys[np.concatenate([[True], np.diff(_ys) > TOL])] if _ys.size else _ys   # coordinate identity TOL
            _pts = [((float(IFACE_X), float(_m)) if AX == 0 else (float(_m), float(IFACE_X))) for _m in _ys]
        _n_out = np.zeros(2)
        _n_out[AX] = S
        def _K_at(_mp):                       # K at the point: a number, or the tensor CoefficientFunction evaluated
            if getattr(K, "regional", False):     # per region: the k of the region the point's own element lies in
                _c = np.mean([mesh[_v].point for _v in mesh[ngsolve.ElementId(ngsolve.VOL, _mp.nr)].vertices], axis=0)
                _kv = np.asarray(K(float(_c[0]), float(_c[1])), float)
                return _kv.reshape(2, 2) if _kv.size == 4 else float(_kv) * np.eye(2)
            if isinstance(K, (int, float)):
                return float(K) * np.eye(2)
            _v = np.asarray(K(_mp), float).ravel()
            return _v.reshape(2, 2) if _v.size == 4 else float(_v[0]) * np.eye(2)
        _gu = ngsolve.grad(gfu)
        with open(f"interface_level{LEVEL}.csv", "w") as _f:
            _f.write("x,y,u,q\n")
            for _px, _py in _pts:
                _mp = mesh(float(_px), float(_py))
                _g = np.asarray(_gu(_mp), float).ravel()
                _f.write(f"{_num(_px)},{_num(_py)},{_num(gfu(_mp))},"
                         f"{_num(-float(_n_out @ (_K_at(_mp) @ _g)))}\n")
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
    print(f"[ngsolve per-level dump] level {LEVEL} dump failed: "
          f"{_dump_exc!r}. exports.json is still written, so the coupling\n"
          f"continues, but this level has no field file to hand in. Fix the\n"
          f"names the dump reads and run this level again.")

if COUPLED:                                          # exports.json LAST; the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "temperature",
        "n_points": int(len(iface_v)),
        "coordinates": [([float(IFACE_X), float(yy)] if AX == 0 else [float(yy), float(IFACE_X)])
                        for yy in y_if],
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`
        "cell_dim": 1,                   # line cells
        "values": [value_at(gfu, d) for d in iface_dofs],
        "normal_fluxes": [float(q) for q in Q],
        "degree": int(ORDER),          # the trace's Lagrange degree along the interface
    }), indent=2))
